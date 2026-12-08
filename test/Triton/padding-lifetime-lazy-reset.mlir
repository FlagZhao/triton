// RUN: triton-opt %s --triton-padding-lifetime-lazy-reset="mode=lazy min-tile-m=64" | FileCheck %s --check-prefix=LAZY64
// RUN: triton-opt %s --triton-padding-lifetime-lazy-reset="mode=lazy min-tile-m=16" | FileCheck %s --check-prefix=LAZY16
// RUN: triton-opt %s --triton-padding-lifetime-lazy-reset="mode=eager_2d min-tile-m=64" | FileCheck %s --check-prefix=EAGER
// RUN: triton-opt %s --triton-padding-lifetime-lazy-reset="mode=off min-tile-m=64" | FileCheck %s --check-prefix=OFF
// RUN: triton-opt %s --triton-padding-lifetime-lazy-reset="mode=lazy min-tile-m=64 dump-diag=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=DIAG

//===----------------------------------------------------------------------===//
// Test 1: Online Softmax GQA Attention -> Tier 2 (1D Absorbing-Preimage Hoist + LICM)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @gqa_softmax_hoist
// LAZY64: %[[ROW_VALID:.*]] = arith.cmpi slt,
// LAZY64-DAG: %[[TRUE_1D:.*]] = arith.constant dense<true> : tensor<128xi1>
// LAZY64-DAG: %[[ROW_OOB:.*]] = arith.xori %[[ROW_VALID]], %[[TRUE_1D]] : tensor<128xi1>
// LAZY64-DAG: %[[POS_INF:.*]] = arith.constant dense<0x7F800000> : tensor<128xf32>
// LAZY64: scf.for
// LAZY64: %[[M_NEW:.*]] = arith.maximumf {{.*}} : tensor<128xf32>
// LAZY64: %[[M_FOR_EXP:.*]] = arith.select %[[ROW_OOB]], %[[POS_INF]], %[[M_NEW]] : tensor<128xi1>, tensor<128xf32>
// LAZY64: %[[M_2D:.*]] = tt.expand_dims %[[M_FOR_EXP]] {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
// LAZY64: %[[M_BCAST:.*]] = tt.broadcast %[[M_2D]] : tensor<128x1xf32> -> tensor<128x128xf32>
// LAZY64: %[[S_SHIFT:.*]] = arith.subf %{{.*}}, %[[M_BCAST]] : tensor<128x128xf32>
// LAZY64: %[[P_F32:.*]] = math.exp2 %[[S_SHIFT]] : tensor<128x128xf32>
// LAZY64: %[[P_BF16:.*]] = arith.truncf %[[P_F32]] : tensor<128x128xf32> to tensor<128x128xbf16>
// LAZY64-NOT: arith.select {{.*}} : tensor<128x128xi1>
// LAZY64: tt.dot %[[P_BF16]],
// LAZY64: scf.yield %{{.*}}, %[[M_NEW]], %{{.*}} : tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>

// EAGER-LABEL: tt.func public @gqa_softmax_hoist
// EAGER: scf.for
// EAGER: %[[P_BF16:.*]] = arith.truncf %{{.*}} : tensor<128x128xf32> to tensor<128x128xbf16>
// EAGER: %[[EAGER_MASK:.*]] = tt.broadcast %{{.*}} : tensor<128x1xi1> -> tensor<128x128xi1>
// EAGER: %[[P_CLEAN:.*]] = arith.select %[[EAGER_MASK]], %[[P_BF16]], %{{.*}} : tensor<128x128xi1>, tensor<128x128xbf16>
// EAGER: tt.dot %[[P_CLEAN]],

// OFF-LABEL: tt.func public @gqa_softmax_hoist
// OFF-NOT: arith.xori
// OFF-NOT: arith.select

// DIAG: "kernel":"gqa_softmax_hoist"{{.*}}"tile_m":128{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier2_absorbing_preimage_hoist"

tt.func public @gqa_softmax_hoist(
    %q_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %k_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %v_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %o_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32,
    %n_iters: i32) {
  %c0 = arith.constant 0 : i32
  %c128 = arith.constant 128 : i32
  %zero_bf16 = arith.constant dense<0.0> : tensor<128x128xbf16>
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %zero_1d = arith.constant dense<0.0> : tensor<128xf32>
  %neg_inf_1d = arith.constant dense<0xFF800000> : tensor<128xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %q = tt.load %q_ptrs, %rv_2d, %zero_bf16 : tensor<128x128x!tt.ptr<bf16>>

  %res:3 = scf.for %iv = %c0 to %n_iters step %c128
      iter_args(%acc_in = %zero_f32, %m_i = %neg_inf_1d, %l_i = %zero_1d)
      -> (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>) : i32 {
    %k = tt.load %k_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %v = tt.load %v_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %s = tt.dot %q, %k, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    %row_max = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maximumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x128xf32>) -> tensor<128xf32>
    %m_new = arith.maximumf %m_i, %row_max : tensor<128xf32>
    %m_new_2d = tt.expand_dims %m_new {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %m_bcast = tt.broadcast %m_new_2d : tensor<128x1xf32> -> tensor<128x128xf32>
    %s_shifted = arith.subf %s, %m_bcast : tensor<128x128xf32>
    %p_f32 = math.exp2 %s_shifted : tensor<128x128xf32>
    %p_sum = "tt.reduce"(%p_f32) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sm = arith.addf %a, %b : f32
      tt.reduce.return %sm : f32
    }) : (tensor<128x128xf32>) -> tensor<128xf32>
    %l_new = arith.addf %l_i, %p_sum : tensor<128xf32>
    %p_bf16 = arith.truncf %p_f32 : tensor<128x128xf32> to tensor<128x128xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc_in : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    scf.yield %acc_next, %m_new, %l_new : tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>
  }

  %o_bf16 = arith.truncf %res#0 : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %o_ptrs, %o_bf16, %rv_2d : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 2: FP8 Online Softmax with max_offset = 8.0 (`fma(s, scale, bcast(bias_1d))`)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @fp8_softmax_max_offset
// LAZY64: %[[ROW_VALID:.*]] = arith.cmpi slt,
// LAZY64-DAG: %[[TRUE_1D:.*]] = arith.constant dense<true> : tensor<128xi1>
// LAZY64-DAG: %[[ROW_OOB:.*]] = arith.xori %[[ROW_VALID]], %[[TRUE_1D]] : tensor<128xi1>
// LAZY64-DAG: %[[NEG_INF:.*]] = arith.constant dense<0xFF800000> : tensor<128xf32>
// LAZY64: scf.for
// LAZY64: %[[BIAS_1D:.*]] = arith.subf %{{.*}}, %{{.*}} : tensor<128xf32>
// LAZY64: %[[BIAS_CLEAN:.*]] = arith.select %[[ROW_OOB]], %[[NEG_INF]], %[[BIAS_1D]] : tensor<128xi1>, tensor<128xf32>
// LAZY64: %[[BIAS_2D1:.*]] = tt.expand_dims %[[BIAS_CLEAN]] {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
// LAZY64: %[[BIAS_BCAST:.*]] = tt.broadcast %[[BIAS_2D1]] : tensor<128x1xf32> -> tensor<128x128xf32>
// LAZY64: %[[FMA_OUT:.*]] = math.fma %{{.*}}, %{{.*}}, %[[BIAS_BCAST]] : tensor<128x128xf32>
// LAZY64: %[[P_F32:.*]] = math.exp2 %[[FMA_OUT]] : tensor<128x128xf32>
// LAZY64: %[[P_FP8:.*]] = tt.fp_to_fp %[[P_F32]]
// LAZY64-NOT: arith.select {{.*}} : tensor<128x128xi1>
// LAZY64: tt.dot %[[P_FP8]],

// DIAG: "kernel":"fp8_softmax_max_offset"{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier2_absorbing_preimage_hoist"

tt.func public @fp8_softmax_max_offset(
    %q_ptrs: tensor<128x128x!tt.ptr<f8E4M3FN>>,
    %k_ptrs: tensor<128x128x!tt.ptr<f8E4M3FN>>,
    %v_ptrs: tensor<128x128x!tt.ptr<f8E4M3FN>>,
    %o_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32,
    %n_iters: i32) {
  %c0 = arith.constant 0 : i32
  %c128 = arith.constant 128 : i32
  %zero_fp8 = arith.constant dense<0.0> : tensor<128x128xf8E4M3FN>
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %scale_2d = arith.constant dense<0.125> : tensor<128x128xf32>
  %scale_1d = arith.constant dense<0.125> : tensor<128xf32>
  %max_offset = arith.constant dense<8.0> : tensor<128xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %q = tt.load %q_ptrs, %rv_2d, %zero_fp8 : tensor<128x128x!tt.ptr<f8E4M3FN>>

  %acc = scf.for %iv = %c0 to %n_iters step %c128
      iter_args(%acc_in = %zero_f32) -> (tensor<128x128xf32>) : i32 {
    %k = tt.load %k_ptrs : tensor<128x128x!tt.ptr<f8E4M3FN>>
    %v = tt.load %v_ptrs : tensor<128x128x!tt.ptr<f8E4M3FN>>
    %s = tt.dot %q, %k, %zero_f32 : tensor<128x128xf8E4M3FN> * tensor<128x128xf8E4M3FN> -> tensor<128x128xf32>
    %row_max = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maximumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x128xf32>) -> tensor<128xf32>
    %m_scaled = arith.mulf %row_max, %scale_1d : tensor<128xf32>
    %bias_1d = arith.subf %max_offset, %m_scaled : tensor<128xf32>
    %bias_2d1 = tt.expand_dims %bias_1d {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %bias_bcast = tt.broadcast %bias_2d1 : tensor<128x1xf32> -> tensor<128x128xf32>
    %s_fma = math.fma %s, %scale_2d, %bias_bcast : tensor<128x128xf32>
    %p_f32 = math.exp2 %s_fma : tensor<128x128xf32>
    %p_fp8 = tt.fp_to_fp %p_f32, rounding = rtne : tensor<128x128xf32> -> tensor<128x128xf8E4M3FN>
    %acc_next = tt.dot %p_fp8, %v, %acc_in : tensor<128x128xf8E4M3FN> * tensor<128x128xf8E4M3FN> -> tensor<128x128xf32>
    scf.yield %acc_next : tensor<128x128xf32>
  }

  %o_bf16 = arith.truncf %acc : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %o_ptrs, %o_bf16, %rv_2d : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 3: Sigmoid Attention -> Tier 2 (Hoisted 1D -inf Bias outside scf.for)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @sigmoid_attention_hoist
// LAZY64: %[[ROW_VALID:.*]] = arith.cmpi slt,
// LAZY64-DAG: %[[TRUE_1D:.*]] = arith.constant dense<true> : tensor<128xi1>
// LAZY64-DAG: %[[ROW_OOB:.*]] = arith.xori %[[ROW_VALID]], %[[TRUE_1D]] : tensor<128xi1>
// LAZY64-DAG: %[[NEG_INF:.*]] = arith.constant dense<0xFF800000> : tensor<128xf32>
// LAZY64-DAG: %[[ZERO_1D:.*]] = arith.constant dense<0.000000e+00> : tensor<128xf32>
// LAZY64: %[[BIAS_1D:.*]] = arith.select %[[ROW_OOB]], %[[NEG_INF]], %[[ZERO_1D]] : tensor<128xi1>, tensor<128xf32>
// LAZY64: %[[BIAS_2D1:.*]] = tt.expand_dims %[[BIAS_1D]] {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
// LAZY64: %[[BIAS_2D:.*]] = tt.broadcast %[[BIAS_2D1]] : tensor<128x1xf32> -> tensor<128x128xf32>
// LAZY64: scf.for
// LAZY64: %[[S_CLEAN:.*]] = arith.addf %{{.*}}, %[[BIAS_2D]] : tensor<128x128xf32>
// LAZY64: %[[NEG_S:.*]] = arith.negf %[[S_CLEAN]] : tensor<128x128xf32>
// LAZY64: %[[EXP_NEG:.*]] = math.exp %[[NEG_S]] : tensor<128x128xf32>
// LAZY64-NOT: arith.select
// LAZY64: tt.dot %{{.*}},

// DIAG: "kernel":"sigmoid_attention_hoist"{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier2_absorbing_preimage_hoist"

tt.func public @sigmoid_attention_hoist(
    %q_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %k_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %v_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %o_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32,
    %n_iters: i32) {
  %c0 = arith.constant 0 : i32
  %c128 = arith.constant 128 : i32
  %zero_bf16 = arith.constant dense<0.0> : tensor<128x128xbf16>
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %one_f32 = arith.constant dense<1.0> : tensor<128x128xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %q = tt.load %q_ptrs, %rv_2d, %zero_bf16 : tensor<128x128x!tt.ptr<bf16>>

  %acc = scf.for %iv = %c0 to %n_iters step %c128
      iter_args(%acc_in = %zero_f32) -> (tensor<128x128xf32>) : i32 {
    %k = tt.load %k_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %v = tt.load %v_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %s = tt.dot %q, %k, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    // sigmoid(s) = 1.0 / (1.0 + exp(-s))
    %neg_s = arith.negf %s : tensor<128x128xf32>
    %exp_neg_s = math.exp %neg_s : tensor<128x128xf32>
    %denom = arith.addf %one_f32, %exp_neg_s : tensor<128x128xf32>
    %sig = arith.divf %one_f32, %denom : tensor<128x128xf32>
    %p_bf16 = arith.truncf %sig : tensor<128x128xf32> to tensor<128x128xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc_in : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    scf.yield %acc_next : tensor<128x128xf32>
  }

  %o_bf16 = arith.truncf %acc : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %o_ptrs, %o_bf16, %rv_2d : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 4: Fused Biased LayerNorm + GeLU + Dual Sibling GEMMs -> Tier 3 Lazy Min-Cut
//         Verifies ZERO resets after addf/tanh, and EXACTLY ONE shared select on bf16!
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @biased_layernorm_lazy_mincut
// LAZY64-NOT: arith.select
// LAZY64: arith.addf %{{.*}}, %{{.*}} : tensor<128x64xf32>
// LAZY64-NOT: arith.select
// LAZY64: tt.extern_elementwise
// LAZY64-NOT: arith.select
// LAZY64: %[[A_BF16:.*]] = arith.truncf %{{.*}} : tensor<128x64xf32> to tensor<128x64xbf16>
// LAZY64: %[[A_CLEAN:.*]] = arith.select %{{.*}}, %[[A_BF16]], %{{.*}} : tensor<128x64xi1>, tensor<128x64xbf16>
// LAZY64-NOT: arith.select
// LAZY64: tt.dot %[[A_CLEAN]], %{{.*}},
// LAZY64-NOT: arith.select
// LAZY64: tt.dot %[[A_CLEAN]], %{{.*}},

// DIAG: "kernel":"biased_layernorm_lazy_mincut"{{.*}}"chosen_tier":"tier3_lazy_mincut_select"
// DIAG: "kernel":"biased_layernorm_lazy_mincut"{{.*}}"chosen_tier":"tier3_lazy_mincut_select_shared"

tt.func public @biased_layernorm_lazy_mincut(
    %x_ptrs: tensor<128x64x!tt.ptr<f32>>,
    %beta_ptrs: tensor<64x!tt.ptr<f32>>,
    %w1_ptrs: tensor<64x128x!tt.ptr<bf16>>,
    %w2_ptrs: tensor<64x128x!tt.ptr<bf16>>,
    %y1_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %y2_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x64xf32>
  %zero_acc = arith.constant dense<0.0> : tensor<128x128xf32>
  %half = arith.constant dense<0.5> : tensor<128x64xf32>
  %one = arith.constant dense<1.0> : tensor<128x64xf32>
  %eps = arith.constant dense<1.0e-5> : tensor<128x64xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_64 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x64xi1>
  %rv_128 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %x = tt.load %x_ptrs, %rv_64, %zero_f32 : tensor<128x64x!tt.ptr<f32>>
  %beta = tt.load %beta_ptrs : tensor<64x!tt.ptr<f32>>
  %beta_2d1 = tt.expand_dims %beta {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
  %beta_bcast = tt.broadcast %beta_2d1 : tensor<1x64xf32> -> tensor<128x64xf32>

  // Norm + beta (+ shift) -> GeLU -> truncf -> TWO sibling GEMMs (e.g., Gate + Up)
  %x_sq = arith.mulf %x, %x : tensor<128x64xf32>
  %var_eps = arith.addf %x_sq, %eps : tensor<128x64xf32>
  %rstd = math.rsqrt %var_eps : tensor<128x64xf32>
  %norm = arith.mulf %x, %rstd : tensor<128x64xf32>
  %shifted = arith.addf %norm, %beta_bcast : tensor<128x64xf32>
  %t = tt.extern_elementwise %shifted {libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"} : (tensor<128x64xf32>) -> tensor<128x64xf32>
  %t_p1 = arith.addf %t, %one : tensor<128x64xf32>
  %half_h = arith.mulf %shifted, %half : tensor<128x64xf32>
  %gelu = arith.mulf %half_h, %t_p1 : tensor<128x64xf32>
  %a_bf16 = arith.truncf %gelu : tensor<128x64xf32> to tensor<128x64xbf16>

  %w1 = tt.load %w1_ptrs : tensor<64x128x!tt.ptr<bf16>>
  %w2 = tt.load %w2_ptrs : tensor<64x128x!tt.ptr<bf16>>
  %y1 = tt.dot %a_bf16, %w1, %zero_acc : tensor<128x64xbf16> * tensor<64x128xbf16> -> tensor<128x128xf32>
  %y2 = tt.dot %a_bf16, %w2, %zero_acc : tensor<128x64xbf16> * tensor<64x128xbf16> -> tensor<128x128xf32>

  %y1_bf16 = arith.truncf %y1 : tensor<128x128xf32> to tensor<128x128xbf16>
  %y2_bf16 = arith.truncf %y2 : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %y1_ptrs, %y1_bf16, %rv_128 : tensor<128x128x!tt.ptr<bf16>>
  tt.store %y2_ptrs, %y2_bf16, %rv_128 : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 5: Dirty tt.load Missing other=0.0 -> Tier 1 Source Repair (0 extra ops!)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @dirty_load_source_repair
// LAZY64: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<128x64xbf16>
// LAZY64: %[[A:.*]] = tt.load %{{.*}}, %{{.*}}, %[[ZERO]] : tensor<128x64x!tt.ptr<bf16>>
// LAZY64-NOT: arith.select
// LAZY64: tt.dot %[[A]],

// EAGER-LABEL: tt.func public @dirty_load_source_repair
// EAGER: %[[A_DIRTY:.*]] = tt.load %{{.*}}, %{{.*}} : tensor<128x64x!tt.ptr<bf16>>
// EAGER: %[[A_CLEAN:.*]] = arith.select %{{.*}}, %[[A_DIRTY]], %{{.*}} : tensor<128x64xi1>, tensor<128x64xbf16>
// EAGER: tt.dot %[[A_CLEAN]],

// DIAG: "kernel":"dirty_load_source_repair"{{.*}}"taint_state":"DEAD_DIRTY"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier1_source_repair"

tt.func public @dirty_load_source_repair(
    %a_ptrs: tensor<128x64x!tt.ptr<bf16>>,
    %b_ptrs: tensor<64x128x!tt.ptr<bf16>>,
    %c_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_acc = arith.constant dense<0.0> : tensor<128x128xf32>
  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_64 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x64xi1>
  %rv_128 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  // Missing `other = 0.0`!
  %a = tt.load %a_ptrs, %rv_64 : tensor<128x64x!tt.ptr<bf16>>
  %b = tt.load %b_ptrs : tensor<64x128x!tt.ptr<bf16>>
  %c = tt.dot %a, %b, %zero_acc : tensor<128x64xbf16> * tensor<64x128xbf16> -> tensor<128x128xf32>
  %c_bf16 = arith.truncf %c : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %c_ptrs, %c_bf16, %rv_128 : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 6: Negative Safety Test - Unmasked tt.store -> MUST NOT REWRITE
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @negative_unmasked_store_safety
// LAZY64-NOT: arith.select
// LAZY64-NOT: arith.xori
// LAZY64: %[[P_BF16:.*]] = arith.truncf %{{.*}} : tensor<128x128xf32> to tensor<128x128xbf16>
// LAZY64: tt.dot %[[P_BF16]],
// LAZY64: tt.store %{{.*}}, %{{.*}} : tensor<128x128x!tt.ptr<bf16>>

// DIAG: "kernel":"negative_unmasked_store_safety"{{.*}}"safety_verdict":"UNSAFE"{{.*}}"safety_reason":"unmasked_store"{{.*}}"chosen_tier":"none_unsafe"

tt.func public @negative_unmasked_store_safety(
    %a_ptrs: tensor<128x128x!tt.ptr<f32>>,
    %b_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %c_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %a = tt.load %a_ptrs, %rv_2d, %zero_f32 : tensor<128x128x!tt.ptr<f32>>
  %e = math.exp2 %a : tensor<128x128xf32>
  %p = arith.truncf %e : tensor<128x128xf32> to tensor<128x128xbf16>
  %b = tt.load %b_ptrs : tensor<128x128x!tt.ptr<bf16>>
  %c = tt.dot %p, %b, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  %c_bf16 = arith.truncf %c : tensor<128x128xf32> to tensor<128x128xbf16>
  // UNMASKED STORE: dead rows escape to global memory!
  tt.store %c_ptrs, %c_bf16 : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 7: Negative Safety Test - M-axis (axis = 0) tt.reduce -> MUST NOT REWRITE
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @negative_m_axis_reduce_safety
// LAZY64-NOT: arith.select
// LAZY64-NOT: arith.xori
// LAZY64: %[[P_BF16:.*]] = arith.truncf %{{.*}} : tensor<128x128xf32> to tensor<128x128xbf16>
// LAZY64: tt.dot %[[P_BF16]],

// DIAG: "kernel":"negative_m_axis_reduce_safety"{{.*}}"safety_verdict":"UNSAFE"{{.*}}"safety_reason":"m_axis_reduce"{{.*}}"chosen_tier":"none_unsafe"

tt.func public @negative_m_axis_reduce_safety(
    %a_ptrs: tensor<128x128x!tt.ptr<f32>>,
    %b_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %out_ptrs: tensor<128x!tt.ptr<f32>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %a = tt.load %a_ptrs, %rv_2d, %zero_f32 : tensor<128x128x!tt.ptr<f32>>
  %e = math.exp2 %a : tensor<128x128xf32>
  %p = arith.truncf %e : tensor<128x128xf32> to tensor<128x128xbf16>
  %b = tt.load %b_ptrs : tensor<128x128x!tt.ptr<bf16>>
  %c = tt.dot %p, %b, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  // Cross-row reduction along axis 0 mixes live and dead rows!
  %col_sum = "tt.reduce"(%c) <{axis = 0 : i32}> ({
  ^bb0(%x: f32, %y: f32):
    %s = arith.addf %x, %y : f32
    tt.reduce.return %s : f32
  }) : (tensor<128x128xf32>) -> tensor<128xf32>
  tt.store %out_ptrs, %col_sum : tensor<128x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 8: Small Tile Cost Gate (`BLOCK_M = 16`)
//         Must NOT rewrite with min-tile-m=64; MUST rewrite with min-tile-m=16!
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @negative_small_tile_cost_gate
// LAZY64-NOT: arith.select
// LAZY64-NOT: arith.xori
// LAZY64: tt.dot %{{.*}},

// LAZY16-LABEL: tt.func public @negative_small_tile_cost_gate
// LAZY16: arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<16x64xi1>, tensor<16x64xbf16>
// LAZY16: tt.dot

// DIAG: "kernel":"negative_small_tile_cost_gate"{{.*}}"tile_m":16{{.*}}"safety_verdict":"SKIPPED"{{.*}}"chosen_tier":"none_small_tile"

tt.func public @negative_small_tile_cost_gate(
    %a_ptrs: tensor<16x64x!tt.ptr<f32>>,
    %b_ptrs: tensor<64x64x!tt.ptr<bf16>>,
    %c_ptrs: tensor<16x64x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<16x64xf32>
  %bias = arith.constant dense<0.25> : tensor<16x64xf32>
  %offs_m = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<16xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<16xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<16x1xi1> -> tensor<16x64xi1>

  %a = tt.load %a_ptrs, %rv_2d, %zero_f32 : tensor<16x64x!tt.ptr<f32>>
  %shifted = arith.addf %a, %bias : tensor<16x64xf32>
  %a_bf16 = arith.truncf %shifted : tensor<16x64xf32> to tensor<16x64xbf16>
  %b = tt.load %b_ptrs : tensor<64x64x!tt.ptr<bf16>>
  %c = tt.dot %a_bf16, %b, %zero_f32 : tensor<16x64xbf16> * tensor<64x64xbf16> -> tensor<16x64xf32>
  %c_bf16 = arith.truncf %c : tensor<16x64xf32> to tensor<16x64xbf16>
  tt.store %c_ptrs, %c_bf16, %rv_2d : tensor<16x64x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Bonus Test 9: SiLU (`x * sigmoid(x)`) is zero-preserving -> NO spurious reset!
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @silu_zero_preserving_clean
// LAZY64-NOT: arith.select
// LAZY64-NOT: arith.xori
// LAZY64: tt.dot

// DIAG: "kernel":"silu_zero_preserving_clean"{{.*}}"taint_state":"DEAD_ZERO"{{.*}}"chosen_tier":"none_clean"

tt.func public @silu_zero_preserving_clean(
    %x_ptrs: tensor<128x64x!tt.ptr<f32>>,
    %w_ptrs: tensor<64x128x!tt.ptr<bf16>>,
    %y_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x64xf32>
  %zero_acc = arith.constant dense<0.0> : tensor<128x128xf32>
  %one_f32 = arith.constant dense<1.0> : tensor<128x64xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_64 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x64xi1>
  %rv_128 = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %x = tt.load %x_ptrs, %rv_64, %zero_f32 : tensor<128x64x!tt.ptr<f32>>
  // sigmoid(x) is 0.5 on dead rows, but x * sigmoid(x) = 0.0 * 0.5 = 0.0!
  %neg_x = arith.negf %x : tensor<128x64xf32>
  %exp_neg = math.exp %neg_x : tensor<128x64xf32>
  %denom = arith.addf %one_f32, %exp_neg : tensor<128x64xf32>
  %sig = arith.divf %one_f32, %denom : tensor<128x64xf32>
  %silu = arith.mulf %x, %sig : tensor<128x64xf32>
  %a_bf16 = arith.truncf %silu : tensor<128x64xf32> to tensor<128x64xbf16>
  %w = tt.load %w_ptrs : tensor<64x128x!tt.ptr<bf16>>
  %y = tt.dot %a_bf16, %w, %zero_acc : tensor<128x64xbf16> * tensor<64x128xbf16> -> tensor<128x128xf32>
  %y_bf16 = arith.truncf %y : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %y_ptrs, %y_bf16, %rv_128 : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Bonus Test 10: TMA Descriptor Load/Store (`tt.descriptor_load` -> Tier 2 hoist)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @tma_descriptor_softmax_hoist
// LAZY64: tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
// LAZY64: arith.cmpi slt,
// LAZY64: arith.xori
// LAZY64: arith.constant dense<0x7F800000> : tensor<128xf32>
// LAZY64: scf.for
// LAZY64: arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<128xi1>, tensor<128xf32>
// LAZY64-NOT: arith.select {{.*}} : tensor<128x128xi1>
// LAZY64: tt.dot

// DIAG: "kernel":"tma_descriptor_softmax_hoist"{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier2_absorbing_preimage_hoist"

tt.func public @tma_descriptor_softmax_hoist(
    %q_base: !tt.ptr<bf16>,
    %o_base: !tt.ptr<bf16>,
    %k_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %v_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %shape_m: i32,
    %shape_d: i32,
    %stride_m: i64,
    %offs_m_base: i32,
    %n_iters: i32) {
  %c0 = arith.constant 0 : i32
  %c128 = arith.constant 128 : i32
  %c1_i64 = arith.constant 1 : i64
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %neg_inf_1d = arith.constant dense<0xFF800000> : tensor<128xf32>

  %q_desc = tt.make_tensor_descriptor %q_base, [%shape_m, %shape_d], [%stride_m, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x128xbf16>
  %o_desc = tt.make_tensor_descriptor %o_base, [%shape_m, %shape_d], [%stride_m, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x128xbf16>
  %q = tt.descriptor_load %q_desc[%offs_m_base, %c0] : !tt.tensordesc<128x128xbf16> -> tensor<128x128xbf16>

  %res:2 = scf.for %iv = %c0 to %n_iters step %c128
      iter_args(%acc_in = %zero_f32, %m_i = %neg_inf_1d)
      -> (tensor<128x128xf32>, tensor<128xf32>) : i32 {
    %k = tt.load %k_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %v = tt.load %v_ptrs : tensor<128x128x!tt.ptr<bf16>>
    %s = tt.dot %q, %k, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    %row_max = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maximumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x128xf32>) -> tensor<128xf32>
    %m_new = arith.maximumf %m_i, %row_max : tensor<128xf32>
    %m_new_2d = tt.expand_dims %m_new {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %m_bcast = tt.broadcast %m_new_2d : tensor<128x1xf32> -> tensor<128x128xf32>
    %s_shifted = arith.subf %s, %m_bcast : tensor<128x128xf32>
    %p_f32 = math.exp2 %s_shifted : tensor<128x128xf32>
    %p_bf16 = arith.truncf %p_f32 : tensor<128x128xf32> to tensor<128x128xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc_in : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
    scf.yield %acc_next, %m_new : tensor<128x128xf32>, tensor<128xf32>
  }

  %o_bf16 = arith.truncf %res#0 : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.descriptor_store %o_desc[%offs_m_base, %c0], %o_bf16 : !tt.tensordesc<128x128xbf16>, tensor<128x128xbf16>
  tt.return
}

//===----------------------------------------------------------------------===//
// Bonus Test 11: Real Triton `offs_m[:, None] < M` (Mx1 cmpi) & Column Mask
//                Combined with `arith.andi` (load in Mx1 form, store in 1D form)
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @combined_row_col_mask_mx1_cmpi
// LAZY64: %[[RES:.*]] = tt.reshape %{{.*}} : tensor<128x1xi1> -> tensor<128xi1>
// LAZY64: %[[EXP:.*]] = tt.expand_dims %[[RES]] {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
// LAZY64: %[[MASK2D:.*]] = tt.broadcast %[[EXP]] : tensor<128x1xi1> -> tensor<128x64xi1>
// LAZY64: %[[CLEAN:.*]] = arith.select %[[MASK2D]], %{{.*}}, %{{.*}} : tensor<128x64xi1>, tensor<128x64xbf16>
// LAZY64: tt.dot %[[CLEAN]],

// DIAG: "kernel":"combined_row_col_mask_mx1_cmpi"{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier3_lazy_mincut_select"

tt.func public @combined_row_col_mask_mx1_cmpi(
    %x_ptrs: tensor<128x64x!tt.ptr<f32>>,
    %w_ptrs: tensor<64x128x!tt.ptr<bf16>>,
    %y_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32,
    %k_valid: i32,
    %n_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x64xf32>
  %zero_acc = arith.constant dense<0.0> : tensor<128x128xf32>
  %bias = arith.constant dense<0.5> : tensor<128x64xf32>

  // Load mask uses Triton's Mx1 comparison idiom ANDed with column mask:
  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %offs_m_mx1 = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
  %m_splat_mx1 = tt.splat %m_valid : i32 -> tensor<128x1xi32>
  %row_mx1 = arith.cmpi slt, %offs_m_mx1, %m_splat_mx1 : tensor<128x1xi32>
  %row_bcast_k = tt.broadcast %row_mx1 : tensor<128x1xi1> -> tensor<128x64xi1>

  %offs_k = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %offs_k_1xk = tt.expand_dims %offs_k {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %k_splat_1xk = tt.splat %k_valid : i32 -> tensor<1x64xi32>
  %col_1xk = arith.cmpi slt, %offs_k_1xk, %k_splat_1xk : tensor<1x64xi32>
  %col_bcast_k = tt.broadcast %col_1xk : tensor<1x64xi1> -> tensor<128x64xi1>
  %load_mask = arith.andi %row_bcast_k, %col_bcast_k : tensor<128x64xi1>

  // Store mask uses 1D comparison idiom ANDed with N column mask (must prove structural equivalence!):
  %m_splat_1d = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_1d = arith.cmpi slt, %offs_m, %m_splat_1d : tensor<128xi32>
  %row_1d_mx1 = tt.expand_dims %row_1d {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %row_bcast_n = tt.broadcast %row_1d_mx1 : tensor<128x1xi1> -> tensor<128x128xi1>
  %offs_n = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %offs_n_1xn = tt.expand_dims %offs_n {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
  %n_splat_1xn = tt.splat %n_valid : i32 -> tensor<1x128xi32>
  %col_1xn = arith.cmpi slt, %offs_n_1xn, %n_splat_1xn : tensor<1x128xi32>
  %col_bcast_n = tt.broadcast %col_1xn : tensor<1x128xi1> -> tensor<128x128xi1>
  %store_mask = arith.andi %row_bcast_n, %col_bcast_n : tensor<128x128xi1>

  %x = tt.load %x_ptrs, %load_mask, %zero_f32 : tensor<128x64x!tt.ptr<f32>>
  %shifted = arith.addf %x, %bias : tensor<128x64xf32>
  %a_bf16 = arith.truncf %shifted : tensor<128x64xf32> to tensor<128x64xbf16>
  %w = tt.load %w_ptrs : tensor<64x128x!tt.ptr<bf16>>
  %y = tt.dot %a_bf16, %w, %zero_acc : tensor<128x64xbf16> * tensor<64x128xbf16> -> tensor<128x128xf32>
  %y_bf16 = arith.truncf %y : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %y_ptrs, %y_bf16, %store_mask : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Bonus Test 12: Negative Safety Test - Dot Output Used as RHS Contraction K
//                -> MUST NOT REWRITE
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @negative_dot_k_contraction_safety
// LAZY64-NOT: arith.select
// LAZY64-NOT: arith.xori
// LAZY64: tt.dot

// DIAG: "kernel":"negative_dot_k_contraction_safety"{{.*}}"safety_verdict":"UNSAFE"{{.*}}"safety_reason":"dot_contraction_k_use"{{.*}}"chosen_tier":"none_unsafe"

tt.func public @negative_dot_k_contraction_safety(
    %a_ptrs: tensor<128x128x!tt.ptr<f32>>,
    %b_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %lhs_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %out_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %m_valid: i32) {
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>
  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %a = tt.load %a_ptrs, %rv_2d, %zero_f32 : tensor<128x128x!tt.ptr<f32>>
  %e = math.exp2 %a : tensor<128x128xf32>
  %p = arith.truncf %e : tensor<128x128xf32> to tensor<128x128xbf16>
  %b = tt.load %b_ptrs : tensor<128x128x!tt.ptr<bf16>>
  %d = tt.dot %p, %b, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  %d_bf16 = arith.truncf %d : tensor<128x128xf32> to tensor<128x128xbf16>
  %lhs = tt.load %lhs_ptrs : tensor<128x128x!tt.ptr<bf16>>
  // %d_bf16 is RHS (K contraction dim!) -> dead rows mix into live output rows!
  %final = tt.dot %lhs, %d_bf16, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  %final_bf16 = arith.truncf %final : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %out_ptrs, %final_bf16, %rv_2d : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Bonus Test 13: Tier 2 Side-Effect Safety Gate
//                O is masked, but unmasked LSE consumes exp2 -> MUST NOT mutate
//                exp2 in-place (Tier 2 rejected); safely falls back to Tier 3!
//===----------------------------------------------------------------------===//

// LAZY64-LABEL: tt.func public @unmasked_lse_tier2_fallback_tier3
// LAZY64-NOT: arith.xori
// LAZY64: %[[P_F32:.*]] = math.exp2
// LAZY64: %[[P_BF16:.*]] = arith.truncf %[[P_F32]] : tensor<128x128xf32> to tensor<128x128xbf16>
// LAZY64: %[[P_CLEAN:.*]] = arith.select %{{.*}}, %[[P_BF16]], %{{.*}} : tensor<128x128xi1>, tensor<128x128xbf16>
// LAZY64: tt.dot %[[P_CLEAN]],

// DIAG: "kernel":"unmasked_lse_tier2_fallback_tier3"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"chosen_tier":"tier3_lazy_mincut_select"

tt.func public @unmasked_lse_tier2_fallback_tier3(
    %q_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %k_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %v_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %o_ptrs: tensor<128x128x!tt.ptr<bf16>>,
    %lse_ptrs: tensor<128x!tt.ptr<f32>>,
    %m_valid: i32) {
  %zero_bf16 = arith.constant dense<0.0> : tensor<128x128xbf16>
  %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_2d1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_2d1 : tensor<128x1xi1> -> tensor<128x128xi1>

  %q = tt.load %q_ptrs, %rv_2d, %zero_bf16 : tensor<128x128x!tt.ptr<bf16>>
  %k = tt.load %k_ptrs : tensor<128x128x!tt.ptr<bf16>>
  %v = tt.load %v_ptrs : tensor<128x128x!tt.ptr<bf16>>
  %s = tt.dot %q, %k, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  %row_max = "tt.reduce"(%s) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %mx = arith.maximumf %a, %b : f32
    tt.reduce.return %mx : f32
  }) : (tensor<128x128xf32>) -> tensor<128xf32>
  %m_2d = tt.expand_dims %row_max {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
  %m_bcast = tt.broadcast %m_2d : tensor<128x1xf32> -> tensor<128x128xf32>
  %s_shifted = arith.subf %s, %m_bcast : tensor<128x128xf32>
  %p_f32 = math.exp2 %s_shifted : tensor<128x128xf32>
  // Unmasked store of row_sum(p_f32) -> blocks in-place Tier 2 mutation of exp2!
  %p_sum = "tt.reduce"(%p_f32) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %sm = arith.addf %a, %b : f32
    tt.reduce.return %sm : f32
  }) : (tensor<128x128xf32>) -> tensor<128xf32>
  tt.store %lse_ptrs, %p_sum : tensor<128x!tt.ptr<f32>>
  // O store IS masked -> Tier 3 safely resets ONLY p_bf16 before tt.dot!
  %p_bf16 = arith.truncf %p_f32 : tensor<128x128xf32> to tensor<128x128xbf16>
  %acc = tt.dot %p_bf16, %v, %zero_f32 : tensor<128x128xbf16> * tensor<128x128xbf16> -> tensor<128x128xf32>
  %o_bf16 = arith.truncf %acc : tensor<128x128xf32> to tensor<128x128xbf16>
  tt.store %o_ptrs, %o_bf16, %rv_2d : tensor<128x128x!tt.ptr<bf16>>
  tt.return
}
