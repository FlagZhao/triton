// RUN: triton-opt %s --triton-dead-lane-default-prop="min-tile-m=64" | FileCheck %s --check-prefix=CHECK
// RUN: triton-opt %s --triton-dead-lane-default-prop="min-tile-m=16" | FileCheck %s --check-prefix=CHECK16
// RUN: triton-opt %s --triton-dead-lane-default-prop="min-tile-m=64 dump-diag=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=DIAG
// RUN: triton-opt %s --triton-dead-lane-default-prop="min-tile-m=64" -o %t.once
// RUN: triton-opt %t.once --triton-dead-lane-default-prop="min-tile-m=64" -o %t.twice
// RUN: diff -u %t.once %t.twice

//===----------------------------------------------------------------------===//
// Test 1: Online Softmax scf.for -> pre-loop m_i init = where(row_valid, -inf, 1e20)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @online_softmax_loop_init
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<128xf32>
// CHECK: %[[INITM:.*]] = arith.select %{{.*}}, %{{.*}}, %[[POSL]] : tensor<128xi1>, tensor<128xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INITM]],
// CHECK-NOT: arith.select
// CHECK: tt.dot
// CHECK: tt.return

// DIAG: "kernel":"online_softmax_loop_init"{{.*}}"taint_state":"DEAD_RESURRECTED"{{.*}}"safety_verdict":"DISCARDED"{{.*}}"action":"loop_init_pos_large"

tt.func public @online_softmax_loop_init(
    %q_ptrs: tensor<128x64x!tt.ptr<bf16>>,
    %k_ptrs: tensor<64x64x!tt.ptr<bf16>>,
    %v_ptrs: tensor<64x64x!tt.ptr<bf16>>,
    %o_ptrs: tensor<128x64x!tt.ptr<bf16>>,
    %m_valid: i32, %n_steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<128x64xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<128x64xf32>
  %ninf1d = arith.constant dense<0xFF800000> : tensor<128xf32>

  %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m_splat = tt.splat %m_valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %offs_m, %m_splat : tensor<128xi32>
  %rv_mx1 = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rv_2d = tt.broadcast %rv_mx1 : tensor<128x1xi1> -> tensor<128x64xi1>

  %q = tt.load %q_ptrs, %rv_2d, %zbf16 : tensor<128x64x!tt.ptr<bf16>>
  %res:2 = scf.for %iv = %c0 to %n_steps step %c1
      iter_args(%m_i = %ninf1d, %acc = %zf32) -> (tensor<128xf32>, tensor<128x64xf32>) : i32 {
    %k = tt.load %k_ptrs : tensor<64x64x!tt.ptr<bf16>>
    %v = tt.load %v_ptrs : tensor<64x64x!tt.ptr<bf16>>
    %s = tt.dot %q, %k, %zf32 : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    %row_max = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x64xf32>) -> tensor<128xf32>
    %m_new = arith.maxnumf %m_i, %row_max : tensor<128xf32>
    %m_mx1 = tt.expand_dims %m_new {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %m_2d = tt.broadcast %m_mx1 : tensor<128x1xf32> -> tensor<128x64xf32>
    %shifted = arith.subf %s, %m_2d : tensor<128x64xf32>
    %p = math.exp2 %shifted : tensor<128x64xf32>
    %p_bf16 = arith.truncf %p : tensor<128x64xf32> to tensor<128x64xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    scf.yield %m_new, %acc_next : tensor<128xf32>, tensor<128x64xf32>
  }
  %o = arith.truncf %res#1 : tensor<128x64xf32> to tensor<128x64xbf16>
  tt.store %o_ptrs, %o, %rv_2d : tensor<128x64x!tt.ptr<bf16>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 2: Sequential scf.for loops + unrolled maxnumf + -inf guard select
//   (vLLM prefix_prefill & Step5 DSA idiom: ONE pre-loop-1 select cleans ALL)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @sequential_loops_neginf_guard
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<128xf32>
// CHECK: %[[INITM:.*]] = arith.select %{{.*}}, %{{.*}}, %[[POSL]] : tensor<128xi1>, tensor<128xf32>
// CHECK: %[[L1:.*]]:2 = scf.for %{{.*}} iter_args(%{{.*}} = %[[INITM]],
// CHECK: %[[L2:.*]]:2 = scf.for %{{.*}} iter_args(%{{.*}} = %[[L1]]#0,
// CHECK: tt.return

// DIAG: "kernel":"sequential_loops_neginf_guard"{{.*}}"action":"loop_init_pos_large"
// DIAG: "kernel":"sequential_loops_neginf_guard"{{.*}}"action":"loop_init_pos_large_shared"

tt.func public @sequential_loops_neginf_guard(
    %q_ptr: tensor<128x64x!tt.ptr<bf16>>,
    %k: tensor<64x64xbf16>, %v: tensor<64x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32, %n1: i32, %n2: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ninf1d = arith.constant dense<0xFF800000> : tensor<128xf32>
  %ninf_mx1 = arith.constant dense<0xFF800000> : tensor<128x1xf32>
  %z1d = arith.constant dense<0.0> : tensor<128xf32>
  %z2d = arith.constant dense<0.0> : tensor<128x64xf32>
  %zbf16 = arith.constant dense<0.0> : tensor<128x64xbf16>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %q = tt.load %q_ptr, %rm2d, %zbf16 : tensor<128x64x!tt.ptr<bf16>>

  %l1:2 = scf.for %i = %c0 to %n1 step %c1 iter_args(%m_i = %ninf1d, %acc = %z2d) -> (tensor<128xf32>, tensor<128x64xf32>) : i32 {
    %qk = tt.dot %q, %k, %z2d : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    %rowmax = "tt.reduce"(%qk) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x64xf32>) -> tensor<128xf32>
    %m_mid = arith.maxnumf %m_i, %rowmax : tensor<128xf32>
    %m_new = arith.maxnumf %m_mid, %rowmax : tensor<128xf32>
    %is_ninf = arith.cmpf oeq, %m_new, %ninf1d : tensor<128xf32>
    %pivot = arith.select %is_ninf, %z1d, %m_new : tensor<128xi1>, tensor<128xf32>
    %pe = tt.expand_dims %pivot {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %pb = tt.broadcast %pe : tensor<128x1xf32> -> tensor<128x64xf32>
    %diff = arith.subf %qk, %pb : tensor<128x64xf32>
    %p = math.exp2 %diff : tensor<128x64xf32>
    %p_bf16 = arith.truncf %p : tensor<128x64xf32> to tensor<128x64xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    scf.yield %m_new, %acc_next : tensor<128xf32>, tensor<128x64xf32>
  }

  %l2:2 = scf.for %j = %c0 to %n2 step %c1 iter_args(%m_i2 = %l1#0, %acc2 = %l1#1) -> (tensor<128xf32>, tensor<128x64xf32>) : i32 {
    %qk2 = tt.dot %q, %k, %z2d : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    %rowmax2 = "tt.reduce"(%qk2) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<128x64xf32>) -> tensor<128xf32>
    %m_new2 = arith.maxnumf %m_i2, %rowmax2 : tensor<128xf32>
    %me2 = tt.expand_dims %m_new2 {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %mb2 = tt.broadcast %me2 : tensor<128x1xf32> -> tensor<128x64xf32>
    %diff2 = arith.subf %qk2, %mb2 : tensor<128x64xf32>
    %p2_raw = math.exp %diff2 : tensor<128x64xf32>
    %is_ninf2 = arith.cmpf oeq, %me2, %ninf_mx1 : tensor<128x1xf32>
    %is_ninf2_b = tt.broadcast %is_ninf2 : tensor<128x1xi1> -> tensor<128x64xi1>
    %p2 = arith.select %is_ninf2_b, %z2d, %p2_raw : tensor<128x64xi1>, tensor<128x64xf32>
    %p2_bf16 = arith.truncf %p2 : tensor<128x64xf32> to tensor<128x64xbf16>
    %acc_next2 = tt.dot %p2_bf16, %v, %acc2 : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    scf.yield %m_new2, %acc_next2 : tensor<128xf32>, tensor<128x64xf32>
  }
  tt.store %out, %l2#1, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 3: Scalar-guarded softmax (MiniMax M3 idiom: valid_blk guard)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @scalar_guarded_softmax_loop
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<64xf32>
// CHECK: %[[INITM:.*]] = arith.select %{{.*}}, %{{.*}}, %[[POSL]] : tensor<64xi1>, tensor<64xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INITM]],
// CHECK: tt.return

tt.func public @scalar_guarded_softmax_loop(
    %q_ptr: tensor<64x64x!tt.ptr<bf16>>,
    %k: tensor<64x64xbf16>, %v: tensor<64x64xbf16>,
    %out: tensor<64x64x!tt.ptr<f32>>, %valid: i32, %n: i32, %valid_blk: i1,
    %col_mask: tensor<64xi1>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ninf1d = arith.constant dense<0xFF800000> : tensor<64xf32>
  %z1d = arith.constant dense<0.0> : tensor<64xf32>
  %z2d = arith.constant dense<0.0> : tensor<64x64xf32>
  %zbf16 = arith.constant dense<0.0> : tensor<64x64xbf16>
  %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %bound = tt.splat %valid : i32 -> tensor<64xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<64xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %rm2d = tt.broadcast %rm : tensor<64x1xi1> -> tensor<64x64xi1>
  %q = tt.load %q_ptr, %rm2d, %zbf16 : tensor<64x64x!tt.ptr<bf16>>

  %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%m_i = %ninf1d, %acc = %z2d) -> (tensor<64xf32>, tensor<64x64xf32>) : i32 {
    %vb_col = tt.splat %valid_blk : i1 -> tensor<64xi1>
    %pos_mask = arith.andi %col_mask, %vb_col : tensor<64xi1>
    %pm_1xn = tt.expand_dims %pos_mask {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %pm_2d = tt.broadcast %pm_1xn : tensor<1x64xi1> -> tensor<64x64xi1>
    %qk = tt.dot %q, %k, %z2d : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %rowmax = "tt.reduce"(%qk) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x64xf32>) -> tensor<64xf32>
    %m_ij = arith.maxnumf %m_i, %rowmax : tensor<64xf32>
    %m_safe_cond = tt.splat %valid_blk : i1 -> tensor<64xi1>
    %m_safe = arith.select %m_safe_cond, %m_ij, %z1d : tensor<64xi1>, tensor<64xf32>
    %me = tt.expand_dims %m_safe {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %mb = tt.broadcast %me : tensor<64x1xf32> -> tensor<64x64xf32>
    %diff = arith.subf %qk, %mb : tensor<64x64xf32>
    %p_raw = math.exp2 %diff : tensor<64x64xf32>
    %p = arith.select %pm_2d, %p_raw, %z2d : tensor<64x64xi1>, tensor<64x64xf32>
    %p_bf16 = arith.truncf %p : tensor<64x64xf32> to tensor<64x64xbf16>
    %acc_next = tt.dot %p_bf16, %v, %acc : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %m_next = arith.select %m_safe_cond, %m_safe, %m_i : tensor<64xi1>, tensor<64xf32>
    scf.yield %m_next, %acc_next : tensor<64xf32>, tensor<64x64xf32>
  }
  tt.store %out, %res#1, %rm2d : tensor<64x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 4: Non-softmax GDN decay exp(min(g_i - g_j, 0)) -> 1D load other = -inf
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @gdn_decay_load_neginf
// CHECK: %[[NINF:.*]] = arith.constant dense<0xFF800000> : tensor<128xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[NINF]] : tensor<128x!tt.ptr<f32>>
// CHECK-NOT: arith.select
// CHECK: tt.return

// DIAG: "kernel":"gdn_decay_load_neginf"{{.*}}"action":"load_neg_inf"

tt.func public @gdn_decay_load_neginf(%g_ptr: tensor<128x!tt.ptr<f32>>,
    %gj: tensor<128xf32>, %v: tensor<128x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32) {
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %gi = tt.load %g_ptr, %row_valid : tensor<128x!tt.ptr<f32>>
  %gi_e = tt.expand_dims %gi {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
  %gi_b = tt.broadcast %gi_e : tensor<128x1xf32> -> tensor<128x128xf32>
  %gj_e = tt.expand_dims %gj {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
  %gj_b = tt.broadcast %gj_e : tensor<1x128xf32> -> tensor<128x128xf32>
  %diff = arith.subf %gi_b, %gj_b : tensor<128x128xf32>
  %z2d = arith.constant dense<0.0> : tensor<128x128xf32>
  %clamped = arith.minnumf %diff, %z2d : tensor<128x128xf32>
  %expv = math.exp %clamped : tensor<128x128xf32>
  %p = arith.truncf %expv : tensor<128x128xf32> to tensor<128x128xbf16>
  %acc0 = arith.constant dense<0.0> : tensor<128x64xf32>
  %d = tt.dot %p, %v, %acc0 : tensor<128x128xbf16> * tensor<128x64xbf16> -> tensor<128x64xf32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  tt.store %out, %d, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 5: Non-softmax ReLU(x + beta) -> prologue load other = -1e20
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @relu_bias_prologue_load
// CHECK: %[[NEGL:.*]] = arith.constant dense<-1.000000e+20> : tensor<128x64xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[NEGL]] : tensor<128x64x!tt.ptr<f32>>
// CHECK-NOT: arith.select
// CHECK: tt.return

tt.func public @relu_bias_prologue_load(%x_ptr: tensor<128x64x!tt.ptr<f32>>,
    %beta: tensor<64xf32>, %w: tensor<64x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32) {
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<128x64x!tt.ptr<f32>>
  %be = tt.expand_dims %beta {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
  %bb = tt.broadcast %be : tensor<1x64xf32> -> tensor<128x64xf32>
  %sum = arith.addf %x, %bb : tensor<128x64xf32>
  %relu = arith.maxnumf %sum, %z : tensor<128x64xf32>
  %act = arith.truncf %relu : tensor<128x64xf32> to tensor<128x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
  tt.store %out, %d, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 6: Dirty 2D in-loop load feeding SiLU(x) -> other = +0.0 (unlocks cp.async!)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @dirty_inloop_silu_unlocks_zero
// CHECK: scf.for
// CHECK: %[[Z:.*]] = arith.constant dense<0.000000e+00> : tensor<128x64xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[Z]] : tensor<128x64x!tt.ptr<f32>>
// CHECK: tt.return

// DIAG: "kernel":"dirty_inloop_silu_unlocks_zero"{{.*}}"action":"load_zero"

tt.func public @dirty_inloop_silu_unlocks_zero(
    %x_ptr: tensor<128x64x!tt.ptr<f32>>, %w: tensor<64x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant dense<1.0> : tensor<128x64xf32>
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %acc = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> tensor<128x64xf32> : i32 {
    %x = tt.load %x_ptr, %rm2d, %one : tensor<128x64x!tt.ptr<f32>>
    %neg = arith.negf %x : tensor<128x64xf32>
    %e = math.exp %neg : tensor<128x64xf32>
    %denom = arith.addf %one, %e : tensor<128x64xf32>
    %sig = arith.divf %one, %denom : tensor<128x64xf32>
    %silu = arith.mulf %x, %sig : tensor<128x64xf32>
    %act = arith.truncf %silu : tensor<128x64xf32> to tensor<128x64xbf16>
    %next = tt.dot %act, %w, %a : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    scf.yield %next : tensor<128x64xf32>
  }
  tt.store %out, %acc, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 7: cp.async guard - MUST NOT put non-zero other on 2D in-loop tt.load
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @cp_async_guard_2d_inloop_load
// CHECK-NOT: dense<-1.000000e+20>
// CHECK: %[[Z:.*]] = arith.constant dense<0.000000e+00> : tensor<128x64xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[Z]] : tensor<128x64x!tt.ptr<f32>>
// CHECK: tt.return

tt.func public @cp_async_guard_2d_inloop_load(
    %x_ptr: tensor<128x64x!tt.ptr<f32>>, %beta: tensor<64xf32>,
    %w: tensor<64x64xbf16>, %out: tensor<128x64x!tt.ptr<f32>>,
    %valid: i32, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %be = tt.expand_dims %beta {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
  %bb = tt.broadcast %be : tensor<1x64xf32> -> tensor<128x64xf32>
  %acc = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> tensor<128x64xf32> : i32 {
    %x = tt.load %x_ptr, %rm2d, %z : tensor<128x64x!tt.ptr<f32>>
    %sum = arith.addf %x, %bb : tensor<128x64xf32>
    %relu = arith.maxnumf %sum, %z : tensor<128x64xf32>
    %act = arith.truncf %relu : tensor<128x64xf32> to tensor<128x64xbf16>
    %next = tt.dot %act, %w, %a : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
    scf.yield %next : tensor<128x64xf32>
  }
  tt.store %out, %acc, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 8: Pure-row arith.select fallback rewrite (ReLU(select(rv, x, 0) + beta))
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @relu_bias_select_fallback
// CHECK: %[[NEGL:.*]] = arith.constant dense<-1.000000e+20> : tensor<128x64xf32>
// CHECK: arith.select %{{.*}}, %{{.*}}, %[[NEGL]] : tensor<128x64xi1>, tensor<128x64xf32>
// CHECK: tt.return

// DIAG: "kernel":"relu_bias_select_fallback"{{.*}}"action":"select_neg_large"

tt.func public @relu_bias_select_fallback(%x: tensor<128x64xf32>,
    %beta: tensor<64xf32>, %w: tensor<64x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32) {
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %xm = arith.select %rm2d, %x, %z : tensor<128x64xi1>, tensor<128x64xf32>
  %be = tt.expand_dims %beta {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
  %bb = tt.broadcast %be : tensor<1x64xf32> -> tensor<128x64xf32>
  %sum = arith.addf %xm, %bb : tensor<128x64xf32>
  %relu = arith.maxnumf %sum, %z : tensor<128x64xf32>
  %act = arith.truncf %relu : tensor<128x64xf32> to tensor<128x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
  tt.store %out, %d, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 9: ninf fastmath -> finite -1e20 instead of -inf
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @ninf_exp_uses_finite_neg_large
// CHECK: %[[NEGL:.*]] = arith.constant dense<-1.000000e+20> : tensor<128x64xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[NEGL]] : tensor<128x64x!tt.ptr<f32>>
// CHECK: tt.return

tt.func public @ninf_exp_uses_finite_neg_large(
    %x_ptr: tensor<128x64x!tt.ptr<f32>>, %w: tensor<64x64xbf16>,
    %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32) {
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<128x64x!tt.ptr<f32>>
  %e = math.exp2 %x fastmath<ninf> : tensor<128x64xf32>
  %act = arith.truncf %e : tensor<128x64xf32> to tensor<128x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
  tt.store %out, %d, %rm2d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 10: Negative safety - Unmasked tt.store -> MUST NOT rewrite
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @negative_unmasked_store
// CHECK-NOT: dense<0xFF800000>
// CHECK-NOT: dense<-1.000000e+20>
// CHECK: tt.store %{{.*}}, %{{.*}} : tensor<128x64x!tt.ptr<f32>>
// CHECK: tt.return

// DIAG: "kernel":"negative_unmasked_store"{{.*}}"safety_verdict":"UNSAFE"{{.*}}"safety_reason":"unmasked_store"

tt.func public @negative_unmasked_store(%x_ptr: tensor<128x64x!tt.ptr<f32>>,
    %w: tensor<64x64xbf16>, %out: tensor<128x64x!tt.ptr<f32>>, %valid: i32) {
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<128x64x!tt.ptr<f32>>
  %e = math.exp2 %x : tensor<128x64xf32>
  %act = arith.truncf %e : tensor<128x64xf32> to tensor<128x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
  tt.store %out, %d : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 11: Negative safety - M-axis reduce -> MUST NOT rewrite
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @negative_m_axis_reduce
// CHECK-NOT: dense<0xFF800000>
// CHECK: tt.return

// DIAG: "kernel":"negative_m_axis_reduce"{{.*}}"safety_verdict":"UNSAFE"{{.*}}"safety_reason":"m_axis_reduce"

tt.func public @negative_m_axis_reduce(%x_ptr: tensor<128x64x!tt.ptr<f32>>,
    %w: tensor<64x64xbf16>, %out: tensor<64x!tt.ptr<f32>>, %valid: i32) {
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %bound = tt.splat %valid : i32 -> tensor<128xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<128xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
  %rm2d = tt.broadcast %rm : tensor<128x1xi1> -> tensor<128x64xi1>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<128x64x!tt.ptr<f32>>
  %e = math.exp2 %x : tensor<128x64xf32>
  %act = arith.truncf %e : tensor<128x64xf32> to tensor<128x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<128x64xbf16> * tensor<64x64xbf16> -> tensor<128x64xf32>
  %col = "tt.reduce"(%d) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) : (tensor<128x64xf32>) -> tensor<64xf32>
  tt.store %out, %col : tensor<64x!tt.ptr<f32>>
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 12: Negative safety - Loop-variant row mask -> MUST NOT rewrite
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @negative_loop_variant_mask
// CHECK: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<64x64xbf16>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ONE]]
// CHECK: tt.return

tt.func public @negative_loop_variant_mask(%in: tensor<64x64x!tt.ptr<bf16>>,
    %b: tensor<64x64xbf16>, %out: tensor<64x64x!tt.ptr<f32>>, %limit: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<64x64xf32>
  %one = arith.constant dense<1.0> : tensor<64x64xbf16>
  %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %last = scf.for %i = %c0 to %limit step %c1 iter_args(%acc = %zero) -> tensor<64x64xf32> : i32 {
    %bound = tt.splat %i : i32 -> tensor<64xi32>
    %keep = arith.cmpi slt, %idx, %bound : tensor<64xi32>
    %m = tt.expand_dims %keep {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
    %rows = tt.broadcast %m : tensor<64x1xi1> -> tensor<64x64xi1>
    %a = tt.load %in, %rows, %one : tensor<64x64x!tt.ptr<bf16>>
    %d = tt.dot %a, %b, %acc : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.store %out, %d, %rows : tensor<64x64x!tt.ptr<f32>>
    scf.yield %d : tensor<64x64xf32>
  }
  tt.return
}

//===----------------------------------------------------------------------===//
// Test 13: Small tile cost gate (M = 16 skipped at min-tile-m=64, hit at 16)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: tt.func public @small_tile_gate
// CHECK-NOT: dense<0xFF800000>
// CHECK: tt.return

// CHECK16-LABEL: tt.func public @small_tile_gate
// CHECK16: %[[NINF:.*]] = arith.constant dense<0xFF800000> : tensor<16x64xf32>
// CHECK16: tt.load %{{.*}}, %{{.*}}, %[[NINF]] : tensor<16x64x!tt.ptr<f32>>
// CHECK16: tt.return

// DIAG: "kernel":"small_tile_gate"{{.*}}"safety_reason":"small_tile_m"{{.*}}"action":"keep_small_tile"

tt.func public @small_tile_gate(%x_ptr: tensor<16x64x!tt.ptr<f32>>,
    %w: tensor<64x64xbf16>, %out: tensor<16x64x!tt.ptr<f32>>, %valid: i32) {
  %z = arith.constant dense<0.0> : tensor<16x64xf32>
  %idx = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %bound = tt.splat %valid : i32 -> tensor<16xi32>
  %row_valid = arith.cmpi slt, %idx, %bound : tensor<16xi32>
  %rm = tt.expand_dims %row_valid {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
  %rm2d = tt.broadcast %rm : tensor<16x1xi1> -> tensor<16x64xi1>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<16x64x!tt.ptr<f32>>
  %e = math.exp2 %x : tensor<16x64xf32>
  %act = arith.truncf %e : tensor<16x64xf32> to tensor<16x64xbf16>
  %d = tt.dot %act, %w, %z : tensor<16x64xbf16> * tensor<64x64xbf16> -> tensor<16x64xf32>
  tt.store %out, %d, %rm2d : tensor<16x64x!tt.ptr<f32>>
  tt.return
}

// At row 32 and stride 8192, row*stride*stride is negative in i32 and positive in i64.
// CHECK-LABEL: tt.func public @mask_overflow_width(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"mask_overflow_width"{{.*}}"safety_reason":"store_mask_does_not_imply_row_mask"
tt.func public @mask_overflow_width(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %stride: i16, %limit: i16) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %i16 = arith.trunci %i : tensor<64xi32> to tensor<64xi16>
  %s16 = tt.splat %stride : i16 -> tensor<64xi16>
  %b16 = tt.splat %limit : i16 -> tensor<64xi16>
  %i32 = arith.extsi %i16 : tensor<64xi16> to tensor<64xi32>
  %s32 = arith.extsi %s16 : tensor<64xi16> to tensor<64xi32>
  %b32 = arith.extsi %b16 : tensor<64xi16> to tensor<64xi32>
  %u32 = arith.muli %i32, %s32 : tensor<64xi32>
  %v32 = arith.muli %u32, %s32 : tensor<64xi32>
  %p32 = arith.cmpi sgt, %v32, %b32 : tensor<64xi32>
  %r32 = tt.expand_dims %p32 {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %m32 = tt.broadcast %r32 : tensor<64x1xi1> -> tensor<64x16xi1>
  %i64 = arith.extsi %i16 : tensor<64xi16> to tensor<64xi64>
  %s64 = arith.extsi %s16 : tensor<64xi16> to tensor<64xi64>
  %b64 = arith.extsi %b16 : tensor<64xi16> to tensor<64xi64>
  %u64 = arith.muli %i64, %s64 : tensor<64xi64>
  %v64 = arith.muli %u64, %s64 : tensor<64xi64>
  %p64 = arith.cmpi sgt, %v64, %b64 : tensor<64xi64>
  %r64 = tt.expand_dims %p64 {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %m64 = tt.broadcast %r64 : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %m32, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %m64 : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @reduce_with_assert(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"reduce_with_assert"{{.*}}"safety_reason":"observable_combiner"
tt.func public @reduce_with_assert(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %row = "tt.reduce"(%d) <{axis = 1 : i32}> ({
  ^bb0(%a0: f32, %b0: f32):
    %zero = arith.constant 0.0 : f32
    %ok = arith.cmpf ogt, %a0, %zero : f32
    tt.assert %ok, "expected positive dot input" : i1
    %sum = arith.addf %a0, %b0 : f32
    tt.reduce.return %sum : f32
  }) : (tensor<64x16xf32>) -> tensor<64xf32>
  %r1 = tt.expand_dims %row {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
  %r2 = tt.broadcast %r1 : tensor<64x1xf32> -> tensor<64x16xf32>
  tt.store %out, %r2, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

tt.func private @checked_sum(%a: f32, %b: f32) -> f32 {
  %zero = arith.constant 0.0 : f32
  %ok = arith.cmpf ogt, %a, %zero : f32
  tt.assert %ok, "expected positive scan input" : i1
  %sum = arith.addf %a, %b : f32
  tt.return %sum : f32
}

// CHECK-LABEL: tt.func public @scan_with_assert_in_callee(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"scan_with_assert_in_callee"{{.*}}"safety_reason":"observable_combiner"
tt.func public @scan_with_assert_in_callee(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %prefix = "tt.scan"(%d) <{axis = 1 : i32, reverse = false}> ({
  ^bb0(%a0: f32, %b0: f32):
    %sum = tt.call @checked_sum(%a0, %b0) : (f32, f32) -> f32
    tt.scan.return %sum : f32
  }) : (tensor<64x16xf32>) -> tensor<64x16xf32>
  tt.store %out, %prefix, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// A scale of 2^-64 needs a fill of -151 * 2^64 to reach the f32 underflow bound.
// CHECK-LABEL: tt.func public @finite_scaled_exp(
// CHECK: %[[FILL:.*]] = arith.constant dense<-2.78545836E+21>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[FILL]] :
// DIAG: "kernel":"finite_scaled_exp"{{.*}}"action":"load_neg_large"
tt.func public @finite_scaled_exp(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %scale = arith.constant dense<0x1F800000> : tensor<64x16xf32>
  %scaled = arith.mulf %scale, %x : tensor<64x16xf32>
  %p = math.exp2 %scaled fastmath<ninf> : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// Even the largest finite f32 cannot produce a sufficiently negative exponent.
// CHECK-LABEL: tt.func public @finite_scale_out_of_range(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"finite_scale_out_of_range"{{.*}}"action":"keep"
tt.func public @finite_scale_out_of_range(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %scale = arith.constant dense<0x00800000> : tensor<64x16xf32>
  %scaled = arith.mulf %scale, %x : tensor<64x16xf32>
  %p = math.exp2 %scaled fastmath<ninf> : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @conflicting_shared_load(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"conflicting_shared_load"{{.*}}"safety_reason":"shared_default_conflict"
tt.func public @conflicting_shared_load(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %raw = arith.truncf %x : tensor<64x16xf32> to tensor<64x16xbf16>
  %first = tt.dot %raw, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %first : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// Two different proposals for the same dirty load must both be rejected.
// CHECK-LABEL: tt.func public @conflicting_dirty_shared_load(
// CHECK: %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK-NEXT: {{.*}}tt.load %{{.*}}, %{{.*}}, %[[ONE]] :
// DIAG-COUNT-2: "kernel":"conflicting_dirty_shared_load"{{.*}}"safety_reason":"shared_default_conflict"
tt.func public @conflicting_dirty_shared_load(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %one = arith.constant dense<1.0> : tensor<64x16xf32>
  %x = tt.load %x_ptr, %mask, %one : tensor<64x16x!tt.ptr<f32>>
  %raw = arith.truncf %x : tensor<64x16xf32> to tensor<64x16xbf16>
  %first = tt.dot %raw, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %first : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func public @compatible_shared_load(
// CHECK: %[[FILL:.*]] = arith.constant dense<0xFF800000>
// CHECK-NEXT: {{.*}}tt.load %{{.*}}, %{{.*}}, %[[FILL]] :
// CHECK-NOT: dense<0xFF800000>
// CHECK: tt.return
tt.func public @compatible_shared_load(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %w2 = arith.negf %w : tensor<16x16xbf16>
  %d2 = tt.dot %a, %w2, %d : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d2, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// The row extent and offset are on descriptor axis 1 after dropping the unit batch dimension.
// CHECK-LABEL: tt.func public @rank_reduced_descriptor(
// CHECK-SAME: %[[NROWS:[^:]+]]: i32, %[[OFFSET:[^:]+]]: i32
// CHECK: tt.splat %[[OFFSET]]
// CHECK: tt.splat %[[NROWS]]
// CHECK: arith.select
// CHECK: scf.for
// DIAG: "kernel":"rank_reduced_descriptor"{{.*}}"action":"loop_init_pos_large"
tt.func public @rank_reduced_descriptor(%base: !tt.ptr<bf16>, %nrows: i32, %offset: i32,
    %w: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>, %steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %s1 = arith.constant 1 : i64
  %s16 = arith.constant 16 : i64
  %s1024 = arith.constant 1024 : i64
  %desc = tt.make_tensor_descriptor %base, [%c1, %nrows, %c16], [%s1024, %s16, %s1] : <bf16>, <1x64x16xbf16>
  %q = tt.descriptor_load %desc[%c0, %offset, %c0] : !tt.tensordesc<1x64x16xbf16> -> tensor<64x16xbf16>
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %ninf = arith.constant dense<0xFF800000> : tensor<64xf32>
  %result:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%prev = %ninf, %acc = %z) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %score = tt.dot %q, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %max = "tt.reduce"(%score) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %m = arith.maxnumf %a, %b : f32
      tt.reduce.return %m : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %next = arith.maxnumf %prev, %max : tensor<64xf32>
    %m1 = tt.expand_dims %next {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %shift = arith.subf %score, %m2 : tensor<64x16xf32>
    %p = math.exp2 %shift : tensor<64x16xf32>
    %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %a, %w, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %next, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  %local = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %off = tt.splat %offset : i32 -> tensor<64xi32>
  %row = arith.addi %local, %off : tensor<64xi32>
  %bound = tt.splat %nrows : i32 -> tensor<64xi32>
  %valid = arith.cmpi slt, %row, %bound : tensor<64xi32>
  %rm = tt.expand_dims %valid {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %rm : tensor<64x1xi1> -> tensor<64x16xi1>
  tt.store %out, %result#1, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// 2D Mx1 row predicate (`offs[:, None] < N`) on load/O store must match 1D
// predicate (`offs < N`) on LSE store while preserving element-width checks.
// CHECK-LABEL: tt.func public @mx1_vs_1d_row_mask_lse_store(
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<64xf32>
// CHECK: %[[INIT:.*]] = arith.select %{{.*}}, %{{.*}}, %[[POSL]] : tensor<64xi1>, tensor<64xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INIT]],
// DIAG: "kernel":"mx1_vs_1d_row_mask_lse_store"{{.*}}"action":"loop_init_pos_large"
tt.func public @mx1_vs_1d_row_mask_lse_store(%q_ptr: tensor<64x16x!tt.ptr<bf16>>, %k: tensor<16x16xbf16>,
    %v: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>, %lse_out: tensor<64x!tt.ptr<f32>>, %steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<64x16xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<64x16xf32>
  %ninf = arith.constant dense<0xFF800000> : tensor<64xf32>
  %c40_1d = arith.constant dense<40> : tensor<64xi32>
  %c40_2d = arith.constant dense<40> : tensor<64x1xi32>
  %offs = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %offs_2d = tt.expand_dims %offs {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %mask_2d_1 = arith.cmpi slt, %offs_2d, %c40_2d : tensor<64x1xi32>
  %mask_2d = tt.broadcast %mask_2d_1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %mask_1d = arith.cmpi slt, %offs, %c40_1d : tensor<64xi32>
  %q = tt.load %q_ptr, %mask_2d, %zbf16 : tensor<64x16x!tt.ptr<bf16>>
  %res:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%m = %ninf, %acc = %zf32) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %s = tt.dot %q, %k, %zf32 : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %rm = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %nm = arith.maxnumf %m, %rm : tensor<64xf32>
    %m1 = tt.expand_dims %nm {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %sh = arith.subf %s, %m2 : tensor<64x16xf32>
    %p = math.exp2 %sh : tensor<64x16xf32>
    %pb = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %pb, %v, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %nm, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  tt.store %out, %res#1, %mask_2d : tensor<64x16x!tt.ptr<f32>>
  tt.store %lse_out, %res#0, %mask_1d : tensor<64x!tt.ptr<f32>>
  tt.return
}

// Scaled max accumulator (`exp2(scores - m_new * LOG2E)`) must still propagate
// the inverted positive finite fill into the pre-loop `scf.for` initializer.
// CHECK-LABEL: tt.func public @scaled_max_accumulator_log2e(
// CHECK: %[[FILL:.*]] = arith.constant dense<6.931472{{.*}}E+19> : tensor<64xf32>
// CHECK: %[[INIT:.*]] = arith.select %{{.*}}, %{{.*}}, %[[FILL]] : tensor<64xi1>, tensor<64xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INIT]],
// DIAG: "kernel":"scaled_max_accumulator_log2e"{{.*}}"action":"loop_init_pos_large"
tt.func public @scaled_max_accumulator_log2e(%q_ptr: tensor<64x16x!tt.ptr<bf16>>, %k: tensor<16x16xbf16>,
    %v: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>, %steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<64x16xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<64x16xf32>
  %ninf = arith.constant dense<0xFF800000> : tensor<64xf32>
  %log2e = arith.constant dense<1.44269502> : tensor<64x16xf32>
  %r1 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %q = tt.load %q_ptr, %mask, %zbf16 : tensor<64x16x!tt.ptr<bf16>>
  %res:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%m = %ninf, %acc = %zf32) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %s = tt.dot %q, %k, %zf32 : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %rm = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %nm = arith.maxnumf %m, %rm : tensor<64xf32>
    %m1 = tt.expand_dims %nm {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %m2s = arith.mulf %m2, %log2e : tensor<64x16xf32>
    %sh = arith.subf %s, %m2s : tensor<64x16xf32>
    %p = math.exp2 %sh : tensor<64x16xf32>
    %pb = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %pb, %v, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %nm, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  tt.store %out, %res#1, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// A non-dot side user carrying fastmath<ninf> must block injecting -inf.
// CHECK-LABEL: tt.func public @side_ninf_user_blocks_neginf(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"side_ninf_user_blocks_neginf"{{.*}}"action":"keep"
tt.func public @side_ninf_user_blocks_neginf(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %one = arith.constant dense<1.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %side = arith.addf %x, %one fastmath<ninf> : tensor<64x16xf32>
  %tot = arith.addf %d, %side : tensor<64x16xf32>
  tt.store %out, %tot, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// A side fptosi user would produce poison on -inf; must not rewrite.
// CHECK-LABEL: tt.func public @fptosi_side_user_blocks_rewrite(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"fptosi_side_user_blocks_rewrite"{{.*}}"action":"keep"
tt.func public @fptosi_side_user_blocks_rewrite(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %iout: tensor<64x16x!tt.ptr<i32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  %xi = arith.fptosi %x : tensor<64x16xf32> to tensor<64x16xi32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.store %iout, %xi, %mask : tensor<64x16x!tt.ptr<i32>>
  tt.return
}

// A positive subnormal scale could flush to 0.0 under FTZ, turning -inf * scale into NaN.
// CHECK-LABEL: tt.func public @subnormal_scale_blocks_neginf(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] :
// DIAG: "kernel":"subnormal_scale_blocks_neginf"{{.*}}"action":"keep"
tt.func public @subnormal_scale_blocks_neginf(%x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %rows: tensor<64xi1>) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  %sub = arith.constant dense<0x00000001> : tensor<64x16xf32>
  %r = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %mask, %z : tensor<64x16x!tt.ptr<f32>>
  %scaled = arith.mulf %x, %sub : tensor<64x16xf32>
  %p = math.exp2 %scaled : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  tt.store %out, %d, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// Multi-block CFG with early return (`cf.cond_br` -> ^bb1 tt.return, ^bb2 body):
// DeadLaneAnalysis must traverse reachable blocks in RPO, not only entry block.
// CHECK-LABEL: tt.func public @multiblock_early_return_softmax(
// CHECK: cf.cond_br %{{.*}}, ^bb1, ^bb2
// CHECK: ^bb2:
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<64xf32>
// CHECK: %[[INITM:.*]] = arith.select %{{.*}}, %{{.*}}, %[[POSL]] : tensor<64xi1>, tensor<64xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INITM]],
// DIAG: "kernel":"multiblock_early_return_softmax"{{.*}}"action":"loop_init_pos_large"
tt.func public @multiblock_early_return_softmax(
    %q_ptr: tensor<64x16x!tt.ptr<bf16>>, %k: tensor<16x16xbf16>,
    %v: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>,
    %rows: tensor<64xi1>, %skip: i1, %steps: i32) {
  cf.cond_br %skip, ^bb1, ^bb2
^bb1:
  tt.return
^bb2:
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<64x16xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<64x16xf32>
  %ninf = arith.constant dense<0xFF800000> : tensor<64xf32>
  %r1 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %mask = tt.broadcast %r1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %q = tt.load %q_ptr, %mask, %zbf16 : tensor<64x16x!tt.ptr<bf16>>
  %res:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%m = %ninf, %acc = %zf32) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %s = tt.dot %q, %k, %zf32 : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %rm = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %nm = arith.maxnumf %m, %rm : tensor<64xf32>
    %m1 = tt.expand_dims %nm {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %sh = arith.subf %s, %m2 : tensor<64x16xf32>
    %p = math.exp2 %sh : tensor<64x16xf32>
    %pb = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %pb, %v, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %nm, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  tt.store %out, %res#1, %mask : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// Compound `andi` 1D row mask inside `tt.expand_dims` + score masking to -inf
// (vLLM triton_decode_attention idiom where dead rows compute exp(-inf - -inf) = NaN).
// `collectRowConjuncts` must decompose `andi` through `expand_dims`, and pre-loop
// `m_i = where(row_mask, -inf, +1e20)` turns dead rows into exp(-inf - +1e20) = +0.0.
// CHECK-LABEL: tt.func public @compound_andi_mask_neginf_nan_resurrection(
// CHECK: %[[POSL:.*]] = arith.constant dense<1.000000e+20> : tensor<64xf32>
// CHECK: %[[MCOMB:.*]] = arith.andi
// CHECK: %[[INITM:.*]] = arith.select %[[MCOMB]], %{{.*}}, %[[POSL]] : tensor<64xi1>, tensor<64xf32>
// CHECK: scf.for %{{.*}} iter_args(%{{.*}} = %[[INITM]],
// DIAG: "kernel":"compound_andi_mask_neginf_nan_resurrection"{{.*}}"action":"loop_init_pos_large"
tt.func public @compound_andi_mask_neginf_nan_resurrection(
    %q_ptr: tensor<64x16x!tt.ptr<bf16>>, %k: tensor<16x16xbf16>,
    %v: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>,
    %lse_out: tensor<64x!tt.ptr<f32>>,
    %r_a: tensor<64xi1>, %r_b: tensor<64xi1>, %col_mask: tensor<1x16xi1>,
    %steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<64x16xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<64x16xf32>
  %ninf1d = arith.constant dense<0xFF800000> : tensor<64xf32>
  %ninf2d = arith.constant dense<0xFF800000> : tensor<64x16xf32>
  %row_mask = arith.andi %r_a, %r_b : tensor<64xi1>
  %rm1 = tt.expand_dims %row_mask {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %rm2d = tt.broadcast %rm1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %cm2d = tt.broadcast %col_mask : tensor<1x16xi1> -> tensor<64x16xi1>
  %rc2d = arith.andi %rm2d, %cm2d : tensor<64x16xi1>
  %q = tt.load %q_ptr, %rm2d, %zbf16 : tensor<64x16x!tt.ptr<bf16>>
  %res:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%m = %ninf1d, %acc = %zf32) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %s0 = tt.dot %q, %k, %zf32 : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %s = arith.select %rc2d, %s0, %ninf2d : tensor<64x16xi1>, tensor<64x16xf32>
    %rm = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %nm = arith.maxnumf %m, %rm : tensor<64xf32>
    %m1 = tt.expand_dims %nm {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %sh = arith.subf %s, %m2 : tensor<64x16xf32>
    %p = math.exp %sh : tensor<64x16xf32>
    %pb = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %pb, %v, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %nm, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  tt.store %out, %res#1, %rm2d : tensor<64x16x!tt.ptr<f32>>
  tt.store %lse_out, %res#0, %row_mask : tensor<64x!tt.ptr<f32>>
  tt.return
}

// Multi-block CFG merge where row mask is defined inside a non-dominating branch:
// safety check must reject passing dead rows across cf.br into ^bb3.
// CHECK-LABEL: tt.func public @negative_cfg_non_dominating_mask_merge(
// CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<64x16xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[ZERO]] : tensor<64x16x!tt.ptr<f32>>
// DIAG: "kernel":"negative_cfg_non_dominating_mask_merge"{{.*}}"safety_reason":"cfg_branch_mask_not_dominating"
tt.func public @negative_cfg_non_dominating_mask_merge(
    %x_ptr: tensor<64x16x!tt.ptr<f32>>, %w: tensor<16x16xbf16>,
    %out: tensor<64x16x!tt.ptr<f32>>, %valid_ptr: !tt.ptr<i32>, %cond: i1) {
  %z = arith.constant dense<0.0> : tensor<64x16xf32>
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %v = tt.load %valid_ptr : !tt.ptr<i32>
  %idx = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %vs = tt.splat %v : i32 -> tensor<64xi32>
  %rm = arith.cmpi slt, %idx, %vs : tensor<64xi32>
  %rm1 = tt.expand_dims %rm {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %rm2d = tt.broadcast %rm1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %x = tt.load %x_ptr, %rm2d, %z : tensor<64x16x!tt.ptr<f32>>
  %p = math.exp2 %x : tensor<64x16xf32>
  %a = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
  %d = tt.dot %a, %w, %z : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
  cf.br ^bb3(%d, %rm2d : tensor<64x16xf32>, tensor<64x16xi1>)
^bb2:
  %t = arith.constant dense<true> : tensor<64x16xi1>
  cf.br ^bb3(%z, %t : tensor<64x16xf32>, tensor<64x16xi1>)
^bb3(%merged: tensor<64x16xf32>, %m: tensor<64x16xi1>):
  tt.store %out, %merged, %m : tensor<64x16x!tt.ptr<f32>>
  tt.return
}

// Already-clean unified_attention idiom: scores masked to -inf on dead rows
// AND safe_m_j = select(m_j > -inf, m_j, 0.0), so exp(-inf - 0.0) = +0.0.
// DeadNegInf lattice must prove the PV dot is DEAD_ZERO (no redundant rewrite).
// CHECK-LABEL: tt.func public @clean_unified_attention_neginf_safe_max(
// CHECK-NOT: dense<1.000000e+20>
// CHECK: tt.return
// DIAG: "kernel":"clean_unified_attention_neginf_safe_max"{{.*}}"taint_state":"DEAD_ZERO"{{.*}}"action":"keep_clean"
tt.func public @clean_unified_attention_neginf_safe_max(
    %q_ptr: tensor<64x16x!tt.ptr<bf16>>, %k: tensor<16x16xbf16>,
    %v: tensor<16x16xbf16>, %out: tensor<64x16x!tt.ptr<f32>>,
    %rows: tensor<64xi1>, %col_mask: tensor<1x16xi1>, %steps: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zbf16 = arith.constant dense<0.0> : tensor<64x16xbf16>
  %zf32 = arith.constant dense<0.0> : tensor<64x16xf32>
  %z1d = arith.constant dense<0.0> : tensor<64xf32>
  %ninf1d = arith.constant dense<0xFF800000> : tensor<64xf32>
  %ninf2d = arith.constant dense<0xFF800000> : tensor<64x16xf32>
  %rm1 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
  %rm2d = tt.broadcast %rm1 : tensor<64x1xi1> -> tensor<64x16xi1>
  %cm2d = tt.broadcast %col_mask : tensor<1x16xi1> -> tensor<64x16xi1>
  %rc2d = arith.andi %rm2d, %cm2d : tensor<64x16xi1>
  %q = tt.load %q_ptr, %rm2d, %zbf16 : tensor<64x16x!tt.ptr<bf16>>
  %res:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%m = %ninf1d, %acc = %zf32) -> (tensor<64xf32>, tensor<64x16xf32>) : i32 {
    %s0 = tt.dot %q, %k, %zf32 : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    %s = arith.select %rc2d, %s0, %ninf2d : tensor<64x16xi1>, tensor<64x16xf32>
    %rm = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maxnumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<64x16xf32>) -> tensor<64xf32>
    %nm = arith.maxnumf %m, %rm : tensor<64xf32>
    %gt = arith.cmpf ogt, %nm, %ninf1d : tensor<64xf32>
    %safe_m = arith.select %gt, %nm, %z1d : tensor<64xi1>, tensor<64xf32>
    %m1 = tt.expand_dims %safe_m {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %m2 = tt.broadcast %m1 : tensor<64x1xf32> -> tensor<64x16xf32>
    %sh = arith.subf %s, %m2 : tensor<64x16xf32>
    %p = math.exp %sh : tensor<64x16xf32>
    %pb = arith.truncf %p : tensor<64x16xf32> to tensor<64x16xbf16>
    %d = tt.dot %pb, %v, %acc : tensor<64x16xbf16> * tensor<16x16xbf16> -> tensor<64x16xf32>
    scf.yield %nm, %d : tensor<64xf32>, tensor<64x16xf32>
  }
  tt.store %out, %res#1, %rm2d : tensor<64x16x!tt.ptr<f32>>
  tt.return
}
