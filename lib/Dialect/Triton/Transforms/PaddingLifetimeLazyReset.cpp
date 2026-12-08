//===- PaddingLifetimeLazyReset.cpp - Lazy Dead-Lane Zero-Reset Pass ------===//
//
// Tracks zero-preservation of out-of-bounds ("dead") M-dimension rows across
// TTIR SSA values, proves bitwise safety via backward dead-row liveness from
// memory exits, and lazily resets dirty/resurrected dead rows back to +0.0
// before qualifying wide-tile `tt.dot` power sinks via 3-tier cost-ordered
// placement (Tier 1: source repair, Tier 2: 1D absorbing-preimage hoist + LICM,
// Tier 3: lazy pre-sink min-cut reset), plus `eager_2d` ablation mode.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <optional>
#include <string>

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONPADDINGLIFETIMELAZYRESET
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-padding-lifetime-lazy-reset"

namespace {

//===----------------------------------------------------------------------===//
// Abstract Domain: 4-Level Dead-Lane Lattice
//===----------------------------------------------------------------------===//

enum class DeadState : uint8_t {
  Bot = 0,
  DeadZero = 1,
  DeadResurrected = 2,
  DeadDirty = 3,
  Unknown = 4,
};

static llvm::StringRef stateToString(DeadState s) {
  switch (s) {
  case DeadState::Bot:
    return "BOT";
  case DeadState::DeadZero:
    return "DEAD_ZERO";
  case DeadState::DeadResurrected:
    return "DEAD_RESURRECTED";
  case DeadState::DeadDirty:
    return "DEAD_DIRTY";
  case DeadState::Unknown:
    return "UNKNOWN";
  }
  return "UNKNOWN";
}

enum class AbsorbingPreimage : uint8_t {
  None = 0,
  NegInf = 1, // f(-inf) == +0.0 (exp2, exp, sigmoid, softplus)
};

// Describes a row-only (axis-0) validity mask over M rows.
struct RowMaskDesc {
  bool isWildcardZero = false;
  // Each conjunct is an SSA value of type tensor<Mxi1> or tensor<Mx1xi1>.
  SmallVector<Value, 2> rowConjuncts;
  // Optional TMA descriptor metadata (from tt.descriptor_load / store).
  Operation *tmaDescOp = nullptr;
  Value tmaOffsM;
  Value tmaShapeM;
  int64_t tileM = 0;

  bool isValid() const {
    return isWildcardZero || !rowConjuncts.empty() ||
           (tmaDescOp != nullptr && tmaShapeM != nullptr && tileM > 0);
  }
  bool isExplicit() const { return !rowConjuncts.empty(); }
  bool isTMA() const {
    return rowConjuncts.empty() && tmaDescOp != nullptr && tmaShapeM != nullptr;
  }
};

struct AbstractVal {
  DeadState state = DeadState::Bot;
  RowMaskDesc mask;
  // True for splat constants <= 0 (including -inf) so max(-inf, 0) = 0 works
  // across scf.for iter_args.
  bool isNonPosConst = false;
  // Provenance for Tier 2 and diagnostics.
  Operation *originOp = nullptr;
  AbsorbingPreimage preimage = AbsorbingPreimage::None;
  // Provenance for Tier 1 (tt.load ops lacking other=0.0).
  SmallVector<Operation *, 4> dirtyLoads;
  // Whether any f(0) != 0 op occurred along this chain (blocks pure Tier 1).
  bool hasZeroDestroyingOp = false;

  bool isWildcardZero() const {
    return state == DeadState::DeadZero && mask.isWildcardZero;
  }
};

//===----------------------------------------------------------------------===//
// Constant & Scalar Helpers
//===----------------------------------------------------------------------===//

static std::optional<APFloat> getSplatFloatConstant(Value v) {
  if (!v)
    return std::nullopt;
  if (auto splat = v.getDefiningOp<SplatOp>())
    return getSplatFloatConstant(splat.getSrc());
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    Attribute attr = cst.getValue();
    if (auto fltAttr = dyn_cast<FloatAttr>(attr))
      return fltAttr.getValue();
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(attr)) {
      if (denseAttr.isSplat() && isa<FloatType>(denseAttr.getElementType()))
        return denseAttr.getSplatValue<APFloat>();
    }
  }
  return std::nullopt;
}

static std::optional<APInt> getSplatIntConstant(Value v) {
  if (!v)
    return std::nullopt;
  if (auto splat = v.getDefiningOp<SplatOp>())
    return getSplatIntConstant(splat.getSrc());
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    Attribute attr = cst.getValue();
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return intAttr.getValue();
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(attr)) {
      if (denseAttr.isSplat() && isa<IntegerType>(denseAttr.getElementType()))
        return denseAttr.getSplatValue<APInt>();
    }
  }
  return std::nullopt;
}

static bool isExactPositiveZero(Value v) {
  if (auto apf = getSplatFloatConstant(v))
    return apf->isPosZero();
  if (auto api = getSplatIntConstant(v))
    return api->isZero();
  return false;
}

static bool isSplatFloatOne(Value v) {
  if (auto apf = getSplatFloatConstant(v)) {
    APFloat one(apf->getSemantics(), 1);
    return apf->bitwiseIsEqual(one);
  }
  return false;
}

static bool isSplatFloatPositiveFinite(Value v) {
  if (auto apf = getSplatFloatConstant(v))
    return !apf->isNaN() && !apf->isInfinity() && !apf->isNegative() &&
           !apf->isZero();
  return false;
}

static bool isSplatFloatNegativeFinite(Value v) {
  if (auto apf = getSplatFloatConstant(v))
    return !apf->isNaN() && !apf->isInfinity() && apf->isNegative() &&
           !apf->isZero();
  return false;
}

static bool isNonPositiveFloatConst(Value v) {
  if (auto apf = getSplatFloatConstant(v)) {
    if (apf->isNaN())
      return false;
    return apf->isNegative() || apf->isZero();
  }
  return false;
}

static bool isKnownNonFiniteConst(Value v) {
  if (auto apf = getSplatFloatConstant(v))
    return apf->isNaN() || apf->isInfinity();
  return false;
}

static bool isNegInfConst(Value v) {
  if (auto apf = getSplatFloatConstant(v))
    return apf->isNegInfinity();
  return false;
}

static bool supportsInfinity(FloatType fltTy) {
  return fltTy.isF16() || fltTy.isBF16() || fltTy.isF32() || fltTy.isF64();
}

static Value createSplatConstant(OpBuilder &b, Location loc, Type ty,
                                 double val, bool isInf = false,
                                 bool isNeg = false) {
  Type elemTy = getElementTypeOrSelf(ty);
  TypedAttr attr;
  if (auto fltTy = dyn_cast<FloatType>(elemTy)) {
    const llvm::fltSemantics &sem = fltTy.getFloatSemantics();
    APFloat apf = isInf ? APFloat::getInf(sem, isNeg)
                        : (val == 0.0 ? APFloat::getZero(sem, isNeg) : APFloat(val));
    if (!isInf && val != 0.0) {
      bool losesInfo = false;
      apf.convert(sem, APFloat::rmNearestTiesToEven, &losesInfo);
    }
    if (auto shaped = dyn_cast<RankedTensorType>(ty))
      attr = DenseElementsAttr::get(shaped, apf);
    else
      attr = FloatAttr::get(fltTy, apf);
  } else if (auto intTy = dyn_cast<IntegerType>(elemTy)) {
    APInt api(intTy.getWidth(), static_cast<uint64_t>(val), /*isSigned=*/true);
    if (auto shaped = dyn_cast<RankedTensorType>(ty))
      attr = DenseElementsAttr::get(shaped, api);
    else
      attr = IntegerAttr::get(intTy, api);
  } else {
    llvm_unreachable("Unsupported element type for constant creation");
  }
  return arith::ConstantOp::create(b, loc, ty, attr);
}

static Value createZeroConstant(OpBuilder &b, Location loc, Type ty) {
  return createSplatConstant(b, loc, ty, 0.0, /*isInf=*/false, /*isNeg=*/false);
}

static Value createTrueConstant(OpBuilder &b, Location loc, Type i1TensorTy) {
  auto shaped = cast<RankedTensorType>(i1TensorTy);
  auto attr = DenseElementsAttr::get(shaped, true);
  return arith::ConstantOp::create(b, loc, shaped, attr);
}

//===----------------------------------------------------------------------===//
// Structural Equivalence & Row Mask Extraction
//===----------------------------------------------------------------------===//

// Strip trivial 1D <-> Mx1 shape wrappers for structural comparison.
static Value stripRowShapeWrapper(Value v) {
  while (v) {
    if (auto exp = v.getDefiningOp<ExpandDimsOp>()) {
      if (exp.getAxis() == 1) {
        v = exp.getSrc();
        continue;
      }
    }
    if (auto res = v.getDefiningOp<ReshapeOp>()) {
      auto srcTy = dyn_cast<RankedTensorType>(res.getSrc().getType());
      auto dstTy = dyn_cast<RankedTensorType>(res.getType());
      if (srcTy && dstTy && srcTy.getShape()[0] == dstTy.getShape()[0] &&
          ((srcTy.getRank() == 1 && dstTy.getRank() == 2 &&
            dstTy.getShape()[1] == 1) ||
           (srcTy.getRank() == 2 && srcTy.getShape()[1] == 1 &&
            dstTy.getRank() == 1))) {
        v = res.getSrc();
        continue;
      }
    }
    break;
  }
  return v;
}

static bool exprEquals(Value a, Value b, int depth = 0) {
  if (!a || !b)
    return false;
  a = stripRowShapeWrapper(a);
  b = stripRowShapeWrapper(b);
  if (a == b)
    return true;
  if (depth > 8)
    return false;

  if (auto ia = getSplatIntConstant(a)) {
    if (auto ib = getSplatIntConstant(b))
      return ia->getBitWidth() == ib->getBitWidth() && *ia == *ib;
  }
  if (auto sa = a.getDefiningOp<SplatOp>()) {
    if (auto sb = b.getDefiningOp<SplatOp>())
      return exprEquals(sa.getSrc(), sb.getSrc(), depth + 1);
  }
  if (auto ra = a.getDefiningOp<MakeRangeOp>()) {
    if (auto rb = b.getDefiningOp<MakeRangeOp>())
      return ra.getStart() == rb.getStart() && ra.getEnd() == rb.getEnd();
  }
  if (auto aa = a.getDefiningOp<arith::AddIOp>()) {
    if (auto ab = b.getDefiningOp<arith::AddIOp>()) {
      return (exprEquals(aa.getLhs(), ab.getLhs(), depth + 1) &&
              exprEquals(aa.getRhs(), ab.getRhs(), depth + 1)) ||
             (exprEquals(aa.getLhs(), ab.getRhs(), depth + 1) &&
              exprEquals(aa.getRhs(), ab.getLhs(), depth + 1));
    }
  }
  if (auto ma = a.getDefiningOp<arith::MulIOp>()) {
    if (auto mb = b.getDefiningOp<arith::MulIOp>()) {
      return (exprEquals(ma.getLhs(), mb.getLhs(), depth + 1) &&
              exprEquals(ma.getRhs(), mb.getRhs(), depth + 1)) ||
             (exprEquals(ma.getLhs(), mb.getRhs(), depth + 1) &&
              exprEquals(ma.getRhs(), mb.getLhs(), depth + 1));
    }
  }
  if (auto ca = a.getDefiningOp<arith::CmpIOp>()) {
    if (auto cb = b.getDefiningOp<arith::CmpIOp>()) {
      return ca.getPredicate() == cb.getPredicate() &&
             exprEquals(ca.getLhs(), cb.getLhs(), depth + 1) &&
             exprEquals(ca.getRhs(), cb.getRhs(), depth + 1);
    }
  }
  if (auto ea = a.getDefiningOp<arith::ExtSIOp>()) {
    if (auto eb = b.getDefiningOp<arith::ExtSIOp>())
      return exprEquals(ea.getIn(), eb.getIn(), depth + 1);
  }
  if (auto xa = a.getDefiningOp<arith::XOrIOp>()) {
    if (auto xb = b.getDefiningOp<arith::XOrIOp>()) {
      return (exprEquals(xa.getLhs(), xb.getLhs(), depth + 1) &&
              exprEquals(xa.getRhs(), xb.getRhs(), depth + 1)) ||
             (exprEquals(xa.getLhs(), xb.getRhs(), depth + 1) &&
              exprEquals(xa.getRhs(), xb.getLhs(), depth + 1));
    }
  }
  return false;
}

static bool predMatchesTMA(Value pred, const RowMaskDesc &tma) {
  if (!tma.isTMA())
    return false;
  pred = stripRowShapeWrapper(pred);
  auto cmp = pred.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  if (cmp.getPredicate() != arith::CmpIPredicate::slt &&
      cmp.getPredicate() != arith::CmpIPredicate::ult)
    return false;
  // Check RHS == splat(tmaShapeM)
  Value rhs = stripRowShapeWrapper(cmp.getRhs());
  auto rhsSplat = rhs.getDefiningOp<SplatOp>();
  if (!rhsSplat || !exprEquals(rhsSplat.getSrc(), tma.tmaShapeM))
    return false;
  // Check LHS == make_range(0, tileM) or make_range(0, tileM) + splat(tmaOffsM)
  Value lhs = stripRowShapeWrapper(cmp.getLhs());
  if (auto mr = lhs.getDefiningOp<MakeRangeOp>()) {
    if (mr.getStart() == 0 && mr.getEnd() == tma.tileM) {
      if (!tma.tmaOffsM)
        return true;
      if (auto c0 = getSplatIntConstant(tma.tmaOffsM))
        return c0->isZero();
    }
  }
  if (auto add = lhs.getDefiningOp<arith::AddIOp>()) {
    auto checkPair = [&](Value rVal, Value oVal) {
      auto mr = stripRowShapeWrapper(rVal).getDefiningOp<MakeRangeOp>();
      auto sp = stripRowShapeWrapper(oVal).getDefiningOp<SplatOp>();
      return mr && mr.getStart() == 0 && mr.getEnd() == tma.tileM && sp &&
             tma.tmaOffsM && exprEquals(sp.getSrc(), tma.tmaOffsM);
    };
    if (checkPair(add.getLhs(), add.getRhs()) ||
        checkPair(add.getRhs(), add.getLhs()))
      return true;
  }
  return false;
}

// Returns true iff storeMask statically implies loadMask (i.e. whenever
// loadMask is false / dead row, storeMask is also guaranteed false).
static bool maskImplies(const RowMaskDesc &storeMask,
                        const RowMaskDesc &loadMask) {
  if (!storeMask.isValid() || !loadMask.isValid())
    return false;
  if (loadMask.isWildcardZero)
    return true;
  if (storeMask.isTMA() && loadMask.isTMA()) {
    return storeMask.tileM == loadMask.tileM &&
           exprEquals(storeMask.tmaShapeM, loadMask.tmaShapeM) &&
           ((!storeMask.tmaOffsM && !loadMask.tmaOffsM) ||
            exprEquals(storeMask.tmaOffsM, loadMask.tmaOffsM));
  }
  if (storeMask.isTMA() && loadMask.isExplicit()) {
    return loadMask.rowConjuncts.size() == 1 &&
           predMatchesTMA(loadMask.rowConjuncts[0], storeMask);
  }
  if (storeMask.isExplicit() && loadMask.isTMA()) {
    for (Value s : storeMask.rowConjuncts)
      if (predMatchesTMA(s, loadMask))
        return true;
    return false;
  }
  // Every conjunct required by loadMask must be present in storeMask.
  for (Value req : loadMask.rowConjuncts) {
    bool found = false;
    for (Value s : storeMask.rowConjuncts) {
      if (exprEquals(s, req)) {
        found = true;
        break;
      }
    }
    if (!found)
      return false;
  }
  return true;
}

static bool masksEquivalent(const RowMaskDesc &a, const RowMaskDesc &b) {
  if (a.isWildcardZero || b.isWildcardZero)
    return true;
  return maskImplies(a, b) && maskImplies(b, a);
}

static void collectRowConjuncts(Value v, SmallVectorImpl<Value> &out) {
  if (!v)
    return;
  if (auto andOp = v.getDefiningOp<arith::AndIOp>()) {
    collectRowConjuncts(andOp.getLhs(), out);
    collectRowConjuncts(andOp.getRhs(), out);
    return;
  }
  auto rtt = dyn_cast<RankedTensorType>(v.getType());
  if (!rtt || !rtt.getElementType().isInteger(1))
    return;
  if (v.getDefiningOp<arith::ConstantOp>() || v.getDefiningOp<SplatOp>())
    return;

  if (rtt.getRank() == 1) {
    for (Value existing : out)
      if (exprEquals(existing, v))
        return;
    out.push_back(v);
    return;
  }

  if (rtt.getRank() == 2) {
    int64_t dim0 = rtt.getShape()[0];
    int64_t dim1 = rtt.getShape()[1];
    if (dim1 == 1) {
      // Mx1 row mask: unwrap expand_dims(..., axis=1) if present.
      Value canon = v;
      if (auto exp = v.getDefiningOp<ExpandDimsOp>()) {
        if (exp.getAxis() == 1)
          canon = exp.getSrc();
      }
      for (Value existing : out)
        if (exprEquals(existing, canon))
          return;
      out.push_back(canon);
      return;
    }
    // 2D MxN mask: only row-broadcasts (from Mx1) are row masks.
    // Column masks (broadcast from 1xN) and 2D causal masks are ignored!
    if (auto bcast = v.getDefiningOp<BroadcastOp>()) {
      auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
      if (srcTy && srcTy.getRank() == 2 && srcTy.getShape()[0] == dim0 &&
          srcTy.getShape()[1] == 1) {
        collectRowConjuncts(bcast.getSrc(), out);
      }
      return;
    }
  }
}

static RowMaskDesc extractRowMask(Value maskVal) {
  RowMaskDesc desc;
  if (!maskVal)
    return desc;
  collectRowConjuncts(maskVal, desc.rowConjuncts);
  if (!desc.rowConjuncts.empty()) {
    auto rtt = cast<RankedTensorType>(desc.rowConjuncts[0].getType());
    desc.tileM = rtt.getShape()[0];
  }
  return desc;
}

static RowMaskDesc extractTMARowMask(Value descVal, ValueRange indices,
                                     RankedTensorType resultTy,
                                     bool &isZeroPad) {
  RowMaskDesc desc;
  isZeroPad = true;
  if (!descVal || !resultTy || resultTy.getRank() < 2 || indices.empty())
    return desc;
  auto makeDesc = descVal.getDefiningOp<MakeTensorDescOp>();
  if (!makeDesc)
    return desc;
  if (makeDesc.getShape().empty())
    return desc;
  isZeroPad = (makeDesc.getPadding() == PaddingOption::PAD_ZERO);
  desc.tmaDescOp = makeDesc.getOperation();
  desc.tmaOffsM = indices[0];
  desc.tmaShapeM = makeDesc.getShape()[0];
  desc.tileM = resultTy.getShape()[0];
  return desc;
}

//===----------------------------------------------------------------------===//
// Pattern Matchers for Sigmoid, Softplus, and 1D Row Broadcasts
//===----------------------------------------------------------------------===//

// Unwrap broadcast(expand_dims(x_1d, 1)) or broadcast(x_mx1).
// Returns the 1D (or Mx1) source value and whether it is a BroadcastOp.
static Value extractRowBroadcastSource(Value v, BroadcastOp *outBcast = nullptr,
                                       ExpandDimsOp *outExp = nullptr) {
  auto bcast = v.getDefiningOp<BroadcastOp>();
  if (!bcast)
    return Value();
  auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
  auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
  if (!srcTy || !dstTy || srcTy.getRank() != 2 || dstTy.getRank() != 2)
    return Value();
  if (srcTy.getShape()[0] != dstTy.getShape()[0] || srcTy.getShape()[1] != 1)
    return Value();
  if (outBcast)
    *outBcast = bcast;
  if (auto exp = bcast.getSrc().getDefiningOp<ExpandDimsOp>()) {
    if (exp.getAxis() == 1) {
      if (outExp)
        *outExp = exp;
      return exp.getSrc();
    }
  }
  return bcast.getSrc();
}

// Matches `sigmoid(x)` lowered as:
//   1.0 / (1.0 + exp(-x))  or  1.0 / (1.0 + exp2(-x * c))
// Returns true and sets `argX`, `negOrMulOp` (the op directly consuming `argX`,
// along with its operand index).
struct AbsorbingMatch {
  enum Kind { Exp2OrExp, Sigmoid, Softplus } kind;
  Operation *rootOp = nullptr;     // exp2 / exp / divf / log
  Operation *consumerOp = nullptr; // op whose operand `consumerIdx` is argX
  unsigned consumerIdx = 0;
  Value argX;
};

static bool isExpOrExp2Op(Operation *op) {
  if (!op)
    return false;
  if (isa<math::Exp2Op, math::ExpOp>(op))
    return true;
  if (auto ext = dyn_cast<ExternElementwiseOp>(op)) {
    if (!ext.getPure() || ext->getNumOperands() != 1)
      return false;
    llvm::StringRef sym = ext.getSymbol();
    return sym == "__nv_exp2f" || sym == "__nv_exp2" ||
           sym == "__nv_fast_expf" || sym == "__nv_expf" || sym == "__nv_exp" ||
           sym == "__ocml_exp2_f32" || sym == "__ocml_exp_f32";
  }
  return false;
}

static bool isLogOrLog2Op(Operation *op) {
  if (!op)
    return false;
  if (isa<math::LogOp, math::Log2Op>(op))
    return true;
  if (auto ext = dyn_cast<ExternElementwiseOp>(op)) {
    if (!ext.getPure() || ext->getNumOperands() != 1)
      return false;
    llvm::StringRef sym = ext.getSymbol();
    return sym == "__nv_logf" || sym == "__nv_log" || sym == "__nv_log2f" ||
           sym == "__nv_log2" || sym == "__nv_fast_logf" ||
           sym == "__nv_fast_log2f" || sym == "__ocml_log_f32" ||
           sym == "__ocml_log2_f32";
  }
  return false;
}

static bool isZeroPreservingExternSymbol(llvm::StringRef sym) {
  return sym == "__nv_tanhf" || sym == "__nv_tanh" || sym == "__nv_erff" ||
         sym == "__nv_erf" || sym == "__nv_sinf" || sym == "__nv_sin" ||
         sym == "__nv_sinhf" || sym == "__nv_tanf" || sym == "__nv_atanf" ||
         sym == "__nv_sqrtf" || sym == "__nv_fabsf" ||
         sym == "__ocml_tanh_f32" || sym == "__ocml_erf_f32";
}

static std::optional<AbsorbingMatch> matchSigmoid(Value v) {
  Operation *op = v.getDefiningOp();
  if (!op)
    return std::nullopt;
  Value num, denom;
  if (isa<arith::DivFOp, PreciseDivFOp, ApproxDivFOp>(op)) {
    num = op->getOperand(0);
    denom = op->getOperand(1);
  } else {
    return std::nullopt;
  }
  if (!isSplatFloatOne(num))
    return std::nullopt;
  auto add = denom.getDefiningOp<arith::AddFOp>();
  if (!add)
    return std::nullopt;
  Value expVal;
  if (isSplatFloatOne(add.getLhs()))
    expVal = add.getRhs();
  else if (isSplatFloatOne(add.getRhs()))
    expVal = add.getLhs();
  else
    return std::nullopt;

  Operation *expOp = expVal.getDefiningOp();
  if (!isExpOrExp2Op(expOp))
    return std::nullopt;
  Value expArg = expOp->getOperand(0);
  if (auto neg = expArg.getDefiningOp<arith::NegFOp>()) {
    return AbsorbingMatch{AbsorbingMatch::Sigmoid, op, neg.getOperation(), 0,
                          neg.getOperand()};
  }
  if (auto mul = expArg.getDefiningOp<arith::MulFOp>()) {
    if (isSplatFloatNegativeFinite(mul.getRhs()))
      return AbsorbingMatch{AbsorbingMatch::Sigmoid, op, mul.getOperation(), 0,
                            mul.getLhs()};
    if (isSplatFloatNegativeFinite(mul.getLhs()))
      return AbsorbingMatch{AbsorbingMatch::Sigmoid, op, mul.getOperation(), 1,
                            mul.getRhs()};
  }
  if (auto sub = expArg.getDefiningOp<arith::SubFOp>()) {
    if (isExactPositiveZero(sub.getLhs()))
      return AbsorbingMatch{AbsorbingMatch::Sigmoid, op, sub.getOperation(), 1,
                            sub.getRhs()};
  }
  return std::nullopt;
}

static std::optional<AbsorbingMatch> matchSoftplus(Value v) {
  Operation *op = v.getDefiningOp();
  if (!isLogOrLog2Op(op))
    return std::nullopt;
  auto add = op->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add)
    return std::nullopt;
  Value expVal;
  if (isSplatFloatOne(add.getLhs()))
    expVal = add.getRhs();
  else if (isSplatFloatOne(add.getRhs()))
    expVal = add.getLhs();
  else
    return std::nullopt;
  Operation *expOp = expVal.getDefiningOp();
  if (!isExpOrExp2Op(expOp))
    return std::nullopt;
  return AbsorbingMatch{AbsorbingMatch::Softplus, op, expOp, 0,
                        expOp->getOperand(0)};
}

static Value stripCasts(Value v) {
  while (v) {
    Operation *def = v.getDefiningOp();
    if (!def)
      break;
    if (isa<arith::TruncFOp, arith::ExtFOp, FpToFpOp, AnnotateOp,
            FpSanBarrierOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    break;
  }
  return v;
}

static unsigned getElementBitWidth(Value v) {
  Type elemTy = getElementTypeOrSelf(v.getType());
  if (elemTy.isIntOrFloat())
    return elemTy.getIntOrFloatBitWidth();
  return 64;
}

static std::string valueToCompactString(Value v) {
  if (!v)
    return "none";
  std::string buf;
  llvm::raw_string_ostream os(buf);
  AsmState state(v.getParentRegion()->getParentOfType<ModuleOp>());
  v.printAsOperand(os, state);
  return os.str();
}

static std::string maskToString(const RowMaskDesc &m) {
  if (m.isWildcardZero)
    return "wildcard_zero";
  if (m.isTMA()) {
    return "tma(" + valueToCompactString(m.tmaOffsM) + " < " +
           valueToCompactString(m.tmaShapeM) + ")";
  }
  if (!m.isExplicit())
    return "none";
  std::string out;
  for (size_t i = 0; i < m.rowConjuncts.size(); ++i) {
    if (i > 0)
      out += " & ";
    out += valueToCompactString(m.rowConjuncts[i]);
  }
  return out;
}

static std::string locToString(Location loc) {
  std::string buf;
  llvm::raw_string_ostream os(buf);
  loc.print(os);
  return os.str();
}

//===----------------------------------------------------------------------===//
// Lattice Operations
//===----------------------------------------------------------------------===//

static bool abstractValEquals(const AbstractVal &a, const AbstractVal &b) {
  if (a.state != b.state || a.isNonPosConst != b.isNonPosConst ||
      a.preimage != b.preimage || a.originOp != b.originOp ||
      a.hasZeroDestroyingOp != b.hasZeroDestroyingOp ||
      a.dirtyLoads.size() != b.dirtyLoads.size())
    return false;
  for (size_t i = 0; i < a.dirtyLoads.size(); ++i)
    if (a.dirtyLoads[i] != b.dirtyLoads[i])
      return false;
  if (a.mask.isValid() != b.mask.isValid())
    return false;
  if (a.mask.isValid() && !masksEquivalent(a.mask, b.mask))
    return false;
  return true;
}

static void mergeDirtyLoads(SmallVectorImpl<Operation *> &dst,
                            ArrayRef<Operation *> src) {
  for (Operation *op : src) {
    if (!llvm::is_contained(dst, op))
      dst.push_back(op);
  }
}

static AbstractVal latticeJoin(const AbstractVal &a, const AbstractVal &b) {
  if (a.state == DeadState::Bot)
    return b;
  if (b.state == DeadState::Bot)
    return a;

  // Special case: an iter_arg initialized to a non-positive splat constant
  // (e.g., dense<-inf> for online softmax row_max) joined with DeadZero(mu).
  // Across iterations, its dead-row value is either <= 0 or 0.0, so
  // max(iter_arg, DeadZero(mu)) stays DeadZero(mu).
  if (a.isNonPosConst && b.state == DeadState::DeadZero && b.mask.isValid() &&
      !b.mask.isWildcardZero) {
    AbstractVal res = b;
    res.isNonPosConst = true;
    return res;
  }
  if (b.isNonPosConst && a.state == DeadState::DeadZero && a.mask.isValid() &&
      !a.mask.isWildcardZero) {
    AbstractVal res = a;
    res.isNonPosConst = true;
    return res;
  }

  if (a.state == DeadState::Unknown || b.state == DeadState::Unknown) {
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    unk.isNonPosConst = a.isNonPosConst && b.isNonPosConst;
    return unk;
  }

  RowMaskDesc mask;
  if (a.isWildcardZero()) {
    mask = b.mask;
  } else if (b.isWildcardZero()) {
    mask = a.mask;
  } else if (a.mask.isValid() && b.mask.isValid() &&
             masksEquivalent(a.mask, b.mask)) {
    mask = a.mask;
  } else {
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    return unk;
  }

  AbstractVal res;
  res.state = static_cast<DeadState>(
      std::max(static_cast<uint8_t>(a.state), static_cast<uint8_t>(b.state)));
  res.mask = mask;
  res.isNonPosConst = a.isNonPosConst && b.isNonPosConst;
  res.hasZeroDestroyingOp = a.hasZeroDestroyingOp || b.hasZeroDestroyingOp;
  res.dirtyLoads = a.dirtyLoads;
  mergeDirtyLoads(res.dirtyLoads, b.dirtyLoads);

  if (a.state == DeadState::DeadResurrected &&
      b.state != DeadState::DeadResurrected) {
    res.originOp = a.originOp;
    res.preimage = a.preimage;
  } else if (b.state == DeadState::DeadResurrected &&
             a.state != DeadState::DeadResurrected) {
    res.originOp = b.originOp;
    res.preimage = b.preimage;
  } else if (a.originOp == b.originOp) {
    res.originOp = a.originOp;
    res.preimage = a.preimage;
  }
  return res;
}

//===----------------------------------------------------------------------===//
// Forward Dataflow Analysis Engine
//===----------------------------------------------------------------------===//

class PaddingLifetimeAnalysis {
public:
  DenseMap<Value, AbstractVal> stateMap;
  SmallVector<Operation *, 8> dotSinks;

  void run(FuncOp funcOp) {
    stateMap.clear();
    dotSinks.clear();
    if (funcOp.getBody().empty())
      return;
    evalBlock(funcOp.getBody().front(), /*recordDots=*/true);
  }

  AbstractVal getState(Value v) const {
    auto it = stateMap.find(v);
    if (it != stateMap.end())
      return it->second;
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    if (isNonPositiveFloatConst(v))
      unk.isNonPosConst = true;
    return unk;
  }

private:
  bool updateState(Value v, const AbstractVal &next) {
    auto it = stateMap.find(v);
    if (it != stateMap.end() && abstractValEquals(it->second, next))
      return false;
    stateMap[v] = next;
    return true;
  }

  AbstractVal transferMul(const AbstractVal &l, Value lhsVal,
                          const AbstractVal &r, Value rhsVal) {
    bool lNonFinite = isKnownNonFiniteConst(lhsVal);
    bool rNonFinite = isKnownNonFiniteConst(rhsVal);
    // 0.0 * finite = 0.0 (captures x * sigmoid(x) SiLU and S * scale!)
    if (l.state == DeadState::DeadZero && l.mask.isValid() &&
        !l.mask.isWildcardZero && r.state != DeadState::DeadDirty &&
        !rNonFinite) {
      AbstractVal res;
      res.state = DeadState::DeadZero;
      res.mask = l.mask;
      return res;
    }
    if (r.state == DeadState::DeadZero && r.mask.isValid() &&
        !r.mask.isWildcardZero && l.state != DeadState::DeadDirty &&
        !lNonFinite) {
      AbstractVal res;
      res.state = DeadState::DeadZero;
      res.mask = r.mask;
      return res;
    }
    // Wildcard zero * finite -> wildcard zero
    if ((l.isWildcardZero() && r.state != DeadState::DeadDirty &&
         !rNonFinite) ||
        (r.isWildcardZero() && l.state != DeadState::DeadDirty &&
         !lNonFinite)) {
      AbstractVal res;
      res.state = DeadState::DeadZero;
      res.mask.isWildcardZero = true;
      return res;
    }
    // Both masked with compatible masks -> join
    if (l.mask.isValid() && !l.mask.isWildcardZero && r.mask.isValid() &&
        !r.mask.isWildcardZero) {
      AbstractVal j = latticeJoin(l, r);
      j.preimage = AbsorbingPreimage::None;
      return j;
    }
    // One side masked (Resurrected or Dirty), other side unmasked scalar/tensor
    if (l.mask.isValid() && !l.mask.isWildcardZero &&
        l.state != DeadState::Unknown) {
      AbstractVal res = l;
      res.preimage = AbsorbingPreimage::None;
      return res;
    }
    if (r.mask.isValid() && !r.mask.isWildcardZero &&
        r.state != DeadState::Unknown) {
      AbstractVal res = r;
      res.preimage = AbsorbingPreimage::None;
      return res;
    }
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    return unk;
  }

  AbstractVal transferAddSub(Operation *op, const AbstractVal &l,
                             const AbstractVal &r) {
    if (l.state == DeadState::DeadZero && r.state == DeadState::DeadZero) {
      if (l.isWildcardZero())
        return r;
      if (r.isWildcardZero())
        return l;
      if (masksEquivalent(l.mask, r.mask)) {
        AbstractVal res;
        res.state = DeadState::DeadZero;
        res.mask = l.mask;
        return res;
      }
    }
    // Adding/subtracting exact +0.0 preserves state
    if (l.isWildcardZero() && r.mask.isValid() && !r.mask.isWildcardZero) {
      AbstractVal res = r;
      res.preimage = AbsorbingPreimage::None;
      return res;
    }
    if (r.isWildcardZero() && l.mask.isValid() && !l.mask.isWildcardZero) {
      AbstractVal res = l;
      res.preimage = AbsorbingPreimage::None;
      return res;
    }
    // Both masked with compatible masks
    if (l.mask.isValid() && !l.mask.isWildcardZero && r.mask.isValid() &&
        !r.mask.isWildcardZero && masksEquivalent(l.mask, r.mask)) {
      AbstractVal res = latticeJoin(l, r);
      res.preimage = AbsorbingPreimage::None;
      if (res.state == DeadState::DeadResurrected)
        res.originOp = op;
      return res;
    }
    // One side masked, other side non-zero bias/broadcast/unknown -> resurrected!
    auto resurrectSide = [&](const AbstractVal &side) -> AbstractVal {
      AbstractVal res = side;
      if (res.state == DeadState::DeadZero)
        res.state = DeadState::DeadResurrected;
      res.originOp = op;
      res.preimage = AbsorbingPreimage::None;
      res.hasZeroDestroyingOp = true;
      return res;
    };
    if (l.mask.isValid() && !l.mask.isWildcardZero &&
        l.state != DeadState::Unknown)
      return resurrectSide(l);
    if (r.mask.isValid() && !r.mask.isWildcardZero &&
        r.state != DeadState::Unknown)
      return resurrectSide(r);

    AbstractVal unk;
    unk.state = DeadState::Unknown;
    return unk;
  }

  bool evalOp(Operation *op, bool recordDots) {
    // 1. Control flow: scf.for (fixpoint over iter_args)
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      bool changed = false;
      auto initArgs = forOp.getInitArgs();
      auto iterArgs = forOp.getRegionIterArgs();
      for (size_t i = 0; i < iterArgs.size(); ++i) {
        AbstractVal initSt = getState(initArgs[i]);
        changed |= updateState(iterArgs[i], initSt);
      }
      // Iterate body until fixpoint (bounded by lattice height + margin).
      for (int iter = 0; iter < 8; ++iter) {
        bool bodyChanged = evalBlock(*forOp.getBody(), /*recordDots=*/false);
        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        bool iterArgChanged = false;
        for (size_t i = 0; i < iterArgs.size(); ++i) {
          AbstractVal curSt = getState(iterArgs[i]);
          AbstractVal yieldSt = getState(yieldOp.getOperand(i));
          AbstractVal joined = latticeJoin(curSt, yieldSt);
          iterArgChanged |= updateState(iterArgs[i], joined);
        }
        changed |= bodyChanged || iterArgChanged;
        if (!bodyChanged && !iterArgChanged)
          break;
      }
      // Record dots once at converged fixpoint state.
      if (recordDots)
        evalBlock(*forOp.getBody(), /*recordDots=*/true);
      auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (size_t i = 0; i < forOp.getNumResults(); ++i) {
        AbstractVal initSt = getState(initArgs[i]);
        AbstractVal yieldSt = getState(yieldOp.getOperand(i));
        changed |= updateState(forOp.getResult(i), latticeJoin(initSt, yieldSt));
      }
      return changed;
    }

    // 2. Control flow: scf.if
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      bool changed = evalBlock(*ifOp.thenBlock(), recordDots);
      bool hasElse = !ifOp.getElseRegion().empty();
      if (hasElse)
        changed |= evalBlock(*ifOp.elseBlock(), recordDots);
      if (ifOp.getNumResults() > 0 && hasElse) {
        auto thenYield = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
        auto elseYield = cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
        for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
          changed |= updateState(
              ifOp.getResult(i),
              latticeJoin(getState(thenYield.getOperand(i)),
                          getState(elseYield.getOperand(i))));
        }
      }
      return changed;
    }

    // Only track ops that produce ranked tensor values.
    if (op->getNumResults() == 0)
      return false;

    // 3. Constants & splats
    if (isa<arith::ConstantOp, SplatOp>(op)) {
      AbstractVal res;
      if (isExactPositiveZero(op->getResult(0))) {
        res.state = DeadState::DeadZero;
        res.mask.isWildcardZero = true;
        res.isNonPosConst = true;
      } else {
        res.state = DeadState::Unknown;
        res.isNonPosConst = isNonPositiveFloatConst(op->getResult(0));
      }
      return updateState(op->getResult(0), res);
    }

    // 4. tt.load
    if (auto loadOp = dyn_cast<LoadOp>(op)) {
      AbstractVal res;
      if (loadOp.getMask()) {
        RowMaskDesc mu = extractRowMask(loadOp.getMask());
        if (mu.isValid()) {
          res.mask = mu;
          if (loadOp.getOther() && isExactPositiveZero(loadOp.getOther())) {
            res.state = DeadState::DeadZero;
          } else {
            res.state = DeadState::DeadDirty;
            res.originOp = op;
            res.dirtyLoads.push_back(op);
          }
          return updateState(loadOp.getResult(), res);
        }
      }
      res.state = DeadState::Unknown;
      return updateState(loadOp.getResult(), res);
    }

    // 5. tt.descriptor_load (TMA)
    if (auto descLoad = dyn_cast<DescriptorLoadOp>(op)) {
      AbstractVal res;
      auto resTy = dyn_cast<RankedTensorType>(descLoad.getResult().getType());
      bool isZeroPad = true;
      RowMaskDesc mu = extractTMARowMask(descLoad.getDesc(),
                                         descLoad.getIndices(), resTy, isZeroPad);
      if (mu.isValid()) {
        res.mask = mu;
        res.state = isZeroPad ? DeadState::DeadZero : DeadState::DeadDirty;
        if (!isZeroPad)
          res.originOp = op;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(descLoad.getResult(), res);
    }

    // 6. Casts and pure transparent annotations
    if (isa<arith::ExtFOp, arith::TruncFOp, FpToFpOp, AnnotateOp,
            FpSanBarrierOp>(op)) {
      return updateState(op->getResult(0), getState(op->getOperand(0)));
    }

    // 7. Row-preserving expand_dims / broadcast / trivial reshape
    if (auto exp = dyn_cast<ExpandDimsOp>(op)) {
      if (exp.getAxis() == 1)
        return updateState(exp.getResult(), getState(exp.getSrc()));
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      return updateState(exp.getResult(), unk);
    }
    if (auto bcast = dyn_cast<BroadcastOp>(op)) {
      auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
      auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
      if (srcTy && dstTy && srcTy.getRank() == 2 && dstTy.getRank() == 2 &&
          srcTy.getShape()[0] == dstTy.getShape()[0] &&
          srcTy.getShape()[1] == 1) {
        return updateState(bcast.getResult(), getState(bcast.getSrc()));
      }
      AbstractVal srcSt = getState(bcast.getSrc());
      if (srcSt.isWildcardZero())
        return updateState(bcast.getResult(), srcSt);
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      return updateState(bcast.getResult(), unk);
    }
    if (auto resOp = dyn_cast<ReshapeOp>(op)) {
      auto srcTy = dyn_cast<RankedTensorType>(resOp.getSrc().getType());
      auto dstTy = dyn_cast<RankedTensorType>(resOp.getType());
      if (srcTy && dstTy && srcTy.getShape()[0] == dstTy.getShape()[0] &&
          ((srcTy.getRank() == 1 && dstTy.getRank() == 2 &&
            dstTy.getShape()[1] == 1) ||
           (srcTy.getRank() == 2 && srcTy.getShape()[1] == 1 &&
            dstTy.getRank() == 1))) {
        return updateState(resOp.getResult(), getState(resOp.getSrc()));
      }
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      return updateState(resOp.getResult(), unk);
    }

    // 8. tt.trans moves M to N -> mark Unknown on M-axis
    if (isa<TransOp>(op)) {
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      return updateState(op->getResult(0), unk);
    }

    // 9. tt.dot / tt.dot_scaled (Power Sink!)
    if (auto dotOp = dyn_cast<DotOp>(op)) {
      if (recordDots && !llvm::is_contained(dotSinks, op))
        dotSinks.push_back(op);
      AbstractVal stA = getState(dotOp.getA());
      AbstractVal stC = getState(dotOp.getC());
      AbstractVal out;
      if (stA.state == DeadState::Unknown || !stA.mask.isValid()) {
        out.state = DeadState::Unknown;
      } else if (stA.isWildcardZero()) {
        out = stC;
      } else if (stA.state == DeadState::DeadZero &&
                 (stC.isWildcardZero() ||
                  (stC.state == DeadState::DeadZero &&
                   masksEquivalent(stA.mask, stC.mask)))) {
        out.state = DeadState::DeadZero;
        out.mask = stA.mask;
      } else if (stC.isWildcardZero()) {
        out = stA;
        out.preimage = AbsorbingPreimage::None;
      } else if (stC.mask.isValid() && masksEquivalent(stA.mask, stC.mask)) {
        out = latticeJoin(stA, stC);
        out.preimage = AbsorbingPreimage::None;
      } else {
        out.state = DeadState::Unknown;
      }
      return updateState(dotOp.getResult(), out);
    }
    if (auto dotScaled = dyn_cast<DotScaledOp>(op)) {
      if (recordDots && !llvm::is_contained(dotSinks, op))
        dotSinks.push_back(op);
      AbstractVal stA = getState(dotScaled.getA());
      AbstractVal stC = getState(dotScaled.getC());
      AbstractVal out =
          (stA.mask.isValid() && !stA.mask.isWildcardZero)
              ? latticeJoin(stA, stC)
              : AbstractVal{DeadState::Unknown};
      out.preimage = AbsorbingPreimage::None;
      return updateState(dotScaled.getResult(), out);
    }

    // 10. math.exp2 / math.exp / libdevice __nv_exp2f/__nv_expf (Tier 2 preimage = -inf)
    if (isExpOrExp2Op(op)) {
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res;
      if (in.mask.isValid() && !in.mask.isWildcardZero &&
          in.state != DeadState::Unknown) {
        res = in;
        res.originOp = op;
        res.hasZeroDestroyingOp = true;
        if (in.state == DeadState::DeadDirty) {
          res.state = DeadState::DeadDirty;
          res.preimage = AbsorbingPreimage::None;
        } else {
          res.state = DeadState::DeadResurrected;
          res.preimage = AbsorbingPreimage::NegInf;
        }
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 11. Softplus: log(1 + exp(x)) / log2(1 + exp2(x)) (incl. libdevice log)
    if (isLogOrLog2Op(op)) {
      if (auto sp = matchSoftplus(op->getResult(0))) {
        AbstractVal in = getState(sp->argX);
        if (in.mask.isValid() && !in.mask.isWildcardZero &&
            in.state != DeadState::Unknown) {
          AbstractVal res = in;
          res.originOp = op;
          res.hasZeroDestroyingOp = true;
          if (in.state == DeadState::DeadDirty) {
            res.state = DeadState::DeadDirty;
            res.preimage = AbsorbingPreimage::None;
          } else {
            res.state = DeadState::DeadResurrected;
            res.preimage = AbsorbingPreimage::NegInf;
          }
          return updateState(op->getResult(0), res);
        }
      }
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res = in;
      if (res.mask.isValid() && !res.mask.isWildcardZero &&
          res.state != DeadState::Unknown) {
        res.state = (res.state == DeadState::DeadDirty)
                        ? DeadState::DeadDirty
                        : DeadState::DeadResurrected;
        res.preimage = AbsorbingPreimage::None;
        res.hasZeroDestroyingOp = true;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 12. Division (including Sigmoid 1/(1+exp(-x)) detection!)
    if (isa<arith::DivFOp, PreciseDivFOp, ApproxDivFOp>(op)) {
      if (auto sig = matchSigmoid(op->getResult(0))) {
        AbstractVal in = getState(sig->argX);
        if (in.mask.isValid() && !in.mask.isWildcardZero &&
            in.state != DeadState::Unknown) {
          AbstractVal res = in;
          res.originOp = op;
          res.hasZeroDestroyingOp = true;
          if (in.state == DeadState::DeadDirty) {
            res.state = DeadState::DeadDirty;
            res.preimage = AbsorbingPreimage::None;
          } else {
            res.state = DeadState::DeadResurrected;
            res.preimage = AbsorbingPreimage::NegInf;
          }
          return updateState(op->getResult(0), res);
        }
      }
      AbstractVal l = getState(op->getOperand(0));
      AbstractVal r = getState(op->getOperand(1));
      AbstractVal res;
      if (l.mask.isValid() && !l.mask.isWildcardZero &&
          l.state != DeadState::Unknown) {
        res = l;
        res.preimage = AbsorbingPreimage::None;
        if (l.state == DeadState::DeadZero &&
            (isSplatFloatPositiveFinite(op->getOperand(1)) ||
             isSplatFloatNegativeFinite(op->getOperand(1)))) {
          // 0.0 / non_zero_const = 0.0
          res.state = DeadState::DeadZero;
        } else if (r.state == DeadState::DeadZero) {
          // 0.0 / 0.0 = NaN hazard!
          res.state = DeadState::DeadDirty;
          res.originOp = op;
          res.hasZeroDestroyingOp = true;
        } else {
          res.state = (l.state == DeadState::DeadDirty)
                          ? DeadState::DeadDirty
                          : DeadState::DeadResurrected;
          res.originOp = op;
          res.hasZeroDestroyingOp = true;
        }
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 13. math.rsqrt (1/sqrt(0 + eps) != 0)
    if (isa<math::RsqrtOp>(op)) {
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res;
      if (in.mask.isValid() && !in.mask.isWildcardZero &&
          in.state != DeadState::Unknown) {
        res = in;
        res.state = (in.state == DeadState::DeadDirty)
                        ? DeadState::DeadDirty
                        : DeadState::DeadResurrected;
        res.originOp = op;
        res.preimage = AbsorbingPreimage::None;
        res.hasZeroDestroyingOp = true;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 14. arith.mulf (handles SiLU x * sigmoid(x) and scaling)
    if (auto mulOp = dyn_cast<arith::MulFOp>(op)) {
      AbstractVal res = transferMul(getState(mulOp.getLhs()), mulOp.getLhs(),
                                    getState(mulOp.getRhs()), mulOp.getRhs());
      return updateState(mulOp.getResult(), res);
    }

    // 15. arith.addf / arith.subf
    if (isa<arith::AddFOp, arith::SubFOp>(op)) {
      AbstractVal res = transferAddSub(op, getState(op->getOperand(0)),
                                       getState(op->getOperand(1)));
      return updateState(op->getResult(0), res);
    }

    // 16. math.fma(a, b, c) = a * b + c
    if (auto fmaOp = dyn_cast<math::FmaOp>(op)) {
      AbstractVal prod = transferMul(getState(fmaOp.getA()), fmaOp.getA(),
                                     getState(fmaOp.getB()), fmaOp.getB());
      AbstractVal res = transferAddSub(op, prod, getState(fmaOp.getC()));
      return updateState(fmaOp.getResult(), res);
    }

    // 17. Zero-preserving unary math ops: f(0) = 0
    if (isa<math::TanhOp, math::ErfOp, math::SinOp, math::SinhOp, math::AtanOp,
            math::AbsFOp, arith::NegFOp, math::SqrtOp, PreciseSqrtOp>(op)) {
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res = in;
      res.preimage = AbsorbingPreimage::None;
      return updateState(op->getResult(0), res);
    }

    // 17b. Pure libdevice extern_elementwise (e.g. __nv_tanhf, __nv_erff, __nv_fmaf)
    if (auto ext = dyn_cast<ExternElementwiseOp>(op)) {
      if (ext.getPure() && ext->getNumOperands() >= 1) {
        llvm::StringRef sym = ext.getSymbol();
        if (ext->getNumOperands() == 1) {
          AbstractVal in = getState(ext->getOperand(0));
          if (in.mask.isValid() && !in.mask.isWildcardZero &&
              in.state != DeadState::Unknown) {
            AbstractVal res = in;
            res.preimage = AbsorbingPreimage::None;
            if (!isZeroPreservingExternSymbol(sym)) {
              if (res.state == DeadState::DeadZero)
                res.state = DeadState::DeadResurrected;
              res.originOp = op;
              res.hasZeroDestroyingOp = true;
            }
            return updateState(ext.getResult(), res);
          }
        } else if ((sym == "__nv_fmaf" || sym == "__nv_fma") &&
                   ext->getNumOperands() == 3) {
          AbstractVal prod =
              transferMul(getState(ext->getOperand(0)), ext->getOperand(0),
                          getState(ext->getOperand(1)), ext->getOperand(1));
          AbstractVal res = transferAddSub(op, prod, getState(ext->getOperand(2)));
          return updateState(ext.getResult(), res);
        }
      }
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      return updateState(ext.getResult(), unk);
    }

    // 18. arith.maximumf / maxnumf / minimumf / minnumf (ReLU & online row_max)
    if (isa<arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp,
            arith::MinNumFOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      AbstractVal l = getState(lhs), r = getState(rhs);
      bool isMax = isa<arith::MaximumFOp, arith::MaxNumFOp>(op);
      AbstractVal res;
      if (isMax) {
        if (l.state == DeadState::DeadZero && l.mask.isValid() &&
            !l.mask.isWildcardZero &&
            (r.isWildcardZero() || r.isNonPosConst ||
             (r.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadZero;
          res.mask = l.mask;
          return updateState(op->getResult(0), res);
        }
        if (r.state == DeadState::DeadZero && r.mask.isValid() &&
            !r.mask.isWildcardZero &&
            (l.isWildcardZero() || l.isNonPosConst ||
             (l.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadZero;
          res.mask = r.mask;
          return updateState(op->getResult(0), res);
        }
      } else {
        if (l.state == DeadState::DeadZero && l.mask.isValid() &&
            !l.mask.isWildcardZero &&
            (r.isWildcardZero() ||
             (r.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadZero;
          res.mask = l.mask;
          return updateState(op->getResult(0), res);
        }
        if (r.state == DeadState::DeadZero && r.mask.isValid() &&
            !r.mask.isWildcardZero &&
            (l.isWildcardZero() ||
             (l.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadZero;
          res.mask = r.mask;
          return updateState(op->getResult(0), res);
        }
      }
      res = latticeJoin(l, r);
      res.preimage = AbsorbingPreimage::None;
      return updateState(op->getResult(0), res);
    }

    // 19. arith.select
    if (auto selOp = dyn_cast<arith::SelectOp>(op)) {
      Value cond = selOp.getCondition();
      Value tv = selOp.getTrueValue();
      Value fv = selOp.getFalseValue();
      // Check if this select itself resets dead rows to exact +0.0!
      RowMaskDesc condMu = extractRowMask(cond);
      if (condMu.isValid() && isExactPositiveZero(fv)) {
        AbstractVal res;
        res.state = DeadState::DeadZero;
        res.mask = condMu;
        return updateState(selOp.getResult(), res);
      }
      // Check inverted row mask: select(xori(row_valid, true), 0.0, x)
      if (auto xori = cond.getDefiningOp<arith::XOrIOp>()) {
        RowMaskDesc invMu = extractRowMask(xori.getLhs());
        if (!invMu.isValid())
          invMu = extractRowMask(xori.getRhs());
        if (invMu.isValid() && isExactPositiveZero(tv)) {
          AbstractVal res;
          res.state = DeadState::DeadZero;
          res.mask = invMu;
          return updateState(selOp.getResult(), res);
        }
      }
      // Column/causal mask select (e.g. select(causal_mask, s, -inf)):
      // preserves row mask metadata from the masked operand!
      AbstractVal stT = getState(tv);
      AbstractVal stF = getState(fv);
      if (stT.mask.isValid() && !stT.mask.isWildcardZero &&
          (isExactPositiveZero(fv) || isNegInfConst(fv))) {
        AbstractVal res = stT;
        res.preimage = AbsorbingPreimage::None;
        if (isNegInfConst(fv) && res.state == DeadState::DeadZero) {
          res.state = DeadState::DeadResurrected;
          res.originOp = op;
        }
        return updateState(selOp.getResult(), res);
      }
      if (stF.mask.isValid() && !stF.mask.isWildcardZero &&
          (isExactPositiveZero(tv) || isNegInfConst(tv))) {
        AbstractVal res = stF;
        res.preimage = AbsorbingPreimage::None;
        if (isNegInfConst(tv) && res.state == DeadState::DeadZero) {
          res.state = DeadState::DeadResurrected;
          res.originOp = op;
        }
        return updateState(selOp.getResult(), res);
      }
      AbstractVal j = latticeJoin(stT, stF);
      j.preimage = AbsorbingPreimage::None;
      return updateState(selOp.getResult(), j);
    }

    // 20. tt.reduce
    if (auto redOp = dyn_cast<ReduceOp>(op)) {
      bool changed = false;
      if (redOp.getAxis() == 0) {
        // M-axis reduction mixes live and dead rows!
        AbstractVal unk;
        unk.state = DeadState::Unknown;
        for (Value r : redOp.getResults())
          changed |= updateState(r, unk);
        return changed;
      }
      if (redOp.getAxis() == 1) {
        // Row-local N-axis reduction (e.g. row_max, row_sum).
        Operation *comb = redOp.getSingleCombiner();
        bool zeroPreserving =
            comb && isa<arith::AddFOp, arith::MaximumFOp, arith::MaxNumFOp,
                        arith::MinimumFOp, arith::MinNumFOp>(comb);
        for (auto [src, res] : llvm::zip(redOp.getSrcs(), redOp.getResults())) {
          AbstractVal st = getState(src);
          st.preimage = AbsorbingPreimage::None;
          if (!zeroPreserving && st.state == DeadState::DeadZero &&
              !st.mask.isWildcardZero) {
            st.state = DeadState::DeadResurrected;
            st.originOp = op;
            st.hasZeroDestroyingOp = true;
          }
          changed |= updateState(res, st);
        }
        return changed;
      }
      AbstractVal unk;
      unk.state = DeadState::Unknown;
      for (Value r : redOp.getResults())
        changed |= updateState(r, unk);
      return changed;
    }

    // Default: conservative Unknown
    bool changed = false;
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    for (Value r : op->getResults())
      changed |= updateState(r, unk);
    return changed;
  }

  bool evalBlock(Block &block, bool recordDots) {
    bool changed = false;
    for (Operation &op : block) {
      if (isa<scf::YieldOp, ReturnOp>(op))
        continue;
      changed |= evalOp(&op, recordDots);
    }
    return changed;
  }
};

//===----------------------------------------------------------------------===//
// Backward Dead-Row Liveness (Bitwise Correctness Gate)
//===----------------------------------------------------------------------===//

struct SafetyVerdict {
  bool discarded = false;
  std::string reason;
};

static SafetyVerdict checkDeadRowsDiscarded(Value rootVal,
                                            const RowMaskDesc &mu) {
  if (!mu.isValid() || mu.isWildcardZero)
    return {false, "invalid_row_mask"};

  DenseSet<Value> visited;
  SmallVector<Value, 16> worklist;
  visited.insert(rootVal);
  worklist.push_back(rootVal);
  bool reachedMaskedExit = false;

  auto enqueue = [&](Value v) {
    if (v && visited.insert(v).second)
      worklist.push_back(v);
  };

  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      unsigned opIdx = use.getOperandNumber();

      // 1. tt.store
      if (auto storeOp = dyn_cast<StoreOp>(user)) {
        if (opIdx != 1)
          return {false, "used_as_store_ptr_or_mask"};
        if (!storeOp.getMask())
          return {false, "unmasked_store"};
        RowMaskDesc storeMu = extractRowMask(storeOp.getMask());
        if (!storeMu.isValid() || !maskImplies(storeMu, mu))
          return {false, "store_mask_does_not_imply_row_mask"};
        reachedMaskedExit = true;
        continue;
      }

      // 2. tt.descriptor_store (TMA)
      if (auto descStore = dyn_cast<DescriptorStoreOp>(user)) {
        if (opIdx != 1)
          return {false, "descriptor_store_non_src_use"};
        auto srcTy = dyn_cast<RankedTensorType>(descStore.getSrc().getType());
        bool isZeroPad = true;
        RowMaskDesc storeMu = extractTMARowMask(
            descStore.getDesc(), descStore.getIndices(), srcTy, isZeroPad);
        if (!storeMu.isValid() || !maskImplies(storeMu, mu))
          return {false, "descriptor_store_mask_mismatch"};
        reachedMaskedExit = true;
        continue;
      }

      // 3. Atomics
      if (auto atomRmw = dyn_cast<AtomicRMWOp>(user)) {
        if (opIdx == 1 && atomRmw.getMask()) {
          RowMaskDesc amu = extractRowMask(atomRmw.getMask());
          if (amu.isValid() && maskImplies(amu, mu)) {
            reachedMaskedExit = true;
            for (Value r : user->getResults())
              enqueue(r);
            continue;
          }
        }
        return {false, "unmasked_atomic_rmw"};
      }
      if (auto atomStore = dyn_cast<AtomicStoreOp>(user)) {
        if (opIdx == 1 && atomStore.getMask()) {
          RowMaskDesc amu = extractRowMask(atomStore.getMask());
          if (amu.isValid() && maskImplies(amu, mu)) {
            reachedMaskedExit = true;
            continue;
          }
        }
        return {false, "unmasked_atomic_store"};
      }
      if (isa<AtomicCASOp, DescriptorReduceOp, DescriptorScatterOp>(user))
        return {false, "unmasked_atomic_or_scatter"};

      // 4. Opaque calls, inline asm, returns, prints, asserts
      if (isa<CallOp, func::CallOp>(user))
        return {false, "opaque_call"};
      if (isa<ElementwiseInlineAsmOp>(user))
        return {false, "inline_asm"};
      if (isa<ReturnOp, func::ReturnOp>(user))
        return {false, "escapes_via_return"};
      if (isa<PrintOp, AssertOp>(user))
        return {false, "escapes_via_print_or_assert"};

      // 5. Cross-row mixing checks
      if (auto redOp = dyn_cast<ReduceOp>(user)) {
        if (redOp.getAxis() == 0)
          return {false, "m_axis_reduce"};
        if (redOp.getAxis() == 1) {
          for (Value r : redOp.getResults())
            enqueue(r);
          continue;
        }
        return {false, "unsupported_reduce_axis"};
      }
      if (auto scanOp = dyn_cast<ScanOp>(user)) {
        if (scanOp.getAxis() == 0)
          return {false, "m_axis_scan"};
        if (scanOp.getAxis() == 1) {
          for (Value r : scanOp.getResults())
            enqueue(r);
          continue;
        }
        return {false, "unsupported_scan_axis"};
      }
      if (auto resOp = dyn_cast<ReshapeOp>(user)) {
        auto srcTy = dyn_cast<RankedTensorType>(resOp.getSrc().getType());
        auto dstTy = dyn_cast<RankedTensorType>(resOp.getType());
        if (srcTy && dstTy && srcTy.getShape()[0] == dstTy.getShape()[0] &&
            ((srcTy.getRank() == 1 && dstTy.getRank() == 2 &&
              dstTy.getShape()[1] == 1) ||
             (srcTy.getRank() == 2 && srcTy.getShape()[1] == 1 &&
              dstTy.getRank() == 1))) {
          enqueue(resOp.getResult());
          continue;
        }
        return {false, "cross_row_reshape"};
      }
      if (isa<TransOp, GatherOp, HistogramOp, JoinOp, SplitOp>(user))
        return {false, "cross_row_layout_op"};

      // 6. Downstream tt.dot / tt.dot_scaled
      if (auto dotOp = dyn_cast<DotOp>(user)) {
        if (opIdx == 1)
          return {false, "dot_contraction_k_use"};
        enqueue(dotOp.getResult());
        continue;
      }
      if (auto dotScaled = dyn_cast<DotScaledOp>(user)) {
        if (opIdx == 1 || opIdx == 4)
          return {false, "dot_scaled_contraction_k_use"};
        enqueue(dotScaled.getResult());
        continue;
      }

      // 7. Control flow yields
      if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
        Operation *parent = yieldOp->getParentOp();
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          enqueue(forOp.getRegionIterArg(opIdx));
          enqueue(forOp.getResult(opIdx));
          continue;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          enqueue(ifOp.getResult(opIdx));
          continue;
        }
        return {false, "unsupported_yield_parent"};
      }

      // 8. Row-preserving shape ops
      if (auto exp = dyn_cast<ExpandDimsOp>(user)) {
        if (exp.getAxis() == 1) {
          enqueue(exp.getResult());
          continue;
        }
        return {false, "expand_dims_axis_0"};
      }
      if (auto bcast = dyn_cast<BroadcastOp>(user)) {
        auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
        auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
        if (srcTy && dstTy && srcTy.getRank() == 2 && dstTy.getRank() == 2 &&
            srcTy.getShape()[0] == dstTy.getShape()[0] &&
            srcTy.getShape()[1] == 1) {
          enqueue(bcast.getResult());
          continue;
        }
        return {false, "cross_row_broadcast"};
      }

      // 9. Pure elementwise arithmetic / math / extern_elementwise
      if (auto extElem = dyn_cast<ExternElementwiseOp>(user)) {
        if (!extElem.getPure())
          return {false, "impure_extern_elementwise"};
        enqueue(extElem.getResult());
        continue;
      }
      if (user->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(user)) {
        for (Value r : user->getResults())
          enqueue(r);
        continue;
      }

      // Conservative fallback: reject any unrecognized user.
      return {false,
              std::string("unknown_user:") + user->getName().getStringRef().str()};
    }
  }

  if (!reachedMaskedExit)
    return {false, "no_masked_store_exit"};
  return {true, "ok"};
}

//===----------------------------------------------------------------------===//
// LICM & Mask Materialization Utilities
//===----------------------------------------------------------------------===//

// Returns true if every SSA value referenced by `mu` is defined outside `loop`.
static bool isMaskInvariantInLoop(const RowMaskDesc &mu,
                                  LoopLikeOpInterface loop) {
  if (mu.isTMA()) {
    if (mu.tmaShapeM && !loop.isDefinedOutsideOfLoop(mu.tmaShapeM))
      return false;
    if (mu.tmaOffsM && !loop.isDefinedOutsideOfLoop(mu.tmaOffsM))
      return false;
    return true;
  }
  for (Value c : mu.rowConjuncts) {
    if (!loop.isDefinedOutsideOfLoop(c))
      return false;
  }
  return true;
}

// Finds the outermost enclosing loop in which `mu` is loop-invariant.
// Inserting immediately before that loop performs LICM automatically.
static Operation *findHoistPointForMask(Operation *anchor,
                                        const RowMaskDesc &mu) {
  Operation *hoistBefore = anchor;
  Operation *cur = anchor->getParentOp();
  while (cur) {
    if (auto loop = dyn_cast<LoopLikeOpInterface>(cur)) {
      if (isMaskInvariantInLoop(mu, loop)) {
        hoistBefore = cur;
        cur = cur->getParentOp();
        continue;
      }
      break;
    }
    if (isa<FuncOp>(cur))
      break;
    cur = cur->getParentOp();
  }
  return hoistBefore;
}

// Materializes a 1D `tensor<Mxi1>` row-valid predicate at `b`'s current point.
static Value materializeRowMask1D(OpBuilder &b, Location loc,
                                  const RowMaskDesc &mu) {
  if (mu.isTMA()) {
    auto i32Ty = b.getI32Type();
    auto idx1DTy = RankedTensorType::get({mu.tileM}, i32Ty);
    Value offs = MakeRangeOp::create(b, loc, idx1DTy, 0,
                                     static_cast<int32_t>(mu.tileM));
    if (mu.tmaOffsM) {
      auto c0 = getSplatIntConstant(mu.tmaOffsM);
      if (!c0 || !c0->isZero()) {
        Value baseSplat = SplatOp::create(b, loc, idx1DTy, mu.tmaOffsM);
        offs = arith::AddIOp::create(b, loc, offs, baseSplat);
      }
    }
    Value boundSplat = SplatOp::create(b, loc, idx1DTy, mu.tmaShapeM);
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, offs,
                                 boundSplat);
  }

  Value combined;
  for (Value c : mu.rowConjuncts) {
    Value c1d = c;
    auto rtt = cast<RankedTensorType>(c.getType());
    if (rtt.getRank() == 2) {
      if (auto exp = c.getDefiningOp<ExpandDimsOp>();
          exp && exp.getAxis() == 1) {
        c1d = exp.getSrc();
      } else {
        auto ty1d = RankedTensorType::get({rtt.getShape()[0]},
                                          rtt.getElementType());
        c1d = ReshapeOp::create(b, loc, ty1d, c);
      }
    }
    combined =
        combined ? Value(arith::AndIOp::create(b, loc, combined, c1d)) : c1d;
  }
  return combined;
}

// Materializes a 2D `tensor<MxKxi1>` row-valid mask from `mu`.
static Value materializeRowMask2D(OpBuilder &b, Location loc,
                                  const RowMaskDesc &mu,
                                  RankedTensorType target2DTy) {
  Value mask1d = materializeRowMask1D(b, loc, mu);
  auto i1Ty = b.getI1Type();
  auto mx1Ty = RankedTensorType::get({target2DTy.getShape()[0], 1}, i1Ty);
  auto mxkTy = RankedTensorType::get(target2DTy.getShape(), i1Ty);
  Value exp = ExpandDimsOp::create(b, loc, mx1Ty, mask1d, 1);
  return BroadcastOp::create(b, loc, mxkTy, exp);
}

//===----------------------------------------------------------------------===//
// Tier 1 / Tier 2 / Tier 3 Rewrite Implementations
//===----------------------------------------------------------------------===//

// Tier 1: Patch masked `tt.load` ops lacking `other = +0.0` in-place.
static bool tryTier1SourceRepair(const AbstractVal &stA,
                                 const RowMaskDesc &mu) {
  if (stA.dirtyLoads.empty())
    return false;
  // Verify every dirty load is a masked tt.load whose own dead rows are safe.
  SmallVector<LoadOp, 4> loadsToPatch;
  for (Operation *op : stA.dirtyLoads) {
    auto loadOp = dyn_cast<LoadOp>(op);
    if (!loadOp || !loadOp.getMask())
      return false;
    RowMaskDesc loadMu = extractRowMask(loadOp.getMask());
    if (!loadMu.isValid() || !masksEquivalent(loadMu, mu))
      return false;
    if (!checkDeadRowsDiscarded(loadOp.getResult(), mu).discarded)
      return false;
    loadsToPatch.push_back(loadOp);
  }

  for (LoadOp loadOp : loadsToPatch) {
    IRRewriter rewriter(loadOp);
    Location loc = loadOp.getLoc();
    Value zero = createZeroConstant(rewriter, loc, loadOp.getType());
    auto newLoad = LoadOp::create(rewriter, loc, loadOp.getPtr(),
                                  loadOp.getMask(), zero,
                                  loadOp.getIsVolatile());
    if (auto cp = loadOp.getCachePolicyAttr())
      newLoad.setCachePolicyAttr(cp);
    rewriter.replaceOp(loadOp, newLoad.getResult());
  }
  return true;
}

// Helper: replace a 1D (or Mx1) bias/max value `orig1d` with
// `select(row_oob, infConst, orig1d)` and wrap it in broadcast to `bcastTy`.
// Hoists `row_oob` and `infConst` outside enclosing loop(s) via LICM!
static Value buildCleanRowBroadcast(OpBuilder &b, Location loc,
                                    Operation *useAnchor, Value origRowVal,
                                    RankedTensorType bcastTy,
                                    const RowMaskDesc &mu, bool usePosInf) {
  auto origTy = cast<RankedTensorType>(origRowVal.getType());
  auto fltTy = cast<FloatType>(origTy.getElementType());
  if (!supportsInfinity(fltTy))
    return Value();

  // Hoist row_oob (and +inf/-inf constant) out of enclosing invariant loops!
  Operation *hoistPt = findHoistPointForMask(useAnchor, mu);
  OpBuilder hoistB(hoistPt);
  Value mask1d = materializeRowMask1D(hoistB, loc, mu);
  auto mask1dTy = cast<RankedTensorType>(mask1d.getType());
  Value true1d = createTrueConstant(hoistB, loc, mask1dTy);
  Value rowOob1d = arith::XOrIOp::create(hoistB, loc, mask1d, true1d);

  Value condVal = rowOob1d;
  if (origTy.getRank() == 2 && origTy.getShape()[1] == 1) {
    auto mx1BoolTy = RankedTensorType::get({origTy.getShape()[0], 1},
                                           b.getI1Type());
    condVal = ExpandDimsOp::create(hoistB, loc, mx1BoolTy, rowOob1d, 1);
  }
  Value infConst = createSplatConstant(hoistB, loc, origTy, 0.0,
                                       /*isInf=*/true, /*isNeg=*/!usePosInf);

  // Place 1D select right after origRowVal (or right before useAnchor) so
  // origRowVal remains completely untouched for scf.yield / rescale / lse!
  OpBuilder selB(useAnchor);
  Value cleanRow =
      arith::SelectOp::create(selB, loc, condVal, infConst, origRowVal);

  Value mx1Val = cleanRow;
  if (origTy.getRank() == 1) {
    auto mx1Ty = RankedTensorType::get({origTy.getShape()[0], 1}, fltTy);
    mx1Val = ExpandDimsOp::create(selB, loc, mx1Ty, cleanRow, 1);
  }
  return BroadcastOp::create(selB, loc, bcastTy, mx1Val);
}

// Erase dead broadcast -> expand_dims chain left behind after replacing an
// operand in Tier 2.
static void eraseDeadRowBroadcast(Value oldBcastVal) {
  if (!oldBcastVal || !oldBcastVal.use_empty())
    return;
  if (auto bcast = oldBcastVal.getDefiningOp<BroadcastOp>()) {
    Value src = bcast.getSrc();
    bcast.erase();
    if (src && src.use_empty()) {
      if (auto exp = src.getDefiningOp<ExpandDimsOp>())
        exp.erase();
    }
  }
}

// Try affine 1D bias/max rewrite on `exprVal` feeding an absorbing op where
// f(-inf) = +0.0. Returns true if an in-place affine 1D rewrite was performed.
static bool tryRewriteAffine1DPreimage(Value exprVal, Operation *consumerOp,
                                       unsigned consumerIdx,
                                       const RowMaskDesc &mu,
                                       const PaddingLifetimeAnalysis &analysis,
                                       std::string &rewriteLocOut) {
  Value inner = exprVal;
  // Unwrap optional outer `* positive_scale` (e.g., (S - m) * sm_scale_log2)
  if (auto mul = inner.getDefiningOp<arith::MulFOp>()) {
    if (isSplatFloatPositiveFinite(mul.getRhs()) &&
        mul.getLhs().hasOneUse()) {
      inner = mul.getLhs();
    } else if (isSplatFloatPositiveFinite(mul.getLhs()) &&
               mul.getRhs().hasOneUse()) {
      inner = mul.getRhs();
    }
  }

  // Case 1: `S - bcast(m_1d)` -> replace m_1d with `select(row_oob, +inf, m_1d)`
  if (auto sub = inner.getDefiningOp<arith::SubFOp>()) {
    Value oldRhs = sub.getRhs();
    if (Value mRow = extractRowBroadcastSource(oldRhs)) {
      // Ensure S is not DeadDirty (so S - (+inf) is guaranteed -inf, not NaN).
      if (analysis.getState(sub.getLhs()).state == DeadState::DeadDirty)
        return false;
      auto bcastTy = cast<RankedTensorType>(oldRhs.getType());
      OpBuilder b(sub);
      Value cleanBcast = buildCleanRowBroadcast(
          b, sub.getLoc(), sub.getOperation(), mRow, bcastTy, mu,
          /*usePosInf=*/true);
      if (!cleanBcast)
        return false;
      sub.getRhsMutable().assign(cleanBcast);
      eraseDeadRowBroadcast(oldRhs);
      rewriteLocOut = "1d_sub_pos_inf@" + locToString(sub.getLoc());
      return true;
    }
  }

  // Case 2: `math.fma(S, scale, bcast(bias_1d))` -> `select(row_oob, -inf, bias_1d)`
  if (auto fma = inner.getDefiningOp<math::FmaOp>()) {
    Value oldC = fma.getC();
    if (Value biasRow = extractRowBroadcastSource(oldC)) {
      if (analysis.getState(fma.getA()).state == DeadState::DeadDirty)
        return false;
      auto bcastTy = cast<RankedTensorType>(oldC.getType());
      OpBuilder b(fma);
      Value cleanBcast = buildCleanRowBroadcast(
          b, fma.getLoc(), fma.getOperation(), biasRow, bcastTy, mu,
          /*usePosInf=*/false);
      if (!cleanBcast)
        return false;
      fma.getCMutable().assign(cleanBcast);
      eraseDeadRowBroadcast(oldC);
      rewriteLocOut = "1d_fma_neg_inf@" + locToString(fma.getLoc());
      return true;
    }
  }

  // Case 3: `arith.addf(S_scaled, bcast(bias_1d))` -> `select(row_oob, -inf, bias_1d)`
  if (auto add = inner.getDefiningOp<arith::AddFOp>()) {
    for (unsigned idx : {1u, 0u}) {
      Value candBias = add->getOperand(idx);
      Value other = add->getOperand(1u - idx);
      if (Value biasRow = extractRowBroadcastSource(candBias)) {
        if (analysis.getState(other).state == DeadState::DeadDirty)
          return false;
        auto bcastTy = cast<RankedTensorType>(candBias.getType());
        OpBuilder b(add);
        Value cleanBcast = buildCleanRowBroadcast(
            b, add.getLoc(), add.getOperation(), biasRow, bcastTy, mu,
            /*usePosInf=*/false);
        if (!cleanBcast)
          return false;
        add->setOperand(idx, cleanBcast);
        eraseDeadRowBroadcast(candBias);
        rewriteLocOut = "1d_add_neg_inf@" + locToString(add.getLoc());
        return true;
      }
    }
  }

  (void)consumerOp;
  (void)consumerIdx;
  return false;
}

// Tier 2: 1D Absorbing-Preimage Hoist + LICM (`exp2`, `exp`, `sigmoid`, `softplus`).
static bool tryTier2AbsorbingPreimageHoist(
    Operation *dotOp, Value dotA, const RowMaskDesc &mu,
    const PaddingLifetimeAnalysis &analysis, std::string &rewriteLocOut) {
  Value base = stripCasts(dotA);
  std::optional<AbsorbingMatch> match;

  if (auto *def = base.getDefiningOp()) {
    if (isExpOrExp2Op(def)) {
      match = AbsorbingMatch{AbsorbingMatch::Exp2OrExp, def, def, 0,
                             def->getOperand(0)};
    }
  }
  if (!match)
    match = matchSigmoid(base);
  if (!match)
    match = matchSoftplus(base);
  if (!match)
    return false;

  // Safety check: modifying the absorbing op's input in-place changes dead rows
  // of `rootOp->getResult(0)`. Ensure ALL transitive users of `rootOp` discard
  // dead rows!
  if (!checkDeadRowsDiscarded(match->rootOp->getResult(0), mu).discarded)
    return false;

  // Ensure argX is float type supporting +/-inf and not DeadDirty.
  auto argTy = dyn_cast<RankedTensorType>(match->argX.getType());
  if (!argTy || argTy.getRank() != 2)
    return false;
  auto fltTy = dyn_cast<FloatType>(argTy.getElementType());
  if (!fltTy || !supportsInfinity(fltTy))
    return false;
  if (analysis.getState(match->argX).state == DeadState::DeadDirty)
    return false;

  // Pattern 2a: Reuse existing 1D affine bias/max (S - bcast(m), fma(S, c, bcast(b)), S + bcast(b)).
  if (tryRewriteAffine1DPreimage(match->argX, match->consumerOp,
                                 match->consumerIdx, mu, analysis,
                                 rewriteLocOut))
    return true;

  // Pattern 2b: No existing 1D affine bias -> hoist 1D `select(row_oob, -inf, 0.0)`
  // and its broadcast OUTSIDE the enclosing loop (LICM), and add to `argX` right
  // before `consumerOp`!
  Location loc = match->consumerOp->getLoc();
  Operation *hoistPt = findHoistPointForMask(match->consumerOp, mu);
  OpBuilder hoistB(hoistPt);

  Value mask1d = materializeRowMask1D(hoistB, loc, mu);
  auto mask1dTy = cast<RankedTensorType>(mask1d.getType());
  Value true1d = createTrueConstant(hoistB, loc, mask1dTy);
  Value rowOob1d = arith::XOrIOp::create(hoistB, loc, mask1d, true1d);

  auto ty1d = RankedTensorType::get({argTy.getShape()[0]}, fltTy);
  Value negInf1d = createSplatConstant(hoistB, loc, ty1d, 0.0,
                                       /*isInf=*/true, /*isNeg=*/true);
  Value zero1d = createZeroConstant(hoistB, loc, ty1d);
  Value bias1d =
      arith::SelectOp::create(hoistB, loc, rowOob1d, negInf1d, zero1d);
  auto mx1Ty = RankedTensorType::get({argTy.getShape()[0], 1}, fltTy);
  Value biasMx1 = ExpandDimsOp::create(hoistB, loc, mx1Ty, bias1d, 1);
  Value bias2d = BroadcastOp::create(hoistB, loc, argTy, biasMx1);

  OpBuilder insB(match->consumerOp);
  Value argClean = arith::AddFOp::create(insB, loc, match->argX, bias2d);
  match->consumerOp->setOperand(match->consumerIdx, argClean);

  const char *kindStr =
      (match->kind == AbsorbingMatch::Sigmoid)
          ? "hoisted_1d_sigmoid_neg_inf@"
          : ((match->kind == AbsorbingMatch::Softplus)
                 ? "hoisted_1d_softplus_neg_inf@"
                 : "hoisted_1d_exp_neg_inf@");
  rewriteLocOut = std::string(kindStr) + locToString(loc);
  (void)dotOp;
  return true;
}

// Pick the narrowest dominating edge along pure cast chain feeding `dotA`.
static Value pickNarrowestCutEdge(Value dotA, const RowMaskDesc &mu) {
  Value best = dotA;
  unsigned bestBits = getElementBitWidth(dotA);
  Value cur = dotA;
  while (Operation *def = cur.getDefiningOp()) {
    if (isa<arith::TruncFOp, arith::ExtFOp, FpToFpOp, AnnotateOp>(def)) {
      Value src = def->getOperand(0);
      unsigned srcBits = getElementBitWidth(src);
      if (srcBits < bestBits &&
          checkDeadRowsDiscarded(src, mu).discarded) {
        best = src;
        bestBits = srcBits;
      }
      cur = src;
      continue;
    }
    break;
  }
  return best;
}

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct PaddingLifetimeLazyResetPass
    : public impl::TritonPaddingLifetimeLazyResetBase<
          PaddingLifetimeLazyResetPass> {
  using impl::TritonPaddingLifetimeLazyResetBase<
      PaddingLifetimeLazyResetPass>::TritonPaddingLifetimeLazyResetBase;

  void emitDiagnosticJSON(FuncOp funcOp, Operation *dotOp, int64_t tileM,
                          int64_t tileN, int64_t tileK,
                          const RowMaskDesc &mask, DeadState taintState,
                          llvm::StringRef safetyVerdict,
                          llvm::StringRef safetyReason,
                          llvm::StringRef chosenTier,
                          llvm::StringRef rewriteLoc) {
    if (!dumpDiag)
      return;
    llvm::json::OStream J(llvm::errs());
    J.object([&] {
      J.attribute("kernel", funcOp.getName().str());
      J.attribute("tile_m", tileM);
      J.attribute("tile_n", tileN);
      J.attribute("tile_k", tileK);
      J.attribute("mask", maskToString(mask));
      J.attribute("taint_state", stateToString(taintState).str());
      J.attribute("safety_verdict", safetyVerdict.str());
      J.attribute("safety_reason", safetyReason.str());
      J.attribute("mode", mode.getValue());
      J.attribute("chosen_tier", chosenTier.str());
      J.attribute("rewrite_loc", rewriteLoc.str());
    });
    llvm::errs() << "\n";
  }

  void processFunc(FuncOp funcOp) {
    if (mode == "off" && !dumpDiag)
      return;

    PaddingLifetimeAnalysis analysis;
    analysis.run(funcOp);

    if (analysis.dotSinks.empty())
      return;

    DominanceInfo domInfo(funcOp);

    // Cache for Tier 3 shared min-cut deduplication:
    // maps (cutEdgeValue, canonicalMaskString) -> cleanValue (dominating sibling dots).
    SmallVector<std::tuple<Value, RowMaskDesc, Value>, 8> tier3Cache;
    auto findCachedReset = [&](Value edge, const RowMaskDesc &mu,
                               Operation *dotOp) -> Value {
      for (auto &[cachedEdge, cachedMu, cachedClean] : tier3Cache) {
        if (cachedEdge == edge && masksEquivalent(cachedMu, mu) &&
            domInfo.properlyDominates(cachedClean, dotOp))
          return cachedClean;
      }
      return Value();
    };

    // Snapshot dot sinks (IR mutations won't erase dotOps).
    SmallVector<Operation *, 8> sinks(analysis.dotSinks.begin(),
                                      analysis.dotSinks.end());

    for (Operation *dotOp : sinks) {
      Value dotA, dotB, dotRes;
      if (auto d = dyn_cast<DotOp>(dotOp)) {
        dotA = d.getA();
        dotB = d.getB();
        dotRes = d.getResult();
      } else if (auto ds = dyn_cast<DotScaledOp>(dotOp)) {
        dotA = ds.getA();
        dotB = ds.getB();
        dotRes = ds.getResult();
      } else {
        continue;
      }

      auto aTy = dyn_cast<RankedTensorType>(dotA.getType());
      auto bTy = dyn_cast<RankedTensorType>(dotB.getType());
      auto dTy = dyn_cast<RankedTensorType>(dotRes.getType());
      if (!aTy || !bTy || !dTy || aTy.getRank() != 2 || bTy.getRank() != 2)
        continue;

      int64_t tileM = aTy.getShape()[0];
      int64_t tileK = aTy.getShape()[1];
      int64_t tileN = dTy.getShape()[1];

      AbstractVal stA = analysis.getState(dotA);

      // 1. Cost Gate: M >= minTileM
      if (tileM < minTileM) {
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "SKIPPED", "small_tile_m",
                           "none_small_tile", locToString(dotOp->getLoc()));
        continue;
      }

      // 2. Taint Gate: only rewrite DEAD_RESURRECTED or DEAD_DIRTY with valid row mask
      if ((stA.state != DeadState::DeadResurrected &&
           stA.state != DeadState::DeadDirty) ||
          !stA.mask.isValid() || stA.mask.isWildcardZero) {
        llvm::StringRef tier =
            (stA.state == DeadState::DeadZero) ? "none_clean" : "none_unknown";
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "SKIPPED", "not_tainted", tier,
                           locToString(dotOp->getLoc()));
        continue;
      }

      // 3. Bitwise Safety Gate (Backward Dead-Row Liveness)
      SafetyVerdict safety = checkDeadRowsDiscarded(dotRes, stA.mask);
      if (!safety.discarded) {
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "UNSAFE", safety.reason, "none_unsafe",
                           locToString(dotOp->getLoc()));
        continue;
      }

      // 4. Mode = off (audit-only if dumpDiag is on)
      if (mode == "off") {
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "DISCARDED", "ok", "none_mode_off",
                           locToString(dotOp->getLoc()));
        continue;
      }

      // 5. Mode = eager_2d (ablation baseline: skip Tier 1 & Tier 2, no LICM hoist,
      //    insert 2D arith.select directly before tt.dot inside the loop)
      if (mode == "eager_2d") {
        OpBuilder b(dotOp);
        Location loc = dotOp->getLoc();
        Value mask2d = materializeRowMask2D(b, loc, stA.mask, aTy);
        Value zero2d = createZeroConstant(b, loc, aTy);
        Value cleanA = arith::SelectOp::create(b, loc, mask2d, dotA, zero2d);
        dotOp->setOperand(0, cleanA);
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "DISCARDED", "ok", "eager_2d",
                           "in_loop_2d_select@" + locToString(loc));
        continue;
      }

      // 6. Mode = lazy: strict 3-tier cost-ordered placement (Tier 1 -> 2 -> 3)
      bool repairedSource = false;
      if (stA.state == DeadState::DeadDirty && !stA.dirtyLoads.empty()) {
        if (tryTier1SourceRepair(stA, stA.mask)) {
          repairedSource = true;
          // Refresh dotA because Tier 1 may have replaced its defining LoadOp!
          dotA = dotOp->getOperand(0);
          // Re-run analysis to check if Tier 1 completely cleaned this sink.
          analysis.run(funcOp);
          stA = analysis.getState(dotA);
          if (stA.state == DeadState::DeadZero) {
            emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                               DeadState::DeadDirty, "DISCARDED", "ok",
                               "tier1_source_repair",
                               "load_other_zero@" + locToString(dotOp->getLoc()));
            continue;
          }
        }
      }

      // Tier 2: 1D Absorbing-Preimage Hoist + LICM
      std::string tier2Loc;
      if (tryTier2AbsorbingPreimageHoist(dotOp, dotA, stA.mask, analysis,
                                         tier2Loc)) {
        analysis.run(funcOp);
        llvm::StringRef tierLabel =
            repairedSource ? "tier1+tier2_absorbing_preimage_hoist"
                           : "tier2_absorbing_preimage_hoist";
        emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                           stA.state, "DISCARDED", "ok", tierLabel, tier2Loc);
        continue;
      }

      // Tier 3: Lazy Pre-Sink Min-Cut Reset (with LICM hoist & sibling dedup)
      Value cutEdge = pickNarrowestCutEdge(dotA, stA.mask);
      auto cutTy = cast<RankedTensorType>(cutEdge.getType());

      Value cleanVal = findCachedReset(cutEdge, stA.mask, dotOp);
      bool reusedSharedCut = (cleanVal != nullptr);
      Location loc = dotOp->getLoc();

      if (!cleanVal) {
        // Hoist 2D zero constant and row mask out of enclosing invariant loops
        // (LICM). Create zero2d BEFORE mask2d so both dominate any insertion
        // point at or after mask2d.
        Operation *hoistPt = findHoistPointForMask(dotOp, stA.mask);
        OpBuilder hoistB(hoistPt);
        Value zero2d = createZeroConstant(hoistB, loc, cutTy);
        Value mask2d = materializeRowMask2D(hoistB, loc, stA.mask, cutTy);

        // Place select right after `cutEdge` if both `mask2d` and `zero2d`
        // dominate `cutEdge` (so sibling `tt.dot`s automatically share ONE
        // reset, and if `cutEdge` is loop-invariant the select is hoisted too).
        // Otherwise place right after `mask2d` (when `cutEdge` dominates it) or
        // directly before `dotOp`.
        OpBuilder selB(dotOp);
        if (Operation *edgeDef = cutEdge.getDefiningOp()) {
          if (domInfo.properlyDominates(mask2d, edgeDef) ||
              (mask2d.getDefiningOp() &&
               mask2d.getDefiningOp()->getBlock() == edgeDef->getBlock() &&
               mask2d.getDefiningOp()->isBeforeInBlock(edgeDef))) {
            selB.setInsertionPointAfter(edgeDef);
          } else if (Operation *maskDef = mask2d.getDefiningOp();
                     maskDef && domInfo.properlyDominates(cutEdge, maskDef) &&
                     domInfo.properlyDominates(maskDef, dotOp)) {
            selB.setInsertionPointAfter(maskDef);
          }
        }
        cleanVal = arith::SelectOp::create(selB, loc, mask2d, cutEdge, zero2d);
        tier3Cache.emplace_back(cutEdge, stA.mask, cleanVal);
      }

      if (cutEdge == dotA) {
        dotOp->setOperand(0, cleanVal);
      } else {
        // Re-apply casts from `cleanVal` back to `dotA`'s type if we cut earlier.
        SmallVector<Operation *, 4> castChain;
        Value cur = dotA;
        while (cur != cutEdge) {
          Operation *def = cur.getDefiningOp();
          castChain.push_back(def);
          cur = def->getOperand(0);
        }
        OpBuilder castB(dotOp);
        Value mapped = cleanVal;
        for (auto it = castChain.rbegin(); it != castChain.rend(); ++it) {
          Operation *origCast = *it;
          OperationState st(loc, origCast->getName());
          st.addOperands(mapped);
          st.addTypes(origCast->getResultTypes());
          st.addAttributes(origCast->getAttrs());
          mapped = castB.create(st)->getResult(0);
        }
        dotOp->setOperand(0, mapped);
      }

      llvm::StringRef tierLabel =
          repairedSource ? "tier1+tier3_lazy_mincut_select"
                         : (reusedSharedCut
                                ? "tier3_lazy_mincut_select_shared"
                                : "tier3_lazy_mincut_select");
      emitDiagnosticJSON(funcOp, dotOp, tileM, tileN, tileK, stA.mask,
                         stA.state, "DISCARDED", "ok", tierLabel,
                         "lazy_mincut@" + locToString(loc));
    }
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod.walk([&](FuncOp funcOp) { processFunc(funcOp); });
  }
};

} // namespace
} // namespace mlir::triton
