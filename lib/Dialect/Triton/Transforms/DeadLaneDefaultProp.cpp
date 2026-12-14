//===- DeadLaneDefaultProp.cpp - Dead-Lane Default-Value Propagation ------===//
//
// Backward dead-lane demand propagation from `tt.dot` / `tt.dot_scaled` A-input
// (+0.0) to existing zero-loop-overhead default sites:
//   1. `tt.load` `other` padding value (preserving `cp.async` zero-fill on 2D
//      in-loop tile loads),
//   2. pure-row `arith.select` fallback value,
//   3. pre-loop `scf.for` `iter_arg` initializer for monotone max accumulators
//      (e.g. online softmax `m_i = where(row_valid, -inf, +1e20)`).
//
// Uses forward 4-level dead-lane dataflow analysis (`DeadZero`, `DeadResurrected`,
// `DeadDirty`, `Unknown`) and backward dead-row liveness from memory exits to
// statically guarantee bitwise identity on all live rows with zero in-loop
// overhead.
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
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <optional>
#include <string>

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONDEADLANEDEFAULTPROP
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-dead-lane-default-prop"

namespace {

//===----------------------------------------------------------------------===//
// Abstract Domain: 4-Level Dead-Lane Lattice
//===----------------------------------------------------------------------===//

enum class DeadState : uint8_t {
  Bot = 0,
  DeadZero = 1,
  DeadNegInf = 2,
  DeadResurrected = 3,
  DeadDirty = 4,
  Unknown = 5,
};

static llvm::StringRef stateToString(DeadState s) {
  switch (s) {
  case DeadState::Bot:
    return "BOT";
  case DeadState::DeadZero:
    return "DEAD_ZERO";
  case DeadState::DeadNegInf:
    return "DEAD_NEG_INF";
  case DeadState::DeadResurrected:
    return "DEAD_RESURRECTED";
  case DeadState::DeadDirty:
    return "DEAD_DIRTY";
  case DeadState::Unknown:
    return "UNKNOWN";
  }
  return "UNKNOWN";
}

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
  // True specifically for splat -inf constants so max(-inf, -inf) = -inf stays
  // DeadNegInf across scf.for iter_args.
  bool isNegInfConst = false;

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

static bool assumesNoInfinity(Operation *op) {
  auto flags = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
  return flags && arith::bitEnumContainsAny(flags.getValue(),
                                            arith::FastMathFlags::ninf);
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

static bool sameElementAndRowShape(Type a, Type b) {
  if (a == b)
    return true;
  auto ta = dyn_cast<RankedTensorType>(a);
  auto tb = dyn_cast<RankedTensorType>(b);
  if (!ta || !tb || ta.getElementType() != tb.getElementType())
    return false;
  auto isRowShape = [](RankedTensorType t) {
    return t.getRank() == 1 || (t.getRank() == 2 && t.getShape()[1] == 1);
  };
  return isRowShape(ta) && isRowShape(tb) &&
         ta.getShape()[0] == tb.getShape()[0];
}

static bool exprEquals(Value a, Value b, int depth = 0) {
  if (!a || !b)
    return false;
  a = stripRowShapeWrapper(a);
  b = stripRowShapeWrapper(b);
  if (a == b)
    return true;
  if (depth > 8 || !sameElementAndRowShape(a.getType(), b.getType()))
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
  Value rhs = stripRowShapeWrapper(cmp.getRhs());
  auto rhsSplat = rhs.getDefiningOp<SplatOp>();
  if (!rhsSplat || !exprEquals(rhsSplat.getSrc(), tma.tmaShapeM))
    return false;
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
    if (auto res = v.getDefiningOp<ReshapeOp>()) {
      auto srcTy = dyn_cast<RankedTensorType>(res.getSrc().getType());
      if (srcTy && srcTy.getRank() == 2 &&
          srcTy.getShape()[0] == rtt.getShape()[0] && srcTy.getShape()[1] == 1) {
        collectRowConjuncts(res.getSrc(), out);
        return;
      }
    }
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
      if (auto exp = v.getDefiningOp<ExpandDimsOp>()) {
        if (exp.getAxis() == 1) {
          collectRowConjuncts(exp.getSrc(), out);
          return;
        }
      }
      if (auto res = v.getDefiningOp<ReshapeOp>()) {
        auto srcTy = dyn_cast<RankedTensorType>(res.getSrc().getType());
        if (srcTy && srcTy.getRank() == 1 && srcTy.getShape()[0] == dim0) {
          collectRowConjuncts(res.getSrc(), out);
          return;
        }
      }
      for (Value existing : out)
        if (exprEquals(existing, v))
          return;
      out.push_back(v);
      return;
    }
    // 2D MxN mask: only row-broadcasts (from Mx1) are row masks.
    // Column masks (broadcast from 1xN) and 2D causal masks are ignored.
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
  if (!descVal || !resultTy || resultTy.getRank() != 2 || indices.empty())
    return desc;
  auto makeDesc = descVal.getDefiningOp<MakeTensorDescOp>();
  if (!makeDesc || makeDesc.getShape().size() != indices.size() ||
      indices.size() < static_cast<size_t>(resultTy.getRank()))
    return desc;
  isZeroPad = (makeDesc.getPadding() == PaddingOption::PAD_ZERO);
  desc.tmaDescOp = makeDesc.getOperation();
  // Rank-reducing descriptor accesses drop leading unit block dimensions.
  size_t rowDim = indices.size() - resultTy.getRank();
  desc.tmaOffsM = indices[rowDim];
  desc.tmaShapeM = makeDesc.getShape()[rowDim];
  desc.tileM = resultTy.getShape()[0];
  return desc;
}

//===----------------------------------------------------------------------===//
// Nonlinearity Pattern Matchers & Diagnostics Formatting
//===----------------------------------------------------------------------===//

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

// Matches `sigmoid(x)` = `1 / (1 + exp(-x))` (or `exp2(-x * c)`), returning `x`.
static Value matchSigmoidArg(Value v) {
  Operation *op = v.getDefiningOp();
  if (!op || !isa<arith::DivFOp, PreciseDivFOp, ApproxDivFOp>(op))
    return Value();
  if (!isSplatFloatOne(op->getOperand(0)))
    return Value();
  auto add = op->getOperand(1).getDefiningOp<arith::AddFOp>();
  if (!add)
    return Value();
  Value expVal;
  if (isSplatFloatOne(add.getLhs()))
    expVal = add.getRhs();
  else if (isSplatFloatOne(add.getRhs()))
    expVal = add.getLhs();
  else
    return Value();
  Operation *expOp = expVal.getDefiningOp();
  if (!isExpOrExp2Op(expOp))
    return Value();
  Value expArg = expOp->getOperand(0);
  if (auto neg = expArg.getDefiningOp<arith::NegFOp>())
    return neg.getOperand();
  if (auto mul = expArg.getDefiningOp<arith::MulFOp>()) {
    if (isSplatFloatNegativeFinite(mul.getRhs()))
      return mul.getLhs();
    if (isSplatFloatNegativeFinite(mul.getLhs()))
      return mul.getRhs();
  }
  if (auto sub = expArg.getDefiningOp<arith::SubFOp>()) {
    if (isExactPositiveZero(sub.getLhs()))
      return sub.getRhs();
  }
  return Value();
}

// Matches `softplus(x)` = `log(1 + exp(x))` (or `log2(1 + exp2(x))`), returning `x`.
static Value matchSoftplusArg(Value v) {
  Operation *op = v.getDefiningOp();
  if (!isLogOrLog2Op(op))
    return Value();
  auto add = op->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add)
    return Value();
  Value expVal;
  if (isSplatFloatOne(add.getLhs()))
    expVal = add.getRhs();
  else if (isSplatFloatOne(add.getRhs()))
    expVal = add.getLhs();
  else
    return Value();
  Operation *expOp = expVal.getDefiningOp();
  if (!isExpOrExp2Op(expOp))
    return Value();
  return expOp->getOperand(0);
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
// Forward Dead-Lane Dataflow Analysis
//===----------------------------------------------------------------------===//

static bool abstractValEquals(const AbstractVal &a, const AbstractVal &b) {
  if (a.state != b.state || a.isNonPosConst != b.isNonPosConst ||
      a.isNegInfConst != b.isNegInfConst)
    return false;
  if (a.mask.isValid() != b.mask.isValid())
    return false;
  if (a.mask.isValid() && !masksEquivalent(a.mask, b.mask))
    return false;
  return true;
}

static AbstractVal latticeJoin(const AbstractVal &a, const AbstractVal &b) {
  if (a.state == DeadState::Bot)
    return b;
  if (b.state == DeadState::Bot)
    return a;

  if (a.isNegInfConst && b.state == DeadState::DeadNegInf && b.mask.isValid() &&
      !b.mask.isWildcardZero) {
    AbstractVal res = b;
    res.isNonPosConst = true;
    res.isNegInfConst = true;
    return res;
  }
  if (b.isNegInfConst && a.state == DeadState::DeadNegInf && a.mask.isValid() &&
      !a.mask.isWildcardZero) {
    AbstractVal res = a;
    res.isNonPosConst = true;
    res.isNegInfConst = true;
    return res;
  }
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
    unk.isNegInfConst = a.isNegInfConst && b.isNegInfConst;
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
  if ((a.state == DeadState::DeadZero && b.state == DeadState::DeadNegInf) ||
      (a.state == DeadState::DeadNegInf && b.state == DeadState::DeadZero)) {
    res.state = DeadState::DeadResurrected;
  } else {
    res.state = static_cast<DeadState>(
        std::max(static_cast<uint8_t>(a.state), static_cast<uint8_t>(b.state)));
  }
  res.mask = mask;
  res.isNonPosConst = a.isNonPosConst && b.isNonPosConst;
  res.isNegInfConst = a.isNegInfConst && b.isNegInfConst;
  return res;
}

class DeadLaneAnalysis {
public:
  DenseMap<Value, AbstractVal> stateMap;
  SmallVector<Operation *, 8> dotSinks;

  void run(FuncOp funcOp) {
    stateMap.clear();
    dotSinks.clear();
    if (funcOp.getBody().empty())
      return;
    if (funcOp.getBody().hasOneBlock()) {
      evalBlock(funcOp.getBody().front(), /*recordDots=*/true);
      return;
    }

    Block *entry = &funcOp.getBody().front();
    SmallVector<Block *, 8> rpo;
    DenseMap<Block *, unsigned> rpoIdx;
    {
      llvm::ReversePostOrderTraversal<Block *> rpot(entry);
      for (Block *b : rpot) {
        rpoIdx[b] = rpo.size();
        rpo.push_back(b);
      }
    }

    auto updateBlockArgs = [&](Block *b, int iter) -> bool {
      if (b == entry || b->getNumArguments() == 0)
        return false;
      unsigned curIdx = rpoIdx.lookup(b);
      bool changed = false;
      for (BlockArgument arg : b->getArguments()) {
        AbstractVal joined = stateMap.count(arg)
                                 ? getState(arg)
                                 : AbstractVal{DeadState::Bot};
        for (Block *pred : b->getPredecessors()) {
          if (!rpoIdx.count(pred))
            continue;
          auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
          if (!br) {
            joined = AbstractVal{DeadState::Unknown};
            break;
          }
          for (unsigned s = 0, e = br->getNumSuccessors(); s < e; ++s) {
            if (br->getSuccessor(s) != b)
              continue;
            SuccessorOperands succOps = br.getSuccessorOperands(s);
            unsigned idx = arg.getArgNumber();
            if (idx < succOps.getProducedOperandCount() || !succOps[idx]) {
              joined = AbstractVal{DeadState::Unknown};
            } else {
              Value incoming = succOps[idx];
              if (iter == 0 && rpoIdx.count(incoming.getParentBlock()) &&
                  rpoIdx.lookup(incoming.getParentBlock()) >= curIdx)
                continue;
              joined = latticeJoin(joined, getState(incoming));
            }
          }
        }
        if (joined.state == DeadState::Bot)
          joined.state = DeadState::Unknown;
        changed |= updateState(arg, joined);
      }
      return changed;
    };

    bool converged = false;
    for (int iter = 0; iter < 8; ++iter) {
      bool iterChanged = false;
      for (Block *b : rpo) {
        iterChanged |= updateBlockArgs(b, iter);
        iterChanged |= evalBlock(*b, /*recordDots=*/false);
      }
      if (!iterChanged) {
        converged = true;
        break;
      }
    }
    if (!converged) {
      for (Block *b : rpo) {
        if (b == entry)
          continue;
        for (BlockArgument arg : b->getArguments())
          updateState(arg, AbstractVal{DeadState::Unknown});
      }
      for (Block *b : rpo)
        evalBlock(*b, /*recordDots=*/false);
    }
    for (Block *b : rpo)
      evalBlock(*b, /*recordDots=*/true);
  }

  AbstractVal getState(Value v) const {
    auto it = stateMap.find(v);
    if (it != stateMap.end())
      return it->second;
    AbstractVal unk;
    unk.state = DeadState::Unknown;
    if (isNonPositiveFloatConst(v))
      unk.isNonPosConst = true;
    if (isNegInfConst(v))
      unk.isNegInfConst = true;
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
    bool lNonFinite = isKnownNonFiniteConst(lhsVal) ||
                      l.state == DeadState::DeadNegInf;
    bool rNonFinite = isKnownNonFiniteConst(rhsVal) ||
                      r.state == DeadState::DeadNegInf;
    auto isPosNormalConst = [](Value v) {
      if (auto apf = getSplatFloatConstant(v))
        return apf->isNormal() && !apf->isNegative();
      return false;
    };
    if (l.state == DeadState::DeadNegInf && l.mask.isValid() &&
        !l.mask.isWildcardZero && isPosNormalConst(rhsVal))
      return l;
    if (r.state == DeadState::DeadNegInf && r.mask.isValid() &&
        !r.mask.isWildcardZero && isPosNormalConst(lhsVal))
      return r;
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
    if ((l.isWildcardZero() && r.state != DeadState::DeadDirty &&
         !rNonFinite) ||
        (r.isWildcardZero() && l.state != DeadState::DeadDirty &&
         !lNonFinite)) {
      AbstractVal res;
      res.state = DeadState::DeadZero;
      res.mask.isWildcardZero = true;
      return res;
    }
    if (l.mask.isValid() && !l.mask.isWildcardZero && r.mask.isValid() &&
        !r.mask.isWildcardZero) {
      if (l.state == DeadState::DeadNegInf || r.state == DeadState::DeadNegInf) {
        AbstractVal res = latticeJoin(l, r);
        if (res.state != DeadState::Unknown)
          res.state = DeadState::DeadDirty;
        return res;
      }
      return latticeJoin(l, r);
    }
    if (l.mask.isValid() && !l.mask.isWildcardZero &&
        l.state != DeadState::Unknown) {
      AbstractVal res = l;
      if (res.state == DeadState::DeadNegInf)
        res.state = DeadState::DeadDirty;
      return res;
    }
    if (r.mask.isValid() && !r.mask.isWildcardZero &&
        r.state != DeadState::Unknown) {
      AbstractVal res = r;
      if (res.state == DeadState::DeadNegInf)
        res.state = DeadState::DeadDirty;
      return res;
    }
    return AbstractVal{DeadState::Unknown};
  }

  AbstractVal transferAddSub(const AbstractVal &l, const AbstractVal &r,
                             bool isSub) {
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
    // (-inf) - 0.0 = -inf, (-inf) + 0.0 = -inf, (-inf) + (-inf) = -inf;
    // (-inf) - (-inf) = NaN (DeadDirty).
    if (l.state == DeadState::DeadNegInf && l.mask.isValid() &&
        !l.mask.isWildcardZero) {
      if (r.isWildcardZero() ||
          (r.state == DeadState::DeadZero && masksEquivalent(l.mask, r.mask)))
        return l;
      if (r.state == DeadState::DeadNegInf && masksEquivalent(l.mask, r.mask)) {
        AbstractVal res;
        res.mask = l.mask;
        res.state = isSub ? DeadState::DeadDirty : DeadState::DeadNegInf;
        return res;
      }
    }
    if (!isSub && r.state == DeadState::DeadNegInf && r.mask.isValid() &&
        !r.mask.isWildcardZero) {
      if (l.isWildcardZero() ||
          (l.state == DeadState::DeadZero && masksEquivalent(l.mask, r.mask)))
        return r;
    }
    if (l.isWildcardZero() && r.mask.isValid() && !r.mask.isWildcardZero) {
      if (isSub && r.state == DeadState::DeadNegInf) {
        AbstractVal res = r;
        res.state = DeadState::DeadResurrected; // 0 - (-inf) = +inf
        return res;
      }
      return r;
    }
    if (r.isWildcardZero() && l.mask.isValid() && !l.mask.isWildcardZero)
      return l;
    if (l.mask.isValid() && !l.mask.isWildcardZero && r.mask.isValid() &&
        !r.mask.isWildcardZero && masksEquivalent(l.mask, r.mask)) {
      AbstractVal joined = latticeJoin(l, r);
      if (l.state == DeadState::DeadNegInf || r.state == DeadState::DeadNegInf)
        joined.state = DeadState::DeadDirty;
      return joined;
    }

    auto resurrectSide = [](const AbstractVal &side) -> AbstractVal {
      AbstractVal res = side;
      if (res.state == DeadState::DeadZero)
        res.state = DeadState::DeadResurrected;
      else if (res.state == DeadState::DeadNegInf)
        res.state = DeadState::DeadDirty;
      return res;
    };
    if (l.mask.isValid() && !l.mask.isWildcardZero &&
        l.state != DeadState::Unknown)
      return resurrectSide(l);
    if (r.mask.isValid() && !r.mask.isWildcardZero &&
        r.state != DeadState::Unknown)
      return resurrectSide(r);
    return AbstractVal{DeadState::Unknown};
  }

  bool evalOp(Operation *op, bool recordDots) {
    // 1. scf.for (fixpoint over iter_args)
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      bool changed = false;
      auto initArgs = forOp.getInitArgs();
      auto iterArgs = forOp.getRegionIterArgs();
      for (size_t i = 0; i < iterArgs.size(); ++i)
        changed |= updateState(iterArgs[i], getState(initArgs[i]));
      for (int iter = 0; iter < 8; ++iter) {
        bool bodyChanged = evalBlock(*forOp.getBody(), /*recordDots=*/false);
        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        bool iterArgChanged = false;
        for (size_t i = 0; i < iterArgs.size(); ++i) {
          AbstractVal joined =
              latticeJoin(getState(iterArgs[i]), getState(yieldOp.getOperand(i)));
          iterArgChanged |= updateState(iterArgs[i], joined);
        }
        changed |= bodyChanged || iterArgChanged;
        if (!bodyChanged && !iterArgChanged)
          break;
      }
      if (recordDots)
        evalBlock(*forOp.getBody(), /*recordDots=*/true);
      auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (size_t i = 0; i < forOp.getNumResults(); ++i) {
        changed |= updateState(
            forOp.getResult(i),
            latticeJoin(getState(initArgs[i]), getState(yieldOp.getOperand(i))));
      }
      return changed;
    }

    // 1b. scf.while (fixpoint over before/after block arguments)
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
      bool changed = false;
      Block &beforeBlock = whileOp.getBefore().front();
      Block &afterBlock = whileOp.getAfter().front();
      auto inits = whileOp.getInits();
      auto beforeArgs = beforeBlock.getArguments();
      auto afterArgs = afterBlock.getArguments();
      for (size_t i = 0; i < beforeArgs.size() && i < inits.size(); ++i)
        changed |= updateState(beforeArgs[i], getState(inits[i]));
      bool converged = false;
      for (int iter = 0; iter < 8; ++iter) {
        bool iterChanged = evalBlock(beforeBlock, /*recordDots=*/false);
        auto condOp = cast<scf::ConditionOp>(beforeBlock.getTerminator());
        auto condArgs = condOp.getArgs();
        for (size_t i = 0; i < afterArgs.size() && i < condArgs.size(); ++i) {
          AbstractVal joined =
              latticeJoin(getState(afterArgs[i]), getState(condArgs[i]));
          iterChanged |= updateState(afterArgs[i], joined);
        }
        iterChanged |= evalBlock(afterBlock, /*recordDots=*/false);
        auto yieldOp = cast<scf::YieldOp>(afterBlock.getTerminator());
        for (size_t i = 0;
             i < beforeArgs.size() && i < yieldOp.getNumOperands(); ++i) {
          AbstractVal joined = latticeJoin(getState(beforeArgs[i]),
                                           getState(yieldOp.getOperand(i)));
          iterChanged |= updateState(beforeArgs[i], joined);
        }
        changed |= iterChanged;
        if (!iterChanged) {
          converged = true;
          break;
        }
      }
      if (!converged) {
        for (BlockArgument arg : beforeArgs)
          updateState(arg, AbstractVal{DeadState::Unknown});
        for (BlockArgument arg : afterArgs)
          updateState(arg, AbstractVal{DeadState::Unknown});
        evalBlock(beforeBlock, /*recordDots=*/false);
        evalBlock(afterBlock, /*recordDots=*/false);
      }
      if (recordDots) {
        evalBlock(beforeBlock, /*recordDots=*/true);
        evalBlock(afterBlock, /*recordDots=*/true);
      }
      auto condOp = cast<scf::ConditionOp>(beforeBlock.getTerminator());
      auto condArgs = condOp.getArgs();
      for (size_t i = 0; i < whileOp.getNumResults() && i < condArgs.size();
           ++i)
        changed |= updateState(whileOp.getResult(i), getState(condArgs[i]));
      return changed;
    }

    // 2. scf.if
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
        res.isNegInfConst = isNegInfConst(op->getResult(0));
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
          if (loadOp.getOther() && isExactPositiveZero(loadOp.getOther()))
            res.state = DeadState::DeadZero;
          else if (loadOp.getOther() && isNegInfConst(loadOp.getOther()))
            res.state = DeadState::DeadNegInf;
          else
            res.state = DeadState::DeadDirty;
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
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(descLoad.getResult(), res);
    }

    // 6. Transparent casts & annotations
    if (isa<arith::ExtFOp, arith::TruncFOp, FpToFpOp, AnnotateOp,
            FpSanBarrierOp>(op)) {
      return updateState(op->getResult(0), getState(op->getOperand(0)));
    }

    // 7. Row-preserving shape ops
    if (auto exp = dyn_cast<ExpandDimsOp>(op)) {
      if (exp.getAxis() == 1)
        return updateState(exp.getResult(), getState(exp.getSrc()));
      return updateState(exp.getResult(), AbstractVal{DeadState::Unknown});
    }
    if (auto bcast = dyn_cast<BroadcastOp>(op)) {
      auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
      auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
      if (srcTy && dstTy && srcTy.getRank() == 2 && dstTy.getRank() == 2 &&
          srcTy.getShape()[0] == dstTy.getShape()[0] &&
          srcTy.getShape()[1] == 1)
        return updateState(bcast.getResult(), getState(bcast.getSrc()));
      AbstractVal srcSt = getState(bcast.getSrc());
      if (srcSt.isWildcardZero())
        return updateState(bcast.getResult(), srcSt);
      return updateState(bcast.getResult(), AbstractVal{DeadState::Unknown});
    }
    if (auto resOp = dyn_cast<ReshapeOp>(op)) {
      auto srcTy = dyn_cast<RankedTensorType>(resOp.getSrc().getType());
      auto dstTy = dyn_cast<RankedTensorType>(resOp.getType());
      if (srcTy && dstTy && srcTy.getShape()[0] == dstTy.getShape()[0] &&
          ((srcTy.getRank() == 1 && dstTy.getRank() == 2 &&
            dstTy.getShape()[1] == 1) ||
           (srcTy.getRank() == 2 && srcTy.getShape()[1] == 1 &&
            dstTy.getRank() == 1)))
        return updateState(resOp.getResult(), getState(resOp.getSrc()));
      return updateState(resOp.getResult(), AbstractVal{DeadState::Unknown});
    }

    // 8. tt.trans moves M to N -> Unknown
    if (isa<TransOp>(op))
      return updateState(op->getResult(0), AbstractVal{DeadState::Unknown});

    // 9. tt.dot / tt.dot_scaled (MMA sinks)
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
      } else if (stC.mask.isValid() && masksEquivalent(stA.mask, stC.mask)) {
        out = latticeJoin(stA, stC);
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
      return updateState(dotScaled.getResult(), out);
    }

    // 10. exp / exp2 (f(0) = 1 != 0 -> DeadResurrected; f(-inf) = +0.0 -> DeadZero)
    if (isExpOrExp2Op(op)) {
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res;
      if (in.mask.isValid() && !in.mask.isWildcardZero &&
          in.state != DeadState::Unknown) {
        res = in;
        if (in.state == DeadState::DeadNegInf && !assumesNoInfinity(op))
          res.state = DeadState::DeadZero;
        else
          res.state = (in.state == DeadState::DeadDirty)
                          ? DeadState::DeadDirty
                          : DeadState::DeadResurrected;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 11. log / log2 (including softplus)
    if (isLogOrLog2Op(op)) {
      Value spArg = matchSoftplusArg(op->getResult(0));
      AbstractVal in = spArg ? getState(spArg) : getState(op->getOperand(0));
      AbstractVal res;
      if (in.mask.isValid() && !in.mask.isWildcardZero &&
          in.state != DeadState::Unknown) {
        res = in;
        res.state = (in.state == DeadState::DeadDirty)
                        ? DeadState::DeadDirty
                        : DeadState::DeadResurrected;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 12. Division (including sigmoid)
    if (isa<arith::DivFOp, PreciseDivFOp, ApproxDivFOp>(op)) {
      if (Value sigArg = matchSigmoidArg(op->getResult(0))) {
        AbstractVal in = getState(sigArg);
        if (in.mask.isValid() && !in.mask.isWildcardZero &&
            in.state != DeadState::Unknown) {
          AbstractVal res = in;
          res.state = (in.state == DeadState::DeadDirty)
                          ? DeadState::DeadDirty
                          : DeadState::DeadResurrected;
          return updateState(op->getResult(0), res);
        }
      }
      AbstractVal l = getState(op->getOperand(0));
      AbstractVal r = getState(op->getOperand(1));
      AbstractVal res;
      if (l.mask.isValid() && !l.mask.isWildcardZero &&
          l.state != DeadState::Unknown) {
        res = l;
        if (l.state == DeadState::DeadZero &&
            (isSplatFloatPositiveFinite(op->getOperand(1)) ||
             isSplatFloatNegativeFinite(op->getOperand(1)))) {
          res.state = DeadState::DeadZero;
        } else if (r.state == DeadState::DeadZero) {
          res.state = DeadState::DeadDirty;
        } else {
          res.state = (l.state == DeadState::DeadDirty)
                          ? DeadState::DeadDirty
                          : DeadState::DeadResurrected;
        }
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 13. math.rsqrt
    if (isa<math::RsqrtOp>(op)) {
      AbstractVal in = getState(op->getOperand(0));
      AbstractVal res;
      if (in.mask.isValid() && !in.mask.isWildcardZero &&
          in.state != DeadState::Unknown) {
        res = in;
        res.state = (in.state == DeadState::DeadDirty)
                        ? DeadState::DeadDirty
                        : DeadState::DeadResurrected;
      } else {
        res.state = DeadState::Unknown;
      }
      return updateState(op->getResult(0), res);
    }

    // 14. arith.mulf / addf / subf / fma
    if (auto mulOp = dyn_cast<arith::MulFOp>(op)) {
      return updateState(mulOp.getResult(),
                         transferMul(getState(mulOp.getLhs()), mulOp.getLhs(),
                                     getState(mulOp.getRhs()), mulOp.getRhs()));
    }
    if (isa<arith::AddFOp, arith::SubFOp>(op)) {
      return updateState(op->getResult(0),
                         transferAddSub(getState(op->getOperand(0)),
                                        getState(op->getOperand(1)),
                                        isa<arith::SubFOp>(op)));
    }
    if (auto fmaOp = dyn_cast<math::FmaOp>(op)) {
      AbstractVal prod = transferMul(getState(fmaOp.getA()), fmaOp.getA(),
                                     getState(fmaOp.getB()), fmaOp.getB());
      return updateState(fmaOp.getResult(),
                         transferAddSub(prod, getState(fmaOp.getC()),
                                        /*isSub=*/false));
    }

    // 15. Zero-preserving unary ops (f(0) = 0; f(-inf) is not -inf)
    if (isa<math::TanhOp, math::ErfOp, math::SinOp, math::SinhOp, math::AtanOp,
            math::AbsFOp, arith::NegFOp, math::SqrtOp, PreciseSqrtOp>(op)) {
      AbstractVal in = getState(op->getOperand(0));
      if (in.state == DeadState::DeadNegInf)
        in.state = DeadState::DeadDirty;
      return updateState(op->getResult(0), in);
    }
    if (auto ext = dyn_cast<ExternElementwiseOp>(op)) {
      if (ext.getPure() && ext->getNumOperands() >= 1) {
        llvm::StringRef sym = ext.getSymbol();
        if (ext->getNumOperands() == 1) {
          AbstractVal in = getState(ext->getOperand(0));
          if (in.mask.isValid() && !in.mask.isWildcardZero &&
              in.state != DeadState::Unknown) {
            AbstractVal res = in;
            if (!isZeroPreservingExternSymbol(sym) &&
                res.state == DeadState::DeadZero)
              res.state = DeadState::DeadResurrected;
            return updateState(ext.getResult(), res);
          }
        } else if ((sym == "__nv_fmaf" || sym == "__nv_fma" ||
                    sym == "__ocml_fma_f32" || sym == "__ocml_fma_f64") &&
                   ext->getNumOperands() == 3) {
          AbstractVal prod =
              transferMul(getState(ext->getOperand(0)), ext->getOperand(0),
                          getState(ext->getOperand(1)), ext->getOperand(1));
          return updateState(ext.getResult(),
                             transferAddSub(prod, getState(ext->getOperand(2)),
                                            /*isSub=*/false));
        }
      }
      return updateState(ext.getResult(), AbstractVal{DeadState::Unknown});
    }

    // 16. arith.maximumf / maxnumf / minimumf / minnumf
    if (isa<arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp,
            arith::MinNumFOp>(op)) {
      AbstractVal l = getState(op->getOperand(0));
      AbstractVal r = getState(op->getOperand(1));
      bool isMax = isa<arith::MaximumFOp, arith::MaxNumFOp>(op);
      AbstractVal res;
      if (isMax) {
        if (l.state == DeadState::DeadNegInf && l.mask.isValid() &&
            !l.mask.isWildcardZero &&
            (r.isNegInfConst || (r.state == DeadState::DeadNegInf &&
                                 masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadNegInf;
          res.mask = l.mask;
          return updateState(op->getResult(0), res);
        }
        if (r.state == DeadState::DeadNegInf && r.mask.isValid() &&
            !r.mask.isWildcardZero &&
            (l.isNegInfConst || (l.state == DeadState::DeadNegInf &&
                                 masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadNegInf;
          res.mask = r.mask;
          return updateState(op->getResult(0), res);
        }
        if (l.state == DeadState::DeadZero && l.mask.isValid() &&
            !l.mask.isWildcardZero &&
            (r.isWildcardZero() || r.isNonPosConst ||
             (r.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)) ||
             (r.state == DeadState::DeadNegInf &&
              masksEquivalent(l.mask, r.mask)))) {
          res.state = DeadState::DeadZero;
          res.mask = l.mask;
          return updateState(op->getResult(0), res);
        }
        if (r.state == DeadState::DeadZero && r.mask.isValid() &&
            !r.mask.isWildcardZero &&
            (l.isWildcardZero() || l.isNonPosConst ||
             (l.state == DeadState::DeadZero &&
              masksEquivalent(l.mask, r.mask)) ||
             (l.state == DeadState::DeadNegInf &&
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
        // min(0.0, c) with c < 0 (including -inf) is c != 0.0; do not let
        // latticeJoin treat isNonPosConst as DeadZero.
        if (l.state == DeadState::DeadZero && l.mask.isValid() &&
            !l.mask.isWildcardZero && r.isNonPosConst && !r.isWildcardZero()) {
          res.state = DeadState::DeadResurrected;
          res.mask = l.mask;
          return updateState(op->getResult(0), res);
        }
        if (r.state == DeadState::DeadZero && r.mask.isValid() &&
            !r.mask.isWildcardZero && l.isNonPosConst && !l.isWildcardZero()) {
          res.state = DeadState::DeadResurrected;
          res.mask = r.mask;
          return updateState(op->getResult(0), res);
        }
      }
      return updateState(op->getResult(0), latticeJoin(l, r));
    }

    // 17. arith.select
    if (auto selOp = dyn_cast<arith::SelectOp>(op)) {
      Value cond = selOp.getCondition();
      Value tv = selOp.getTrueValue();
      Value fv = selOp.getFalseValue();
      // `-inf` guard on a DeadNegInf row vector (e.g. `select(m > -inf, m, 0.0)`
      // or `select(m == -inf, 0.0, p)`): dead rows evaluate statically to 0.0.
      {
        Value cmpVal = stripRowShapeWrapper(cond);
        if (auto bcast = cmpVal.getDefiningOp<BroadcastOp>()) {
          auto sTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
          auto dTy = dyn_cast<RankedTensorType>(bcast.getType());
          if (sTy && dTy && sTy.getRank() == 2 && dTy.getRank() == 2 &&
              sTy.getShape()[0] == dTy.getShape()[0] && sTy.getShape()[1] == 1)
            cmpVal = stripRowShapeWrapper(bcast.getSrc());
        }
        if (auto cmp = cmpVal.getDefiningOp<arith::CmpFOp>()) {
          auto pred = cmp.getPredicate();
          Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
          Value xVal;
          bool trueOnNegInf = false, falseOnNegInf = false;
          auto evalNegInf = [&](arith::CmpFPredicate p, bool swapped) {
            if (swapped) {
              switch (p) {
              case arith::CmpFPredicate::OLT: p = arith::CmpFPredicate::OGT; break;
              case arith::CmpFPredicate::OLE: p = arith::CmpFPredicate::OGE; break;
              case arith::CmpFPredicate::OGT: p = arith::CmpFPredicate::OLT; break;
              case arith::CmpFPredicate::OGE: p = arith::CmpFPredicate::OLE; break;
              case arith::CmpFPredicate::ULT: p = arith::CmpFPredicate::UGT; break;
              case arith::CmpFPredicate::ULE: p = arith::CmpFPredicate::UGE; break;
              case arith::CmpFPredicate::UGT: p = arith::CmpFPredicate::ULT; break;
              case arith::CmpFPredicate::UGE: p = arith::CmpFPredicate::ULE; break;
              default: break;
              }
            }
            switch (p) {
            case arith::CmpFPredicate::OEQ:
            case arith::CmpFPredicate::UEQ:
            case arith::CmpFPredicate::OLE:
            case arith::CmpFPredicate::ULE:
              trueOnNegInf = true;
              break;
            case arith::CmpFPredicate::ONE:
            case arith::CmpFPredicate::UNE:
            case arith::CmpFPredicate::OGT:
            case arith::CmpFPredicate::UGT:
            case arith::CmpFPredicate::OLT:
            case arith::CmpFPredicate::ULT:
              falseOnNegInf = true;
              break;
            default:
              break;
            }
          };
          if (isNegInfConst(rhs)) {
            xVal = lhs;
            evalNegInf(pred, /*swapped=*/false);
          } else if (isNegInfConst(lhs)) {
            xVal = rhs;
            evalNegInf(pred, /*swapped=*/true);
          }
          if (xVal) {
            AbstractVal xSt = getState(xVal);
            if (xSt.state == DeadState::DeadNegInf && xSt.mask.isValid() &&
                !xSt.mask.isWildcardZero) {
              if (trueOnNegInf && isExactPositiveZero(tv)) {
                AbstractVal res;
                res.state = DeadState::DeadZero;
                res.mask = xSt.mask;
                return updateState(selOp.getResult(), res);
              }
              if (falseOnNegInf && isExactPositiveZero(fv)) {
                AbstractVal res;
                res.state = DeadState::DeadZero;
                res.mask = xSt.mask;
                return updateState(selOp.getResult(), res);
              }
            }
          }
        }
      }
      RowMaskDesc condMu = extractRowMask(cond);
      if (condMu.isValid() && isExactPositiveZero(fv)) {
        AbstractVal res;
        res.state = DeadState::DeadZero;
        res.mask = condMu;
        return updateState(selOp.getResult(), res);
      }
      if (condMu.isValid() && isNegInfConst(fv)) {
        AbstractVal res;
        res.state = DeadState::DeadNegInf;
        res.mask = condMu;
        return updateState(selOp.getResult(), res);
      }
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
      AbstractVal stT = getState(tv);
      AbstractVal stF = getState(fv);
      if (stT.mask.isValid() && !stT.mask.isWildcardZero &&
          (isExactPositiveZero(fv) || isNegInfConst(fv))) {
        AbstractVal res = stT;
        if (isNegInfConst(fv) && res.state == DeadState::DeadZero)
          res.state = DeadState::DeadResurrected;
        return updateState(selOp.getResult(), res);
      }
      if (stF.mask.isValid() && !stF.mask.isWildcardZero &&
          (isExactPositiveZero(tv) || isNegInfConst(tv))) {
        AbstractVal res = stF;
        if (isNegInfConst(tv) && res.state == DeadState::DeadZero)
          res.state = DeadState::DeadResurrected;
        return updateState(selOp.getResult(), res);
      }
      return updateState(selOp.getResult(), latticeJoin(stT, stF));
    }

    // 18. tt.reduce
    if (auto redOp = dyn_cast<ReduceOp>(op)) {
      bool changed = false;
      if (redOp.getAxis() == 1) {
        Operation *comb = redOp.getSingleCombiner();
        bool zeroPreserving =
            comb && isa<arith::AddFOp, arith::MaximumFOp, arith::MaxNumFOp,
                        arith::MinimumFOp, arith::MinNumFOp>(comb);
        for (auto [src, res] : llvm::zip(redOp.getSrcs(), redOp.getResults())) {
          AbstractVal st = getState(src);
          if (st.state == DeadState::DeadNegInf &&
              !(comb && isa<arith::MaximumFOp, arith::MaxNumFOp,
                            arith::MinimumFOp, arith::MinNumFOp,
                            arith::AddFOp>(comb)))
            st.state = DeadState::DeadDirty;
          else if (!zeroPreserving && st.state == DeadState::DeadZero &&
                   !st.mask.isWildcardZero)
            st.state = DeadState::DeadResurrected;
          changed |= updateState(res, st);
        }
        return changed;
      }
      for (Value r : redOp.getResults())
        changed |= updateState(r, AbstractVal{DeadState::Unknown});
      return changed;
    }

    bool changed = false;
    for (Value r : op->getResults())
      changed |= updateState(r, AbstractVal{DeadState::Unknown});
    return changed;
  }

  bool evalBlock(Block &block, bool recordDots) {
    bool changed = false;
    for (Operation &op : block) {
      if (isa<scf::YieldOp, scf::ConditionOp, ReturnOp>(op))
        continue;
      changed |= evalOp(&op, recordDots);
    }
    return changed;
  }
};

//===----------------------------------------------------------------------===//
// Backward Dead-Row Liveness (Bitwise Correctness Gate)
//===----------------------------------------------------------------------===//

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

struct SafetyVerdict {
  bool discarded = false;
  std::string reason;
};

// Reduce and scan are marked Pure, but their scalar callbacks may observe
// intermediate values (including through a tt.call).
static bool hasObservableCombiner(Region &region, DenseSet<Region *> &visited) {
  if (!visited.insert(&region).second)
    return false;
  return region
      .walk([&](Operation *op) -> WalkResult {
        if (auto call = dyn_cast<CallOp>(op)) {
          auto callee = dyn_cast_or_null<FuncOp>(call.resolveCallable());
          if (!callee || callee.getBody().empty() ||
              hasObservableCombiner(callee.getBody(), visited))
            return WalkResult::interrupt();
        } else if (isa<ElementwiseInlineAsmOp>(op) || !isMemoryEffectFree(op)) {
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}

static bool maskStrictlyDominatesBlock(const RowMaskDesc &mu, Block *block,
                                       DominanceInfo &domInfo) {
  if (!mu.isValid() || mu.isWildcardZero || !block)
    return false;
  auto domVal = [&](Value v) {
    return !v || domInfo.properlyDominates(v.getParentBlock(), block);
  };
  if (mu.isTMA())
    return domVal(mu.tmaShapeM) && domVal(mu.tmaOffsM);
  for (Value c : mu.rowConjuncts) {
    if (!domVal(c))
      return false;
  }
  return true;
}

static SafetyVerdict
checkDeadRowsDiscarded(Value rootVal, const RowMaskDesc &mu,
                       DominanceInfo &domInfo,
                       DenseSet<Operation *> *affectedDots = nullptr,
                       bool injectInf = false) {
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

      // 4. Opaque calls, inline asm, returns, prints, asserts, ninf hazards
      if (injectInf && assumesNoInfinity(user))
        return {false, "ninf_user_sees_inf"};
      if (isa<CallOp, func::CallOp>(user))
        return {false, "opaque_call"};
      if (isa<ElementwiseInlineAsmOp>(user))
        return {false, "inline_asm"};
      if (isa<ReturnOp, func::ReturnOp>(user))
        return {false, "escapes_via_return"};
      if (isa<PrintOp, AssertOp>(user))
        return {false, "escapes_via_print_or_assert"};

      // 5. Cross-row mixing checks
      if (isa<ReduceOp, ScanOp>(user)) {
        DenseSet<Region *> visitedRegions;
        if (hasObservableCombiner(user->getRegion(0), visitedRegions))
          return {false, "observable_combiner"};
      }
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
        if (affectedDots && opIdx == 0)
          affectedDots->insert(user);
        enqueue(dotOp.getResult());
        continue;
      }
      if (auto dotScaled = dyn_cast<DotScaledOp>(user)) {
        if (opIdx != 2 && (opIdx != 0 || !dotScaled.getLhsKPack()))
          return {false, "dot_scaled_contraction_k_use"};
        if (affectedDots && opIdx == 0)
          affectedDots->insert(user);
        enqueue(dotScaled.getResult());
        continue;
      }

      // 7. Control flow yields & sequential scf.for loops
      if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
        Operation *parent = yieldOp->getParentOp();
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          if (!isMaskInvariantInLoop(mu, forOp))
            return {false, "loop_variant_row_mask"};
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
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        unsigned numControl = forOp.getNumControlOperands();
        if (opIdx >= numControl) {
          if (!isMaskInvariantInLoop(mu, forOp))
            return {false, "loop_variant_row_mask"};
          unsigned iterIdx = opIdx - numControl;
          enqueue(forOp.getRegionIterArg(iterIdx));
          enqueue(forOp.getResult(iterIdx));
          continue;
        }
        return {false, "loop_bound_use"};
      }
      if (auto br = dyn_cast<BranchOpInterface>(user)) {
        if (auto targetArg = br.getSuccessorBlockArgument(opIdx)) {
          if (!maskStrictlyDominatesBlock(mu, targetArg->getOwner(), domInfo))
            return {false, "cfg_branch_mask_not_dominating"};
          enqueue(*targetArg);
          continue;
        }
        return {false, "cfg_branch_cond_use"};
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
      if (user->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(user) &&
          !isa<arith::FPToSIOp, arith::FPToUIOp, arith::DivSIOp, arith::DivUIOp,
               arith::RemSIOp, arith::RemUIOp>(user)) {
        for (Value r : user->getResults())
          enqueue(r);
        continue;
      }

      return {false,
              std::string("unknown_user:") + user->getName().getStringRef().str()};
    }
  }

  if (!reachedMaskedExit)
    return {false, "no_masked_store_exit"};
  return {true, "ok"};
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

//===----------------------------------------------------------------------===//
// Backward Dead-Lane Demand Propagation
//===----------------------------------------------------------------------===//

enum class DeadDemand : uint8_t {
  ExactPosZero = 0, // dead rows must be exact +0.0
  NonPos = 1,       // dead rows must be <= 0.0 (e.g., feeding ReLU max(x, 0))
  NegLarge = 2,     // dead rows must be finite <= -1e20 (or -16384 for f16)
  NegInf = 3,       // dead rows must be -inf (falls back to NegLarge under ninf)
  PosLarge = 4,     // dead rows must be finite >= +1e20 (for max-accumulators)
};

static double getLargeFiniteMag(FloatType fltTy) {
  if (fltTy.isF16())
    return 16384.0;
  if (fltTy.isBF16() || fltTy.isF32() || fltTy.isF64())
    return 1e20;
  return 0.0;
}

static bool isPureRowMask(Value pred) {
  if (!pred)
    return false;
  if (auto andOp = pred.getDefiningOp<arith::AndIOp>())
    return isPureRowMask(andOp.getLhs()) && isPureRowMask(andOp.getRhs());
  if (pred.getDefiningOp<arith::CmpFOp>())
    return false;
  auto rtt = dyn_cast<RankedTensorType>(pred.getType());
  if (!rtt || !rtt.getElementType().isInteger(1))
    return false;
  if (pred.getDefiningOp<arith::ConstantOp>() || pred.getDefiningOp<SplatOp>())
    return false;
  if (rtt.getRank() == 1)
    return true;
  if (rtt.getRank() == 2) {
    if (rtt.getShape()[1] == 1) {
      if (auto exp = pred.getDefiningOp<ExpandDimsOp>())
        return isPureRowMask(exp.getSrc());
      return true;
    }
    if (auto bcast = pred.getDefiningOp<BroadcastOp>()) {
      auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
      if (srcTy && srcTy.getRank() == 2 &&
          srcTy.getShape()[0] == rtt.getShape()[0] && srcTy.getShape()[1] == 1)
        return isPureRowMask(bcast.getSrc());
    }
  }
  return false;
}

static bool maskDominatesOp(const RowMaskDesc &mu, Operation *op,
                            DominanceInfo &domInfo) {
  if (!mu.isValid() || mu.isWildcardZero)
    return false;
  if (mu.isTMA()) {
    if (mu.tmaShapeM && !domInfo.properlyDominates(mu.tmaShapeM, op))
      return false;
    if (mu.tmaOffsM && !domInfo.properlyDominates(mu.tmaOffsM, op))
      return false;
    return true;
  }
  for (Value c : mu.rowConjuncts) {
    if (!domInfo.properlyDominates(c, op))
      return false;
  }
  return true;
}

static bool isDeadRowNonPos(Value v, const DeadLaneAnalysis &analysis,
                            RowMaskDesc &outMask, int depth = 0) {
  if (!v || depth > 8)
    return false;
  AbstractVal st = analysis.getState(v);
  if ((st.state == DeadState::DeadZero || st.state == DeadState::DeadNegInf) &&
      st.mask.isValid() && !st.mask.isWildcardZero) {
    outMask = st.mask;
    return true;
  }
  if (isNonPositiveFloatConst(v))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isa<arith::ExtFOp, arith::TruncFOp, FpToFpOp, AnnotateOp,
          FpSanBarrierOp>(def))
    return isDeadRowNonPos(def->getOperand(0), analysis, outMask, depth + 1);
  if (auto exp = dyn_cast<ExpandDimsOp>(def)) {
    if (exp.getAxis() == 1)
      return isDeadRowNonPos(exp.getSrc(), analysis, outMask, depth + 1);
    if (exp.getAxis() == 0) {
      RowMaskDesc dummy;
      return isDeadRowNonPos(exp.getSrc(), analysis, dummy, depth + 1);
    }
  }
  if (auto bcast = dyn_cast<BroadcastOp>(def)) {
    auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
    if (srcTy && dstTy && srcTy.getRank() == 2 && dstTy.getRank() == 2) {
      if (srcTy.getShape()[0] == dstTy.getShape()[0] && srcTy.getShape()[1] == 1)
        return isDeadRowNonPos(bcast.getSrc(), analysis, outMask, depth + 1);
      if (srcTy.getShape()[0] == 1 && srcTy.getShape()[1] == dstTy.getShape()[1]) {
        RowMaskDesc dummy;
        return isDeadRowNonPos(bcast.getSrc(), analysis, dummy, depth + 1);
      }
    }
  }
  if (auto addOp = dyn_cast<arith::AddFOp>(def)) {
    RowMaskDesc m1, m2;
    if (isDeadRowNonPos(addOp.getLhs(), analysis, m1, depth + 1) &&
        isDeadRowNonPos(addOp.getRhs(), analysis, m2, depth + 1)) {
      bool v1 = m1.isValid() && !m1.isWildcardZero;
      bool v2 = m2.isValid() && !m2.isWildcardZero;
      if (v1 && v2 && !masksEquivalent(m1, m2))
        return false;
      if (v1)
        outMask = m1;
      else if (v2)
        outMask = m2;
      return true;
    }
  }
  if (auto mulOp = dyn_cast<arith::MulFOp>(def)) {
    if (isSplatFloatPositiveFinite(mulOp.getRhs()))
      return isDeadRowNonPos(mulOp.getLhs(), analysis, outMask, depth + 1);
    if (isSplatFloatPositiveFinite(mulOp.getLhs()))
      return isDeadRowNonPos(mulOp.getRhs(), analysis, outMask, depth + 1);
  }
  if (auto sel = dyn_cast<arith::SelectOp>(def)) {
    if (isNonPositiveFloatConst(sel.getFalseValue())) {
      if (isDeadRowNonPos(sel.getTrueValue(), analysis, outMask, depth + 1))
        return true;
      RowMaskDesc condMu = extractRowMask(sel.getCondition());
      if (condMu.isValid() && !condMu.isWildcardZero) {
        outMask = condMu;
        return true;
      }
    }
    if (isNonPositiveFloatConst(sel.getTrueValue()) &&
        isDeadRowNonPos(sel.getFalseValue(), analysis, outMask, depth + 1))
      return true;
  }
  if (auto red = dyn_cast<ReduceOp>(def)) {
    if (red.getAxis() == 1 && red.getNumOperands() == 1) {
      Operation *comb = red.getSingleCombiner();
      if (comb && isa<arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp,
                      arith::MinNumFOp, arith::AddFOp>(comb))
        return isDeadRowNonPos(red.getSrcs()[0], analysis, outMask, depth + 1);
    }
  }
  return false;
}

static bool alreadySatisfiesDemand(Value fill, DeadDemand demand,
                                   FloatAttr scaledFill = {}) {
  if (!fill)
    return false;
  if (scaledFill)
    return getSplatFloatConstant(fill) == scaledFill.getValue();
  switch (demand) {
  case DeadDemand::ExactPosZero:
    return isExactPositiveZero(fill);
  case DeadDemand::NonPos:
    return isNonPositiveFloatConst(fill);
  case DeadDemand::NegInf:
    return isNegInfConst(fill);
  case DeadDemand::NegLarge:
    if (auto apf = getSplatFloatConstant(fill))
      return apf->isNegInfinity() ||
             (apf->isNegative() && !apf->isNaN() &&
              std::abs(apf->convertToDouble()) >= 1e4);
    return false;
  case DeadDemand::PosLarge:
    if (auto apf = getSplatFloatConstant(fill))
      return !apf->isNegative() && !apf->isNaN() && !apf->isInfinity() &&
             apf->convertToDouble() >= 1e4;
    return false;
  }
  return false;
}

static FloatAttr getDemandFill(Type ty, DeadDemand demand) {
  auto fltTy = dyn_cast<FloatType>(getElementTypeOrSelf(ty));
  if (!fltTy)
    return {};
  const auto &sem = fltTy.getFloatSemantics();
  switch (demand) {
  case DeadDemand::ExactPosZero:
  case DeadDemand::NonPos:
    return FloatAttr::get(fltTy, APFloat::getZero(sem));
  case DeadDemand::NegInf:
    return supportsInfinity(fltTy)
               ? FloatAttr::get(fltTy, APFloat::getInf(sem, true))
               : FloatAttr{};
  case DeadDemand::NegLarge:
  case DeadDemand::PosLarge: {
    double mag = getLargeFiniteMag(fltTy);
    if (!mag)
      return {};
    return FloatAttr::get(fltTy, demand == DeadDemand::NegLarge ? -mag : mag);
  }
  }
  llvm_unreachable("unknown dead-lane demand");
}

// Solve a chain of positive constant scales in the operand's own precision.
// Round the inverse away from zero, then check every forward rounding as well;
// a subnormal factor or intermediate could flush to zero on the target.
static FloatAttr invertFiniteScales(Value &src, FloatAttr target) {
  SmallVector<APFloat, 4> factors;
  APFloat fill = target.getValue();
  while (auto mul = src.getDefiningOp<arith::MulFOp>()) {
    Value factor = mul.getRhs(), input = mul.getLhs();
    if (!isSplatFloatPositiveFinite(factor))
      std::swap(factor, input);
    auto scale = getSplatFloatConstant(factor);
    if (!scale || !scale->isNormal() || scale->isNegative())
      return {};
    fill.divide(*scale, fill.isNegative() ? APFloat::rmTowardNegative
                                          : APFloat::rmTowardPositive);
    if (!fill.isNormal())
      return {};
    factors.push_back(*scale);
    src = input;
  }
  APFloat result = fill;
  for (const APFloat &scale : llvm::reverse(factors)) {
    result.multiply(scale, APFloat::rmNearestTiesToEven);
    if (!result.isNormal())
      return {};
  }
  if (result.compareAbsoluteValue(target.getValue()) == APFloat::cmpLessThan)
    return {};
  return FloatAttr::get(target.getType(), fill);
}

static llvm::StringRef demandTag(DeadDemand d) {
  switch (d) {
  case DeadDemand::ExactPosZero:
    return "zero";
  case DeadDemand::NonPos:
    return "nonpos";
  case DeadDemand::NegLarge:
    return "neg_large";
  case DeadDemand::NegInf:
    return "neg_inf";
  case DeadDemand::PosLarge:
    return "pos_large";
  }
  return "unknown";
}

struct DefaultPropResult {
  Value site; // Load/select result or the loop region iter_arg.
  FloatAttr fill;
  bool alreadySatisfied = false;
  DenseSet<Operation *> affectedDots;
  RowMaskDesc mask;
  std::string action;
  std::string rewriteLoc;

  bool checkSite(Value candidate, const RowMaskDesc &candidateMask,
                 DominanceInfo &domInfo, bool injectInf = false) {
    affectedDots.clear();
    return checkDeadRowsDiscarded(candidate, candidateMask, domInfo,
                                  &affectedDots, injectInf)
        .discarded;
  }
};

// Materialize only after checking the demands of all dots that share the site.
static void applyDefault(const DefaultPropResult &plan) {
  Value site = plan.site;
  auto arg = dyn_cast<BlockArgument>(site);
  Operation *op = arg ? arg.getOwner()->getParentOp() : site.getDefiningOp();
  OpBuilder b(op);
  Location loc = op->getLoc();
  auto ty = cast<RankedTensorType>(site.getType());
  Value fill = arith::ConstantOp::create(b, loc, ty,
                                         DenseElementsAttr::get(ty, plan.fill));
  if (arg) {
    auto loop = cast<scf::ForOp>(op);
    unsigned i = arg.getArgNumber() - 1;
    Value mask = materializeRowMask1D(b, loc, plan.mask);
    if (ty.getRank() == 2)
      mask = ExpandDimsOp::create(b, loc, mask, 1);
    Value init =
        arith::SelectOp::create(b, loc, mask, loop.getInitArgs()[i], fill);
    loop.getInitArgsMutable()[i].assign(init);
  } else if (auto load = dyn_cast<LoadOp>(op)) {
    load.getOtherMutable().assign(fill);
  } else {
    cast<arith::SelectOp>(op).getFalseValueMutable().assign(fill);
  }
}

static void collectScalarTrueConjuncts(Value cond, SmallVectorImpl<Value> &out,
                                       int depth = 0) {
  if (!cond || depth > 8)
    return;
  if (cond.getType().isInteger(1)) {
    if (!llvm::is_contained(out, cond))
      out.push_back(cond);
    if (auto andOp = cond.getDefiningOp<arith::AndIOp>()) {
      collectScalarTrueConjuncts(andOp.getLhs(), out, depth + 1);
      collectScalarTrueConjuncts(andOp.getRhs(), out, depth + 1);
    }
    return;
  }
  Operation *def = cond.getDefiningOp();
  if (!def)
    return;
  if (auto splat = dyn_cast<SplatOp>(def))
    collectScalarTrueConjuncts(splat.getSrc(), out, depth + 1);
  else if (auto exp = dyn_cast<ExpandDimsOp>(def))
    collectScalarTrueConjuncts(exp.getSrc(), out, depth + 1);
  else if (auto bcast = dyn_cast<BroadcastOp>(def))
    collectScalarTrueConjuncts(bcast.getSrc(), out, depth + 1);
  else if (auto resOp = dyn_cast<ReshapeOp>(def))
    collectScalarTrueConjuncts(resOp.getSrc(), out, depth + 1);
  else if (auto andOp = dyn_cast<arith::AndIOp>(def)) {
    collectScalarTrueConjuncts(andOp.getLhs(), out, depth + 1);
    collectScalarTrueConjuncts(andOp.getRhs(), out, depth + 1);
  }
}

static Value getUniformScalarCond(Value cond, int depth = 0) {
  if (!cond || depth > 6)
    return Value();
  if (cond.getType().isInteger(1))
    return cond;
  Operation *def = cond.getDefiningOp();
  if (!def)
    return Value();
  if (auto splat = dyn_cast<SplatOp>(def))
    return getUniformScalarCond(splat.getSrc(), depth + 1);
  if (auto exp = dyn_cast<ExpandDimsOp>(def))
    return getUniformScalarCond(exp.getSrc(), depth + 1);
  if (auto bcast = dyn_cast<BroadcastOp>(def))
    return getUniformScalarCond(bcast.getSrc(), depth + 1);
  if (auto resOp = dyn_cast<ReshapeOp>(def))
    return getUniformScalarCond(resOp.getSrc(), depth + 1);
  return Value();
}

static bool isMonotoneMaxPreserving(Value v, Value arg, RowMaskDesc &mu,
                                    const DeadLaneAnalysis &analysis,
                                    Value knownTrueCond = Value(),
                                    int depth = 0) {
  if (!v || depth > 20)
    return false;
  if (v == arg)
    return true;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isa<arith::MaxNumFOp, arith::MaximumFOp>(def)) {
    Value lhs = def->getOperand(0), rhs = def->getOperand(1);
    auto tryPair = [&](Value accSide, Value stepSide) -> bool {
      RowMaskDesc stepMu;
      if (!isDeadRowNonPos(stepSide, analysis, stepMu))
        return false;
      RowMaskDesc mergedMu = mu;
      if (stepMu.isValid() && !stepMu.isWildcardZero) {
        if (mergedMu.isValid() && !mergedMu.isWildcardZero &&
            !masksEquivalent(mergedMu, stepMu))
          return false;
        mergedMu = stepMu;
      }
      if (isMonotoneMaxPreserving(accSide, arg, mergedMu, analysis,
                                  knownTrueCond, depth + 1)) {
        mu = mergedMu;
        return true;
      }
      return false;
    };
    return tryPair(lhs, rhs) || tryPair(rhs, lhs);
  }
  if (auto sel = dyn_cast<arith::SelectOp>(def)) {
    Value c = sel.getCondition();
    if (knownTrueCond && c == knownTrueCond)
      return isMonotoneMaxPreserving(sel.getTrueValue(), arg, mu, analysis,
                                     knownTrueCond, depth + 1);
    RowMaskDesc muT = mu, muF = mu;
    if (isMonotoneMaxPreserving(sel.getTrueValue(), arg, muT, analysis, c,
                                depth + 1) &&
        isMonotoneMaxPreserving(sel.getFalseValue(), arg, muF, analysis,
                                knownTrueCond, depth + 1)) {
      if (muT.isValid() && !muT.isWildcardZero && muF.isValid() &&
          !muF.isWildcardZero && !masksEquivalent(muT, muF))
        return false;
      mu = (muT.isValid() && !muT.isWildcardZero) ? muT : muF;
      return true;
    }
  }
  return false;
}

static bool isAlreadyPosLargeRowInit(Value initVal, const RowMaskDesc &mu,
                                     FloatAttr scaledFill = {}) {
  auto sel = initVal.getDefiningOp<arith::SelectOp>();
  if (!sel)
    return false;
  if (!alreadySatisfiesDemand(sel.getFalseValue(), DeadDemand::PosLarge,
                              scaledFill))
    return false;
  if (!isPureRowMask(sel.getCondition()))
    return false;
  RowMaskDesc initMu = extractRowMask(sel.getCondition());
  return initMu.isValid() && !initMu.isWildcardZero &&
         masksEquivalent(initMu, mu);
}

static bool tryDefaultPropRec(Value val, DeadDemand demand,
                              const RowMaskDesc &muHint, bool forbidInf,
                              const SmallVectorImpl<Value> &assumedTrueScalars,
                              const DeadLaneAnalysis &analysis,
                              DominanceInfo &domInfo,
                              DenseSet<const void *> &visited, int depth,
                              DefaultPropResult &out,
                              FloatAttr scaledFill = {}) {
  if (!val || depth > 24)
    return false;
  if (forbidInf && demand == DeadDemand::NegInf)
    demand = DeadDemand::NegLarge;
  if (!visited.insert(val.getAsOpaquePointer()).second)
    return false;

  // Terminal 1: pre-loop `scf.for` monotone max-accumulator initializer.
  if (auto arg = dyn_cast<BlockArgument>(val)) {
    if (demand != DeadDemand::PosLarge)
      return false;
    auto forOp = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!forOp || arg.getArgNumber() == 0)
      return false;
    unsigned iterIdx = arg.getArgNumber() - 1;
    Value origInit = forOp.getInitArgs()[iterIdx];
    auto initTy = dyn_cast<RankedTensorType>(origInit.getType());
    if (!initTy)
      return false;
    bool is1D = (initTy.getRank() == 1);
    bool isMx1 = (initTy.getRank() == 2 && initTy.getShape()[1] == 1);
    if (!is1D && !isMx1)
      return false;
    auto fltTy = dyn_cast<FloatType>(initTy.getElementType());
    if (!fltTy || getLargeFiniteMag(fltTy) == 0.0)
      return false;
    if (scaledFill && scaledFill.getType() != fltTy)
      return false;

    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    Value yielded = yieldOp.getOperand(iterIdx);
    RowMaskDesc mu =
        (muHint.isValid() && !muHint.isWildcardZero) ? muHint : RowMaskDesc{};
    if (!isMonotoneMaxPreserving(yielded, arg, mu, analysis))
      return false;
    if (!mu.isValid() || mu.isWildcardZero)
      return false;

    if (isAlreadyPosLargeRowInit(origInit, mu, scaledFill)) {
      out.site = arg;
      out.alreadySatisfied = true;
      out.mask = mu;
      out.action = "loop_init_pos_large_shared";
      out.rewriteLoc = "preloop_init@" + locToString(forOp.getLoc());
      return true;
    }

    if (auto prevRes = dyn_cast<OpResult>(origInit)) {
      if (isa<scf::ForOp>(prevRes.getOwner())) {
        return tryDefaultPropRec(origInit, DeadDemand::PosLarge, mu, forbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out, scaledFill);
      }
    }

    if (!isNonPositiveFloatConst(origInit))
      return false;
    if (!isMaskInvariantInLoop(mu, forOp) || !maskDominatesOp(mu, forOp, domInfo))
      return false;
    if (!out.checkSite(arg, mu, domInfo))
      return false;

    out.site = arg;
    out.fill = scaledFill ? scaledFill : getDemandFill(initTy, DeadDemand::PosLarge);
    out.mask = mu;
    out.action = "loop_init_pos_large";
    out.rewriteLoc = "preloop_init@" + locToString(forOp.getLoc());
    return true;
  }

  Operation *def = val.getDefiningOp();
  if (!def)
    return false;

  // An inverse scale specifies a concrete value at this type. Only carry it
  // through operations which preserve that value exactly.
  if (scaledFill) {
    bool exactForPosLarge =
        demand == DeadDemand::PosLarge &&
        isa<arith::MaxNumFOp, arith::MaximumFOp, scf::ForOp>(def);
    if (!exactForPosLarge &&
        !isa<LoadOp, arith::SelectOp, arith::MulFOp, ExpandDimsOp, BroadcastOp,
             ReshapeOp, AnnotateOp, FpSanBarrierOp>(def))
      return false;
  }

  // Sequential scf.for result -> propagate PosLarge into preceding loop.
  if (auto prevFor = dyn_cast<scf::ForOp>(def)) {
    if (demand == DeadDemand::PosLarge) {
      unsigned resIdx = cast<OpResult>(val).getResultNumber();
      return tryDefaultPropRec(prevFor.getRegionIterArg(resIdx), demand, muHint,
                               forbidInf, assumedTrueScalars, analysis, domInfo,
                               visited, depth + 1, out, scaledFill);
    }
    return false;
  }

  bool nextForbidInf = forbidInf || assumesNoInfinity(def);
  if (nextForbidInf && demand == DeadDemand::NegInf)
    demand = DeadDemand::NegLarge;

  // Terminal 2: masked `tt.load` with pure row predicate.
  if (auto loadOp = dyn_cast<LoadOp>(def)) {
    Value pred = loadOp.getMask();
    if (!pred || !isPureRowMask(pred))
      return false;
    RowMaskDesc mu = extractRowMask(pred);
    if (!mu.isValid() || mu.isWildcardZero)
      return false;
    auto elem = dyn_cast<FloatType>(getElementTypeOrSelf(loadOp.getType()));
    if (!elem)
      return false;
    if (alreadySatisfiesDemand(loadOp.getOther(), demand, scaledFill))
      return false;
    // Hardware cp.async (LDGSTS) / TMA only supports zero-fill (`other = +0.0`).
    // Avoid setting a non-zero `other` on 2D+ in-loop loads so software
    // pipelining stays intact.
    auto loadTy = dyn_cast<RankedTensorType>(loadOp.getType());
    if (demand != DeadDemand::ExactPosZero && loadTy && loadTy.getRank() >= 2 &&
        loadOp->getParentOfType<scf::ForOp>())
      return false;
    FloatAttr fill =
        scaledFill ? scaledFill : getDemandFill(val.getType(), demand);
    if (!fill)
      return false;
    if (!out.checkSite(loadOp.getResult(), mu, domInfo,
                       fill.getValue().isInfinity()))
      return false;

    out.fill = fill;
    out.site = val;
    out.mask = mu;
    out.action = std::string("load_") + demandTag(demand).str();
    out.rewriteLoc = "load_other@" + locToString(loadOp.getLoc());
    return true;
  }

  // Terminal 3 (or passthrough): `arith.select`.
  if (auto selOp = dyn_cast<arith::SelectOp>(def)) {
    Value cond = selOp.getCondition();
    Value tv = selOp.getTrueValue();
    Value fv = selOp.getFalseValue();
    if (isPureRowMask(cond)) {
      RowMaskDesc mu = extractRowMask(cond);
      FloatAttr fill =
          scaledFill ? scaledFill : getDemandFill(val.getType(), demand);
      if (fill && mu.isValid() && !mu.isWildcardZero &&
          !alreadySatisfiesDemand(fv, demand, scaledFill) &&
          out.checkSite(selOp.getResult(), mu, domInfo,
                        fill.getValue().isInfinity())) {
        out.fill = fill;
        out.site = val;
        out.mask = mu;
        out.action = std::string("select_") + demandTag(demand).str();
        out.rewriteLoc = "select_fill@" + locToString(selOp.getLoc());
        return true;
      }
      // Fall through to passthrough rules if not rewritten in-place.
    }
    if (!scaledFill) {
      if (alreadySatisfiesDemand(fv, demand)) {
        SmallVector<Value, 4> nextScalars(assumedTrueScalars.begin(),
                                          assumedTrueScalars.end());
        if (demand == DeadDemand::ExactPosZero)
          collectScalarTrueConjuncts(cond, nextScalars);
        return tryDefaultPropRec(tv, demand, muHint, nextForbidInf, nextScalars,
                                 analysis, domInfo, visited, depth + 1, out);
      }
      if (alreadySatisfiesDemand(tv, demand))
        return tryDefaultPropRec(fv, demand, muHint, nextForbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out);
      if (Value sc = getUniformScalarCond(cond)) {
        if (llvm::is_contained(assumedTrueScalars, sc))
          return tryDefaultPropRec(tv, demand, muHint, nextForbidInf,
                                   assumedTrueScalars, analysis, domInfo,
                                   visited, depth + 1, out);
      }
    }
    // `-inf` guard idiom for PosLarge (e.g. `select(m == -inf, 0.0, m)`).
    // Any positive normal `scaledFill` is also strictly != -inf.
    if (demand == DeadDemand::PosLarge) {
      if (auto cmp = cond.getDefiningOp<arith::CmpFOp>()) {
        auto pred = cmp.getPredicate();
        Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
        Value xVal;
        bool cmpTrueForPosLarge = false;
        bool cmpFalseForPosLarge = false;
        auto evalPred = [&](arith::CmpFPredicate p, bool swapped) {
          if (swapped) {
            switch (p) {
            case arith::CmpFPredicate::OLT: p = arith::CmpFPredicate::OGT; break;
            case arith::CmpFPredicate::OLE: p = arith::CmpFPredicate::OGE; break;
            case arith::CmpFPredicate::OGT: p = arith::CmpFPredicate::OLT; break;
            case arith::CmpFPredicate::OGE: p = arith::CmpFPredicate::OLE; break;
            case arith::CmpFPredicate::ULT: p = arith::CmpFPredicate::UGT; break;
            case arith::CmpFPredicate::ULE: p = arith::CmpFPredicate::UGE; break;
            case arith::CmpFPredicate::UGT: p = arith::CmpFPredicate::ULT; break;
            case arith::CmpFPredicate::UGE: p = arith::CmpFPredicate::ULE; break;
            default: break;
            }
          }
          switch (p) {
          case arith::CmpFPredicate::OEQ:
          case arith::CmpFPredicate::UEQ:
          case arith::CmpFPredicate::OLT:
          case arith::CmpFPredicate::ULT:
          case arith::CmpFPredicate::OLE:
          case arith::CmpFPredicate::ULE:
            cmpFalseForPosLarge = true;
            break;
          case arith::CmpFPredicate::ONE:
          case arith::CmpFPredicate::UNE:
          case arith::CmpFPredicate::OGT:
          case arith::CmpFPredicate::UGT:
          case arith::CmpFPredicate::OGE:
          case arith::CmpFPredicate::UGE:
            cmpTrueForPosLarge = true;
            break;
          default:
            break;
          }
        };
        if (isNegInfConst(rhs)) {
          xVal = lhs;
          evalPred(pred, /*swapped=*/false);
        } else if (isNegInfConst(lhs)) {
          xVal = rhs;
          evalPred(pred, /*swapped=*/true);
        }
        if (xVal && cmpFalseForPosLarge && fv == xVal)
          return tryDefaultPropRec(xVal, demand, muHint, nextForbidInf,
                                   assumedTrueScalars, analysis, domInfo,
                                   visited, depth + 1, out, scaledFill);
        if (xVal && cmpTrueForPosLarge && tv == xVal)
          return tryDefaultPropRec(xVal, demand, muHint, nextForbidInf,
                                   assumedTrueScalars, analysis, domInfo,
                                   visited, depth + 1, out, scaledFill);
      }
    }
    return false;
  }

  // Transparent casts & row-preserving shape ops.
  if (isa<arith::TruncFOp, arith::ExtFOp, FpToFpOp, AnnotateOp,
          FpSanBarrierOp>(def)) {
    return tryDefaultPropRec(def->getOperand(0), demand, muHint, nextForbidInf,
                             assumedTrueScalars, analysis, domInfo, visited,
                             depth + 1, out, scaledFill);
  }
  if (auto exp = dyn_cast<ExpandDimsOp>(def)) {
    if (exp.getAxis() == 1)
      return tryDefaultPropRec(exp.getSrc(), demand, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out, scaledFill);
    return false;
  }
  if (auto bcast = dyn_cast<BroadcastOp>(def)) {
    auto srcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(bcast.getType());
    if (srcTy && dstTy && srcTy.getRank() == 2 && dstTy.getRank() == 2 &&
        srcTy.getShape()[0] == dstTy.getShape()[0] && srcTy.getShape()[1] == 1)
      return tryDefaultPropRec(bcast.getSrc(), demand, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out, scaledFill);
    return false;
  }
  if (auto resOp = dyn_cast<ReshapeOp>(def)) {
    auto srcTy = dyn_cast<RankedTensorType>(resOp.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(resOp.getType());
    if (srcTy && dstTy && srcTy.getShape()[0] == dstTy.getShape()[0] &&
        ((srcTy.getRank() == 1 && dstTy.getRank() == 2 &&
          dstTy.getShape()[1] == 1) ||
         (srcTy.getRank() == 2 && srcTy.getShape()[1] == 1 &&
          dstTy.getRank() == 1)))
      return tryDefaultPropRec(resOp.getSrc(), demand, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out, scaledFill);
    return false;
  }

  // Absorbing nonlinearities: f(-inf) = +0.0 (exp, exp2, sigmoid, softplus).
  if (demand == DeadDemand::ExactPosZero) {
    DeadDemand argDem =
        nextForbidInf ? DeadDemand::NegLarge : DeadDemand::NegInf;
    if (isExpOrExp2Op(def)) {
      Value input = def->getOperand(0);
      auto feedsThroughMul = [](Value v) {
        while (v) {
          if (v.getDefiningOp<arith::MulFOp>())
            return true;
          if (auto exp = v.getDefiningOp<ExpandDimsOp>()) {
            if (exp.getAxis() == 1) {
              v = exp.getSrc();
              continue;
            }
          }
          if (auto bcast = v.getDefiningOp<BroadcastOp>()) {
            auto sTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
            auto dTy = dyn_cast<RankedTensorType>(bcast.getType());
            if (sTy && dTy && sTy.getRank() == 2 && dTy.getRank() == 2 &&
                sTy.getShape()[0] == dTy.getShape()[0] &&
                sTy.getShape()[1] == 1) {
              v = bcast.getSrc();
              continue;
            }
          }
          if (auto res = v.getDefiningOp<ReshapeOp>()) {
            auto sTy = dyn_cast<RankedTensorType>(res.getSrc().getType());
            auto dTy = dyn_cast<RankedTensorType>(res.getType());
            if (sTy && dTy && sTy.getShape()[0] == dTy.getShape()[0] &&
                ((sTy.getRank() == 1 && dTy.getRank() == 2 &&
                  dTy.getShape()[1] == 1) ||
                 (sTy.getRank() == 2 && sTy.getShape()[1] == 1 &&
                  dTy.getRank() == 1))) {
              v = res.getSrc();
              continue;
            }
          }
          if (isa_and_nonnull<AnnotateOp, FpSanBarrierOp>(v.getDefiningOp())) {
            v = v.getDefiningOp()->getOperand(0);
            continue;
          }
          break;
        }
        return false;
      };
      FloatAttr target;
      if (nextForbidInf && feedsThroughMul(input)) {
        auto ty = cast<FloatType>(getElementTypeOrSelf(input.getType()));
        if (!supportsInfinity(ty))
          return false;
        // One exponent below the halfway point between zero and the smallest
        // subnormal. Both exp2(x) and exp(x) round to zero here.
        const auto &sem = ty.getFloatSemantics();
        int exponent = APFloat::semanticsMinExponent(sem) -
                       static_cast<int>(APFloat::semanticsPrecision(sem)) - 1;
        target = FloatAttr::get(ty, static_cast<double>(exponent));
      }
      return tryDefaultPropRec(input, argDem, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out, target);
    }
    if (Value sigArg = matchSigmoidArg(val))
      return tryDefaultPropRec(sigArg, argDem, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out);
    if (Value spArg = matchSoftplusArg(val))
      return tryDefaultPropRec(spArg, argDem, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out);
  }

  // Zero-preserving unary ops (f(0) = 0).
  if (demand == DeadDemand::ExactPosZero) {
    if (isa<math::TanhOp, math::ErfOp, math::SinOp, math::SinhOp, math::AtanOp,
            math::AbsFOp, arith::NegFOp, math::SqrtOp, PreciseSqrtOp>(def))
      return tryDefaultPropRec(def->getOperand(0), DeadDemand::ExactPosZero,
                               muHint, nextForbidInf, assumedTrueScalars,
                               analysis, domInfo, visited, depth + 1, out);
    if (auto ext = dyn_cast<ExternElementwiseOp>(def)) {
      if (ext.getPure() && ext->getNumOperands() == 1 &&
          isZeroPreservingExternSymbol(ext.getSymbol()))
        return tryDefaultPropRec(ext->getOperand(0), DeadDemand::ExactPosZero,
                                 muHint, nextForbidInf, assumedTrueScalars,
                                 analysis, domInfo, visited, depth + 1, out);
    }
  }

  // arith.mulf
  if (auto mulOp = dyn_cast<arith::MulFOp>(def)) {
    Value lhs = mulOp.getLhs(), rhs = mulOp.getRhs();
    auto isFactorSafeForZero = [&](Value factor, Value zeroed) {
      if (isKnownNonFiniteConst(factor))
        return false;
      if (analysis.getState(factor).state != DeadState::DeadDirty)
        return true;
      if (Value sigArg = matchSigmoidArg(factor))
        return sigArg == zeroed;
      if (Operation *fOp = factor.getDefiningOp()) {
        if (isa<math::TanhOp, math::ErfOp>(fOp) && fOp->getOperand(0) == zeroed)
          return true;
      }
      return false;
    };
    if (demand == DeadDemand::ExactPosZero) {
      if (isFactorSafeForZero(rhs, lhs) &&
          tryDefaultPropRec(lhs, DeadDemand::ExactPosZero, muHint,
                            nextForbidInf, assumedTrueScalars, analysis,
                            domInfo, visited, depth + 1, out))
        return true;
      if (isFactorSafeForZero(lhs, rhs) &&
          tryDefaultPropRec(rhs, DeadDemand::ExactPosZero, muHint,
                            nextForbidInf, assumedTrueScalars, analysis,
                            domInfo, visited, depth + 1, out))
        return true;
      return false;
    }
    if (demand == DeadDemand::NegLarge || demand == DeadDemand::PosLarge) {
      Value input = val;
      auto target =
          scaledFill ? scaledFill : getDemandFill(val.getType(), demand);
      if (!target)
        return false;
      FloatAttr fill = invertFiniteScales(input, target);
      return fill && tryDefaultPropRec(input, demand, muHint, nextForbidInf,
                                       assumedTrueScalars, analysis, domInfo,
                                       visited, depth + 1, out, fill);
    }
    auto isSafePosScale = [&](Value v) {
      if (demand == DeadDemand::NegInf) {
        // Under FTZ, a positive subnormal flushes to 0.0 and (-inf) * 0.0 -> NaN.
        if (auto apf = getSplatFloatConstant(v))
          return apf->isNormal() && !apf->isNegative();
        return false;
      }
      return isSplatFloatPositiveFinite(v);
    };
    if (isSafePosScale(rhs))
      return tryDefaultPropRec(lhs, demand, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out);
    if (isSafePosScale(lhs))
      return tryDefaultPropRec(rhs, demand, muHint, nextForbidInf,
                               assumedTrueScalars, analysis, domInfo, visited,
                               depth + 1, out);
    return false;
  }

  // arith.maxnumf / maximumf (ReLU and monotone max accumulators)
  if (isa<arith::MaxNumFOp, arith::MaximumFOp>(def)) {
    Value lhs = def->getOperand(0), rhs = def->getOperand(1);
    if (demand == DeadDemand::ExactPosZero) {
      if (isExactPositiveZero(rhs))
        return tryDefaultPropRec(lhs, DeadDemand::NonPos, muHint, nextForbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out);
      if (isExactPositiveZero(lhs))
        return tryDefaultPropRec(rhs, DeadDemand::NonPos, muHint, nextForbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out);
    }
    if (demand == DeadDemand::PosLarge) {
      RowMaskDesc m;
      if (isDeadRowNonPos(rhs, analysis, m)) {
        RowMaskDesc nextMu =
            (muHint.isValid() && !muHint.isWildcardZero) ? muHint : m;
        if (tryDefaultPropRec(lhs, DeadDemand::PosLarge, nextMu, nextForbidInf,
                              assumedTrueScalars, analysis, domInfo, visited,
                              depth + 1, out, scaledFill))
          return true;
      }
      RowMaskDesc m2;
      if (isDeadRowNonPos(lhs, analysis, m2)) {
        RowMaskDesc nextMu =
            (muHint.isValid() && !muHint.isWildcardZero) ? muHint : m2;
        if (tryDefaultPropRec(rhs, DeadDemand::PosLarge, nextMu, nextForbidInf,
                              assumedTrueScalars, analysis, domInfo, visited,
                              depth + 1, out, scaledFill))
          return true;
      }
    }
    return false;
  }

  // arith.minnumf / minimumf
  if (isa<arith::MinNumFOp, arith::MinimumFOp>(def)) {
    if (demand == DeadDemand::NegInf || demand == DeadDemand::NegLarge ||
        demand == DeadDemand::NonPos) {
      Value lhs = def->getOperand(0), rhs = def->getOperand(1);
      auto isFiniteConst = [](Value c) {
        if (auto apf = getSplatFloatConstant(c))
          return !apf->isNaN() && !apf->isInfinity();
        return false;
      };
      if (isFiniteConst(rhs))
        return tryDefaultPropRec(lhs, demand, muHint, nextForbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out);
      if (isFiniteConst(lhs))
        return tryDefaultPropRec(rhs, demand, muHint, nextForbidInf,
                                 assumedTrueScalars, analysis, domInfo, visited,
                                 depth + 1, out);
    }
    return false;
  }

  // arith.subf
  if (auto subOp = dyn_cast<arith::SubFOp>(def)) {
    Value lhs = subOp.getLhs(), rhs = subOp.getRhs();
    if (demand == DeadDemand::NegInf || demand == DeadDemand::NegLarge ||
        demand == DeadDemand::NonPos) {
      DeadDemand lhsDem =
          (demand == DeadDemand::NonPos)
              ? (nextForbidInf ? DeadDemand::NegLarge : DeadDemand::NegInf)
              : demand;
      if (!isKnownNonFiniteConst(rhs) &&
          analysis.getState(rhs).state != DeadState::DeadDirty) {
        if (tryDefaultPropRec(lhs, lhsDem, muHint, nextForbidInf,
                              assumedTrueScalars, analysis, domInfo, visited,
                              depth + 1, out))
          return true;
      }
      RowMaskDesc lhsMu;
      bool lhsSafe = isDeadRowNonPos(lhs, analysis, lhsMu);
      if (!lhsSafe) {
        if (auto apf = getSplatFloatConstant(lhs))
          lhsSafe = !apf->isNaN() && !apf->isInfinity();
      }
      if (lhsSafe) {
        RowMaskDesc nextMu =
            (muHint.isValid() && !muHint.isWildcardZero) ? muHint : lhsMu;
        if (tryDefaultPropRec(rhs, DeadDemand::PosLarge, nextMu, nextForbidInf,
                              assumedTrueScalars, analysis, domInfo, visited,
                              depth + 1, out))
          return true;
      }
    }
    return false;
  }

  // arith.addf
  if (auto addOp = dyn_cast<arith::AddFOp>(def)) {
    if (demand == DeadDemand::NegInf || demand == DeadDemand::NegLarge ||
        demand == DeadDemand::NonPos) {
      DeadDemand sideDem =
          (demand == DeadDemand::NonPos) ? DeadDemand::NegLarge : demand;
      for (unsigned idx : {0u, 1u}) {
        Value cand = addOp->getOperand(idx);
        Value other = addOp->getOperand(1u - idx);
        if (!isKnownNonFiniteConst(other) &&
            analysis.getState(other).state != DeadState::DeadDirty) {
          if (tryDefaultPropRec(cand, sideDem, muHint, nextForbidInf,
                                assumedTrueScalars, analysis, domInfo, visited,
                                depth + 1, out))
            return true;
        }
      }
    }
    return false;
  }

  // math.fma(a, b, c)
  if (auto fmaOp = dyn_cast<math::FmaOp>(def)) {
    if (demand == DeadDemand::NegInf || demand == DeadDemand::NegLarge ||
        demand == DeadDemand::NonPos) {
      RowMaskDesc aMu;
      if (isDeadRowNonPos(fmaOp.getA(), analysis, aMu)) {
        RowMaskDesc nextMu =
            (muHint.isValid() && !muHint.isWildcardZero) ? muHint : aMu;
        DeadDemand cDem =
            (demand == DeadDemand::NonPos) ? DeadDemand::NegLarge : demand;
        if (tryDefaultPropRec(fmaOp.getC(), cDem, nextMu, nextForbidInf,
                              assumedTrueScalars, analysis, domInfo, visited,
                              depth + 1, out))
          return true;
      }
    }
    return false;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct DeadLaneDefaultPropPass
    : public impl::TritonDeadLaneDefaultPropBase<DeadLaneDefaultPropPass> {
  using impl::TritonDeadLaneDefaultPropBase<
      DeadLaneDefaultPropPass>::TritonDeadLaneDefaultPropBase;

  void emitDiagnosticJSON(FuncOp funcOp, int64_t tileM, int64_t tileN,
                          int64_t tileK, const RowMaskDesc &mask,
                          DeadState taintState, llvm::StringRef safetyVerdict,
                          llvm::StringRef safetyReason, llvm::StringRef action,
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
      J.attribute("action", action.str());
      J.attribute("rewrite_loc", rewriteLoc.str());
    });
    llvm::errs() << "\n";
  }

  void processFunc(FuncOp funcOp) {
    DeadLaneAnalysis analysis;
    analysis.run(funcOp);

    if (analysis.dotSinks.empty())
      return;

    DominanceInfo domInfo(funcOp);
    ArrayRef<Operation *> sinks = analysis.dotSinks;

    DenseMap<Operation *, DefaultPropResult> plans;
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

      if (tileM < minTileM) {
        emitDiagnosticJSON(funcOp, tileM, tileN, tileK, stA.mask, stA.state,
                           "SKIPPED", "small_tile_m", "keep_small_tile",
                           locToString(dotOp->getLoc()));
        continue;
      }

      if (stA.state == DeadState::DeadZero) {
        emitDiagnosticJSON(funcOp, tileM, tileN, tileK, stA.mask, stA.state,
                           "SKIPPED", "not_tainted", "keep_clean",
                           locToString(dotOp->getLoc()));
        continue;
      }

      if (stA.mask.isValid() && !stA.mask.isWildcardZero) {
        SafetyVerdict safety = checkDeadRowsDiscarded(dotRes, stA.mask, domInfo);
        if (!safety.discarded) {
          emitDiagnosticJSON(funcOp, tileM, tileN, tileK, stA.mask, stA.state,
                             "UNSAFE", safety.reason, "keep_unsafe",
                             locToString(dotOp->getLoc()));
          continue;
        }
      }

      DenseSet<const void *> visited;
      SmallVector<Value, 4> assumedScalars;
      DefaultPropResult propRes;
      if (tryDefaultPropRec(dotA, DeadDemand::ExactPosZero, stA.mask,
                            /*forbidInf=*/false, assumedScalars, analysis,
                            domInfo, visited, /*depth=*/0, propRes)) {
        plans.try_emplace(dotOp, std::move(propRes));
      } else {
        emitDiagnosticJSON(funcOp, tileM, tileN, tileK, stA.mask, stA.state,
                           "SKIPPED", "no_zero_overhead_site", "keep",
                           locToString(dotOp->getLoc()));
      }
    }

    // Working from the original IR also protects clean dots, which have no
    // rewrite plan. Require agreement before changing any shared default.
    DenseMap<Value, bool> compatible;
    for (const auto &[dot, plan] : plans) {
      if (plan.alreadySatisfied || compatible.count(plan.site))
        continue;
      compatible[plan.site] =
          llvm::all_of(plan.affectedDots, [&](Operation *consumer) {
            auto it = plans.find(consumer);
            return it != plans.end() && it->second.site == plan.site &&
                   it->second.fill == plan.fill &&
                   masksEquivalent(it->second.mask, plan.mask);
          });
    }
    DenseSet<Value> applied;
    for (Operation *dot : sinks) {
      auto it = plans.find(dot);
      if (it == plans.end())
        continue;
      const DefaultPropResult &plan = it->second;
      bool accepted = plan.alreadySatisfied || compatible.lookup(plan.site);
      StringRef action = plan.action;
      if (accepted && !plan.alreadySatisfied) {
        if (applied.insert(plan.site).second)
          applyDefault(plan);
        else if (action == "loop_init_pos_large")
          action = "loop_init_pos_large_shared";
      }
      auto aTy = cast<RankedTensorType>(dot->getOperand(0).getType());
      auto dTy = cast<RankedTensorType>(dot->getResult(0).getType());
      emitDiagnosticJSON(funcOp, aTy.getShape()[0], dTy.getShape()[1],
                         aTy.getShape()[1], plan.mask,
                         analysis.getState(dot->getOperand(0)).state,
                         accepted ? "DISCARDED" : "SKIPPED",
                         accepted ? "ok" : "shared_default_conflict",
                         accepted ? action : "keep", plan.rewriteLoc);
    }
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod.walk([&](FuncOp funcOp) { processFunc(funcOp); });
  }
};

} // namespace

} // namespace mlir::triton
