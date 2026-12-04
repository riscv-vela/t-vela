//===- TVelaDialect.cpp - T-Vela dialect implementation -----------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TVela/TVelaDialect.h"
#include "TVela/TVelaOps.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <cmath>
#include <limits>

using namespace mlir;
using namespace npu::tvela;

#include "TVela/TVelaDialect.cpp.inc"

#define GET_OP_CLASSES
#include "TVela/TVela.cpp.inc"

namespace {

LogicalResult verifyConfig(Operation *op, int64_t m, int64_t idx) {
  constexpr int64_t maxConfigField = 0xffff;
  if (m < 0 || m > maxConfigField || idx < 0 || idx > maxConfigField)
    return op->emitOpError("requires m and idx in the range 0..65535");
  return success();
}

LogicalResult verifyTensorType(Operation *op, Type type, StringRef name) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || tensorType.getShape() != ArrayRef<int64_t>{8} ||
      !tensorType.getElementType().isSignlessInteger(16))
    return op->emitOpError() << "requires " << name << " to be tensor<8xi16>";
  return success();
}

LogicalResult verifyMemRefType(Operation *op, Type type, StringRef name) {
  auto memRefType = dyn_cast<MemRefType>(type);
  if (!memRefType || memRefType.getShape() != ArrayRef<int64_t>{8} ||
      !memRefType.getElementType().isSignlessInteger(16))
    return op->emitOpError() << "requires " << name << " to be memref<8xi16>";
  if (!memRefType.getLayout().isIdentity())
    return op->emitOpError()
           << "requires " << name << " to have an identity layout";
  if (memRefType.getMemorySpace())
    return op->emitOpError()
           << "requires " << name << " to use the default memory space";
  return success();
}

LogicalResult verifyTernaryTensorType(Operation *op, Type type,
                                      ArrayRef<int64_t> shape, StringRef name) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || tensorType.getShape() != shape ||
      !tensorType.getElementType().isSignlessInteger(8)) {
    auto expected =
        RankedTensorType::get(shape, IntegerType::get(op->getContext(), 8));
    return op->emitOpError() << "requires " << name << " to be " << expected;
  }
  return success();
}

LogicalResult verifyTernaryMemRefType(Operation *op, Type type,
                                      ArrayRef<int64_t> shape, StringRef name) {
  auto memRefType = dyn_cast<MemRefType>(type);
  if (!memRefType || memRefType.getShape() != shape ||
      !memRefType.getElementType().isSignlessInteger(8)) {
    auto expected =
        MemRefType::get(shape, IntegerType::get(op->getContext(), 8));
    return op->emitOpError() << "requires " << name << " to be " << expected;
  }
  if (!memRefType.getLayout().isIdentity())
    return op->emitOpError()
           << "requires " << name << " to have an identity layout";
  if (memRefType.getMemorySpace())
    return op->emitOpError()
           << "requires " << name << " to use the default memory space";
  return success();
}

LogicalResult verifyAttention(Operation *op, Type q, Type k, Type v,
                              Type result, StringRef target, int64_t queryBase,
                              double scale, int64_t profilerFlags,
                              int64_t traceCapacity, bool buffers) {
  SmallVector<ShapedType> types;
  SmallVector<Type> operandTypes{q, k, v, result};
  const StringRef names[] = {"q", "k", "v", "output"};
  for (auto [type, name] : llvm::zip(operandTypes, names)) {
    auto shaped = dyn_cast<ShapedType>(type);
    if (!shaped || !shaped.hasRank() || shaped.getRank() != 2 ||
        !shaped.hasStaticShape() || shaped.getDimSize(0) <= 0 ||
        shaped.getDimSize(1) <= 0)
      return op->emitOpError() << "requires " << name
                               << " to have a positive static rank-2 shape";
    if (shaped.getDimSize(0) > std::numeric_limits<int32_t>::max() ||
        shaped.getDimSize(1) > std::numeric_limits<int32_t>::max())
      return op->emitOpError("requires dimensions no larger than INT32_MAX");
    bool output = name == "output";
    if (output ? !shaped.getElementType().isF32()
               : !shaped.getElementType().isBF16())
      return op->emitOpError("requires BF16 q/k/v and FP32 output");
    if (buffers) {
      auto memref = dyn_cast<MemRefType>(type);
      if (!memref || !memref.getLayout().isIdentity() ||
          memref.getMemorySpace())
        return op->emitOpError(
            "requires identity-layout buffers in default memory space");
    }
    types.push_back(shaped);
  }
  int64_t queries = types[0].getDimSize(0);
  int64_t sequence = types[1].getDimSize(0);
  int64_t dimension = types[0].getDimSize(1);
  if (types[1].getDimSize(1) != dimension ||
      types[2].getShape() != types[1].getShape() ||
      types[3].getShape() != types[0].getShape())
    return op->emitOpError("requires q/output=[Q,D] and k/v=[S,D]");
  if (target != "1x16" && target != "4x8")
    return op->emitOpError("requires target to be '1x16' or '4x8'");
  if (queryBase < 0 || queryBase > sequence || queries > sequence - queryBase)
    return op->emitOpError("requires 0 <= query_base and query_base + Q <= S");
  if (!std::isfinite(scale) || scale <= 0)
    return op->emitOpError("requires a finite positive attention scale");
  if (profilerFlags < 0 || profilerFlags > 15)
    return op->emitOpError("requires profiler_flags to be in [0, 15]");
  if (traceCapacity < 0 || ((profilerFlags & 2) && traceCapacity == 0))
    return op->emitOpError(
        "requires positive trace_capacity when Gemmini trace is enabled");
  if (traceCapacity == std::numeric_limits<int64_t>::max())
    return op->emitOpError(
        "trace_capacity must leave room for the guard record");
  return success();
}

} // namespace

void TVelaDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TVela/TVela.cpp.inc"
      >();
}

LogicalResult VFRopeQ15ChunkOp::verify() {
  if (failed(verifyTensorType(getOperation(), getInput().getType(), "input")) ||
      failed(verifyTensorType(getOperation(), getResult().getType(), "result")))
    return failure();
  return verifyConfig(getOperation(), getM(), getIdx());
}

LogicalResult VFRopeQ15ChunkBufferOp::verify() {
  if (failed(verifyMemRefType(getOperation(), getInput().getType(), "input")) ||
      failed(verifyMemRefType(getOperation(), getOutput().getType(), "output")))
    return failure();
  return verifyConfig(getOperation(), getM(), getIdx());
}

LogicalResult TernaryMatmulOp::verify() {
  if (failed(verifyTernaryTensorType(getOperation(), getLhs().getType(),
                                     {1, 64}, "lhs")) ||
      failed(verifyTernaryTensorType(getOperation(), getPackedRhs().getType(),
                                     {64, 16}, "packed_rhs")) ||
      failed(verifyTernaryTensorType(getOperation(), getResult().getType(),
                                     {1, 64}, "result")))
    return failure();
  return success();
}

LogicalResult TernaryMatmulBufferOp::verify() {
  if (failed(verifyTernaryMemRefType(getOperation(), getLhs().getType(),
                                     {1, 64}, "lhs")) ||
      failed(verifyTernaryMemRefType(getOperation(), getPackedRhs().getType(),
                                     {64, 16}, "packed_rhs")) ||
      failed(verifyTernaryMemRefType(getOperation(), getOutput().getType(),
                                     {1, 64}, "output")))
    return failure();
  return success();
}

// A page-packed RHS is the whole packed weight (its layout depends on the
// full logical width), never a slice; a block of it is addressed by element
// offsets within the logical [K, N] matrix. Offsets apply only to a packed
// RHS (an ordinary RHS is sliced like any view).
static LogicalResult verifyMatmulBlock(Operation *op, Type lhsType,
                                       Value rhs, Type resultType,
                                       bool transpose, bool packed,
                                       int64_t offsetK, int64_t offsetN) {
  if (offsetK < 0 || offsetN < 0)
    return op->emitOpError("RHS block offsets must be nonnegative");
  if (!packed) {
    if (offsetK || offsetN)
      return op->emitOpError(
          "RHS block offsets require a page-packed RHS; slice an ordinary RHS");
    return success();
  }
  if (transpose)
    return op->emitOpError("a page-packed RHS is stored [K, N] (no transpose)");
  if (Operation *def = rhs.getDefiningOp())
    if (def->getName().getStringRef() == "tensor.extract_slice" ||
        def->getName().getStringRef() == "memref.subview")
      return op->emitOpError(
          "a page-packed RHS must be the whole packed weight; address a block "
          "with rhs_block_offset_k/n instead of slicing it");
  auto lhs = cast<ShapedType>(lhsType);
  auto right = cast<ShapedType>(rhs.getType());
  auto result = cast<ShapedType>(resultType);
  if (lhs.hasStaticShape() && right.hasStaticShape() && result.hasStaticShape() &&
      (offsetK + lhs.getDimSize(1) > right.getDimSize(0) ||
       offsetN + result.getDimSize(1) > right.getDimSize(1)))
    return op->emitOpError("RHS block [")
           << offsetK << ", " << offsetN << "] + [" << lhs.getDimSize(1) << ", "
           << result.getDimSize(1) << "] exceeds the packed RHS "
           << right.getDimSize(0) << "x" << right.getDimSize(1);
  return success();
}

LogicalResult MatmulOp::verify() {
  return verifyMatmulBlock(getOperation(), getLhs().getType(), getRhs(),
                           getResult().getType(), getTransposeRhs(),
                           getPagePackedRhs(), getRhsBlockOffsetK(),
                           getRhsBlockOffsetN());
}

LogicalResult MatmulBufferOp::verify() {
  return verifyMatmulBlock(getOperation(), getLhs().getType(), getRhs(),
                           getOutput().getType(), getTransposeRhs(),
                           getPagePackedRhs(), getRhsBlockOffsetK(),
                           getRhsBlockOffsetN());
}

LogicalResult AttentionOp::verify() {
  return verifyAttention(
      getOperation(), getQ().getType(), getK().getType(), getV().getType(),
      getResult().getType(), getTarget(), getQueryBaseAttr().getInt(),
      getScale().convertToDouble(), getProfilerFlagsAttr().getInt(),
      getTraceCapacityAttr().getInt(), false);
}

LogicalResult AttentionBufferOp::verify() {
  return verifyAttention(
      getOperation(), getQ().getType(), getK().getType(), getV().getType(),
      getOutput().getType(), getTarget(), getQueryBaseAttr().getInt(),
      getScale().convertToDouble(), getProfilerFlagsAttr().getInt(),
      getTraceCapacityAttr().getInt(), true);
}

namespace {
// q [1,H,1,D] (or [H,D]), k/v [1,Hkv,S,D] (or [Hkv,S,D]) with H % Hkv == 0,
// output like q with V's width, FP32 (or BF16 on tensors).
LogicalResult verifyDecodeAttention(Operation *op, Type q, Type k, Type v,
                                    Type output, int64_t kvBlock,
                                    bool buffers) {
  auto shaped = [](Type type) { return dyn_cast<ShapedType>(type); };
  auto qt = shaped(q), kt = shaped(k), vt = shaped(v), ot = shaped(output);
  auto lead = [](ShapedType type, int64_t keep) {
    return llvm::all_of(type.getShape().drop_back(keep),
                        [](int64_t n) { return n == 1; });
  };
  if (!qt || !kt || !vt || !ot || !qt.hasStaticShape() ||
      !kt.hasStaticShape() || !vt.hasStaticShape() || !ot.hasStaticShape() ||
      qt.getRank() < 2 || kt.getRank() < 3 || kt.getRank() != vt.getRank() ||
      !qt.getElementType().isBF16() || !kt.getElementType().isBF16() ||
      !vt.getElementType().isBF16())
    return op->emitOpError("requires static BF16 Q [1,H,1,D] and K/V caches "
                           "[1,Hkv,S_max,D]");
  int64_t rank = qt.getRank();
  bool queryShape = rank == 2 || (rank == 4 && qt.getDimSize(0) == 1 &&
                                  qt.getDimSize(2) == 1);
  int64_t heads = qt.getDimSize(rank == 2 ? 0 : 1), width = qt.getShape().back();
  int64_t kvHeads = kt.getDimSize(kt.getRank() - 3);
  int64_t capacity = kt.getDimSize(kt.getRank() - 2);
  if (!queryShape || !lead(kt, 3) || kt.getShape() != vt.getShape() ||
      kt.getShape().back() != width || heads <= 0 || kvHeads <= 0 ||
      heads % kvHeads || capacity <= 0 || kvBlock < 0 || kvBlock > capacity)
    return op->emitOpError("requires one query token per head, H divisible "
                           "by Hkv and a KV block of at most S_max");
  if (ot.getShape() != qt.getShape() ||
      !(ot.getElementType().isF32() ||
        (!buffers && ot.getElementType().isBF16())))
    return op->emitOpError("result must have Q's shape and be FP32 (or BF16 "
                           "on tensors)");
  return success();
}
} // namespace

namespace {
// q [.., H, M, D], k/v [.., Hkv, S, D] BF16 with equal leading dimensions
// and H % Hkv == 0, output [.., H, M, N] FP32 (BF16 on tensors); positive
// blocks; causal needs S >= M and q_block <= kv_block, or with a query
// offset P (a chunk after P cached keys) S >= P + M and any blocks.
LogicalResult verifyPrefillAttention(Operation *op, Type q, Type k, Type v,
                                     Type output, bool causal, int64_t qBlock,
                                     int64_t kvBlock, int64_t offset,
                                     bool buffers) {
  auto qt = dyn_cast<ShapedType>(q), kt = dyn_cast<ShapedType>(k),
       vt = dyn_cast<ShapedType>(v), ot = dyn_cast<ShapedType>(output);
  if (!qt || !kt || !vt || !ot || !qt.hasStaticShape() ||
      !kt.hasStaticShape() || !vt.hasStaticShape() || !ot.hasStaticShape() ||
      qt.getRank() < 2 || kt.getRank() != qt.getRank() ||
      vt.getRank() != qt.getRank() || ot.getRank() != qt.getRank() ||
      !qt.getElementType().isBF16() || !kt.getElementType().isBF16() ||
      !vt.getElementType().isBF16() ||
      !(ot.getElementType().isF32() ||
        (!buffers && ot.getElementType().isBF16())))
    return op->emitOpError("requires static BF16 Q/K/V and an FP32 output "
                           "(or BF16 on tensors) of one rank");
  int64_t rank = qt.getRank();
  int64_t heads = rank > 2 ? qt.getDimSize(rank - 3) : 1;
  int64_t kvHeads = rank > 2 ? kt.getDimSize(rank - 3) : 1;
  int64_t rows = qt.getDimSize(rank - 2), keys = kt.getDimSize(rank - 2);
  auto batch = [&](ShapedType type) {
    return type.getShape().drop_back(std::min<int64_t>(3, rank));
  };
  if (batch(qt) != batch(kt) ||
      kt.getShape().drop_back() != vt.getShape().drop_back() ||
      kt.getShape().back() != qt.getShape().back() || heads <= 0 ||
      kvHeads <= 0 || heads % kvHeads || rows <= 0 || keys <= 0 ||
      ot.getShape().drop_back() != qt.getShape().drop_back() ||
      ot.getShape().back() != vt.getShape().back())
    return op->emitOpError("requires Q [..,H,M,D], K/V [..,Hkv,S,D] with H "
                           "divisible by Hkv and output [..,H,M,N]");
  if (offset < 0 || (offset && (!causal || keys < offset + rows)))
    return op->emitOpError("a query offset P needs causal attention and "
                           "S >= P + M");
  if (qBlock <= 0 || kvBlock <= 0 ||
      (causal && !offset && (qBlock > kvBlock || keys < rows)))
    return op->emitOpError("requires positive blocks; causal attention needs "
                           "a query block of at most the KV block and S >= M");
  return success();
}
} // namespace

LogicalResult PrefillAttentionOp::verify() {
  return verifyPrefillAttention(getOperation(), getQ().getType(),
                                getK().getType(), getV().getType(),
                                getResult().getType(), getCausal(),
                                getQBlock(), getKvBlock(), getQueryOffset(),
                                false);
}

LogicalResult PrefillAttentionBufferOp::verify() {
  return verifyPrefillAttention(getOperation(), getQ().getType(),
                                getK().getType(), getV().getType(),
                                getOutput().getType(), getCausal(),
                                getQBlock(), getKvBlock(), getQueryOffset(),
                                true);
}

LogicalResult DecodeAttentionOp::verify() {
  return verifyDecodeAttention(getOperation(), getQ().getType(),
                               getK().getType(), getV().getType(),
                               getResult().getType(), getKvBlock(), false);
}

LogicalResult DecodeAttentionBufferOp::verify() {
  return verifyDecodeAttention(getOperation(), getQ().getType(),
                               getK().getType(), getV().getType(),
                               getOutput().getType(), getKvBlock(), true);
}

namespace {
LogicalResult verifyVpu(Operation *op, Type output, bool buffers) {
  auto input = dyn_cast<ShapedType>(op->getOperand(0).getType());
  auto result = dyn_cast<ShapedType>(output);
  // A host result may be BF16 (the VPU rounds FP32 lanes in its store path,
  // like Gemmini's full_C=false move-out). Resident ACC results stay FP32.
  bool resident = false;
  if (auto memref = dyn_cast<MemRefType>(output))
    resident = buffers && memref.getMemorySpaceAsInt() != 0;
  if (auto memory = op->getAttrOfType<IntegerAttr>("memory"))
    resident |= !buffers && memory.getInt() != 0;
  if (!input || !input.hasRank() || input.getRank() < 1 ||
      !input.hasStaticShape() || !input.getElementType().isF32() ||
      llvm::any_of(input.getShape(), [](int64_t n) { return n <= 0; }) ||
      !result || result.getShape() != input.getShape() ||
      !(result.getElementType().isF32() ||
        (result.getElementType().isBF16() && !resident)))
    return op->emitOpError(
        "requires matching positive static FP32 input/output shapes "
        "(a host output may be BF16)");
  uint64_t elements = 1;
  for (int64_t n : input.getShape()) {
    if (uint64_t(n) > UINT32_MAX / elements)
      return op->emitOpError(
          "element count exceeds the 32-bit VPU address space");
    elements *= n;
  }
  for (auto [index, type] : llvm::enumerate(op->getOperandTypes())) {
    auto shaped = dyn_cast<ShapedType>(type);
    if (!shaped || !shaped.hasStaticShape() ||
        llvm::any_of(shaped.getShape(), [](int64_t n) { return n <= 0; }))
      return op->emitOpError("requires positive static operand shapes");
    if (buffers) {
      auto memref = dyn_cast<MemRefType>(type);
      // RoPE/permute address their input and output by rows, elementwise
      // programs every operand: a row view (contiguous rows with one stride,
      // e.g. a fused-projection column slice or a KV-cache row view) needs
      // no copy.
      bool rows = false;
      bool elementwise =
          isa<ReluBufferOp, SigmoidBufferOp, TanhBufferOp, GeluBufferOp,
              SiluBufferOp, NegBufferOp, CopyBufferOp, AddBufferOp, MulBufferOp,
              SwigluBufferOp>(op);
      if (memref && memref.getMemorySpaceAsInt() == 0 &&
          ((isa<RopeBufferOp, PermuteBufferOp>(op) &&
            (index == 0 || index + 1 == op->getNumOperands())) ||
           elementwise)) {
        SmallVector<int64_t> strides;
        int64_t offset;
        rows = succeeded(getStridesAndOffset(memref, strides, offset)) &&
               strides.back() == 1;
      }
      if (!memref || (!memref.getLayout().isIdentity() && !rows) ||
          (memref.getMemorySpaceAsInt() != 0 &&
           !(op->hasAttr("block_fused") &&
             memref.getMemorySpaceAsInt() == 1 &&
             isa<ReluBufferOp, SigmoidBufferOp, TanhBufferOp, GeluBufferOp,
                 SiluBufferOp, NegBufferOp, CopyBufferOp, AddBufferOp,
                 MulBufferOp, SwigluBufferOp>(op))))
        return op->emitOpError(
            "requires identity-layout host buffers or block-fused ACC operands");
    }
  }
  StringRef name = op->getName().getStringRef();
  bool permute = name.contains("permute");
  for (unsigned i = 1; i < op->getNumOperands() - unsigned(buffers); ++i) {
    auto operand = cast<ShapedType>(op->getOperand(i).getType());
    if (permute ? !operand.getElementType().isSignlessInteger(32)
                : !operand.getElementType().isF32())
      return op->emitOpError(
          "requires FP32 operands (permute indices use raw i32)");
    if (name.contains("rope") && operand.getRank() == input.getRank()) {
      if (operand.getShape().back() != input.getShape().back())
        return op->emitOpError("RoPE angles require the input width");
      for (int64_t axis = 0; axis + 1 < input.getRank(); ++axis)
        if (operand.getDimSize(axis) != 1 &&
            operand.getDimSize(axis) != input.getDimSize(axis))
          return op->emitOpError("RoPE angle dimensions must match or broadcast");
    } else if (name.contains("rms_norm") || name.contains("final_norm") ||
               name.contains("rope") || permute) {
      if (operand.getRank() != 1 ||
          operand.getDimSize(0) != input.getShape().back())
        return op->emitOpError(
            "requires a shared last-dimension parameter vector");
    } else if (name.contains("batch_norm")) {
      if (input.getRank() < 2 || operand.getRank() != 1 ||
          operand.getDimSize(0) != input.getDimSize(1))
        return op->emitOpError(
            "requires N,C,... input and C-element parameters");
    } else if (operand.getShape() != input.getShape()) {
      return op->emitOpError("requires same-shape elementwise operands; "
                             "broadcasting must be explicit");
    }
  }
  if (auto epsilon = op->getAttrOfType<FloatAttr>("epsilon"))
    if (!std::isfinite(epsilon.getValueAsDouble()) ||
        epsilon.getValueAsDouble() <= 0)
      return op->emitOpError("requires a finite positive epsilon");
  if (name.contains("rope") && input.getShape().back() % 2)
    return op->emitOpError("RoPE requires an even last dimension");
  return success();
}
} // namespace

LogicalResult SoftmaxOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult SoftmaxBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult ReluOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult ReluBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult SigmoidOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult SigmoidBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult TanhOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult TanhBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult GeluOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult GeluBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult SiluOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult SiluBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult NegOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult NegBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult CopyOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult CopyBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult AddOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult AddBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult MulOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult MulBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult SwigluOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult SwigluBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult RmsNormOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult RmsNormBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult FinalNormOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult FinalNormBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult BatchNormOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult BatchNormBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult RopeOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult RopeBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

LogicalResult PermuteOp::verify() {
  return verifyVpu(getOperation(), getResult().getType(), false);
}

LogicalResult PermuteBufferOp::verify() {
  return verifyVpu(getOperation(), getOutput().getType(), true);
}

namespace {
// Online RMSNorm statistics and normalization: an FP32 [rows, chunk]
// matrix, [rows] sums, and (normalization) a weight covering the chunk's
// columns of a row of `columns`.
LogicalResult verifyOnlineNorm(Operation *op, ShapedType input,
                               ShapedType sums, ShapedType weight,
                               int64_t columns, int64_t columnOffset,
                               double epsilon) {
  if (!input.hasStaticShape() || !sums.hasStaticShape() ||
      input.getDimSize(0) <= 0 || input.getDimSize(1) <= 0 ||
      sums.getDimSize(0) != input.getDimSize(0))
    return op->emitOpError("requires a static [rows, chunk] input and [rows] "
                           "sums");
  if (!weight)
    return success();
  if (!weight.hasStaticShape() || columnOffset < 0 ||
      columnOffset + input.getDimSize(1) > columns ||
      weight.getDimSize(0) != columns)
    return op->emitOpError("requires a [columns] weight covering the chunk");
  if (!std::isfinite(epsilon) || epsilon <= 0)
    return op->emitOpError("requires a finite positive epsilon");
  return success();
}
} // namespace

LogicalResult RowSumSquaresOp::verify() {
  if (getAccumulator() && getAccumulator().getType() != getSums().getType())
    return emitOpError("accumulator and sums types differ");
  return verifyOnlineNorm(getOperation(), getInput().getType(),
                          getSums().getType(), nullptr, 0, 0, 1);
}

LogicalResult RowSumSquaresBufferOp::verify() {
  return verifyOnlineNorm(getOperation(), getInput().getType(),
                          getSums().getType(), nullptr, 0, 0, 1);
}

LogicalResult RmsScaleOp::verify() {
  if (getResult().getType() != getInput().getType())
    return emitOpError("result and input types differ");
  return verifyOnlineNorm(getOperation(), getInput().getType(),
                          getSums().getType(), getWeight().getType(),
                          getColumns(), getColumnOffset(),
                          getEpsilon().convertToDouble());
}

LogicalResult RmsScaleBufferOp::verify() {
  if (getOutput().getType().getShape() != getInput().getType().getShape())
    return emitOpError("output and input shapes differ");
  return verifyOnlineNorm(getOperation(), getInput().getType(),
                          getSums().getType(), getWeight().getType(),
                          getColumns(), getColumnOffset(),
                          getEpsilon().convertToDouble());
}
