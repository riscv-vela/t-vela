//===- BufferizableOpInterfaceImpl.cpp - T-Vela bufferization -----------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TVela/BufferizableOpInterfaceImpl.h"

#include "TVela/TVelaDialect.h"
#include "TVela/TVelaOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/DialectRegistry.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::bufferization;
using namespace npu::tvela;

namespace {

// A view whose strides and offset already equal the dense layout's (e.g. a
// leading row slice of a table, or a reshape of a dense buffer) is the same
// memory as a dense buffer: cast it instead of copying.
// A static row view: rows of contiguous elements with one row stride (at
// least the width) and any offset, e.g. a column slice of a fused matmul
// result. Lowerings that address rows directly accept it without a copy.
bool rowView(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (type.getRank() < 1 || !type.hasStaticShape() ||
      failed(getStridesAndOffset(type, strides, offset)) ||
      strides.back() != 1 || llvm::any_of(strides, ShapedType::isDynamic))
    return false;
  int64_t columns = type.getShape().back(), rows = 1, rowStride = columns;
  bool first = true;
  for (int64_t axis = type.getRank() - 2; axis >= 0; --axis) {
    if (type.getDimSize(axis) == 1)
      continue;
    if (first)
      rowStride = strides[axis];
    else if (strides[axis] != rowStride * rows)
      return false;
    first = false;
    rows *= type.getDimSize(axis);
  }
  return rowStride >= columns;
}

Value castIfDense(RewriterBase &rewriter, Location loc, Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  if (type.getLayout().isIdentity())
    return buffer;
  auto dense = MemRefType::get(type.getShape(), type.getElementType(),
                               MemRefLayoutAttrInterface{},
                               type.getMemorySpace());
  SmallVector<int64_t> strides, denseStrides;
  int64_t offset, denseOffset;
  if (!type.hasStaticShape() ||
      failed(getStridesAndOffset(type, strides, offset)) ||
      failed(getStridesAndOffset(dense, denseStrides, denseOffset)) ||
      strides != denseStrides || offset != denseOffset)
    return Value();
  return rewriter.create<memref::CastOp>(loc, dense, buffer);
}

struct VFRopeQ15ChunkOpInterface
    : public BufferizableOpInterface::ExternalModel<VFRopeQ15ChunkOpInterface,
                                                    VFRopeQ15ChunkOp> {
  bool bufferizesToAllocation(Operation *op, Value value) const { return true; }

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return true;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return false;
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  AliasingOpOperandList
  getAliasingOpOperands(Operation *op, Value value,
                        const AnalysisState &state) const {
    return {};
  }

  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto ropeOp = cast<VFRopeQ15ChunkOp>(op);
    auto inputType = bufferization::getBufferType(ropeOp.getInput(), options,
                                                  invocationStack);
    if (failed(inputType))
      return failure();
    auto resultType = cast<RankedTensorType>(ropeOp.getResult().getType());
    return MemRefType::get(resultType.getShape(), resultType.getElementType(),
                           MemRefLayoutAttrInterface(),
                           inputType->getMemorySpace());
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto ropeOp = cast<VFRopeQ15ChunkOp>(op);
    FailureOr<Value> inputBuffer =
        getBuffer(rewriter, ropeOp.getInput(), options);
    if (failed(inputBuffer))
      return failure();

    auto inputType = cast<MemRefType>(inputBuffer->getType());
    auto outputType = MemRefType::get(
        inputType.getShape(), inputType.getElementType(),
        MemRefLayoutAttrInterface(), inputType.getMemorySpace());
    FailureOr<Value> outputBuffer = options.createAlloc(
        rewriter, ropeOp.getLoc(), outputType, ValueRange());
    if (failed(outputBuffer))
      return failure();

    rewriter.create<VFRopeQ15ChunkBufferOp>(ropeOp.getLoc(), *inputBuffer,
                                            *outputBuffer, ropeOp.getMAttr(),
                                            ropeOp.getIdxAttr());
    replaceOpWithBufferizedValues(rewriter, op, *outputBuffer);
    return success();
  }
};

struct TernaryMatmulOpInterface
    : public BufferizableOpInterface::ExternalModel<TernaryMatmulOpInterface,
                                                    TernaryMatmulOp> {
  bool bufferizesToAllocation(Operation *op, Value value) const { return true; }

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return true;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return false;
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  AliasingOpOperandList
  getAliasingOpOperands(Operation *op, Value value,
                        const AnalysisState &state) const {
    return {};
  }

  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto matmulOp = cast<TernaryMatmulOp>(op);
    auto lhsType = bufferization::getBufferType(matmulOp.getLhs(), options,
                                                invocationStack);
    if (failed(lhsType))
      return failure();
    auto resultType = cast<RankedTensorType>(matmulOp.getResult().getType());
    return MemRefType::get(resultType.getShape(), resultType.getElementType(),
                           MemRefLayoutAttrInterface(),
                           lhsType->getMemorySpace());
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto matmulOp = cast<TernaryMatmulOp>(op);
    FailureOr<Value> lhsBuffer =
        getBuffer(rewriter, matmulOp.getLhs(), options);
    FailureOr<Value> packedRhsBuffer =
        getBuffer(rewriter, matmulOp.getPackedRhs(), options);
    if (failed(lhsBuffer) || failed(packedRhsBuffer))
      return failure();

    auto lhsType = cast<MemRefType>(lhsBuffer->getType());
    auto resultType = cast<RankedTensorType>(matmulOp.getResult().getType());
    auto outputType =
        MemRefType::get(resultType.getShape(), resultType.getElementType(),
                        MemRefLayoutAttrInterface(), lhsType.getMemorySpace());
    FailureOr<Value> outputBuffer = options.createAlloc(
        rewriter, matmulOp.getLoc(), outputType, ValueRange());
    if (failed(outputBuffer))
      return failure();

    rewriter.create<TernaryMatmulBufferOp>(matmulOp.getLoc(), *lhsBuffer,
                                           *packedRhsBuffer, *outputBuffer);
    replaceOpWithBufferizedValues(rewriter, op, *outputBuffer);
    return success();
  }
};

struct AttentionOpInterface
    : public BufferizableOpInterface::ExternalModel<
          AttentionOpInterface, AttentionOp> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }

  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto attention = cast<AttentionOp>(op);
    auto qType = bufferization::getBufferType(attention.getQ(), options,
                                              invocationStack);
    if (failed(qType))
      return failure();
    auto result = cast<RankedTensorType>(attention.getResult().getType());
    return MemRefType::get(result.getShape(), result.getElementType(),
                           MemRefLayoutAttrInterface(),
                           qType->getMemorySpace());
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto attention = cast<AttentionOp>(op);
    auto q = getBuffer(rewriter, attention.getQ(), options);
    auto k = getBuffer(rewriter, attention.getK(), options);
    auto v = getBuffer(rewriter, attention.getV(), options);
    if (failed(q) || failed(k) || failed(v))
      return failure();

    // A head selected from a batched tensor normally bufferizes to a subview
    // with a nonzero offset. The hardware commands use dense addresses, so
    // materialize such views rather than silently discarding their offset.
    auto makeDense = [&](Value buffer) -> FailureOr<Value> {
      auto type = cast<MemRefType>(buffer.getType());
      if (type.getLayout().isIdentity())
        return buffer;
      auto denseType =
          MemRefType::get(type.getShape(), type.getElementType(),
                          MemRefLayoutAttrInterface(), type.getMemorySpace());
      auto dense = options.createAlloc(rewriter, attention.getLoc(), denseType,
                                       ValueRange());
      if (failed(dense) || failed(options.createMemCpy(
                               rewriter, attention.getLoc(), buffer, *dense)))
        return failure();
      return *dense;
    };
    q = makeDense(*q);
    k = makeDense(*k);
    v = makeDense(*v);
    if (failed(q) || failed(k) || failed(v))
      return failure();
    auto inputType = cast<MemRefType>(q->getType());
    auto result = cast<RankedTensorType>(attention.getResult().getType());
    auto outputType = MemRefType::get(
        result.getShape(), result.getElementType(), MemRefLayoutAttrInterface(),
        inputType.getMemorySpace());
    auto output = options.createAlloc(rewriter, attention.getLoc(), outputType,
                                      ValueRange());
    if (failed(output))
      return failure();
    rewriter.create<AttentionBufferOp>(attention.getLoc(), TypeRange{},
                                ValueRange{*q, *k, *v, *output},
                                attention->getAttrs());
    replaceOpWithBufferizedValues(rewriter, op, *output);
    return success();
  }
};

// Decode attention reads Q and the caches where they are: the caches are
// whole function-argument buffers addressed per block at execution time,
// so they are never copied (unlike AttentionOp's dense head views).
struct DecodeAttentionOpInterface
    : public BufferizableOpInterface::ExternalModel<DecodeAttentionOpInterface,
                                                    DecodeAttentionOp> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }
  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto decode = cast<DecodeAttentionOp>(op);
    auto qType =
        bufferization::getBufferType(decode.getQ(), options, invocationStack);
    if (failed(qType))
      return failure();
    auto result = cast<RankedTensorType>(decode.getResult().getType());
    return MemRefType::get(result.getShape(), result.getElementType(),
                           MemRefLayoutAttrInterface(),
                           qType->getMemorySpace());
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto decode = cast<DecodeAttentionOp>(op);
    if (!isa<IndexType>(decode.getLength().getType()))
      return op->emitOpError(
          "requires an index length (run lower-tvela-attention first)");
    auto q = getBuffer(rewriter, decode.getQ(), options);
    auto k = getBuffer(rewriter, decode.getK(), options);
    auto v = getBuffer(rewriter, decode.getV(), options);
    if (failed(q) || failed(k) || failed(v))
      return failure();
    auto result = cast<RankedTensorType>(decode.getResult().getType());
    auto outputType = MemRefType::get(
        result.getShape(), result.getElementType(), MemRefLayoutAttrInterface(),
        cast<MemRefType>(q->getType()).getMemorySpace());
    auto output =
        options.createAlloc(rewriter, op->getLoc(), outputType, ValueRange());
    if (failed(output))
      return failure();
    rewriter.create<DecodeAttentionBufferOp>(
        op->getLoc(), TypeRange{},
        ValueRange{*q, *k, *v, *output, decode.getLength()},
        decode->getAttrs());
    replaceOpWithBufferizedValues(rewriter, op, *output);
    return success();
  }
};

// Prefill attention reads Q, K and V where they are (head and block views
// at execution time, no dense copies) and allocates its FP32 output.
struct PrefillAttentionOpInterface
    : public BufferizableOpInterface::ExternalModel<PrefillAttentionOpInterface,
                                                    PrefillAttentionOp> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }
  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto prefill = cast<PrefillAttentionOp>(op);
    auto qType =
        bufferization::getBufferType(prefill.getQ(), options, invocationStack);
    if (failed(qType))
      return failure();
    auto result = cast<RankedTensorType>(prefill.getResult().getType());
    return MemRefType::get(result.getShape(), result.getElementType(),
                           MemRefLayoutAttrInterface(),
                           qType->getMemorySpace());
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto prefill = cast<PrefillAttentionOp>(op);
    auto q = getBuffer(rewriter, prefill.getQ(), options);
    auto k = getBuffer(rewriter, prefill.getK(), options);
    auto v = getBuffer(rewriter, prefill.getV(), options);
    if (failed(q) || failed(k) || failed(v))
      return failure();
    auto result = cast<RankedTensorType>(prefill.getResult().getType());
    auto outputType = MemRefType::get(
        result.getShape(), result.getElementType(), MemRefLayoutAttrInterface(),
        cast<MemRefType>(q->getType()).getMemorySpace());
    auto output =
        options.createAlloc(rewriter, op->getLoc(), outputType, ValueRange());
    if (failed(output))
      return failure();
    rewriter.create<PrefillAttentionBufferOp>(
        op->getLoc(), TypeRange{}, ValueRange{*q, *k, *v, *output},
        prefill->getAttrs());
    replaceOpWithBufferizedValues(rewriter, op, *output);
    return success();
  }
};

// Matmul and store allocate host outputs; fused intermediates use standard
// memrefs in ACC or VPU-state memory, with addresses assigned by lowering.
template <typename OpTy, typename BufferOpTy>
struct TensorOpInterface : public BufferizableOpInterface::ExternalModel<
                               TensorOpInterface<OpTy, BufferOpTy>, OpTy> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }
  FailureOr<BaseMemRefType> getBufferType(Operation *op, Value value,
                                          const BufferizationOptions &,
                                          SmallVector<Value> &) const {
    auto type = cast<RankedTensorType>(value.getType());
    unsigned space = cast<OpTy>(op).getMemory();
    if (space > 1)
      return op->emitOpError("memory must be 0 (host) or 1 (ACC)"), failure();
    if constexpr (std::is_same_v<OpTy, OnlineSoftmaxOp> ||
                  std::is_same_v<OpTy, RowRescaleOp>)
      if (space != 1)
        return op->emitOpError("online softmax and rescale require ACC results"),
               failure();
    if constexpr (std::is_same_v<OpTy, OnlineSoftmaxOp>)
      if (cast<OpResult>(value).getResultNumber())
        space = 2;
    return MemRefType::get(
        type.getShape(), type.getElementType(), MemRefLayoutAttrInterface{},
        IntegerAttr::get(IntegerType::get(op->getContext(), 64), space));
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto loc = op->getLoc();
    SmallVector<Value> inputs, outputs;
    for (Value value : op->getOperands()) {
      auto buffer = getBuffer(rewriter, value, options);
      if (failed(buffer))
        return failure();
      auto type = cast<MemRefType>(buffer->getType());
      Type element = type.getElementType();
      bool bf16 = std::is_same_v<OpTy, MatmulOp> &&
                  inputs.size() < 2 && !type.getMemorySpaceAsInt();
      // An FP32 A operand stays FP32: after placement, lower-gemmini either
      // keeps it in ACC or has its producer write the BF16 host copy.
      if (bf16 && inputs.empty() && type.getElementType().isF32())
        bf16 = false;
      if (bf16)
        element = rewriter.getBF16Type();
      if (type.getMemorySpaceAsInt() && !type.getLayout().isIdentity())
        return op->emitOpError("resident buffers cannot be copied by the CPU");
      bool contiguousView = false;
      if constexpr (std::is_same_v<OpTy, MatmulOp>) {
        // Host BF16 operands are addressed by row (rows may be strided).
        if (!type.getMemorySpaceAsInt() && inputs.size() < 2 &&
            type.getRank() == 2 && type.getElementType().isBF16() &&
            !cast<OpTy>(op).getPagePackedRhs() && rowView(type))
          contiguousView = true;
        // Resident (ACC output) matmuls address host rows the same way, so
        // block-fused weight blocks are read in place.
        if (cast<OpTy>(op).getMemory() == 1 && type.getRank() == 2 &&
            type.getElementType().isBF16()) {
          SmallVector<int64_t> strides;
          int64_t offset;
          contiguousView =
              (contiguousView && !type.getMemorySpaceAsInt()) ||
              (succeeded(getStridesAndOffset(type, strides, offset)) &&
               !ShapedType::isDynamic(offset) && offset >= 0 &&
               strides[0] == type.getDimSize(1) && strides[1] == 1);
        }
      }
      if (element == type.getElementType() && !contiguousView &&
          !type.getMemorySpaceAsInt())
        if (Value same = castIfDense(rewriter, loc, *buffer)) {
          buffer = same;
          type = cast<MemRefType>(same.getType());
        }
      if ((!type.getLayout().isIdentity() && !contiguousView) ||
          element != type.getElementType()) {
        auto dense = options.createAlloc(
            rewriter, loc, MemRefType::get(type.getShape(), element),
            ValueRange{});
        if (failed(dense))
          return failure();
        if (element == type.getElementType()) {
          if (failed(options.createMemCpy(rewriter, loc, *buffer, *dense)))
            return failure();
        } else {
          if (!type.getElementType().isF32())
            return op->emitOpError("matmul inputs must be BF16 or FP32");
          auto identity = rewriter.getMultiDimIdentityMap(type.getRank());
          SmallVector<utils::IteratorType> iterators(
              type.getRank(), utils::IteratorType::parallel);
          rewriter.create<linalg::GenericOp>(
              loc, ValueRange{*buffer}, ValueRange{*dense},
              ArrayRef<AffineMap>{identity, identity}, iterators,
              [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                Value cast =
                    builder.create<arith::TruncFOp>(bodyLoc, element, args[0]);
                builder.create<linalg::YieldOp>(bodyLoc, cast);
              });
        }
        buffer = *dense;
      }
      inputs.push_back(*buffer);
    }
    for (Value result : op->getResults()) {
      SmallVector<Value> invocationStack;
      auto type = getBufferType(op, result, options, invocationStack);
      if (failed(type))
        return failure();
      auto memrefType = cast<MemRefType>(*type);
      if (!memrefType.getMemorySpaceAsInt()) {
        auto buffer =
            options.createAlloc(rewriter, loc, memrefType, ValueRange{});
        if (failed(buffer))
          return failure();
        outputs.push_back(*buffer);
        continue;
      }
      // Online softmax and rescale update the matrix in place. Keep the same
      // memref so that sharing is explicit before instruction lowering.
      unsigned index = cast<OpResult>(result).getResultNumber();
      if constexpr (std::is_same_v<OpTy, RowRescaleOp> ||
                    std::is_same_v<OpTy, OnlineSoftmaxOp>) {
        if (!index) {
          if (cast<MemRefType>(inputs[0].getType()) != memrefType)
            return op->emitOpError("resident update requires matching ACC input");
          outputs.push_back(inputs[0]);
          continue;
        }
      }
      int64_t id = -1;
      if constexpr (std::is_same_v<OpTy, MatmulOp>)
        id = cast<OpTy>(op).getBufferId();
      if constexpr (std::is_same_v<OpTy, OnlineSoftmaxOp>)
        id = 3 * cast<OpTy>(op).getStateId() + index - 1;
      if (id < 0 || !memrefType.hasStaticShape())
        return op->emitOpError("resident results require a static shape and "
                               "nonnegative buffer_id or state_id");
      unsigned space = memrefType.getMemorySpaceAsInt();
      memref::AllocaOp allocation;
      int64_t elements = memrefType.getNumElements();
      for (Operation &candidate : *op->getBlock()) {
        if (auto existing = dyn_cast<memref::AllocaOp>(candidate)) {
          auto bufferId = existing->getAttrOfType<IntegerAttr>("buffer_id");
          if (existing.getType().getMemorySpaceAsInt() == space && bufferId &&
              bufferId.getInt() == id)
            allocation = existing;
        }
        if (auto matrix = dyn_cast<MatmulOp>(candidate)) {
          if (space == 1 && matrix.getMemory() == 1 &&
              matrix.getBufferIdAttr().getInt() == id) {
            auto type = cast<RankedTensorType>(matrix.getResult().getType());
            if (!type.hasStaticShape())
              return matrix.emitOpError("resident matrix requires static shape");
            elements = std::max(elements, type.getNumElements());
          }
        }
        if (auto softmax = dyn_cast<OnlineSoftmaxOp>(candidate)) {
          if (space == 2 && softmax.getStateIdAttr().getInt() == id / 3) {
            auto type = cast<RankedTensorType>(
                softmax->getResult(1 + id % 3).getType());
            if (!type.hasStaticShape())
              return softmax.emitOpError("resident state requires static shape");
            elements = std::max(elements, type.getNumElements());
          }
        }
      }
      if (!allocation) {
        auto allocationType = MemRefType::get(
            {elements}, memrefType.getElementType(),
            MemRefLayoutAttrInterface{}, memrefType.getMemorySpace());
        allocation = rewriter.create<memref::AllocaOp>(loc, allocationType);
        allocation->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
        if (op->hasAttr("block_fused"))
          allocation->setAttr("block_fused", rewriter.getUnitAttr());
        // The alternating slot of a double buffer (placed in the other half).
        if (space == 1)
          if (auto pair = op->getAttr("buffer_pair"))
            allocation->setAttr("buffer_pair", pair);
      } else if (!allocation->isBeforeInBlock(op)) {
        allocation->moveBefore(op);
      }
      if (allocation.getType() == memrefType) {
        outputs.push_back(allocation);
        continue;
      }
      Value existingView;
      for (Operation *user : allocation->getUsers())
        if (auto view = dyn_cast<memref::ReinterpretCastOp>(user))
          if (view.getType() == memrefType && view.getStaticOffsets()[0] == 0) {
            if (!view->isBeforeInBlock(op))
              view->moveBefore(op);
            existingView = view;
            break;
          }
      if (existingView) {
        outputs.push_back(existingView);
        continue;
      }
      SmallVector<int64_t> strides(memrefType.getRank());
      int64_t stride = 1;
      for (int64_t i = memrefType.getRank() - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= memrefType.getDimSize(i);
      }
      outputs.push_back(rewriter.create<memref::ReinterpretCastOp>(
          loc, memrefType, allocation, 0, memrefType.getShape(), strides));
    }
    if constexpr (std::is_same_v<OpTy, MatmulOp>) {
      SmallVector<Value> operands{inputs[0], inputs[1], outputs[0]};
      if (inputs.size() == 3)
        operands.push_back(inputs[2]);
      rewriter.create<BufferOpTy>(loc, TypeRange{}, operands, op->getAttrs());
    } else {
      inputs.append(outputs);
      rewriter.create<BufferOpTy>(loc, TypeRange{}, inputs, op->getAttrs());
    }
    replaceOpWithBufferizedValues(rewriter, op, outputs);
    return success();
  }
};

template <typename OpTy, typename BufferOpTy>
struct VpuOpInterface : public BufferizableOpInterface::ExternalModel<
                            VpuOpInterface<OpTy, BufferOpTy>, OpTy> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }
  FailureOr<BaseMemRefType> getBufferType(Operation *op, Value,
                                          const BufferizationOptions &,
                                          SmallVector<Value> &) const {
    auto result = cast<RankedTensorType>(op->getResult(0).getType());
    auto memory = op->getAttrOfType<IntegerAttr>("memory");
    unsigned space = memory ? memory.getInt() : 0;
    if (space > 1 || (space && !op->hasAttr("block_fused")))
      return op->emitOpError(
                 "requires host output or a block-fused ACC result"),
             failure();
    return MemRefType::get(
        result.getShape(), result.getElementType(), MemRefLayoutAttrInterface{},
        space ? IntegerAttr::get(IntegerType::get(op->getContext(), 64), space)
              : Attribute());
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    SmallVector<Value> operands;
    for (Value value : op->getOperands()) {
      auto input = getBuffer(rewriter, value, options);
      if (failed(input))
        return failure();
      auto tensor = cast<RankedTensorType>(value.getType());
      auto type = MemRefType::get(tensor.getShape(), tensor.getElementType());
      if (Value same = castIfDense(rewriter, op->getLoc(), *input))
        input = same;
      // The RoPE/permute lowering addresses its input by rows, the
      // elementwise lowering every operand (e.g. the gate/up column slices
      // of a fused projection).
      if (((isa<RopeOp, PermuteOp>(op) && operands.empty()) ||
           isa<ReluOp, SigmoidOp, TanhOp, GeluOp, SiluOp, NegOp, CopyOp, AddOp,
               MulOp, SwigluOp>(op)) &&
          rowView(cast<MemRefType>(input->getType()))) {
        operands.push_back(*input);
        continue;
      }
      if (!cast<MemRefType>(input->getType()).getLayout().isIdentity()) {
        auto dense =
            options.createAlloc(rewriter, op->getLoc(), type, ValueRange());
        if (failed(dense) || failed(options.createMemCpy(rewriter, op->getLoc(),
                                                         *input, *dense)))
          return failure();
        input = *dense;
      }
      operands.push_back(*input);
    }
    auto result = cast<RankedTensorType>(op->getResult(0).getType());
    auto memory = op->getAttrOfType<IntegerAttr>("memory");
    unsigned space = memory ? memory.getInt() : 0;
    auto type = MemRefType::get(
        result.getShape(), result.getElementType(), MemRefLayoutAttrInterface{},
        space ? rewriter.getI64IntegerAttr(space) : Attribute());
    FailureOr<Value> output = failure();
    if (space) {
      auto id = op->getAttrOfType<IntegerAttr>("buffer_id");
      if (!id || id.getInt() < 0 || result.getRank() != 2)
        return op->emitOpError(
            "block-fused VPU requires a rank-2 ACC buffer ID");
      int64_t elements = result.getNumElements();
      memref::AllocaOp allocation;
      for (Operation &candidate : *op->getBlock()) {
        auto otherId = candidate.getAttrOfType<IntegerAttr>("buffer_id");
        if (!otherId || otherId != id)
          continue;
        if (auto existing = dyn_cast<memref::AllocaOp>(candidate)) {
          if (existing.getType().getMemorySpaceAsInt() == 1)
            allocation = existing;
        } else if (candidate.hasAttr("block_fused") &&
                   candidate.getNumResults() == 1) {
          if (auto tensor =
                  dyn_cast<RankedTensorType>(candidate.getResult(0).getType()))
            elements = std::max(elements, tensor.getNumElements());
        }
      }
      if (!allocation) {
        allocation = rewriter.create<memref::AllocaOp>(
            op->getLoc(), MemRefType::get({elements}, result.getElementType(),
                                          MemRefLayoutAttrInterface{},
                                          type.getMemorySpace()));
        allocation->setAttr("buffer_id", id);
        allocation->setAttr("block_fused", rewriter.getUnitAttr());
        if (auto pair = op->getAttr("buffer_pair"))
          allocation->setAttr("buffer_pair", pair);
      } else if (!allocation->isBeforeInBlock(op)) {
        allocation->moveBefore(op);
      }
      output = rewriter
                   .create<memref::ReinterpretCastOp>(
                       op->getLoc(), type, allocation, 0, result.getShape(),
                       ArrayRef<int64_t>{result.getDimSize(1), 1})
                   .getResult();
    } else {
      output = options.createAlloc(rewriter, op->getLoc(), type, ValueRange());
    }
    if (failed(output))
      return failure();
    operands.push_back(*output);
    rewriter.create<BufferOpTy>(op->getLoc(), TypeRange{}, operands,
                                op->getAttrs());
    replaceOpWithBufferizedValues(rewriter, op, *output);
    return success();
  }
};

// Online RMSNorm statistics live in VPU FP state (memory space 2): the sums
// of one row block take state buffer 3 * state_id (online softmax state IDs
// take 3 * id .. 3 * id + 2), sized for the largest row block using it, and
// a chunk with an accumulator updates its sums in place.
struct RowSumSquaresOpInterface
    : public BufferizableOpInterface::ExternalModel<RowSumSquaresOpInterface,
                                                    RowSumSquaresOp> {
  bool bufferizesToAllocation(Operation *, Value) const { return true; }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const {
    return false;
  }
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  AliasingOpOperandList getAliasingOpOperands(Operation *, Value,
                                              const AnalysisState &) const {
    return {};
  }
  FailureOr<BaseMemRefType> getBufferType(Operation *op, Value value,
                                          const BufferizationOptions &,
                                          SmallVector<Value> &) const {
    auto type = cast<RankedTensorType>(value.getType());
    return MemRefType::get(
        type.getShape(), type.getElementType(), MemRefLayoutAttrInterface{},
        IntegerAttr::get(IntegerType::get(op->getContext(), 64), 2));
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto sumsOp = cast<RowSumSquaresOp>(op);
    auto loc = op->getLoc();
    auto input = getBuffer(rewriter, sumsOp.getInput(), options);
    if (failed(input))
      return failure();
    if (!cast<MemRefType>(input->getType()).getMemorySpaceAsInt())
      return op->emitOpError("requires a resident ACC input");
    auto type = cast<RankedTensorType>(sumsOp.getSums().getType());
    auto memrefType = MemRefType::get(
        type.getShape(), type.getElementType(), MemRefLayoutAttrInterface{},
        rewriter.getI64IntegerAttr(2));
    Value sums;
    if (sumsOp.getAccumulator()) {
      auto buffer = getBuffer(rewriter, sumsOp.getAccumulator(), options);
      if (failed(buffer))
        return failure();
      if (cast<MemRefType>(buffer->getType()) != memrefType)
        return op->emitOpError("accumulator must be its VPU state buffer");
      sums = *buffer;
    } else {
      int64_t id = 3 * sumsOp.getStateId();
      int64_t elements = type.getNumElements();
      memref::AllocaOp allocation;
      for (Operation &candidate : *op->getBlock()) {
        if (auto existing = dyn_cast<memref::AllocaOp>(candidate)) {
          auto bufferId = existing->getAttrOfType<IntegerAttr>("buffer_id");
          if (existing.getType().getMemorySpaceAsInt() == 2 && bufferId &&
              bufferId.getInt() == id)
            allocation = existing;
        }
        if (auto other = dyn_cast<RowSumSquaresOp>(candidate))
          if (other.getStateId() == sumsOp.getStateId())
            elements = std::max(elements, other.getSums().getType()
                                              .getNumElements());
      }
      if (!allocation) {
        allocation = rewriter.create<memref::AllocaOp>(
            loc, MemRefType::get({elements}, type.getElementType(),
                                 MemRefLayoutAttrInterface{},
                                 memrefType.getMemorySpace()));
        allocation->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
      } else if (!allocation->isBeforeInBlock(op)) {
        allocation->moveBefore(op);
      }
      sums = allocation;
      if (allocation.getType() != memrefType)
        sums = rewriter.create<memref::ReinterpretCastOp>(
            loc, memrefType, allocation, 0, type.getShape(),
            ArrayRef<int64_t>{1});
    }
    rewriter.create<RowSumSquaresBufferOp>(
        loc, *input, sums, rewriter.getBoolAttr(bool(sumsOp.getAccumulator())),
        sumsOp.getStateIdAttr());
    replaceOpWithBufferizedValues(rewriter, op, sums);
    return success();
  }
};

} // namespace

void npu::tvela::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, TVelaDialect *dialect) {
    MatmulOp::attachInterface<TensorOpInterface<MatmulOp, MatmulBufferOp>>(*ctx);
    OnlineSoftmaxOp::attachInterface<
        TensorOpInterface<OnlineSoftmaxOp, OnlineSoftmaxBufferOp>>(*ctx);
    RowRescaleOp::attachInterface<
        TensorOpInterface<RowRescaleOp, RowRescaleBufferOp>>(*ctx);
    StoreOp::attachInterface<TensorOpInterface<StoreOp, StoreBufferOp>>(*ctx);
    RowSumSquaresOp::attachInterface<RowSumSquaresOpInterface>(*ctx);
    RmsScaleOp::attachInterface<VpuOpInterface<RmsScaleOp, RmsScaleBufferOp>>(
        *ctx);
    VFRopeQ15ChunkOp::attachInterface<VFRopeQ15ChunkOpInterface>(*ctx);
    TernaryMatmulOp::attachInterface<TernaryMatmulOpInterface>(*ctx);
    AttentionOp::attachInterface<AttentionOpInterface>(*ctx);
    DecodeAttentionOp::attachInterface<DecodeAttentionOpInterface>(*ctx);
    PrefillAttentionOp::attachInterface<PrefillAttentionOpInterface>(*ctx);
    SoftmaxOp::attachInterface<VpuOpInterface<SoftmaxOp, SoftmaxBufferOp>>(
        *ctx);
    ReluOp::attachInterface<VpuOpInterface<ReluOp, ReluBufferOp>>(*ctx);
    SigmoidOp::attachInterface<VpuOpInterface<SigmoidOp, SigmoidBufferOp>>(
        *ctx);
    TanhOp::attachInterface<VpuOpInterface<TanhOp, TanhBufferOp>>(*ctx);
    GeluOp::attachInterface<VpuOpInterface<GeluOp, GeluBufferOp>>(*ctx);
    SiluOp::attachInterface<VpuOpInterface<SiluOp, SiluBufferOp>>(*ctx);
    NegOp::attachInterface<VpuOpInterface<NegOp, NegBufferOp>>(*ctx);
    CopyOp::attachInterface<VpuOpInterface<CopyOp, CopyBufferOp>>(*ctx);
    AddOp::attachInterface<VpuOpInterface<AddOp, AddBufferOp>>(*ctx);
    MulOp::attachInterface<VpuOpInterface<MulOp, MulBufferOp>>(*ctx);
    SwigluOp::attachInterface<VpuOpInterface<SwigluOp, SwigluBufferOp>>(*ctx);
    RmsNormOp::attachInterface<VpuOpInterface<RmsNormOp, RmsNormBufferOp>>(
        *ctx);
    FinalNormOp::attachInterface<
        VpuOpInterface<FinalNormOp, FinalNormBufferOp>>(*ctx);
    BatchNormOp::attachInterface<
        VpuOpInterface<BatchNormOp, BatchNormBufferOp>>(*ctx);
    RopeOp::attachInterface<VpuOpInterface<RopeOp, RopeBufferOp>>(*ctx);
    PermuteOp::attachInterface<VpuOpInterface<PermuteOp, PermuteBufferOp>>(
        *ctx);
  });
}
