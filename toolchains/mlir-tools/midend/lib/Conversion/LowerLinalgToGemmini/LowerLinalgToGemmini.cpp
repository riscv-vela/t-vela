//====- LowerLinalgToGemmini.cpp - Linalg Dialect Lowering Pass -----------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This file defines Linalg dialect lowering pass.
//
//===----------------------------------------------------------------------===//
#include "Gemmini/GemminiDialect.h"
#include "Gemmini/GemminiOps.h"
#include "Gemmini/Transform.h"
#include "TVela/TVelaDialect.h"
#include "TVela/TVelaOps.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <tuple>
#include <climits>
#include <cmath>
#include <limits>

using namespace mlir;
using namespace ::npu;

//===----------------------------------------------------------------------===//
// Rewrite Pattern
//===----------------------------------------------------------------------===//

namespace {

class RowRescaleTensorLowering
    : public OpRewritePattern<tvela::RowRescaleOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  static bool requiresStore(tvela::RowRescaleOp op) {
    auto producer = op.getInput().getDefiningOp();
    auto memory = producer ? producer->getAttrOfType<IntegerAttr>("memory")
                           : IntegerAttr();
    return op.getMemory() == 0 && memory && memory.getInt() == 1;
  }
  LogicalResult matchAndRewrite(tvela::RowRescaleOp op,
                                PatternRewriter &rewriter) const override {
    if (!requiresStore(op))
      return failure();
    NamedAttrList attrs(op->getAttrs());
    attrs.set("memory", rewriter.getI64IntegerAttr(1));
    auto normalized = rewriter.create<tvela::RowRescaleOp>(
        op.getLoc(), op->getResultTypes(), op->getOperands(), attrs);
    auto store = rewriter.replaceOpWithNewOp<tvela::StoreOp>(
        op, op.getResult().getType(), normalized.getResult(),
        rewriter.getI64IntegerAttr(0));
    // The attention's final store stays in its region.
    if (op->hasAttr(kAttentionRegionAttr))
      store->setAttr(kAttentionRegionAttr, rewriter.getUnitAttr());
    return success();
  }
};

class ScaledDotProductAttentionLowering
    : public OpRewritePattern<tvela::ScaledDotProductAttentionOp> {
  bool fusion;
  int64_t qRows, kvRows;
  bool prefillLoops, alignKvBlocks;

public:
  ScaledDotProductAttentionLowering(MLIRContext *context, bool fusion,
                                    int64_t qRows, int64_t kvRows,
                                    bool prefillLoops = false,
                                    bool alignKvBlocks = false)
      : OpRewritePattern(context), fusion(fusion), qRows(qRows),
        kvRows(kvRows), prefillLoops(prefillLoops),
        alignKvBlocks(alignKvBlocks) {}
  LogicalResult matchAndRewrite(tvela::ScaledDotProductAttentionOp op,
                                PatternRewriter &rewriter) const override {
    // Everything this lowering creates lands between `previous` and `op`.
    Operation *previous = op->getPrevNode();
    auto qType = cast<RankedTensorType>(op.getQ().getType());
    auto kType = cast<RankedTensorType>(op.getK().getType());
    auto vType = cast<RankedTensorType>(op.getV().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    int64_t rank = qType.getRank();
    if (rank < 2 || kType.getRank() != rank || vType.getRank() != rank ||
        !qType.hasStaticShape() || !kType.hasStaticShape() ||
        !vType.hasStaticShape() ||
        (!qType.getElementType().isBF16() && !qType.getElementType().isF32()) ||
        (!kType.getElementType().isBF16() && !kType.getElementType().isF32()) ||
        (!vType.getElementType().isBF16() && !vType.getElementType().isF32()) ||
        kType.getShape().drop_back(2) != vType.getShape().drop_back(2) ||
        qType.getShape().back() != kType.getShape().back() ||
        kType.getDimSize(rank - 2) != vType.getDimSize(rank - 2) ||
        !std::isfinite(op.getScale().convertToDouble()))
      return op.emitOpError("requires static BF16/FP32 Q/K/V with matching "
                            "K/V batch/head dimensions and Q/K width");
    int64_t groups = 1;
    if (rank >= 3) {
      int64_t heads = qType.getDimSize(rank - 3);
      int64_t kvHeads = kType.getDimSize(rank - 3);
      if (qType.getShape().drop_back(3) != kType.getShape().drop_back(3) ||
          heads <= 0 || kvHeads <= 0 || heads % kvHeads ||
          (heads != kvHeads && !op.getEnableGqa()))
        return op.emitOpError("requires matching batch dimensions and "
                              "Q heads divisible by KV heads with enable_gqa");
      groups = heads / kvHeads;
    }
    int64_t M = qType.getDimSize(rank - 2), S = kType.getDimSize(rank - 2);
    int64_t D = qType.getDimSize(rank - 1), N = vType.getDimSize(rank - 1);
    if (M <= 0 || S <= 0 || D <= 0 || N <= 0 || qRows < 0 || kvRows < 0)
      return op.emitOpError("requires positive attention dimensions and "
                            "nonnegative block options");
    SmallVector<int64_t> shape(qType.getShape());
    shape.back() = N;
    SmallVector<Value> qkv{op.getQ(), op.getK(), op.getV()};
    // Legalize each FP32 input once, using stock Linalg/arith conversions.
    // BF16 inputs retain their original buffers throughout all KV blocks.
    for (Value &value : qkv) {
      auto type = cast<RankedTensorType>(value.getType());
      if (type.getElementType().isBF16())
        continue;
      auto bf16Type =
          RankedTensorType::get(type.getShape(), rewriter.getBF16Type());
      Value converted = rewriter.create<tensor::EmptyOp>(
          op.getLoc(), type.getShape(), rewriter.getBF16Type());
      auto identity = rewriter.getMultiDimIdentityMap(type.getRank());
      SmallVector<utils::IteratorType> iterators(type.getRank(),
                                                 utils::IteratorType::parallel);
      value = rewriter
                  .create<linalg::GenericOp>(
                      op.getLoc(), TypeRange{bf16Type}, ValueRange{value},
                      ValueRange{converted},
                      ArrayRef<AffineMap>{identity, identity}, iterators,
                      [&](OpBuilder &builder, Location loc, ValueRange args) {
                        Value result = builder.create<arith::TruncFOp>(
                            loc, builder.getBF16Type(), args[0]);
                        builder.create<linalg::YieldOp>(loc, result);
                      })
                  .getResult(0);
    }
    auto f32 = rewriter.getF32Type();
    auto outputType = RankedTensorType::get(shape, f32);
    Value output = rewriter.create<tensor::EmptyOp>(op.getLoc(), shape, f32);
    int64_t batches = 1;
    for (int64_t size : qType.getShape().drop_back(2))
      batches *= size;
    int64_t qb = fusion ? (qRows ? qRows : 16) : M;
    if (groups == 1)
      qb = std::min(M, qb);
    int64_t kvb = std::min(S, kvRows ? kvRows : 256);
    // align-kv-blocks: a causal prefill's KV block shrinks to a multiple of
    // its query block (a short prompt S < kv-block-rows, e.g. 97 keys in
    // blocks of 96 + 1), so the compact form below applies.
    if (alignKvBlocks && prefillLoops && fusion && op.getCausal() && M > 1 &&
        kvb % std::min(qb, M) && kvb >= std::min(qb, M))
      kvb -= kvb % std::min(qb, M);
    auto loc = op.getLoc();
    // prefill-loops: several query rows per head become one compact
    // operation with this block plan (query blocks of min(qb, M) rows, KV
    // blocks of kvb keys, causal boundary blocks narrowed to the visible
    // keys as below); lower-gemmini expands it after placement into
    // execution-time head, query-block and KV-block loops of the same
    // matmul/VPU operations. Causal needs whole query blocks per KV block.
    // A chunk after cached keys (query_offset) has only that form, with any
    // block sizes.
    int64_t offset = op.getQueryOffset();
    if (offset && (!op.getCausal() || !prefillLoops || !fusion ||
                   S < offset + M))
      return op.emitOpError("query_offset needs fused causal attention in the "
                            "compact prefill-loops form and S >= offset + M");
    bool compact = prefillLoops && fusion && (M > 1 || offset) &&
                   (!op.getCausal() || offset ||
                    (kvb % std::min(qb, M) == 0 && S >= M));
    if (compact)
      output = rewriter.create<tvela::PrefillAttentionOp>(
          loc, outputType, qkv[0], qkv[1], qkv[2], op.getScaleAttr(),
          op.getCausalAttr(), rewriter.getI64IntegerAttr(std::min(qb, M)),
          rewriter.getI64IntegerAttr(kvb), op.getQueryOffsetAttr());
    // ACC buffer IDs of this attention only (score slots base and base + 1,
    // the output base + 2): placement gives them this attention's lifetime.
    int64_t base = 0;
    op->getParentOfType<func::FuncOp>().walk([&](Operation *other) {
      if (auto id = other->getAttrOfType<IntegerAttr>("buffer_id"))
        base = std::max(base, id.getInt() + 1);
    });
    for (int64_t batch = 0; batch < (compact ? 0 : batches); batch += groups) {
      SmallVector<OpFoldResult> prefix;
      int64_t remaining = batch;
      SmallVector<int64_t> coordinates(rank - 2);
      for (int64_t i = rank - 3; i >= 0; --i) {
        coordinates[i] = remaining % qType.getDimSize(i);
        remaining /= qType.getDimSize(i);
      }
      for (int64_t coordinate : coordinates)
        prefix.push_back(rewriter.getIndexAttr(coordinate));
      SmallVector<OpFoldResult> kvPrefix(prefix);
      if (rank >= 3)
        kvPrefix.back() = rewriter.getIndexAttr(coordinates.back() / groups);
      // One KV head supplies every Q head in its group. A single query row
      // per head (decode) combines the group's heads into matrix rows,
      // bounded by the existing Q-block budget, including large groups.
      // Several query rows (prefill) run head by head: each head's rows are
      // one contiguous operand of Q, so no packed copy is made.
      for (int64_t head = 0; head < groups;) {
        int64_t headCount =
            M == 1 ? std::min(groups - head, fusion ? qb : groups) : 1;
        if (rank >= 3)
          prefix.back() = rewriter.getIndexAttr(coordinates.back() + head);
        for (int64_t start = 0; start < M;) {
          int64_t tokens = std::min(fusion ? qb / headCount : M, M - start);
          if (fusion && headCount > 1 && op.getCausal()) {
            // A power-of-two token period keeps the causal row mapping within
            // the existing VPU integer loop ISA, including arbitrary head ratios.
            int64_t period = 1;
            while (period <= tokens / 2)
              period *= 2;
            tokens = period;
          }
          int64_t rows = headCount * tokens;
          SmallVector<OpFoldResult> offsets(prefix),
              sizes(rank - 2, rewriter.getIndexAttr(1));
          SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
          if (rank >= 3)
            sizes.back() = rewriter.getIndexAttr(headCount);
          offsets.append(
              {rewriter.getIndexAttr(start), rewriter.getIndexAttr(0)});
          sizes.append({rewriter.getIndexAttr(tokens), rewriter.getIndexAttr(D)});
          SmallVector<int64_t> queryShape{tokens, D};
          if (headCount > 1)
            queryShape.insert(queryShape.begin(), headCount);
          Value query = rewriter.create<tensor::ExtractSliceOp>(
              loc, RankedTensorType::get(queryShape, rewriter.getBF16Type()),
              qkv[0], offsets, sizes, strides);
          if (headCount > 1) {
            // Pack Q once per query block, outside the KV loop. K/V remain
            // original views and are loaded once for the combined GEMM tile.
            Value packed = rewriter.create<tensor::EmptyOp>(
                loc, queryShape, rewriter.getBF16Type());
            auto identity = rewriter.getMultiDimIdentityMap(3);
            query = rewriter
                        .create<linalg::GenericOp>(
                            loc, TypeRange{packed.getType()}, ValueRange{query},
                            ValueRange{packed},
                            ArrayRef<AffineMap>{identity, identity},
                            SmallVector<utils::IteratorType>(
                                3, utils::IteratorType::parallel),
                            [&](OpBuilder &builder, Location bodyLoc,
                                ValueRange args) {
                              builder.create<linalg::YieldOp>(bodyLoc, args[0]);
                            })
                        .getResult(0);
            query = rewriter.create<tensor::CollapseShapeOp>(
                loc, RankedTensorType::get({rows, D}, rewriter.getBF16Type()),
                query, ArrayRef<ReassociationIndices>{{0, 1}, {2}});
          }
          Value out, maximum, denominator;
          if (fusion) {
            auto stateType = RankedTensorType::get({rows}, f32);
            maximum = rewriter.create<arith::ConstantOp>(
                loc,
                DenseElementsAttr::get(
                    stateType,
                    ArrayRef<float>{-std::numeric_limits<float>::infinity()}));
            denominator = rewriter.create<arith::ConstantOp>(
                loc, DenseElementsAttr::get(stateType, ArrayRef<float>{0.f}));
          }
          int64_t end = fusion && op.getCausal() ? std::min(S, start + tokens) : S;
          int64_t step = fusion ? kvb : S;
          for (int64_t keyStart = 0; keyStart < end; keyStart += step) {
            int64_t columns = std::min(step, end - keyStart);
            // Query heads in one GQA group reference the same original KV
            // slice. No repeated-KV tensor or expanded cache is materialized.
            SmallVector<OpFoldResult> keyOffsets(kvPrefix),
                keySizes(rank - 2, rewriter.getIndexAttr(1));
            keyOffsets.append(
                {rewriter.getIndexAttr(keyStart), rewriter.getIndexAttr(0)});
            keySizes.append(
                {rewriter.getIndexAttr(columns), rewriter.getIndexAttr(D)});
            Value key = rewriter.create<tensor::ExtractSliceOp>(
                loc, RankedTensorType::get({columns, D}, rewriter.getBF16Type()),
                qkv[1], keyOffsets, keySizes, strides);
            keySizes.back() = rewriter.getIndexAttr(N);
            Value value = rewriter.create<tensor::ExtractSliceOp>(
                loc, RankedTensorType::get({columns, N}, rewriter.getBF16Type()),
                qkv[2], keyOffsets, keySizes, strides);
            auto scoreType = RankedTensorType::get({rows, columns}, f32);
            NamedAttrList attrs;
            attrs.set("transpose_rhs", rewriter.getBoolAttr(true));
            attrs.set("memory", rewriter.getI64IntegerAttr(fusion ? 1 : 0));
            attrs.set("buffer_id",
                      rewriter.getI64IntegerAttr(base + (keyStart / step) % 2));
            // Score blocks alternate between two slots (opposite ACC halves).
            if (fusion)
              attrs.set("buffer_pair", rewriter.getI64IntegerAttr(
                                           base + 1 - (keyStart / step) % 2));
            attrs.set("partition", rewriter.getI64IntegerAttr(2));
            Value scores =
                rewriter
                    .create<tvela::MatmulOp>(
                        loc, TypeRange{scoreType}, ValueRange{query, key}, attrs)
                    .getResult();
            Value probability;
            if (fusion) {
              auto stateType = RankedTensorType::get({rows}, f32);
              attrs.clear();
              attrs.set("query_base", rewriter.getI64IntegerAttr(start));
              attrs.set("key_start", rewriter.getI64IntegerAttr(keyStart));
              attrs.set("scale", op.getScaleAttr());
              attrs.set("causal", op.getCausalAttr());
              attrs.set("memory", rewriter.getI64IntegerAttr(1));
              attrs.set("state_id", rewriter.getI64IntegerAttr(0));
              if (headCount > 1 && op.getCausal())
                attrs.set("query_row_period", rewriter.getI64IntegerAttr(tokens));
              auto softmax = rewriter.create<tvela::OnlineSoftmaxOp>(
                  loc, TypeRange{scoreType, stateType, stateType, stateType},
                  ValueRange{scores, maximum, denominator}, attrs);
              probability = softmax.getProbabilities();
              maximum = softmax.getUpdatedMaximum();
              denominator = softmax.getUpdatedDenominator();
              if (out) {
                attrs.clear();
                attrs.set("divide", rewriter.getBoolAttr(false));
                attrs.set("memory", rewriter.getI64IntegerAttr(1));
                out = rewriter
                          .create<tvela::RowRescaleOp>(
                              loc, TypeRange{out.getType()},
                              ValueRange{out, softmax.getAlpha()}, attrs)
                          .getResult();
              }
            } else {
              Value scaled = rewriter.create<tensor::EmptyOp>(
                  loc, scoreType.getShape(), f32);
              auto identity = rewriter.getMultiDimIdentityMap(2);
              auto generic = rewriter.create<linalg::GenericOp>(
                  loc, TypeRange{scoreType}, ValueRange{scores},
                  ValueRange{scaled}, ArrayRef<AffineMap>{identity, identity},
                  ArrayRef<utils::IteratorType>{utils::IteratorType::parallel,
                                                utils::IteratorType::parallel},
                  [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                    Value scale = builder.create<arith::ConstantOp>(
                        bodyLoc, op.getScaleAttr());
                    Value score =
                        builder.create<arith::MulFOp>(bodyLoc, args[0], scale);
                    if (op.getCausal()) {
                      Value row = builder.create<linalg::IndexOp>(bodyLoc, 0);
                      Value col = builder.create<linalg::IndexOp>(bodyLoc, 1);
                      if (headCount > 1) {
                        Value period = builder.create<arith::ConstantIndexOp>(
                            bodyLoc, tokens);
                        row = builder.create<arith::RemUIOp>(bodyLoc, row, period);
                      }
                      Value masked = builder.create<arith::CmpIOp>(
                          bodyLoc, arith::CmpIPredicate::sgt, col, row);
                      Value minusInfinity = builder.create<arith::ConstantOp>(
                          bodyLoc, builder.getF32FloatAttr(
                                       -std::numeric_limits<float>::infinity()));
                      score = builder.create<arith::SelectOp>(
                          bodyLoc, masked, minusInfinity, score);
                    }
                    builder.create<linalg::YieldOp>(bodyLoc, score);
                  });
              probability = rewriter
                                .create<tvela::SoftmaxOp>(loc, scoreType,
                                                          generic.getResult(0))
                                .getResult();
            }
            attrs.clear();
            attrs.set("transpose_rhs", rewriter.getBoolAttr(false));
            attrs.set("memory", rewriter.getI64IntegerAttr(fusion ? 1 : 0));
            attrs.set("buffer_id", rewriter.getI64IntegerAttr(base + 2));
            attrs.set("partition", rewriter.getI64IntegerAttr(1));
            SmallVector<Value> operands{probability, value};
            if (out)
              operands.push_back(out);
            out = rewriter
                      .create<tvela::MatmulOp>(
                          loc, TypeRange{RankedTensorType::get({rows, N}, f32)},
                          operands, attrs)
                      .getResult();
          }
          if (fusion) {
            NamedAttrList attrs;
            attrs.set("divide", rewriter.getBoolAttr(true));
            attrs.set("memory", rewriter.getI64IntegerAttr(0));
            out = rewriter
                      .create<tvela::RowRescaleOp>(
                          loc, TypeRange{out.getType()},
                          ValueRange{out, denominator}, attrs)
                      .getResult();
          }
          sizes.back() = rewriter.getIndexAttr(N);
          if (headCount > 1)
            out = rewriter.create<tensor::ExpandShapeOp>(
                loc, RankedTensorType::get({headCount, tokens, N}, f32), out,
                ArrayRef<ReassociationIndices>{{0, 1}, {2}});
          output = rewriter.create<tensor::InsertSliceOp>(
              loc, out, output, offsets, sizes, strides);
          start += tokens;
        }
        head += headCount;
      }
    }
    if (resultType.getElementType().isBF16()) {
      Value converted =
          rewriter.create<tensor::EmptyOp>(loc, shape, rewriter.getBF16Type());
      auto identity = rewriter.getMultiDimIdentityMap(rank);
      SmallVector<utils::IteratorType> iterators(rank,
                                                 utils::IteratorType::parallel);
      output =
          rewriter
              .create<linalg::GenericOp>(
                  loc, TypeRange{resultType}, ValueRange{output},
                  ValueRange{converted},
                  ArrayRef<AffineMap>{identity, identity}, iterators,
                  [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                    Value value = builder.create<arith::TruncFOp>(
                        bodyLoc, builder.getBF16Type(), args[0]);
                    builder.create<linalg::YieldOp>(bodyLoc, value);
                  })
              .getResult(0);
    } else if (resultType != outputType) {
      return op.emitOpError("attention output must have the Q batch/row shape, "
                            "V width and BF16/FP32 type");
    }
    // Attention provenance for the non-attention ACC fusion policy: the QK,
    // softmax, rescale, PV, normalization and store operations (and their
    // slices) built here form the attention region. A fused prefill or
    // decode attention operation is that region by its type; constants move
    // no value and stay untagged (so they still fold with equal constants).
    for (Operation *created = previous ? previous->getNextNode()
                                       : &op->getBlock()->front();
         created != op.getOperation(); created = created->getNextNode())
      created->walk([&](Operation *nested) {
        if (!isa<tvela::PrefillAttentionOp, tvela::DecodeAttentionOp>(nested) &&
            !nested->hasTrait<OpTrait::ConstantLike>())
          nested->setAttr(kAttentionRegionAttr, rewriter.getUnitAttr());
      });
    rewriter.replaceOp(op, output);
    return success();
  }
};

// Match the bufferized form produced by torch-mlir for an i8 torch.matmul:
//
//   linalg.matmul ... outs(%acc : memref<...xi32>)
//   // torch-mlir may zero-initialize %acc with linalg.fill before the matmul.
//   linalg.generic ins(%acc) outs(%result : memref<...xi8>) {
//     %truncated = arith.trunci ... : i32 to i8
//     linalg.yield %truncated : i8
//   }
//
// Gemmini can perform this final truncation while moving C out of the
// accumulator. Only match a private accumulator allocation with no other
// users, so redirecting the move-out to the i8 result cannot remove an
// observable i32 result.
static linalg::GenericOp matchTruncatingMatmulResult(linalg::MatmulOp matMulOp,
                                                     Value accumulator) {
  auto accumulatorType = dyn_cast<MemRefType>(accumulator.getType());
  if (!accumulatorType || !accumulatorType.getElementType().isInteger(32) ||
      !accumulator.getDefiningOp<memref::AllocOp>())
    return nullptr;

  linalg::GenericOp truncatingOp;
  linalg::FillOp zeroFillOp;
  for (Operation *user : accumulator.getUsers()) {
    if (user == matMulOp || isa<memref::DeallocOp>(user))
      continue;
    if (auto fillOp = dyn_cast<linalg::FillOp>(user)) {
      if (zeroFillOp || fillOp.getInputs().size() != 1 ||
          fillOp.getOutputs().size() != 1 ||
          fillOp.getOutputs().front() != accumulator ||
          !matchPattern(fillOp.getInputs().front(), m_Zero()))
        return nullptr;
      zeroFillOp = fillOp;
      continue;
    }
    auto genericOp = dyn_cast<linalg::GenericOp>(user);
    if (!genericOp || truncatingOp)
      return nullptr;
    truncatingOp = genericOp;
  }
  if (!truncatingOp || truncatingOp.getInputs().size() != 1 ||
      truncatingOp.getOutputs().size() != 1 ||
      truncatingOp.getInputs().front() != accumulator)
    return nullptr;

  auto resultType =
      dyn_cast<MemRefType>(truncatingOp.getOutputs().front().getType());
  if (!resultType || !resultType.getElementType().isInteger(8) ||
      resultType.getShape() != accumulatorType.getShape())
    return nullptr;

  // A cast is elementwise only when both indexing maps are identities and all
  // iterators are parallel. Do not fold transposes or other data movement into
  // Gemmini's C move-out.
  auto indexingMaps = truncatingOp.getIndexingMapsArray();
  if (indexingMaps.size() != 2 ||
      !llvm::all_of(indexingMaps,
                    [](AffineMap map) { return map.isIdentity(); }) ||
      !llvm::all_of(truncatingOp.getIteratorTypesArray(),
                    [](utils::IteratorType iteratorType) {
                      return iteratorType == utils::IteratorType::parallel;
                    }))
    return nullptr;

  Block &body = truncatingOp.getRegion().front();
  if (body.getNumArguments() != 2 || !body.getArgument(1).use_empty() ||
      body.getOperations().size() != 2)
    return nullptr;
  auto truncOp = dyn_cast<arith::TruncIOp>(body.front());
  auto yieldOp = dyn_cast<linalg::YieldOp>(body.back());
  if (!truncOp || !yieldOp || truncOp.getIn() != body.getArgument(0) ||
      yieldOp->getNumOperands() != 1 ||
      yieldOp->getOperand(0) != truncOp.getResult())
    return nullptr;

  // The fused Gemmini op is built at the truncating op and writes its
  // destination there, so both linalg ops must live in the same block with the
  // matmul first. Anything in between must be free of memory effects: an
  // intervening read of the destination, or write to the accumulator, would
  // observe a different value once the two ops collapse into one.
  if (truncatingOp->getBlock() != matMulOp->getBlock() ||
      !matMulOp->isBeforeInBlock(truncatingOp))
    return nullptr;
  for (Operation *op = matMulOp->getNextNode();
       op != truncatingOp.getOperation(); op = op->getNextNode())
    if (!isMemoryEffectFree(op))
      return nullptr;

  // A zero fill only initialises the accumulator when it runs before the
  // matmul. A fill placed after it clears the product instead, and dropping it
  // would turn an all-zero result into the matmul result.
  if (zeroFillOp && (zeroFillOp->getBlock() != matMulOp->getBlock() ||
                     !zeroFillOp->isBeforeInBlock(matMulOp)))
    return nullptr;

  return truncatingOp;
}

class MatmulLowering : public OpRewritePattern<linalg::MatmulOp> {
public:
  explicit MatmulLowering(MLIRContext *context, std::string accType,
                          bool fuseTruncation, std::string hardwareTarget)
      : OpRewritePattern(context), accType(accType),
        fuseTruncation(fuseTruncation), hardwareTarget(hardwareTarget) {}
  using OpRewritePattern<linalg::MatmulOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::MatmulOp matMulOp,
                                PatternRewriter &rewriter) const override {
    auto inputs = matMulOp.getInputs();
    auto ouputs = matMulOp.getOutputs();
    Location loc = matMulOp.getLoc();
    Value input0 = inputs[0];
    Value input1 = inputs[1];
    Value output0 = ouputs[0];
    MemRefType input0Type = dyn_cast<MemRefType>(input0.getType());
    MemRefType output0Type = dyn_cast<MemRefType>(output0.getType());
    if (!input0Type || !output0Type)
      return failure();

    linalg::GenericOp truncatingOp;
    Value gemminiOutput = output0;
    if (fuseTruncation && input0Type.getElementType().isInteger(8)) {
      truncatingOp = matchTruncatingMatmulResult(matMulOp, output0);
      if (truncatingOp)
        gemminiOutput = truncatingOp.getOutputs().front();
    }
    auto gemminiOutputType = cast<MemRefType>(gemminiOutput.getType());

    // Gemmini moves C out either as elem_t or, with fullC, as acc_t. For an i8
    // elem_t there is no encoding for any other C type, so reject the
    // combination instead of silently emitting an i8 move-out into it.
    Type inputElementType = input0Type.getElementType();
    Type outputElementType = gemminiOutputType.getElementType();
    if (inputElementType.isInteger(8) && !outputElementType.isInteger(8) &&
        !outputElementType.isInteger(32))
      return failure();

    // Build at the truncating op when it is fused away: its destination is
    // written there, and it need not dominate the matmul.
    if (truncatingOp)
      rewriter.setInsertionPoint(truncatingOp);

    if (!hardwareTarget.empty()) {
      SmallVector<Value, 2> gemminiInputs{input0, input1};
      llvm::SmallSetVector<Operation *, 2> redundantExtensions;
      AliasAnalysis aliasAnalysis(matMulOp->getParentOp());
      // Cycle samples and ordering fences do not access matrix buffers. They
      // must not prevent folding the PyTorch BF16 extensions/transpose.
      auto isTimingOperation = [](Operation *op) {
        if (isa<LLVM::FenceOp>(op))
          return true;
        auto call = dyn_cast<LLVM::CallOp>(op);
        return call && call.getCallee() == "llvm.readcyclecounter";
      };
      bool bTranspose = false;
      linalg::TransposeOp redundantTranspose;
      // torch.matmul(a.float(), b.float().T) transposes after extension.
      // Recover that host view first, then fold its BF16 extension below.
      auto rhsType = cast<MemRefType>(gemminiInputs[1].getType());
      if (rhsType.getElementType().isF32() &&
          gemminiInputs[1].getDefiningOp<memref::AllocOp>()) {
        Value rhs = gemminiInputs[1];
        for (Operation *previous = matMulOp->getPrevNode(); previous;
             previous = previous->getPrevNode()) {
          if (auto transpose = dyn_cast<linalg::TransposeOp>(previous)) {
            if (transpose.getInit() == rhs &&
                transpose.getPermutation() == ArrayRef<int64_t>({1, 0})) {
              Value source = transpose.getInput();
              bool unchanged = aliasAnalysis.alias(source, output0).isNo();
              for (Operation *between = transpose->getNextNode();
                   between != matMulOp.getOperation();
                   between = between->getNextNode())
                if (!isTimingOperation(between) &&
                    (aliasAnalysis.getModRef(between, source).isMod() ||
                     isa<memref::DeallocOp>(between)))
                  unchanged = false;
              if (unchanged) {
                gemminiInputs[1] = source;
                bTranspose = true;
                if (llvm::all_of(rhs.getUsers(), [&](Operation *user) {
                      return user == transpose || user == matMulOp ||
                             isa<memref::DeallocOp>(user);
                    }))
                  redundantTranspose = transpose;
              }
              break;
            }
          }
          if (!isTimingOperation(previous) &&
              aliasAnalysis.getModRef(previous, rhs).isMod())
            break;
        }
      }
      // An FP32 matmul of extended BF16 values has exactly the inputs that
      // Gemmini consumes. Keep its FP32 result through fullC, and bypass the
      // input extensions instead of changing BF16 matmul rounding semantics.
      for (Value &input : gemminiInputs) {
        auto type = dyn_cast<MemRefType>(input.getType());
        if (type && type.getElementType().isBF16())
          continue;
        if (!type || !type.getElementType().isF32() ||
            !input.getDefiningOp<memref::AllocOp>())
          return matMulOp.emitOpError(
              "Chipyard matmul requires BF16 inputs or their FP32 extensions");
        linalg::GenericOp extension;
        for (Operation *previous = matMulOp->getPrevNode(); previous;
             previous = previous->getPrevNode()) {
          auto generic = dyn_cast<linalg::GenericOp>(previous);
          if (generic && generic.getOutputs().size() == 1 &&
              generic.getOutputs().front() == input) {
            extension = generic;
            break;
          }
          if (isTimingOperation(previous))
            continue;
          if (aliasAnalysis.getModRef(previous, input).isMod())
            break;
        }
        if (!extension || extension.getInputs().size() != 1 ||
            extension.getNumResults() != 0)
          return matMulOp.emitOpError("requires an elementwise BF16 extension");
        Value source = extension.getInputs().front();
        auto sourceType = dyn_cast<MemRefType>(source.getType());
        auto maps = extension.getIndexingMapsArray();
        Block &body = extension.getRegion().front();
        if (!sourceType || !sourceType.getElementType().isBF16() ||
            sourceType.getShape() != type.getShape() || maps.size() != 2 ||
            !maps[0].isIdentity() || !maps[1].isIdentity() ||
            !llvm::all_of(extension.getIteratorTypesArray(),
                          [](utils::IteratorType iterator) {
                            return iterator == utils::IteratorType::parallel;
                          }) ||
            body.getNumArguments() != 2 || !body.getArgument(1).use_empty() ||
            body.getOperations().size() != 2)
          return matMulOp.emitOpError("requires an elementwise BF16 extension");
        auto extend = dyn_cast<arith::ExtFOp>(body.front());
        auto yield = dyn_cast<linalg::YieldOp>(body.back());
        if (!extend || !yield || extend.getIn() != body.getArgument(0) ||
            yield.getValues().size() != 1 ||
            yield.getValues().front() != extend.getResult())
          return matMulOp.emitOpError("requires an elementwise BF16 extension");
        if (!aliasAnalysis.alias(source, output0).isNo() ||
            !aliasAnalysis.alias(input, output0).isNo())
          return matMulOp.emitOpError(
              "extended BF16 input must not alias the matmul output");
        for (Operation *between = extension->getNextNode();
             between != matMulOp.getOperation();
             between = between->getNextNode())
          if (!isTimingOperation(between) &&
              (aliasAnalysis.getModRef(between, source).isMod() ||
               isa<memref::DeallocOp>(between)))
            return matMulOp.emitOpError(
                "BF16 input must remain unchanged until matmul");

        // A fresh allocation with only direct matrix/vector users cannot be
        // observed by unrelated profiler or VPU operations. Retain casts
        // whose buffers escape, have aliases, or are read inside regions.
        bool redundant = llvm::all_of(input.getUsers(), [&](Operation *user) {
          return user == extension || user == matMulOp ||
                 isa<memref::DeallocOp>(user) ||
                 (user->getBlock() == extension->getBlock() &&
                  (isa<linalg::LinalgOp>(user) ||
                   isa<gemmini::MatmulOp, gemmini::TileMatMulOp,
                       gemmini::VpuSoftmaxOp, npu::tvela::SoftmaxBufferOp>(
                       user)));
        });
        for (Operation *user = extension->getNextNode(); user;
             user = user->getNextNode()) {
          if (!redundant)
            break;
          if (user == matMulOp || user == redundantTranspose ||
              isa<memref::DeallocOp>(user) ||
              isTimingOperation(user) ||
              !llvm::is_contained(input.getUsers(), user))
            continue;
          if (auto generic = dyn_cast<linalg::GenericOp>(user)) {
            if (generic.getOutputs().size() == 1 &&
                generic.getOutputs().front() == input &&
                generic.getIndexingMapsArray().back().isIdentity() &&
                generic.getRegion().front().getArguments().back().use_empty() &&
                llvm::all_of(generic.getIteratorTypesArray(),
                             [](utils::IteratorType iterator) {
                               return iterator == utils::IteratorType::parallel;
                             }) &&
                llvm::all_of(generic.getInputs(), [&](Value value) {
                  return aliasAnalysis.alias(value, input).isNo();
                }))
              break;
          }
          if (auto matmul = dyn_cast<gemmini::MatmulOp>(user))
            if (matmul.getOutput() == input && !matmul.getAccumulator() &&
                aliasAnalysis.alias(matmul.getLhs(), input).isNo() &&
                aliasAnalysis.alias(matmul.getRhs(), input).isNo())
              break;
          if (auto tile = dyn_cast<gemmini::TileMatMulOp>(user))
            if (tile.getCArray() == input && tile.getNoBias() &&
                aliasAnalysis.alias(tile.getAArray(), input).isNo() &&
                aliasAnalysis.alias(tile.getBArray(), input).isNo())
              break;
          bool observed = false;
          if (auto interface = dyn_cast<MemoryEffectOpInterface>(user)) {
            SmallVector<MemoryEffects::EffectInstance> effects;
            interface.getEffects(effects);
            for (auto effect : effects) {
              if (!isa<MemoryEffects::Read>(effect.getEffect()))
                continue;
              Value value = effect.getValue();
              // A static global cannot alias this fresh private allocation.
              if (value && value.getDefiningOp<memref::GetGlobalOp>())
                continue;
              if (!value || !aliasAnalysis.alias(value, input).isNo())
                observed = true;
            }
          } else {
            observed = !isMemoryEffectFree(user);
          }
          if (observed) {
            redundant = false;
            break;
          }
        }
        if (redundant)
          redundantExtensions.insert(extension.getOperation());
        input = source;
      }
      Value rhs = gemminiInputs[1];
      if (!bTranspose && rhs.getDefiningOp<memref::AllocOp>()) {
        linalg::TransposeOp transpose;
        for (Operation *previous = matMulOp->getPrevNode(); previous;
             previous = previous->getPrevNode()) {
          auto candidate = dyn_cast<linalg::TransposeOp>(previous);
          if (candidate && candidate.getInit() == rhs) {
            transpose = candidate;
            break;
          }
          if (isTimingOperation(previous))
            continue;
          if (aliasAnalysis.getModRef(previous, rhs).isMod())
            break;
        }
        if (transpose &&
            transpose.getPermutation() == ArrayRef<int64_t>({1, 0})) {
          Value source = transpose.getInput();
          bool unchanged = aliasAnalysis.alias(source, output0).isNo();
          for (Operation *between = transpose->getNextNode();
               between != matMulOp.getOperation();
               between = between->getNextNode())
            if (!isTimingOperation(between) &&
                (aliasAnalysis.getModRef(between, source).isMod() ||
                 isa<memref::DeallocOp>(between)))
              unchanged = false;
          if (unchanged) {
            // Pass the original BF16 K buffer to the hardware transpose.
            // Retain the CPU transpose if another operation still reads it.
            bool redundant = llvm::all_of(rhs.getUsers(), [&](Operation *user) {
              return user == transpose || user == matMulOp ||
                     isa<memref::DeallocOp>(user) ||
                     (user->getBlock() == transpose->getBlock() &&
                      isa<linalg::LinalgOp>(user));
            });
            for (Operation *user = transpose->getNextNode(); redundant && user;
                 user = user->getNextNode()) {
              if (user == matMulOp || isa<memref::DeallocOp>(user) ||
                  redundantExtensions.contains(user) ||
                  !llvm::is_contained(rhs.getUsers(), user))
                continue;
              if (auto next = dyn_cast<linalg::TransposeOp>(user))
                if (next.getInit() == rhs &&
                    aliasAnalysis.alias(next.getInput(), rhs).isNo())
                  break;
              redundant = false;
            }
            if (redundant)
              redundantTranspose = transpose;
            gemminiInputs[1] = source;
            bTranspose = true;
          }
        }
      }
      if ((hardwareTarget != "1x16" && hardwareTarget != "4x8") ||
          !gemminiOutputType.getElementType().isF32())
        return matMulOp.emitOpError(
            "Chipyard ordinary matmul requires target=1x16 or "
            "4x8, BF16 inputs and FP32 accumulation");
      // linalg.matmul adds to its initial output. Use that buffer as D on
      // the first K step, unless a private output is known to start at +0.
      // In that case noBias initializes the accumulator in hardware.
      linalg::FillOp zeroFill;
      bool removeZeroFill = false;
      if (output0.getDefiningOp<memref::AllocOp>()) {
        for (Operation *previous = matMulOp->getPrevNode(); previous;
             previous = previous->getPrevNode()) {
          if (auto fill = dyn_cast<linalg::FillOp>(previous)) {
            if (fill.getOutputs().size() == 1 &&
                fill.getOutputs().front() == output0) {
              llvm::APFloat initial(0.0f);
              if (fill.getInputs().size() == 1 &&
                  matchPattern(fill.getInputs().front(),
                               m_ConstantFloat(&initial)) &&
                  initial.isZero() && !initial.isNegative())
                zeroFill = fill;
              break;
            }
          }
          if (!isTimingOperation(previous) &&
              aliasAnalysis.getModRef(previous, output0).isMod())
            break;
        }
        if (zeroFill) {
          removeZeroFill = true;
          for (Operation *between = zeroFill->getNextNode();
               between != matMulOp.getOperation();
               between = between->getNextNode())
            if (!isTimingOperation(between) &&
                aliasAnalysis.getModRef(between, output0).isRef())
              removeZeroFill = false;
        }
      }
      SmallVector<Value> operands{gemminiInputs[0], gemminiInputs[1], output0};
      if (!zeroFill)
        operands.push_back(output0);
      NamedAttrList attrs;
      attrs.set("transpose_rhs", rewriter.getBoolAttr(bTranspose));
      // lhs, rhs, output, accumulator, valid_length.
      attrs.set("operandSegmentSizes",
                rewriter.getDenseI32ArrayAttr(
                    {1, 1, 1, int32_t(operands.size() - 3), 0, 0}));
      rewriter.create<gemmini::MatmulOp>(loc, TypeRange{}, operands, attrs);
      rewriter.eraseOp(matMulOp);
      if (removeZeroFill)
        rewriter.eraseOp(zeroFill);
      for (Operation *extension : redundantExtensions)
        rewriter.eraseOp(extension);
      if (redundantTranspose)
        rewriter.eraseOp(redundantTranspose);
      return success();
    }

    MemRefType biasType =
        MemRefType::get(gemminiOutputType.getShape(), rewriter.getI32Type());
    TypedAttr fillOpInputAttr = rewriter.getI32IntegerAttr(0);
    Type fillOpInsType = rewriter.getI32Type();
    if (accType == "f32") {
      biasType =
          MemRefType::get(gemminiOutputType.getShape(), rewriter.getF32Type());
      fillOpInputAttr = rewriter.getF32FloatAttr(0);
      fillOpInsType = rewriter.getF32Type();
    }
    llvm::APFloat scale1((float)1.0);
    llvm::APFloat scale0((float)0.0);
    Value bias = rewriter.create<memref::AllocOp>(loc, biasType);
    Value fillOpInputValue =
        rewriter.create<arith::ConstantOp>(loc, fillOpInsType, fillOpInputAttr);
    rewriter.create<linalg::FillOp>(loc, fillOpInputValue, bias);
    auto tileMatMulOp = rewriter.create<gemmini::TileMatMulOp>(
        loc, input0, input1, gemminiOutput, bias,
        /*aScaleFactor = */ scale1,
        /*bScaleFactor = */ scale1, /*dScaleFactor = */ scale1, /*act = */ 0,
        /*accScale = */ scale1, /*bertScale = */ scale0);
    // fullC controls both the Gemmini move-out format and the DRAM stride. It
    // must therefore describe the buffer passed as C, not the intermediate
    // linalg.matmul accumulator that may have been fused away.
    if (inputElementType.isInteger(8) && outputElementType.isInteger(32))
      tileMatMulOp->setAttr("fullC", rewriter.getBoolAttr(true));
    rewriter.create<memref::DeallocOp>(loc, bias);

    if (!truncatingOp) {
      rewriter.eraseOp(matMulOp);
      return success();
    }

    // Collect before erasing anything: a user stays on the accumulator's use
    // list until the conversion driver commits the erasure.
    Operation *accumulatorAlloc = output0.getDefiningOp();
    llvm::SmallSetVector<Operation *, 4> deadUsers;
    for (Operation *user : output0.getUsers())
      if (isa<memref::DeallocOp, linalg::FillOp>(user))
        deadUsers.insert(user);
    rewriter.eraseOp(matMulOp);
    rewriter.eraseOp(truncatingOp);
    for (Operation *user : deadUsers)
      rewriter.eraseOp(user);
    rewriter.eraseOp(accumulatorAlloc);
    return success();
  }

private:
  std::string accType;
  bool fuseTruncation;
  std::string hardwareTarget;
};

class TernaryMatmulLowering
    : public OpRewritePattern<tvela::TernaryMatmulBufferOp> {
public:
  using OpRewritePattern<tvela::TernaryMatmulBufferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tvela::TernaryMatmulBufferOp matmulOp,
                                PatternRewriter &rewriter) const override {
    Location loc = matmulOp.getLoc();
    auto outputType = cast<MemRefType>(matmulOp.getOutput().getType());
    auto biasType =
        MemRefType::get(outputType.getShape(), rewriter.getI32Type());
    Value bias = rewriter.create<memref::AllocOp>(loc, biasType);

    llvm::APFloat scale1(1.0f);
    llvm::APFloat scale0(0.0f);
    auto tileMatmulOp = rewriter.create<gemmini::TileMatMulOp>(
        loc, matmulOp.getLhs(), matmulOp.getPackedRhs(), matmulOp.getOutput(),
        bias, scale1, scale1, scale1, /*act=*/0, scale1, scale0);
    tileMatmulOp->setAttr("noBias", rewriter.getBoolAttr(true));
    tileMatmulOp->setAttr("ternary", rewriter.getBoolAttr(true));
    rewriter.create<memref::DeallocOp>(loc, bias);
    rewriter.eraseOp(matmulOp);
    return success();
  }
};

class MatmulBufferLowering : public OpRewritePattern<tvela::MatmulBufferOp> {
public:
  using OpRewritePattern<tvela::MatmulBufferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tvela::MatmulBufferOp op,
                                PatternRewriter &rewriter) const override {
    // lhs, rhs, output, accumulator, valid_length.
    NamedAttrList attrs(op->getAttrs());
    attrs.set("operandSegmentSizes",
              rewriter.getDenseI32ArrayAttr(
                  {1, 1, 1, int32_t(op->getNumOperands() - 3), 0, 0}));
    rewriter.replaceOpWithNewOp<gemmini::MatmulOp>(op, TypeRange{},
                                                   op->getOperands(), attrs);
    return success();
  }
};

class OnlineSoftmaxLowering
    : public OpRewritePattern<tvela::OnlineSoftmaxBufferOp> {
public:
  using OpRewritePattern<tvela::OnlineSoftmaxBufferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tvela::OnlineSoftmaxBufferOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<gemmini::VpuOnlineSoftmaxOp>(
        op, TypeRange{}, op->getOperands(), op->getAttrs());
    return success();
  }
};

class RowRescaleLowering
    : public OpRewritePattern<tvela::RowRescaleBufferOp> {
public:
  using OpRewritePattern<tvela::RowRescaleBufferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tvela::RowRescaleBufferOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<gemmini::VpuRescaleOp>(
        op, TypeRange{}, op->getOperands(), op->getAttrs());
    return success();
  }
};

class StoreLowering : public OpRewritePattern<tvela::StoreBufferOp> {
public:
  using OpRewritePattern<tvela::StoreBufferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tvela::StoreBufferOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<gemmini::StoreOp>(
        op, TypeRange{}, op->getOperands(), op->getAttrs());
    return success();
  }
};

class AttentionLowering
    : public OpRewritePattern<::npu::tvela::AttentionBufferOp> {
  int64_t requestedQ, requestedKV, profileKVPrefix;
  bool pipelined;
  std::string hardwareTarget;

public:
  AttentionLowering(MLIRContext *context, int64_t qRows, int64_t kvRows,
                    int64_t profilePrefix, bool pipelined,
                    std::string hardwareTarget)
      : OpRewritePattern(context), requestedQ(qRows), requestedKV(kvRows),
        profileKVPrefix(profilePrefix), pipelined(pipelined),
        hardwareTarget(hardwareTarget) {}
  LogicalResult matchAndRewrite(::npu::tvela::AttentionBufferOp op,
                                PatternRewriter &rewriter) const override {
    if ((hardwareTarget != "1x16" && hardwareTarget != "4x8") ||
        op.getTarget() != hardwareTarget)
      return op.emitOpError("attention target does not match "
                            "--convert-linalg-to-gemmini=target=<1x16|4x8>");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || !llvm::hasSingleElement(function.getBody()) ||
        op->getBlock() != &function.getBody().front())
      return op.emitOpError(
          "native FA schedule requires a straight-line function body");
    if (requestedQ < 0 || requestedKV < 0)
      return op.emitOpError("FA block overrides must be nonnegative");

    rewriter.replaceOpWithNewOp<gemmini::AttentionOp>(
        op, op.getQ(), op.getK(), op.getV(), op.getOutput(), op.getTargetAttr(),
        op.getQueryBaseAttr(), op.getScaleAttr(),
        rewriter.getI64IntegerAttr(requestedQ),
        rewriter.getI64IntegerAttr(requestedKV), op.getProfilerFlagsAttr(),
        op.getTraceCapacityAttr(), rewriter.getI64IntegerAttr(profileKVPrefix),
        rewriter.getBoolAttr(pipelined));
    return success();
  }
};

// Decode attention -> gemmini.decode_attention on [H,D] / [Hkv,S,D] views
// with the scratch of one row block (two score slots, the output, the VPU
// running state) as standard ACC/state memrefs; lower-gemmini placement
// assigns them and expands the execution-time KV-block loop. A row block is
// the largest divisor of the KV group's query heads within DIM rows (one
// row tile); larger groups run as several row blocks reading the same K/V.
// Capacity policy (required structure): the KV block starts at the request
// (fa-kv-rows / kv_block, default 256, at most S_max) and halves down to DIM
// until one group's QK/PV blocks and scratch fit the target ACC/SPAD;
// otherwise compilation stops with an error. S_max need not be a multiple of
// the block: the last block of a capacity that is not reads only the rows
// left (lower-gemmini's expansion).
class DecodeAttentionBufferLowering
    : public OpRewritePattern<tvela::DecodeAttentionBufferOp> {
  int64_t requestedKV;
  bool pipelined;
  std::string hardwareTarget;
  int64_t accRowsOption, bankRowsOption;

public:
  DecodeAttentionBufferLowering(MLIRContext *context, int64_t kvRows,
                                bool pipelined, std::string hardwareTarget,
                                int64_t accRows = 0, int64_t bankRows = 0)
      : OpRewritePattern(context), requestedKV(kvRows), pipelined(pipelined),
        hardwareTarget(std::move(hardwareTarget)), accRowsOption(accRows),
        bankRowsOption(bankRows) {}
  LogicalResult matchAndRewrite(tvela::DecodeAttentionBufferOp op,
                                PatternRewriter &rewriter) const override {
    if (hardwareTarget != "1x16" && hardwareTarget != "4x8")
      return op.emitOpError(
          "decode attention requires "
          "--convert-linalg-to-gemmini=target=<1x16|4x8>");
    // The target's Gemmini geometry: acc-rows / bank-rows when given (the
    // configuration's generated sizes), else the target's defaults
    // (lower-gemmini re-checks the plan). A private unit runs on one owner:
    // its scratch must fit that owner's ACC/SPAD.
    int64_t dim = hardwareTarget == "1x16" ? 16 : 8;
    int64_t accRows = accRowsOption > 0 ? accRowsOption
                      : hardwareTarget == "1x16" ? 4096

                                                 : 8192;
    int64_t bankRows = bankRowsOption > 0 ? bankRowsOption
                       : hardwareTarget == "1x16" ? 2048

                                                  : 4096;
    Location loc = op.getLoc();
    auto dense = [&](Value buffer,
                     ArrayRef<ReassociationIndices> groups) -> Value {
      auto type = cast<MemRefType>(buffer.getType());
      // Groups that merge only unit dimensions into one other (a head or
      // KV-head slice of a [1, H, 1, D] / [1, Hkv, S, D] buffer: its unit
      // batch stride need not match) drop them through a rank-reducing
      // view instead of a copy.
      bool unitOnly = llvm::all_of(groups, [&](const ReassociationIndices &g) {
        return llvm::count_if(g, [&](int64_t d) { return type.getDimSize(d) != 1; }) <= 1;
      });
      if (!memref::CollapseShapeOp::isGuaranteedCollapsible(type, groups) &&
          unitOnly && type.hasStaticShape()) {
        SmallVector<int64_t> shape;
        for (const ReassociationIndices &g : groups) {
          int64_t size = 1;
          for (int64_t d : g)
            size *= type.getDimSize(d);
          shape.push_back(size);
        }
        SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
        SmallVector<OpFoldResult> sizes, strides(type.getRank(), rewriter.getIndexAttr(1));
        for (int64_t d = 0; d < type.getRank(); ++d)
          sizes.push_back(rewriter.getIndexAttr(type.getDimSize(d)));
        auto reduced = cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
            shape, type, offsets, sizes, strides));
        return rewriter.create<memref::SubViewOp>(loc, reduced, buffer, offsets,
                                                  sizes, strides);
      }
      if (!memref::CollapseShapeOp::isGuaranteedCollapsible(type, groups)) {
        auto copyType = MemRefType::get(type.getShape(), type.getElementType());
        Value copy = rewriter.create<memref::AllocOp>(loc, copyType);
        rewriter.create<memref::CopyOp>(loc, buffer, copy);
        buffer = copy;
      }
      return rewriter.create<memref::CollapseShapeOp>(loc, buffer, groups);
    };
    auto qType = cast<MemRefType>(op.getQ().getType());
    auto kType = cast<MemRefType>(op.getK().getType());
    auto vType = cast<MemRefType>(op.getV().getType());
    SmallVector<ReassociationIndices> rows;
    if (qType.getRank() == 4)
      rows = {{0, 1, 2}, {3}};
    SmallVector<ReassociationIndices> caches;
    for (int64_t i = 0, e = kType.getRank(); i < e; ++i)
      if (i + 3 < e)
        continue;
      else if (i + 3 == e)
        caches.push_back(llvm::to_vector(llvm::seq<int64_t>(0, i + 1)));
      else
        caches.push_back({i});
    Value q = rows.empty() ? op.getQ() : dense(op.getQ(), rows);
    Value output = rows.empty() ? op.getOutput() : dense(op.getOutput(), rows);
    Value k = kType.getRank() == 3 ? op.getK() : dense(op.getK(), caches);
    Value v = vType.getRank() == 3 ? op.getV() : dense(op.getV(), caches);
    auto q2 = cast<MemRefType>(q.getType());
    auto k3 = cast<MemRefType>(k.getType());
    auto v3 = cast<MemRefType>(v.getType());
    int64_t heads = q2.getDimSize(0), width = q2.getDimSize(1);
    int64_t kvHeads = k3.getDimSize(0), capacity = k3.getDimSize(1);
    int64_t columns = v3.getDimSize(2), blockRows = 0;
    for (int64_t rows = std::min<int64_t>(heads / kvHeads, dim);
         rows >= 1 && !blockRows; --rows)
      if ((heads / kvHeads) % rows == 0)
        blockRows = rows;
    auto tiles = [&](int64_t n) { return (n + dim - 1) / dim; };
    // ACC halves (placement): the score slots take one offset in both
    // halves, O the lower half, and the upper half ends with the two VPU
    // scratch tiles.
    auto fits = [&](int64_t block) {
      int64_t i = tiles(blockRows), j = tiles(block), k = tiles(width),
              n = tiles(columns);
      return i * j * dim <= accRows / 2 && i * n * dim <= accRows / 2 &&
             i * dim <= bankRows && j * dim <= bankRows &&
             n * j * dim <= bankRows && k >= 1 &&
             (i * j + i * n) * dim <= accRows / 2 &&
             (i * j + 2) * dim <= accRows / 2;
    };
    int64_t block = op.getKvBlock() ? op.getKvBlock()
                                    : (requestedKV ? requestedKV : 256);
    block = std::min(block, capacity);
    while (block > dim && !fits(block))
      block = std::max<int64_t>(dim, block / 2);
    if (!fits(block))
      return op.emitOpError("decode attention block does not fit the target "
                            "ACC/SPAD at any KV block down to DIM (")
             << dim << ") for S_max=" << capacity;
    auto f32 = rewriter.getF32Type();
    auto acc = rewriter.getI64IntegerAttr(1);
    // `pair`: the buffer the slot alternates with (the opposite ACC half).
    auto matrix = [&](int64_t id, int64_t height, int64_t length,
                      int64_t pair = -1) -> Value {
      auto flat = rewriter.create<memref::AllocaOp>(
          loc, MemRefType::get({height * length}, f32,
                               MemRefLayoutAttrInterface{}, acc));
      flat->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
      if (pair >= 0)
        flat->setAttr("buffer_pair", rewriter.getI64IntegerAttr(pair));
      return rewriter.create<memref::ReinterpretCastOp>(
          loc,
          MemRefType::get({height, length}, f32, MemRefLayoutAttrInterface{},
                          acc),
          flat, 0, ArrayRef<int64_t>{height, length},
          ArrayRef<int64_t>{length, 1});
    };
    auto state = [&](int64_t id) -> Value {
      auto value = rewriter.create<memref::AllocaOp>(
          loc, MemRefType::get({blockRows}, f32, MemRefLayoutAttrInterface{},
                               rewriter.getI64IntegerAttr(2)));
      value->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
      return value;
    };
    // ACC scratch IDs of this decode only (placement then gives each
    // decode's scratch its own lifetime); the VPU state IDs are shared.
    int64_t base = 0;
    op->getParentOfType<func::FuncOp>().walk([&](Operation *other) {
      if (auto id = other->getAttrOfType<IntegerAttr>("buffer_id"))
        base = std::max(base, id.getInt() + 1);
    });
    Value scores0 = matrix(base, blockRows, block, base + 1);
    Value scores1 = matrix(base + 1, blockRows, block, base);
    Value accumulator = matrix(base + 2, blockRows, columns);
    Value maximum = state(0), denominator = state(1), alpha = state(2);
    auto decode = rewriter.replaceOpWithNewOp<gemmini::DecodeAttentionOp>(
        op, q, k, v, output, op.getLength(), scores0, scores1, accumulator,
        maximum, denominator, alpha, op.getScaleAttr(),
        rewriter.getI64IntegerAttr(block), rewriter.getBoolAttr(pipelined));
    return success();
  }
};

// Prefill attention -> gemmini.prefill_attention on [H,M,D] / [Hkv,S,D]
// views (leading batch dimensions folded into the heads) with the scratch of
// one query block (two score slots of kv_block keys, the output rows, the
// VPU running state), as for decode: lower-gemmini placement assigns it (and
// stops when it does not fit, as for the unrolled blocks) and expands the
// head, query-block and KV-block loops. The block plan is the tensor
// lowering's (prefill blocks keep their sizes; the matmul lowering tiles
// their K steps).
class PrefillAttentionBufferLowering
    : public OpRewritePattern<tvela::PrefillAttentionBufferOp> {
  bool pipelined;
  std::string hardwareTarget;

public:
  PrefillAttentionBufferLowering(MLIRContext *context, bool pipelined,
                                 std::string hardwareTarget)
      : OpRewritePattern(context), pipelined(pipelined),
        hardwareTarget(std::move(hardwareTarget)) {}
  LogicalResult matchAndRewrite(tvela::PrefillAttentionBufferOp op,
                                PatternRewriter &rewriter) const override {
    if (hardwareTarget != "1x16" && hardwareTarget != "4x8")
      return op.emitOpError(
          "prefill attention requires "
          "--convert-linalg-to-gemmini=target=<1x16|4x8>");
    Location loc = op.getLoc();
    // [.., H, M, D] -> [B*H, M, D] (a copy only when not collapsible).
    auto heads = [&](Value buffer) -> Value {
      auto type = cast<MemRefType>(buffer.getType());
      int64_t rank = type.getRank();
      if (rank == 3)
        return buffer;
      if (rank == 2)
        return rewriter.create<memref::ExpandShapeOp>(
            loc,
            MemRefType::get({1, type.getDimSize(0), type.getDimSize(1)},
                            type.getElementType(),
                            MemRefLayoutAttrInterface{},
                            type.getMemorySpace()),
            buffer, ArrayRef<ReassociationIndices>{{0, 1}, {2}});
      SmallVector<ReassociationIndices> groups{
          llvm::to_vector(llvm::seq<int64_t>(0, rank - 2)), {rank - 2},
          {rank - 1}};
      if (!memref::CollapseShapeOp::isGuaranteedCollapsible(type, groups)) {
        Value copy = rewriter.create<memref::AllocOp>(
            loc, MemRefType::get(type.getShape(), type.getElementType()));
        rewriter.create<memref::CopyOp>(loc, buffer, copy);
        buffer = copy;
      }
      return rewriter.create<memref::CollapseShapeOp>(loc, buffer, groups);
    };
    Value q = heads(op.getQ()), k = heads(op.getK()), v = heads(op.getV());
    Value output = heads(op.getOutput());
    int64_t columns = cast<MemRefType>(v.getType()).getDimSize(2);
    int64_t rows = op.getQBlock(), block = op.getKvBlock();
    auto f32 = rewriter.getF32Type();
    auto acc = rewriter.getI64IntegerAttr(1);
    auto matrix = [&](int64_t id, int64_t height, int64_t length,
                      int64_t pair = -1) -> Value {
      auto flat = rewriter.create<memref::AllocaOp>(
          loc, MemRefType::get({height * length}, f32,
                               MemRefLayoutAttrInterface{}, acc));
      flat->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
      if (pair >= 0)
        flat->setAttr("buffer_pair", rewriter.getI64IntegerAttr(pair));
      return rewriter.create<memref::ReinterpretCastOp>(
          loc,
          MemRefType::get({height, length}, f32, MemRefLayoutAttrInterface{},
                          acc),
          flat, 0, ArrayRef<int64_t>{height, length},
          ArrayRef<int64_t>{length, 1});
    };
    auto state = [&](int64_t id) -> Value {
      auto value = rewriter.create<memref::AllocaOp>(
          loc, MemRefType::get({rows}, f32, MemRefLayoutAttrInterface{},
                               rewriter.getI64IntegerAttr(2)));
      value->setAttr("buffer_id", rewriter.getI64IntegerAttr(id));
      return value;
    };
    int64_t base = 0;
    op->getParentOfType<func::FuncOp>().walk([&](Operation *other) {
      if (auto id = other->getAttrOfType<IntegerAttr>("buffer_id"))
        base = std::max(base, id.getInt() + 1);
    });
    Value scores0 = matrix(base, rows, block, base + 1);
    Value scores1 = matrix(base + 1, rows, block, base);
    Value accumulator = matrix(base + 2, rows, columns);
    Value maximum = state(0), denominator = state(1), alpha = state(2);
    rewriter.replaceOpWithNewOp<gemmini::PrefillAttentionOp>(
        op, q, k, v, output, scores0, scores1, accumulator, maximum,
        denominator, alpha, op.getScaleAttr(), op.getCausalAttr(),
        op.getQBlockAttr(), op.getKvBlockAttr(),
        rewriter.getBoolAttr(pipelined), op.getQueryOffsetAttr());
    return success();
  }
};

template <typename OpTy, typename GemminiOpTy>
class VpuLowering : public OpRewritePattern<OpTy> {
  std::string hardwareTarget;

public:
  VpuLowering(MLIRContext *context, std::string hardwareTarget)
      : OpRewritePattern<OpTy>(context), hardwareTarget(hardwareTarget) {}
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (hardwareTarget != "1x16" && hardwareTarget != "4x8")
      return op.emitOpError("requires a Chipyard VPU target");
    rewriter.template replaceOpWithNewOp<GemminiOpTy>(
        op, TypeRange{}, op->getOperands(), op->getAttrs());
    return success();
  }
};

class Conv2DNchwFchwLowering
    : public OpRewritePattern<linalg::Conv2DNchwFchwOp> {
public:
  explicit Conv2DNchwFchwLowering(MLIRContext *context, std::string accType)
      : OpRewritePattern(context), accType(accType) {}
  using OpRewritePattern<linalg::Conv2DNchwFchwOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::Conv2DNchwFchwOp convOp,
                                PatternRewriter &rewriter) const override {
    auto inputs = convOp.getInputs();
    Value input0 = inputs[0];
    Value input1 = inputs[1];
    Value output = convOp.getOutputs()[0];
    Location loc = convOp.getLoc();
    MemRefType inputType = dyn_cast<MemRefType>(input0.getType());
    MemRefType weightsType = dyn_cast<MemRefType>(input1.getType());
    MemRefType outputType = dyn_cast<MemRefType>(output.getType());
    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> outputShape = outputType.getShape();
    ArrayRef<int64_t> weightsShape = weightsType.getShape();
    Type inputElemType = inputType.getElementType();
    Type weightsElemType = weightsType.getElementType();
    Type outputElemType = outputType.getElementType();
    DenseIntElementsAttr dilationsAttr = convOp.getDilationsAttr();
    DenseIntElementsAttr stridesAttr = convOp.getStrides();
    size_t dilations = 1;
    size_t strides = 1;
    // Gemmini only support 1-D dilations.
    if (dilationsAttr)
      dilations = (*dilationsAttr.begin()).getLimitedValue();
    if (stridesAttr)
      strides = (*stridesAttr.begin()).getLimitedValue();
    SmallVector<int64_t> inputMatShape = {inputShape[0], inputShape[2],
                                          inputShape[3], inputShape[1]};
    SmallVector<int64_t> weightsMatShape = {
        weightsShape[1] * weightsShape[2] * weightsShape[3], weightsShape[0]};
    MemRefType inputMatType = MemRefType::get(inputMatShape, inputElemType);
    MemRefType weightsMatType =
        MemRefType::get(weightsMatShape, weightsElemType);
    Value inputMat = rewriter.create<memref::AllocOp>(loc, inputMatType);
    Value weightsMat = rewriter.create<memref::AllocOp>(loc, weightsMatType);
    MemRefType biasType =
        MemRefType::get(weightsShape[0], rewriter.getI32Type());
    if (accType == "f32")
      biasType = MemRefType::get(weightsShape[0], rewriter.getF32Type());
    SmallVector<int64_t, 2> outputMatShape = {
        inputShape[0] * outputShape[2] * outputShape[3], outputShape[1]};
    MemRefType outputMatType = MemRefType::get(outputMatShape, outputElemType);
    Value bias = rewriter.create<memref::AllocOp>(loc, biasType);
    TypedAttr zeroAttr = rewriter.getI32IntegerAttr(0);
    if (accType == "f32")
      zeroAttr = rewriter.getF32FloatAttr(0);
    Value zero = rewriter.create<arith::ConstantOp>(loc, zeroAttr);
    rewriter.create<linalg::FillOp>(loc, zero, bias);
    Value outputMat = rewriter.create<memref::AllocOp>(loc, outputMatType);
    TypedAttr outDimAttr = rewriter.getI64IntegerAttr(outputShape[2]);
    Value outDim = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64Type(), outDimAttr);
    Value kernelDim =
        rewriter.create<arith::ConstantIndexOp>(loc, weightsShape[2]);
    Value inChannels =
        rewriter.create<arith::ConstantIndexOp>(loc, inputShape[1]);
    SmallVector<Value, 4> loopIvs0;
    SmallVector<Value, 4> loopIvs1;
    Operation *loopOp = nullptr;
    for (unsigned i = 0, e = inputShape.size(); i != e; i++) {
      Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, inputShape[i]);
      Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      loopIvs0.push_back(loop.getInductionVar());
      rewriter.setInsertionPointToStart(loop.getBody());
      if (i == 0)
        loopOp = loop.getOperation();
    }
    loopIvs1.push_back(loopIvs0[0]);
    loopIvs1.push_back(loopIvs0[2]);
    loopIvs1.push_back(loopIvs0[3]);
    loopIvs1.push_back(loopIvs0[1]);
    Value element = rewriter.create<memref::LoadOp>(loc, input0, loopIvs0);
    rewriter.create<memref::StoreOp>(loc, element, inputMat, loopIvs1);
    rewriter.setInsertionPointAfter(loopOp);
    loopIvs0.clear();
    loopIvs1.clear();
    for (unsigned i = 0, e = weightsShape.size(); i != e; i++) {
      Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, weightsShape[i]);
      Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      loopIvs0.push_back(loop.getInductionVar());
      rewriter.setInsertionPointToStart(loop.getBody());
      if (i == 0)
        loopOp = loop.getOperation();
    }
    Value tmp0 =
        rewriter.create<arith::MulIOp>(loc, /*krow*/ loopIvs0[2], kernelDim);
    tmp0 = rewriter.create<arith::MulIOp>(loc, tmp0, inChannels);
    Value tmp1 =
        rewriter.create<arith::MulIOp>(loc, /*kcol*/ loopIvs0[3], inChannels);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, tmp1);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, /*inchannel*/ loopIvs0[1]);
    tmp1 = rewriter.create<memref::LoadOp>(loc, input1, loopIvs0);
    SmallVector<Value, 2> valueRange = {tmp0, loopIvs0[0]};
    rewriter.create<memref::StoreOp>(loc, tmp1, weightsMat, valueRange);
    rewriter.setInsertionPointAfter(loopOp);
    kernelDim = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(weightsShape[2]));
    rewriter.create<gemmini::TileConvOp>(
        loc, inputMat, weightsMat, bias, outputMat, outDim, outDim, kernelDim,
        llvm::APFloat(float(1.0)), strides, dilations);
    rewriter.eraseOp(convOp);
    loopIvs0.clear();
    loopIvs1.clear();
    for (unsigned i = 0, e = outputShape.size(); i != e; i++) {
      Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, outputShape[i]);
      Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      loopIvs0.push_back(loop.getInductionVar());
      rewriter.setInsertionPointToStart(loop.getBody());
      if (i == 0)
        loopOp = loop.getOperation();
    }
    outDim = rewriter.create<arith::ConstantIndexOp>(loc, outputShape[2]);
    tmp0 = rewriter.create<arith::MulIOp>(loc, loopIvs0[0], outDim);
    tmp0 = rewriter.create<arith::MulIOp>(loc, tmp0, outDim);
    tmp1 = rewriter.create<arith::MulIOp>(loc, loopIvs0[2], outDim);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, tmp1);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, loopIvs0[3]);
    loopIvs1.push_back(tmp0);
    loopIvs1.push_back(loopIvs0[1]);
    tmp1 = rewriter.create<memref::LoadOp>(loc, outputMat, loopIvs1);
    rewriter.create<memref::StoreOp>(loc, tmp1, output, loopIvs0);
    rewriter.setInsertionPointAfter(loopOp);
    rewriter.create<memref::DeallocOp>(loc, inputMat);
    rewriter.create<memref::DeallocOp>(loc, weightsMat);
    rewriter.create<memref::DeallocOp>(loc, outputMat);
    rewriter.create<memref::DeallocOp>(loc, bias);
    return success();
  }

private:
  std::string accType;
};

class Conv2DNhwcHwcfLowering
    : public OpRewritePattern<linalg::Conv2DNhwcHwcfOp> {
public:
  explicit Conv2DNhwcHwcfLowering(MLIRContext *context, std::string accType)
      : OpRewritePattern(context), accType(accType) {}
  using OpRewritePattern<linalg::Conv2DNhwcHwcfOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::Conv2DNhwcHwcfOp convOp,
                                PatternRewriter &rewriter) const override {
    Value input = convOp.getInputs()[0];
    Value kernel = convOp.getInputs()[1];
    Value output = convOp.getOutputs()[0];
    Location loc = convOp.getLoc();
    MemRefType inputType = dyn_cast<MemRefType>(input.getType());
    MemRefType kernelType = dyn_cast<MemRefType>(kernel.getType());
    MemRefType outputType = dyn_cast<MemRefType>(output.getType());
    Type kernelElemType = kernelType.getElementType();
    Type outputElemType = outputType.getElementType();
    ArrayRef<int64_t> inputShape = inputType.getShape();
    DenseIntElementsAttr dilationsAttr = convOp.getDilationsAttr();
    DenseIntElementsAttr stridesAttr = convOp.getStrides();
    size_t dilations = 1;
    size_t strides = 1;
    // Gemmini only support 1-D dilations.
    if (dilationsAttr)
      dilations = (*dilationsAttr.begin()).getLimitedValue();
    if (stridesAttr)
      strides = (*stridesAttr.begin()).getLimitedValue();

    if (inputShape[1] != inputShape[2])
      return failure();
    ArrayRef<int64_t> kernelShape = kernelType.getShape();
    if (kernelShape[0] != kernelShape[1])
      return failure();
    ArrayRef<int64_t> outputShape = outputType.getShape();
    // Create kernelMat and outputMat.
    SmallVector<int64_t> memRefShape = {
        kernelShape[0] * kernelShape[1] * kernelShape[2], kernelShape[3]};
    MemRefType kernelMatType = MemRefType::get(memRefShape, kernelElemType);
    Value kernelMat = rewriter.create<memref::AllocOp>(loc, kernelMatType);
    memRefShape.assign(
        {outputShape[0] * outputShape[1] * outputShape[2], outputShape[3]});
    MemRefType outputMatType = MemRefType::get(memRefShape, outputElemType);
    Value outputMat = rewriter.create<memref::AllocOp>(loc, outputMatType);
    memRefShape.assign({outputShape[3]});
    MemRefType biasType = MemRefType::get(memRefShape, rewriter.getI32Type());
    if (accType == "f32")
      biasType = MemRefType::get(memRefShape, rewriter.getF32Type());
    Value bias = rewriter.create<memref::AllocOp>(loc, biasType);
    TypedAttr attr = rewriter.getI32IntegerAttr(0);
    if (accType == "f32")
      attr = rewriter.getF32FloatAttr(0);
    Value constant0 = rewriter.create<arith::ConstantOp>(loc, attr);
    SmallVector<Value, 1> inputs = {constant0};
    SmallVector<Value, 1> outputs = {bias};
    rewriter.create<linalg::FillOp>(loc, inputs, outputs);
    // Transferring kernel data to kernelMat.
    Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Operation *loopOp = nullptr;
    SmallVector<Value, 4> loopIvs;
    for (size_t i = 0; i != kernelShape.size(); i++) {
      Value upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, kernelShape[i]);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      loopIvs.push_back(loop.getInductionVar());
      if (i == 0)
        loopOp = loop.getOperation();
      rewriter.setInsertionPointToStart(loop.getBody());
    }
    Value kernelDim =
        rewriter.create<arith::ConstantIndexOp>(loc, kernelShape[1]);
    Value inChannels =
        rewriter.create<arith::ConstantIndexOp>(loc, kernelShape[2]);
    Value tmp0 = rewriter.create<arith::MulIOp>(loc, loopIvs[0], kernelDim);
    tmp0 = rewriter.create<arith::MulIOp>(loc, tmp0, inChannels);
    Value tmp1 = rewriter.create<arith::MulIOp>(loc, loopIvs[1], inChannels);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, tmp1);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, loopIvs[2]);
    tmp1 = rewriter.create<memref::LoadOp>(loc, kernel, loopIvs);
    SmallVector<Value, 2> indices = {tmp0, loopIvs[3]};
    rewriter.create<memref::StoreOp>(loc, tmp1, kernelMat, indices);
    rewriter.setInsertionPointAfter(loopOp);
    attr = rewriter.getI64IntegerAttr(outputShape[1]);
    Value outDim = rewriter.create<arith::ConstantOp>(loc, attr);
    attr = rewriter.getI64IntegerAttr(kernelShape[1]);
    kernelDim = rewriter.create<arith::ConstantOp>(loc, attr);
    rewriter.create<gemmini::TileConvOp>(
        loc, input, kernelMat, bias, outputMat, outDim, outDim, kernelDim,
        llvm::APFloat(float(1.0)), strides, dilations);
    // after the conv operation is completed, the data in outputmat needs to be
    // transferred into output.
    loopIvs.clear();
    indices.clear();
    for (size_t i = 0; i < outputShape.size(); i++) {
      Value upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, outputShape[i]);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      loopIvs.push_back(loop.getInductionVar());
      if (i == 0)
        loopOp = loop.getOperation();
      rewriter.setInsertionPointToStart(loop.getBody());
    }

    // Because outputRow is equal to outputCol,here you only need to use
    // outputRow.
    Value row = rewriter.create<arith::ConstantIndexOp>(loc, outputShape[1]);
    tmp0 = rewriter.create<arith::MulIOp>(loc, loopIvs[0], row);
    tmp0 = rewriter.create<arith::MulIOp>(loc, tmp0, row);
    tmp1 = rewriter.create<arith::MulIOp>(loc, row, loopIvs[1]);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, tmp1);
    tmp0 = rewriter.create<arith::AddIOp>(loc, tmp0, loopIvs[2]);
    indices.assign({tmp0, loopIvs[3]});
    tmp0 = rewriter.create<memref::LoadOp>(loc, outputMat, indices);
    rewriter.create<memref::StoreOp>(loc, tmp0, output, loopIvs);
    rewriter.setInsertionPointAfter(loopOp);
    rewriter.create<memref::DeallocOp>(loc, kernelMat);
    rewriter.create<memref::DeallocOp>(loc, outputMat);
    rewriter.create<memref::DeallocOp>(loc, bias);
    rewriter.eraseOp(convOp);
    return success();
  }

private:
  std::string accType;
};

class MemRefCopyLowering : public OpRewritePattern<memref::CopyOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &rewriter) const override {
    auto source = dyn_cast<MemRefType>(op.getSource().getType());
    auto target = dyn_cast<MemRefType>(op.getTarget().getType());
    if (!source || !target || source.getRank() != target.getRank())
      return failure();
    rewriter.replaceOpWithNewOp<linalg::CopyOp>(op, op.getSource(),
                                               op.getTarget());
    return success();
  }
};

class BatchMatMulOpLowering : public OpRewritePattern<linalg::BatchMatmulOp> {
public:
  using OpRewritePattern<linalg::BatchMatmulOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::BatchMatmulOp batchMatMulOp,
                                PatternRewriter &rewriter) const override {
    Location loc = batchMatMulOp.getLoc();
    auto inputs = batchMatMulOp.getInputs();
    Value input0 = inputs[0];
    Value input1 = inputs[1];
    Value output = batchMatMulOp.getOutputs()[0];
    MemRefType input0Type = dyn_cast<MemRefType>(input0.getType());
    ArrayRef<int64_t> input0Shape = input0Type.getShape();
    MemRefType input1Type = dyn_cast<MemRefType>(input1.getType());
    ArrayRef<int64_t> input1Shape = input1Type.getShape();
    MemRefType outputType = dyn_cast<MemRefType>(output.getType());
    ArrayRef<int64_t> outputShape = outputType.getShape();
    Type elemType = input0Type.getElementType();
    for (unsigned i = 0; i != input0Shape[0]; i++) {
      SmallVector<int64_t> staticOffsets = {i, 0, 0};
      SmallVector<int64_t> staticSizes = {1, input0Shape[1], input0Shape[2]};
      SmallVector<int64_t> staticStrides = {1, 1, 1};
      SmallVector<int64_t> resultShape = {input0Shape[1], input0Shape[2]};
      SmallVector<int64_t> layout = {input0Shape[2], 1};
      FailureOr<StridedLayoutAttr> computelayout =
          StridedLayoutAttr::get(batchMatMulOp.getContext(),
                                 i * input0Shape[1] * input0Shape[2], layout);
      MemRefType resultType =
          MemRefType::get(resultShape, elemType, *computelayout, 0);
      Value subInput0 = rewriter.create<memref::SubViewOp>(
          loc, resultType, input0, staticOffsets, staticSizes, staticStrides);

      staticSizes.assign({1, input1Shape[1], input1Shape[2]});
      resultShape.assign({input1Shape[1], input1Shape[2]});
      layout.assign({input1Shape[2], 1});
      computelayout =
          StridedLayoutAttr::get(batchMatMulOp.getContext(),
                                 i * input1Shape[1] * input1Shape[2], layout);
      resultType = MemRefType::get(resultShape, elemType, *computelayout, 0);
      Value subInput1 = rewriter.create<memref::SubViewOp>(
          loc, resultType, input1, staticOffsets, staticSizes, staticStrides);

      staticSizes.assign({1, outputShape[1], outputShape[2]});
      resultShape.assign({outputShape[1], outputShape[2]});
      layout.assign({outputShape[2], 1});
      computelayout =
          StridedLayoutAttr::get(batchMatMulOp.getContext(),
                                 i * outputShape[1] * outputShape[2], layout);
      resultType = MemRefType::get(resultShape, elemType, *computelayout, 0);
      Value subOutput = rewriter.create<memref::SubViewOp>(
          loc, resultType, output, staticOffsets, staticSizes, staticStrides);
      SmallVector<Value> inputs = {subInput0, subInput1};
      SmallVector<Value> output = {subOutput};
      rewriter.create<linalg::MatmulOp>(batchMatMulOp.getLoc(), inputs, output);
    }
    rewriter.eraseOp(batchMatMulOp.getOperation());
    return success();
  }
};

} // namespace

void populateLowerLinalgToGemminiConversionPatterns(
    RewritePatternSet &patterns, std::string accType, bool fuseTruncation,
    int64_t faQRows, int64_t faKVRows, int64_t faProfileKVPrefix,
    bool faPipelined, std::string hardwareTarget, int64_t accRows = 0,
    int64_t bankRows = 0) {
  patterns.add<MatmulLowering>(patterns.getContext(), accType, fuseTruncation,
                               hardwareTarget);
  patterns.add<TernaryMatmulLowering>(patterns.getContext());
  patterns.add<MatmulBufferLowering, OnlineSoftmaxLowering,
               RowRescaleLowering, StoreLowering>(patterns.getContext());
  patterns.add<AttentionLowering>(
      patterns.getContext(), faQRows, faKVRows, faProfileKVPrefix, faPipelined,
      hardwareTarget);
  patterns.add<DecodeAttentionBufferLowering>(patterns.getContext(), faKVRows,
                                              faPipelined, hardwareTarget,
                                              accRows, bankRows);
  patterns.add<PrefillAttentionBufferLowering>(patterns.getContext(),
                                               faPipelined, hardwareTarget);
  patterns.add<VpuLowering<tvela::SoftmaxBufferOp, gemmini::VpuSoftmaxOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::ReluBufferOp, gemmini::VpuReluOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::SigmoidBufferOp, gemmini::VpuSigmoidOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::TanhBufferOp, gemmini::VpuTanhOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::GeluBufferOp, gemmini::VpuGeluOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::SiluBufferOp, gemmini::VpuSiluOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::NegBufferOp, gemmini::VpuNegOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::CopyBufferOp, gemmini::VpuCopyOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::AddBufferOp, gemmini::VpuAddOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::MulBufferOp, gemmini::VpuMulOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::SwigluBufferOp, gemmini::VpuSwigluOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::RmsNormBufferOp, gemmini::VpuRmsNormOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<
      VpuLowering<tvela::RowSumSquaresBufferOp, gemmini::VpuRowSumSquaresOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::RmsScaleBufferOp, gemmini::VpuRmsScaleOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::FinalNormBufferOp, gemmini::VpuFinalNormOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::BatchNormBufferOp, gemmini::VpuBatchNormOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::RopeBufferOp, gemmini::VpuRopeOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<VpuLowering<tvela::PermuteBufferOp, gemmini::VpuPermuteOp>>(
      patterns.getContext(), hardwareTarget);
  patterns.add<Conv2DNchwFchwLowering>(patterns.getContext(), accType);
  patterns.add<Conv2DNhwcHwcfLowering>(patterns.getContext(), accType);
  patterns.add<BatchMatMulOpLowering>(patterns.getContext());
}

//===----------------------------------------------------------------------===//
// LowerLinalgToGemmini
//===----------------------------------------------------------------------===//

namespace {
// Recognize the tensor form of the BF16-extension matmul already handled by
// MatMulOpLowering after bufferization. Expose it before block fusion without
// changing arbitrary FP32 CPU matmuls or BF16 output-rounding boundaries.
// ---------------------------------------------------------------------------
// BF16 conversions between operations (tensor level).
//
// A conversion is an identity-map, all-parallel linalg.generic whose body is
// a single arith.extf or arith.truncf of its input. Exact rewrites always
// apply: truncf(extf(x)) == x, and a matmul may read the FP32 value that a
// truncf would have rounded (its A operand is rounded the same way on the
// way into Gemmini). With bf16-intermediate-rounding=elide, roundings that
// PyTorch's BF16 graph performs between operations are dropped as well:
// extf(truncf(x)) -> x and extf(matmul BF16 result) -> FP32 matmul result.
// Extensions move toward producers through reshapes/transposes; truncations
// move toward consumers only through free reshapes, so a CPU transpose keeps
// working on BF16 data.
// ---------------------------------------------------------------------------
enum class Conversion { None, Extend, Truncate };

Conversion conversionKind(Operation *op) {
  auto generic = dyn_cast_or_null<linalg::GenericOp>(op);
  if (!generic || generic.getNumDpsInputs() != 1 ||
      generic.getNumDpsInits() != 1 || generic->getNumResults() != 1 ||
      !generic.hasTensorSemantics() ||
      !llvm::all_of(generic.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); }) ||
      !llvm::all_of(generic.getIteratorTypesArray(), [](auto iterator) {
        return iterator == utils::IteratorType::parallel;
      }))
    return Conversion::None;
  Block &body = generic.getRegion().front();
  if (body.getOperations().size() != 2)
    return Conversion::None;
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  Operation &first = body.front();
  if (!yield || yield.getNumOperands() != 1 || first.getNumResults() != 1 ||
      first.getNumOperands() != 1 ||
      yield.getOperand(0) != first.getResult(0) ||
      first.getOperand(0) != body.getArgument(0))
    return Conversion::None;
  if (isa<arith::ExtFOp>(first))
    return Conversion::Extend;
  if (isa<arith::TruncFOp>(first))
    return Conversion::Truncate;
  return Conversion::None;
}

Value createConversion(PatternRewriter &rewriter, Location loc, Value source,
                       Type element, bool extend) {
  auto type = cast<RankedTensorType>(source.getType());
  Value init =
      rewriter.create<tensor::EmptyOp>(loc, type.getShape(), element);
  AffineMap map = rewriter.getMultiDimIdentityMap(type.getRank());
  SmallVector<utils::IteratorType> iterators(type.getRank(),
                                             utils::IteratorType::parallel);
  return rewriter
      .create<linalg::GenericOp>(
          loc, TypeRange{init.getType()}, ValueRange{source}, ValueRange{init},
          ArrayRef<AffineMap>{map, map}, iterators,
          [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
            Value value =
                extend ? builder.create<arith::ExtFOp>(bodyLoc, element, args[0])
                             .getResult()
                       : builder.create<arith::TruncFOp>(bodyLoc, element,
                                                         args[0])
                             .getResult();
            builder.create<linalg::YieldOp>(bodyLoc, value);
          })
      .getResult(0);
}

bool isLayoutOp(Operation *op, bool transposes) {
  return isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op) ||
         (transposes && isa_and_nonnull<linalg::TransposeOp>(op));
}

// The same reshape/transpose applied to `source` (another element type).
Value rebuildLayout(PatternRewriter &rewriter, Operation *layout,
                    Value source) {
  Type element = cast<RankedTensorType>(source.getType()).getElementType();
  auto type = cast<RankedTensorType>(layout->getResult(0).getType())
                  .clone(element);
  if (auto expand = dyn_cast<tensor::ExpandShapeOp>(layout))
    return rewriter.create<tensor::ExpandShapeOp>(
        expand.getLoc(), type, source, expand.getReassociationIndices());
  if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(layout))
    return rewriter.create<tensor::CollapseShapeOp>(
        collapse.getLoc(), type, source, collapse.getReassociationIndices());
  auto transpose = cast<linalg::TransposeOp>(layout);
  Value init = rewriter.create<tensor::EmptyOp>(transpose.getLoc(),
                                                type.getShape(), element);
  return rewriter
      .create<linalg::TransposeOp>(transpose.getLoc(), source, init,
                                   transpose.getPermutation())
      ->getResult(0);
}

// extf(layout(x)) -> layout(extf(x)). A linalg consumer (for example the
// linalg.matmul recognizer) keeps its adjacent extension.
class HoistExtendThroughLayout : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (conversionKind(op) != Conversion::Extend ||
        llvm::any_of(op->getUsers(), [](Operation *user) {
          auto contraction = dyn_cast<linalg::LinalgOp>(user);
          return contraction && contraction.getNumReductionLoops() > 0;
        }))
      return failure();
    Operation *layout = op.getDpsInputs()[0].getDefiningOp();
    if (!isLayoutOp(layout, true) || !layout->getResult(0).hasOneUse())
      return failure();
    Type element = cast<RankedTensorType>(op->getResult(0).getType())
                       .getElementType();
    Value converted = createConversion(rewriter, op.getLoc(),
                                       layout->getOperand(0), element, true);
    rewriter.replaceOp(op, rebuildLayout(rewriter, layout, converted));
    rewriter.eraseOp(layout);
    return success();
  }
};

// extract_slice(x)... each followed by extf -> extract_slice(extf(x)) when
// every user of x is a column slice (a horizontally fused projection): one
// conversion of the producer result, which ExtendMatmulResult then removes.
// A slice kept in BF16 (e.g. the V columns of a fused Q/K/V projection,
// written to the KV cache) becomes truncf(extract_slice(extf(x))): exact,
// and once the matmul produces FP32 it is the same round-to-nearest-even of
// the FP32 accumulator that a BF16 Gemmini move-out performs.
class HoistExtendThroughSlices : public OpRewritePattern<tvela::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tvela::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Value result = op.getResult();
    auto type = dyn_cast<RankedTensorType>(result.getType());
    auto widens = [](tensor::ExtractSliceOp slice) {
      return !slice.getResult().use_empty() &&
             llvm::all_of(slice->getUsers(), [](Operation *reader) {
               return conversionKind(reader) == Conversion::Extend;
             });
    };
    // The slices may read a reshape of the result (e.g. [T, N] expanded
    // back to [B, T, N] by a linear layer on a 3-D input).
    Value sliced = result;
    Operation *reshape = nullptr;
    if (result.hasOneUse() && isLayoutOp(*result.getUsers().begin(), false)) {
      reshape = *result.getUsers().begin();
      sliced = reshape->getResult(0);
    }
    if (!type || !type.getElementType().isBF16() || sliced.use_empty() ||
        llvm::any_of(sliced.getUsers(),
                     [](Operation *user) {
                       return !isa<tensor::ExtractSliceOp>(user);
                     }) ||
        llvm::none_of(sliced.getUsers(), [&](Operation *user) {
          return widens(cast<tensor::ExtractSliceOp>(user));
        }))
      return failure();
    rewriter.setInsertionPointAfter(reshape ? reshape : op.getOperation());
    Value widened = createConversion(rewriter, op.getLoc(), result,
                                     rewriter.getF32Type(), true);
    if (reshape)
      widened = rebuildLayout(rewriter, reshape, widened);
    for (Operation *user : llvm::make_early_inc_range(sliced.getUsers())) {
      auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
      if (!slice || user == widened.getDefiningOp())
        continue;
      rewriter.setInsertionPoint(slice);
      auto sliceType = slice.getType().clone(rewriter.getF32Type());
      Value wide = rewriter.create<tensor::ExtractSliceOp>(
          slice.getLoc(), sliceType, widened, slice.getMixedOffsets(),
          slice.getMixedSizes(), slice.getMixedStrides());
      if (widens(slice)) {
        for (Operation *reader : llvm::make_early_inc_range(slice->getUsers()))
          rewriter.replaceOp(reader, wide);
        rewriter.eraseOp(slice);
      } else {
        rewriter.replaceOp(slice, createConversion(rewriter, slice.getLoc(), wide,
                                                   rewriter.getBF16Type(),
                                                   false));
      }
    }
    return success();
  }
};

// A column slice of a one-row matrix ([1,N] -> [1,n], or [1,1,N] ->
// [1,1,n]) as a slice of the vector [N] expanded back: its buffer then has
// canonical strides, so later reshapes stay views (this MLIR's
// collapse_shape compares the meaningless stride of a size-1 dimension and
// would copy otherwise).
class UnitRowSlice : public OpRewritePattern<tensor::ExtractSliceOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::ExtractSliceOp op,
                                PatternRewriter &rewriter) const override {
    auto source = op.getSourceType();
    auto result = op.getType();
    int64_t rank = source.getRank();
    auto unitRows = [&](RankedTensorType type) {
      for (int64_t axis = 0; axis + 1 < rank; ++axis)
        if (type.getDimSize(axis) != 1)
          return false;
      return true;
    };
    if (rank < 2 || result.getRank() != rank || !source.hasStaticShape() ||
        !result.hasStaticShape() || !unitRows(source) || !unitRows(result) ||
        source.getShape().back() == result.getShape().back() ||
        !op.hasUnitStride() ||
        !llvm::all_of(op.getStaticOffsets(), [](int64_t v) {
          return !ShapedType::isDynamic(v);
        }))
      return failure();
    Location loc = op.getLoc();
    ReassociationIndices all;
    for (int64_t axis = 0; axis < rank; ++axis)
      all.push_back(axis);
    Value vector = rewriter.create<tensor::CollapseShapeOp>(
        loc, op.getSource(), ArrayRef<ReassociationIndices>{all});
    Value part = rewriter.create<tensor::ExtractSliceOp>(
        loc,
        RankedTensorType::get({result.getShape().back()},
                              result.getElementType()),
        vector,
        ArrayRef<OpFoldResult>{
            rewriter.getIndexAttr(op.getStaticOffsets().back())},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(result.getShape().back())},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        op, result, part, ArrayRef<ReassociationIndices>{all});
    return success();
  }
};

// reshape(truncf(x)) -> truncf(reshape(x)): reshapes are free views.
class SinkTruncateThroughReshape : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (conversionKind(op) != Conversion::Truncate ||
        !op->getResult(0).hasOneUse())
      return failure();
    Operation *reshape = *op->getResult(0).getUsers().begin();
    if (!isLayoutOp(reshape, false))
      return failure();
    Type element = cast<RankedTensorType>(op->getResult(0).getType())
                       .getElementType();
    rewriter.setInsertionPoint(reshape);
    Value relaid = rebuildLayout(rewriter, reshape, op.getDpsInputs()[0]);
    rewriter.replaceOp(reshape, createConversion(rewriter, reshape->getLoc(),
                                                 relaid, element, false));
    rewriter.eraseOp(op);
    return success();
  }
};

// truncf(insert_slice(src, dest)) -> insert_slice(truncf(src), truncf(dest))
// for a destination chain built on tensor.empty (for example attention heads
// assembled into one output), so each producer gets its own truncation.
class HoistTruncateThroughInsertSlice
    : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (conversionKind(op) != Conversion::Truncate)
      return failure();
    // Free reshapes between the assembly and the truncation move along.
    SmallVector<Operation *> reshapes;
    Value assembled = op.getDpsInputs()[0];
    while (isLayoutOp(assembled.getDefiningOp(), false) &&
           assembled.hasOneUse()) {
      reshapes.push_back(assembled.getDefiningOp());
      assembled = assembled.getDefiningOp()->getOperand(0);
    }
    auto insert = assembled.getDefiningOp<tensor::InsertSliceOp>();
    if (!insert || !insert->hasOneUse())
      return failure();
    Value dest = insert.getDest();
    while (auto inner = dest.getDefiningOp<tensor::InsertSliceOp>()) {
      if (!inner->hasOneUse())
        return failure();
      dest = inner.getDest();
    }
    if (!dest.getDefiningOp<tensor::EmptyOp>())
      return failure();
    Type element =
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    rewriter.setInsertionPoint(op);
    Value source = createConversion(rewriter, op.getLoc(), insert.getSource(),
                                    element, false);
    Value target = createConversion(rewriter, op.getLoc(), insert.getDest(),
                                    element, false);
    Value result = rewriter.create<tensor::InsertSliceOp>(
        op.getLoc(), source, target, insert.getMixedOffsets(),
        insert.getMixedSizes(), insert.getMixedStrides());
    for (Operation *reshape : llvm::reverse(reshapes))
      result = rebuildLayout(rewriter, reshape, result);
    rewriter.replaceOp(op, result);
    for (Operation *reshape : reshapes)
      rewriter.eraseOp(reshape);
    rewriter.eraseOp(insert);
    return success();
  }
};

// A conversion of uninitialized contents is uninitialized contents.
class ConvertEmptyTensor : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (conversionKind(op) == Conversion::None ||
        !op.getDpsInputs()[0].getDefiningOp<tensor::EmptyOp>())
      return failure();
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, type.getShape(),
                                                 type.getElementType());
    return success();
  }
};

class CancelConversionPair : public OpRewritePattern<linalg::GenericOp> {
  bool elide;

public:
  CancelConversionPair(MLIRContext *context, bool elide)
      : OpRewritePattern(context), elide(elide) {}
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    Conversion outer = conversionKind(op);
    if (outer == Conversion::None)
      return failure();
    Operation *producer = op.getDpsInputs()[0].getDefiningOp();
    Conversion inner = conversionKind(producer);
    if (inner == Conversion::None || outer == inner)
      return failure();
    Value original = cast<linalg::GenericOp>(producer).getDpsInputs()[0];
    if (original.getType() != op->getResult(0).getType() ||
        (outer == Conversion::Extend && !elide))
      return failure();
    rewriter.replaceOp(op, original);
    return success();
  }
};

// extf(extract_slice(truncf(x))) -> extract_slice(x) (elide only): a slice of
// a rounded value read back as FP32, e.g. the last token's residual row in
// the last layer, reads the FP32 value itself. The truncation stays for its
// other readers (and folds away when the slice was the last one).
class ElideSlicedRounding : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (conversionKind(op) != Conversion::Extend)
      return failure();
    auto slice = op.getDpsInputs()[0].getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice)
      return failure();
    Operation *producer = slice.getSource().getDefiningOp();
    if (conversionKind(producer) != Conversion::Truncate)
      return failure();
    Value original = cast<linalg::GenericOp>(producer).getDpsInputs()[0];
    Type element =
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    if (cast<RankedTensorType>(original.getType()).getElementType() != element)
      return failure();
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        op, slice.getType().clone(element), original, slice.getMixedOffsets(),
        slice.getMixedSizes(), slice.getMixedStrides());
    return success();
  }
};

// extf(matmul BF16 result) -> FP32 matmul result (full_C move-out): only
// when every reader extends it, so no new truncation is introduced.
class ExtendMatmulResult : public OpRewritePattern<tvela::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tvela::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto memory = op->getAttrOfType<IntegerAttr>("memory");
    if (!type || !type.getElementType().isBF16() ||
        (memory && memory.getInt()) || op->use_empty() ||
        llvm::any_of(op->getUsers(), [](Operation *user) {
          return conversionKind(user) != Conversion::Extend ||
                 !cast<RankedTensorType>(user->getResult(0).getType())
                      .getElementType()
                      .isF32();
        }))
      return failure();
    auto widened = rewriter.create<tvela::MatmulOp>(
        op.getLoc(), TypeRange{type.clone(rewriter.getF32Type())},
        op->getOperands(), op->getAttrs());
    for (Operation *user : llvm::make_early_inc_range(op->getUsers()))
      rewriter.replaceOp(user, widened->getResults());
    rewriter.eraseOp(op);
    return success();
  }
};

// matmul(truncf(x)) -> matmul(x) when x comes from an accelerator operation:
// the FP32 A operand is rounded identically before Gemmini, and the FP32
// connection lets placement keep x on chip.
class FloatMatmulLhs : public OpRewritePattern<tvela::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tvela::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Operation *truncate = op->getOperand(0).getDefiningOp();
    if (conversionKind(truncate) != Conversion::Truncate)
      return failure();
    Value source = cast<linalg::GenericOp>(truncate).getDpsInputs()[0];
    Value root = source;
    while (isLayoutOp(root.getDefiningOp(), false))
      root = root.getDefiningOp()->getOperand(0);
    Operation *producer = root.getDefiningOp();
    if (!cast<RankedTensorType>(source.getType()).getElementType().isF32() ||
        !producer || !isa<tvela::TVelaDialect>(producer->getDialect()))
      return failure();
    rewriter.updateRootInPlace(op, [&] { op->setOperand(0, source); });
    return success();
  }
};

// List-schedule mixed matrix/vector DAGs before bufferization. SSA edges
// describe mathematical dependencies; declared resident-buffer aliases add
// RAW/WAR/WAW edges. No attention-stage names or fixed QK/PV sequence is used.
class TVelaPipeline : public RewritePattern {
public:
  TVelaPipeline(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), 1, context) {}
  LogicalResult matchAndRewrite(Operation *first,
                                PatternRewriter &rewriter) const override {
    if (first->hasAttr("pipelined"))
      return failure();
    auto compute = [](Operation *op) {
      return isa<tvela::MatmulOp, tvela::OnlineSoftmaxOp, tvela::RowRescaleOp,
                 tvela::StoreOp, tvela::SoftmaxOp, tvela::ReluOp,
                 tvela::SigmoidOp, tvela::TanhOp, tvela::GeluOp, tvela::SiluOp,
                 tvela::NegOp, tvela::CopyOp, tvela::AddOp, tvela::MulOp,
                 tvela::SwigluOp, tvela::RmsNormOp, tvela::FinalNormOp,
                 tvela::BatchNormOp, tvela::RopeOp, tvela::PermuteOp,
                 tvela::RowSumSquaresOp, tvela::RmsScaleOp>(op);
    };
    auto metadata = [](Operation *op) {
      return isa<arith::ConstantOp, tensor::EmptyOp, tensor::ExtractSliceOp,
                 tensor::InsertSliceOp, tensor::CollapseShapeOp,
                 tensor::ExpandShapeOp, tensor::CastOp>(op);
    };
    if (!compute(first))
      return failure();
    // Greedy rewriting visits later operations first. Only schedule the start
    // of a complete pure region, never a suffix of another candidate region.
    Operation *previous = first->getPrevNode();
    while (previous && metadata(previous))
      previous = previous->getPrevNode();
    if (previous && compute(previous) &&
        (!isa<tvela::StoreOp>(previous) || previous->hasAttr("block_fused")))
      return failure();
    SmallVector<Operation *> selected;
    // The scanned region [first, end): every producer of a selected operation
    // in this block that is not before `first`.
    DenseSet<Operation *> region;
    for (Operation *op = first; op; op = op->getNextNode()) {
      if (!isMemoryEffectFree(op) || (!compute(op) && !metadata(op)))
        break;
      region.insert(op);
      if (compute(op)) {
        if (op->hasAttr("pipelined"))
          break;
        selected.push_back(op);
      }
      // A host store is a completion boundary, including between heads and
      // query blocks. Explicit profiler/timing operations also end a region.
      if (isa<tvela::StoreOp>(op) && !op->hasAttr("block_fused"))
        break;
    }
    if (selected.size() < 3 ||
        llvm::none_of(selected, [](Operation *op) {
          return isa<tvela::MatmulOp>(op);
        }) || llvm::all_of(selected, [](Operation *op) {
          return isa<tvela::MatmulOp>(op);
        }))
      return failure();
    using Key = std::pair<unsigned, int64_t>;
    struct Node {
      Operation *op;
      unsigned request = 0, stage = 0;
      bool matrix, issued = false, completed = false, terminal = true;
      SmallVector<unsigned> dependencies, data;
    };
    SmallVector<Node> nodes;
    DenseMap<Operation *, unsigned> ids;
    DenseMap<Value, Key> keys;
    for (Operation *op : selected) {
      ids[op] = nodes.size();
      nodes.push_back({op, 0, 0, isa<tvela::MatmulOp>(op)});
    }
    std::map<Key, unsigned> writers;
    std::map<Key, SmallVector<unsigned>> readers;
    SmallVector<unsigned> starts, ends;
    SmallVector<bool> bounded;
    DenseMap<int64_t, unsigned> blockRequests;
    int lastOrdered = -1;
    auto keyOf = [&](auto &&self, Value value) -> std::optional<Key> {
      auto found = keys.find(value);
      if (found != keys.end())
        return found->second;
      Operation *op = value.getDefiningOp();
      if (op && isa<tensor::ExtractSliceOp, tensor::CollapseShapeOp,
                    tensor::ExpandShapeOp, tensor::CastOp>(op))
        return self(self, op->getOperand(0));
      return std::nullopt;
    };
    for (unsigned index = 0; index < nodes.size(); ++index) {
      Node &node = nodes[index];
      auto depend = [&](unsigned producer, bool data) {
        if (producer == index)
          return;
        if (!llvm::is_contained(node.dependencies, producer))
          node.dependencies.push_back(producer);
        if (data && !llvm::is_contained(node.data, producer))
          node.data.push_back(producer);
      };
      auto producer = [&](auto &&self, Value value) -> void {
        Operation *op = value.getDefiningOp();
        if (!op)
          return;
        auto found = ids.find(op);
        if (found != ids.end()) {
          depend(found->second, true);
          return;
        }
        if (op->getBlock() == first->getBlock() && metadata(op))
          for (Value operand : op->getOperands())
            self(self, operand);
      };
      for (Value value : node.op->getOperands())
        producer(producer, value);
      // A fusion that emitted its own pipeline (fusion_ordered) keeps its
      // order: an issue edge from the previous such operation.
      if (node.op->hasAttr("fusion_ordered")) {
        if (lastOrdered >= 0)
          depend(lastOrdered, false);
        lastOrdered = index;
      }
      // A block-fused operation belongs to its logical block (e.g. an FFN
      // block's gate, up, SwiGLU and down-chunk updates): one request that
      // holds a slot of every double buffer, whatever its data edges (the
      // down accumulator carried across blocks does not join them).
      if (auto logical = node.op->getAttrOfType<IntegerAttr>("fusion_block")) {
        auto [entry, inserted] =
            blockRequests.try_emplace(logical.getInt(), starts.size());
        if (inserted) {
          starts.push_back(index);
          ends.push_back(index);
          bounded.push_back(true);
        }
        node.request = entry->second;
        for (unsigned dependency : node.data) {
          nodes[dependency].terminal = false;
          if (nodes[dependency].request == node.request)
            node.stage = std::max(node.stage, nodes[dependency].stage + 1);
        }
        ends[node.request] = index;
      } else if (node.data.empty()) {
        node.request = starts.size();
        starts.push_back(index);
        ends.push_back(index);
        auto matrix = dyn_cast<tvela::MatmulOp>(node.op);
        bounded.push_back(matrix && matrix.getMemory() == 1);
      } else {
        for (unsigned dependency : node.data)
          node.request = std::max(node.request, nodes[dependency].request);
        for (unsigned dependency : node.data) {
          nodes[dependency].terminal = false;
          if (nodes[dependency].request == node.request)
            node.stage = std::max(node.stage, nodes[dependency].stage + 1);
        }
        ends[node.request] = index;
      }
      SmallVector<Key> reads, writes;
      for (Value value : node.op->getOperands())
        if (auto key = keyOf(keyOf, value))
          if (!llvm::is_contained(reads, *key))
            reads.push_back(*key);
      if (auto matrix = dyn_cast<tvela::MatmulOp>(node.op)) {
        if (matrix.getMemory() == 1)
          keys[matrix.getResult()] = {1, matrix.getBufferId()};
      } else if (auto softmax = dyn_cast<tvela::OnlineSoftmaxOp>(node.op)) {
        if (auto score = keyOf(keyOf, softmax.getScores()))
          keys[softmax.getProbabilities()] = *score;
        for (unsigned result = 1; result < 4; ++result)
          keys[softmax->getResult(result)] =
              {2, 3 * softmax.getStateId() + result - 1};
      } else if (auto rescale = dyn_cast<tvela::RowRescaleOp>(node.op)) {
        if (rescale.getMemory() == 1)
          if (auto input = keyOf(keyOf, rescale.getInput()))
            keys[rescale.getResult()] = *input;
      } else if (auto sums = dyn_cast<tvela::RowSumSquaresOp>(node.op)) {
        keys[sums.getSums()] = {2, 3 * sums.getStateId()};
      } else if (node.op->hasAttr("block_fused") &&
                 !isa<tvela::StoreOp>(node.op)) {
        if (auto id = node.op->getAttrOfType<IntegerAttr>("buffer_id"))
          keys[node.op->getResult(0)] = {1, id.getInt()};
      }
      for (Value value : node.op->getResults())
        if (auto key = keyOf(keyOf, value))
          if (!llvm::is_contained(writes, *key))
            writes.push_back(*key);
      // A dead slot used as VPU scratch (block fusion) is written too.
      if (auto scratch =
              node.op->getAttrOfType<IntegerAttr>("vpu_scratch_buffer"))
        writes.push_back({1, scratch.getInt()});
      for (Key key : reads) {
        auto writer = writers.find(key);
        if (writer != writers.end())
          depend(writer->second, false);
      }
      for (Key key : writes) {
        auto writer = writers.find(key);
        if (writer != writers.end())
          depend(writer->second, false);
        for (unsigned reader : readers[key])
          depend(reader, false);
        readers[key].clear();
        writers[key] = index;
      }
      for (Key key : reads)
        readers[key].push_back(index);
    }
    SmallVector<Operation *> order;
    // A request has started once any of its operations issued.
    SmallVector<bool> startedRequests(starts.size(), false);
    while (order.size() < nodes.size()) {
      unsigned matrixActive = 0, vpuActive = 0;
      for (const Node &node : nodes)
        if (node.issued && !node.completed)
          (node.matrix ? matrixActive : vpuActive)++;
      int chosen = -1;
      std::array<int, 4> best{};
      for (unsigned index = 0; index < nodes.size(); ++index) {
        Node &node = nodes[index];
        if (node.issued ||
            !llvm::all_of(node.dependencies, [&](unsigned dependency) {
              return nodes[dependency].issued;
            }))
          continue;
        unsigned matrices = matrixActive, vectors = vpuActive;
        for (unsigned dependency : node.dependencies)
          if (!nodes[dependency].completed)
            (nodes[dependency].matrix ? matrices : vectors)--;
        (node.matrix ? matrices : vectors)++;
        if (matrices > 2 || vectors > 1)
          continue;
        unsigned resident = 0, residentBounded = 0;
        for (unsigned request = 0; request < starts.size(); ++request) {
          bool started = startedRequests[request] || node.request == request;
          bool finished = nodes[ends[request]].completed ||
                          llvm::is_contained(node.dependencies, ends[request]);
          resident += started && !finished;
          residentBounded += started && !finished && bounded[request];
        }
        if (residentBounded > 2)
          continue;
        std::array<int, 4> priority{
            int(node.matrix ? matrixActive < 2 : vpuActive < 1), int(resident),
            -int(node.request), -int(node.stage)};
        if (chosen < 0 || priority > best) {
          chosen = index;
          best = priority;
        }
      }
      if (chosen < 0)
        return rewriter.notifyMatchFailure(first, "unschedulable matrix/vector DAG");
      Node &node = nodes[chosen];
      for (unsigned dependency : node.dependencies)
        nodes[dependency].completed = true;
      node.issued = true;
      startedRequests[node.request] = true;
      // Escaping host results have completion fences in their lowering.
      if (node.terminal &&
          !(isa<tvela::MatmulOp>(node.op) &&
            cast<tvela::MatmulOp>(node.op).getMemory() == 1) &&
          !isa<tvela::OnlineSoftmaxOp, tvela::RowRescaleOp,
               tvela::RowSumSquaresOp, tvela::RmsScaleOp>(node.op))
        node.completed = true;
      order.push_back(node.op);
    }
    // Placement keeps the block as [before `first`] [placed, ending at
    // `cursor`] [the rest of the region in its order] [after it], so a
    // producer is after the cursor exactly when it is a region operation not
    // placed yet - no block-order query (each move would make the next one
    // renumber the whole block).
    Operation *cursor = first->getPrevNode();
    DenseSet<Operation *> placed;
    auto place = [&](auto &&self, Operation *op) -> void {
      for (Value operand : op->getOperands())
        if (Operation *producer = operand.getDefiningOp())
          if (region.contains(producer) && !placed.contains(producer))
            self(self, producer);
      if (cursor)
        op->moveAfter(cursor);
      else
        op->moveBefore(&op->getBlock()->front());
      cursor = op;
      placed.insert(op);
    };
    for (Operation *op : order) {
      place(place, op);
      rewriter.updateRootInPlace(
          op, [&] { op->setAttr("pipelined", rewriter.getBoolAttr(true)); });
    }
    return success();
  }
};

// CPU elementwise fusion control: a producer generic fuses into its only
// consumer generic (one CPU loop instead of two, e.g. the embedding gather
// and its BF16->FP32 extension), except for conversions that later steps
// fold elsewhere: a conversion of an accelerator (tvela) result (host format
// finalization writes it from the producer), and an extension read by a
// matmul (the BF16 matmul recognition consumes it).
static bool fuseCpuElementwise(OpOperand *fused) {
  auto producer = fused->get().getDefiningOp<linalg::GenericOp>();
  auto consumer = dyn_cast<linalg::GenericOp>(fused->getOwner());
  if (!producer || !consumer || !producer->hasOneUse())
    return false;
  auto through = [](Value value) {
    while (isa_and_nonnull<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
        value.getDefiningOp()))
      value = value.getDefiningOp()->getOperand(0);
    return value;
  };
  auto accelerator = [](Operation *op) {
    return op && op->getName().getDialectNamespace() == "tvela";
  };
  auto readByMatmul = [&](Value value) {
    SmallVector<Value> values{value};
    for (size_t i = 0; i < values.size(); ++i)
      for (Operation *user : values[i].getUsers()) {
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(user))
          values.push_back(user->getResult(0));
        else if (isa<linalg::MatmulOp, linalg::BatchMatmulOp,
                     linalg::MatmulTransposeBOp>(user) ||
                 isa<tvela::MatmulOp>(user))
          return true;
      }
    return false;
  };
  for (linalg::GenericOp generic : {producer, consumer}) {
    Conversion kind = conversionKind(generic);
    if (kind == Conversion::None)
      continue;
    if (accelerator(through(generic.getDpsInputs()[0]).getDefiningOp()))
      return false;
    if (kind == Conversion::Extend && readByMatmul(generic->getResult(0)))
      return false;
  }
  return true;
}
class PipelineTVelaAttentionPass
    : public PassWrapper<PipelineTVelaAttentionPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineTVelaAttentionPass)
  PipelineTVelaAttentionPass() = default;
  PipelineTVelaAttentionPass(const PipelineTVelaAttentionPass &) {}
  StringRef getArgument() const final { return "pipeline-tvela-attention"; }
  StringRef getDescription() const final {
    return "Pipeline independent matrix/VPU operation DAGs before "
           "bufferization.";
  }

  Option<bool> enabled{*this, "enabled", llvm::cl::desc("Enable dependency/resource-aware matrix/VPU scheduling."),
                       llvm::cl::init(true)};
  Option<std::string> intermediateRounding{
      *this, "bf16-intermediate-rounding",
      llvm::cl::desc("preserve: keep the BF16 rounding PyTorch performs "
                     "between operations; elide: keep FP32 between them"),
      llvm::cl::init("preserve")};
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tvela::TVelaDialect, tensor::TensorDialect,
                    arith::ArithDialect, linalg::LinalgDialect>();
  }
  void runOnOperation() override {
    if (intermediateRounding != "preserve" && intermediateRounding != "elide") {
      getOperation().emitError(
          "bf16-intermediate-rounding must be preserve or elide");
      return signalPassFailure();
    }
    {
      RewritePatternSet conversions(&getContext());
      conversions.add<HoistExtendThroughLayout, SinkTruncateThroughReshape,
                      HoistTruncateThroughInsertSlice, ConvertEmptyTensor,
                      FloatMatmulLhs, HoistExtendThroughSlices>(&getContext());
      conversions.add<CancelConversionPair>(&getContext(),
                                            intermediateRounding == "elide");
      if (intermediateRounding == "elide")
        conversions.add<ExtendMatmulResult, ElideSlicedRounding>(&getContext());
      if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                              std::move(conversions))))
        return signalPassFailure();
    }
    {
      // After the conversions settle (fused projections already widened).
      RewritePatternSet slices(&getContext());
      slices.add<UnitRowSlice>(&getContext());
      if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                              std::move(slices))))
        return signalPassFailure();
    }
    {
      RewritePatternSet fusion(&getContext());
      linalg::populateElementwiseOpsFusionPatterns(fusion, fuseCpuElementwise);
      if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                              std::move(fusion))))
        return signalPassFailure();
    }
    if (!enabled)
      return;
    RewritePatternSet patterns(&getContext());
    patterns.add<TVelaPipeline>(&getContext());
    if (failed(
            applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

// The frontend passes a position or length as a one-element i64 tensor.
static Value scalarIndex(OpBuilder &builder, Location loc, Value value) {
  if (isa<IndexType>(value.getType()))
    return value;
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<Value> zeros(type.getRank(),
                           builder.create<arith::ConstantIndexOp>(loc, 0));
  Value element = builder.create<tensor::ExtractOp>(loc, value, zeros);
  return builder.create<arith::IndexCastOp>(loc, builder.getIndexType(),
                                            element);
}

class DecodeAttentionLowering
    : public OpRewritePattern<tvela::DecodeAttentionOp> {
  int64_t kvRows;

public:
  DecodeAttentionLowering(MLIRContext *context, int64_t kvRows)
      : OpRewritePattern(context), kvRows(kvRows) {}
  static bool normalized(tvela::DecodeAttentionOp op) {
    return isa<IndexType>(op.getLength().getType()) &&
           cast<RankedTensorType>(op.getResult().getType())
               .getElementType()
               .isF32();
  }
  LogicalResult matchAndRewrite(tvela::DecodeAttentionOp op,
                                PatternRewriter &rewriter) const override {
    if (normalized(op))
      return failure();
    Location loc = op.getLoc();
    auto kType = cast<RankedTensorType>(op.getK().getType());
    Value length = scalarIndex(rewriter, loc, op.getLength());
    if (!isa<IndexType>(op.getLength().getType())) {
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      Value capacity = rewriter.create<arith::ConstantIndexOp>(
          loc, kType.getDimSize(kType.getRank() - 2));
      Value inRange = rewriter.create<arith::AndIOp>(
          loc,
          rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                         length, one),
          rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                         length, capacity));
      rewriter.create<cf::AssertOp>(
          loc, inRange, "decode attention requires 1 <= length <= the cache "
                        "length");
    }
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    auto f32Type = RankedTensorType::get(resultType.getShape(),
                                         rewriter.getF32Type());
    NamedAttrList attrs(op->getAttrs());
    if (kvRows && !op.getKvBlock())
      attrs.set("kv_block", rewriter.getI64IntegerAttr(kvRows));
    Value result = rewriter.create<tvela::DecodeAttentionOp>(
        loc, TypeRange{f32Type},
        ValueRange{op.getQ(), op.getK(), op.getV(), length}, attrs);
    if (resultType.getElementType().isBF16())
      result = truncateAttentionResult(rewriter, loc, result, resultType);
    rewriter.replaceOp(op, result);
    return success();
  }

  // The FP32 -> BF16 conversion of an attention's FP32 result.
  static Value truncateAttentionResult(PatternRewriter &rewriter, Location loc,
                                       Value result,
                                       RankedTensorType resultType) {
    Value empty = rewriter.create<tensor::EmptyOp>(loc, resultType.getShape(),
                                                   rewriter.getBF16Type());
    auto identity = rewriter.getMultiDimIdentityMap(resultType.getRank());
    SmallVector<utils::IteratorType> iterators(resultType.getRank(),
                                               utils::IteratorType::parallel);
    return rewriter
        .create<linalg::GenericOp>(
            loc, TypeRange{resultType}, ValueRange{result}, ValueRange{empty},
            ArrayRef<AffineMap>{identity, identity}, iterators,
            [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
              Value value = builder.create<arith::TruncFOp>(
                  bodyLoc, builder.getBF16Type(), args[0]);
              builder.create<linalg::YieldOp>(bodyLoc, value);
            })
        .getResult(0);
  }
};

// tvela.prefill_attention with a BF16 result: the FP32 attention and one
// FP32->BF16 conversion, which host format finalization folds into the
// output's BF16 move-out (the last PV's store or the VPU store).
class PrefillAttentionLowering
    : public OpRewritePattern<tvela::PrefillAttentionOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  static bool normalized(tvela::PrefillAttentionOp op) {
    return cast<RankedTensorType>(op.getResult().getType())
        .getElementType()
        .isF32();
  }
  LogicalResult matchAndRewrite(tvela::PrefillAttentionOp op,
                                PatternRewriter &rewriter) const override {
    if (normalized(op))
      return failure();
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    auto f32Type =
        RankedTensorType::get(resultType.getShape(), rewriter.getF32Type());
    Value result = rewriter.create<tvela::PrefillAttentionOp>(
        op.getLoc(), TypeRange{f32Type}, op->getOperands(), op->getAttrs());
    rewriter.replaceOp(op, DecodeAttentionLowering::truncateAttentionResult(
                               rewriter, op.getLoc(), result, resultType));
    return success();
  }
};

// A transpose that only moves size-1 dimensions keeps the element order:
// replace it with reshapes (for example decode's [1,1,H,D] -> [1,H,1,D]).
class UnitDimTransposeToReshape : public OpRewritePattern<linalg::TransposeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto source = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!source || !result || !source.hasStaticShape() || !op.hasTensorSemantics())
      return failure();
    ArrayRef<int64_t> permutation = op.getPermutation();
    SmallVector<int64_t> kept;
    for (int64_t dimension : permutation)
      if (source.getDimSize(dimension) != 1)
        kept.push_back(dimension);
    if (kept.empty() || !llvm::is_sorted(kept))
      return failure();
    // Group every size-1 dimension with the next larger one (or the last).
    auto groups = [](ArrayRef<int64_t> shape) {
      SmallVector<ReassociationIndices> reassociation;
      ReassociationIndices current;
      for (int64_t i = 0, e = shape.size(); i < e; ++i) {
        current.push_back(i);
        if (shape[i] != 1) {
          reassociation.push_back(current);
          current.clear();
        }
      }
      if (!current.empty())
        reassociation.back().append(current.begin(), current.end());
      return reassociation;
    };
    SmallVector<int64_t> compact;
    for (int64_t size : source.getShape())
      if (size != 1)
        compact.push_back(size);
    auto compactType = RankedTensorType::get(compact, source.getElementType());
    Value collapsed = op.getInput();
    if (source.getRank() != int64_t(compact.size()))
      collapsed = rewriter.create<tensor::CollapseShapeOp>(
          op.getLoc(), compactType, op.getInput(), groups(source.getShape()));
    Value reshaped = collapsed;
    if (result.getRank() != int64_t(compact.size()))
      reshaped = rewriter.create<tensor::ExpandShapeOp>(
          op.getLoc(), result, collapsed, groups(result.getShape()));
    rewriter.replaceOp(op, reshaped);
    return success();
  }
};

class LowerTVelaAttentionPass
    : public PassWrapper<LowerTVelaAttentionPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerTVelaAttentionPass)
  LowerTVelaAttentionPass() = default;
  LowerTVelaAttentionPass(const LowerTVelaAttentionPass &) {}
  Option<bool> fusion{
      *this, "fusion",
      llvm::cl::desc(
          "Fuse recognized PyTorch attention into resident block operations."),
      llvm::cl::init(true)};
  Option<int64_t> qRows{*this, "q-block-rows", llvm::cl::init(0)};
  Option<int64_t> kvRows{*this, "kv-block-rows", llvm::cl::init(0)};
  Option<bool> prefillLoops{
      *this, "prefill-loops",
      llvm::cl::desc("Fused attention with several query rows per head as one "
                     "compact operation, expanded after placement into "
                     "execution-time head/query/KV-block loops (false: every "
                     "head, query block and KV block unrolled here)"),
      llvm::cl::init(true)};
  Option<bool> alignKvBlocks{
      *this, "align-kv-blocks",
      llvm::cl::desc("Causal prefill: KV blocks a multiple of the query "
                     "block for compact prefill loops"),
      llvm::cl::init(false)};
  StringRef getArgument() const final { return "lower-tvela-attention"; }
  StringRef getDescription() const final {
    return "Lower recognized PyTorch attention to independent TVela operations";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tvela::TVelaDialect, tensor::TensorDialect,
                    linalg::LinalgDialect, arith::ArithDialect,
                    cf::ControlFlowDialect>();
  }
  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addDynamicallyLegalOp<tvela::RowRescaleOp>(
        [](tvela::RowRescaleOp op) {
          return !RowRescaleTensorLowering::requiresStore(op);
        });
    target.addIllegalOp<tvela::ScaledDotProductAttentionOp>();
    target.addDynamicallyLegalOp<tvela::DecodeAttentionOp>(
        DecodeAttentionLowering::normalized);
    target.addDynamicallyLegalOp<tvela::PrefillAttentionOp>(
        PrefillAttentionLowering::normalized);
    RewritePatternSet patterns(&getContext());
    patterns.add<RowRescaleTensorLowering,
                 PrefillAttentionLowering>(&getContext());
    patterns.add<DecodeAttentionLowering>(&getContext(), kvRows);
    patterns.add<ScaledDotProductAttentionLowering>(
        &getContext(), fusion, qRows, kvRows, prefillLoops, alignKvBlocks);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      return signalPassFailure();
    RewritePatternSet cleanup(&getContext());
    cleanup.add<UnitDimTransposeToReshape>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(cleanup))))
      signalPassFailure();
  }
};

class LowerLinalgToGemminiPass
    : public PassWrapper<LowerLinalgToGemminiPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgToGemminiPass);
  LowerLinalgToGemminiPass() = default;
  LowerLinalgToGemminiPass(const LowerLinalgToGemminiPass &) {}
  StringRef getArgument() const final { return "convert-linalg-to-gemmini"; }
  StringRef getDescription() const final {
    return "convert linalg dialect to gemmini dialect";
  }
  void runOnOperation() override;
  Option<std::string> accType{*this, "acc_t",
                              llvm::cl::desc("The type of acc_t."),
                              llvm::cl::init("i32")};
  Option<std::string> hardwareTarget{
      *this, "target", llvm::cl::desc("Attention hardware target: 1x16 or 4x8"),
      llvm::cl::init("")};
  Option<bool> expandCopies{
      *this, "expand-copies",
      llvm::cl::desc("Lower strided copies to loops without a C runtime"),
      llvm::cl::init(false)};
  Option<bool> fp32CPU{
      *this, "fp32-cpu",
      llvm::cl::desc("Keep native FP32 GEMM on the CPU; BF16 GEMM uses Gemmini"),
      llvm::cl::init(false)};
  Option<int64_t> faQRows{
      *this, "fa-q-rows",
      llvm::cl::desc("FA query block rows; zero selects the native planner"),
      llvm::cl::init(0)};
  Option<int64_t> faKVRows{
      *this, "fa-kv-rows",
      llvm::cl::desc("FA KV block rows; zero selects the native planner"),
      llvm::cl::init(0)};
  Option<int64_t> faProfileKVPrefix{
      *this, "fa-profile-kv-prefix",
      llvm::cl::desc("Diagnostic capture: stop after this many PV blocks of "
                     "the first query block; zero runs the whole model"),
      llvm::cl::init(0)};
  Option<bool> faPipelined{
      *this, "fa-pipelined",
      llvm::cl::desc(
          "Issue FA QK lookahead; false issues QK/softmax/rescale/PV "
          "for each KV block without intermediate fences"),
      llvm::cl::init(true)};
  Option<int64_t> accRows{
      *this, "acc-rows",
      llvm::cl::desc("The configuration's ACC rows (decode attention "
                     "planning); zero takes the target's default"),
      llvm::cl::init(0)};
  Option<int64_t> bankRows{
      *this, "bank-rows",
      llvm::cl::desc("The configuration's SPAD bank rows (decode attention "
                     "planning); zero takes the target's default"),
      llvm::cl::init(0)};
  // Off by default: Gemmini clamps the accumulator to [-128, 127] on an i8
  // move-out, while arith.trunci keeps the low 8 bits. The two agree only
  // while the accumulator stays in range, so folding one into the other is a
  // deliberate change of result, not a pure optimisation.
  Option<bool> fuseTruncation{
      *this, "fuse-truncation",
      llvm::cl::desc("Fold an i8 truncation of the matmul result into "
                     "Gemmini's C move-out. The move-out saturates, so an "
                     "accumulator outside the int8 range yields a different "
                     "result than arith.trunci."),
      llvm::cl::init(false)};
  // buffer-results-to-out-params leaves `alloc; producers; copy alloc -> out;
  // dealloc`: a heap allocation, page population and a CPU copy per result.
  Option<bool> forwardResults{
      *this, "forward-results",
      llvm::cl::desc("Let the producers of a function result write its "
                     "out-param directly instead of a local allocation that "
                     "is copied into it"),
      llvm::cl::init(true)};
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<gemmini::GemminiDialect, func::FuncDialect,
                memref::MemRefDialect, linalg::LinalgDialect,
                arith::ArithDialect, scf::SCFDialect, tvela::TVelaDialect>();
  }
};
} // namespace

// `%a = memref.alloc; ...; memref.copy %a, %out; memref.dealloc %a` with %out
// an entry-block argument of the same type used only by that copy: every use
// of %a precedes the copy in its block, so %out can stand in for %a.
static void forwardResultBuffers(ModuleOp module) {
  SmallVector<memref::CopyOp> copies;
  module.walk([&](memref::CopyOp copy) { copies.push_back(copy); });
  for (memref::CopyOp copy : copies) {
    auto out = dyn_cast<BlockArgument>(copy.getTarget());
    auto alloc = copy.getSource().getDefiningOp<memref::AllocOp>();
    if (!out || !alloc || !out.hasOneUse() ||
        alloc.getType() != out.getType() ||
        alloc->getBlock() != copy->getBlock() ||
        !isa<func::FuncOp>(out.getOwner()->getParentOp()) ||
        !out.getOwner()->isEntryBlock())
      continue;
    SmallVector<memref::DeallocOp> deallocs;
    bool before = llvm::all_of(alloc->getUses(), [&](OpOperand &use) {
      Operation *user = use.getOwner();
      if (user == copy)
        return true;
      if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
        deallocs.push_back(dealloc);
        return true;
      }
      Operation *ancestor = copy->getBlock()->findAncestorOpInBlock(*user);
      return ancestor && ancestor->isBeforeInBlock(copy);
    });
    if (!before)
      continue;
    for (memref::DeallocOp dealloc : deallocs)
      dealloc.erase();
    copy.erase();
    alloc.getResult().replaceAllUsesWith(out);
    alloc.erase();
  }
}

void LowerLinalgToGemminiPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ModuleOp module = getOperation();
  if (forwardResults)
    forwardResultBuffers(module);
  if (faProfileKVPrefix < 0) {
    module.emitError("invalid fa-profile-kv-prefix");
    signalPassFailure();
    return;
  }
  if (faProfileKVPrefix) {
    unsigned attentionCount = 0;
    module.walk([&](Operation *op) {
      if (isa<tvela::AttentionOp, tvela::AttentionBufferOp>(op))
        ++attentionCount;
    });
    if (attentionCount != 1) {
      module.emitError(
          "FA profile prefix requires exactly one attention operation");
      signalPassFailure();
      return;
    }
  }
  ConversionTarget target(*context);
  target.addLegalDialect<memref::MemRefDialect, gemmini::GemminiDialect,
                         arith::ArithDialect, scf::SCFDialect>();
  target.addLegalOp<linalg::FillOp, linalg::YieldOp>();
  if (!hardwareTarget.empty())
    target.addDynamicallyLegalOp<linalg::MatmulOp>([&](linalg::MatmulOp op) {
      // FP32-only work such as rotary-frequency construction has no exact
      // Gemmini BF16 encoding. CPU execution is an explicit build choice.
      return fp32CPU && llvm::all_of(op.getInputs(), [](Value value) {
        return cast<MemRefType>(value.getType()).getElementType().isF32();
      });
    });

  target.addIllegalOp<
      tvela::TernaryMatmulOp, tvela::TernaryMatmulBufferOp, tvela::AttentionOp,
      tvela::AttentionBufferOp, tvela::SoftmaxOp, tvela::SoftmaxBufferOp,
      tvela::ReluOp, tvela::ReluBufferOp, tvela::SigmoidOp,
      tvela::SigmoidBufferOp, tvela::TanhOp, tvela::TanhBufferOp, tvela::GeluOp,
      tvela::GeluBufferOp, tvela::SiluOp, tvela::SiluBufferOp, tvela::NegOp,
      tvela::NegBufferOp, tvela::CopyOp, tvela::CopyBufferOp, tvela::AddOp,
      tvela::AddBufferOp, tvela::MulOp, tvela::MulBufferOp, tvela::SwigluOp,
      tvela::SwigluBufferOp, tvela::RmsNormOp, tvela::RmsNormBufferOp,
      tvela::FinalNormOp, tvela::FinalNormBufferOp, tvela::BatchNormOp,
      tvela::BatchNormBufferOp, tvela::RopeOp, tvela::RopeBufferOp,
      tvela::PermuteOp, tvela::PermuteBufferOp,
      tvela::ScaledDotProductAttentionOp, tvela::MatmulOp,
      tvela::MatmulBufferOp, tvela::OnlineSoftmaxOp,
      tvela::OnlineSoftmaxBufferOp, tvela::RowRescaleOp,
      tvela::RowRescaleBufferOp, tvela::StoreOp, tvela::StoreBufferOp,
      tvela::DecodeAttentionOp, tvela::DecodeAttentionBufferOp,
      tvela::PrefillAttentionOp, tvela::PrefillAttentionBufferOp,
      tvela::RowSumSquaresOp, tvela::RowSumSquaresBufferOp, tvela::RmsScaleOp,
      tvela::RmsScaleBufferOp>();
  RewritePatternSet patterns(context);
  if (expandCopies) {
    target.addIllegalOp<memref::CopyOp>();
    target.addLegalOp<linalg::CopyOp>();
    patterns.add<MemRefCopyLowering>(context);
  }
  populateLowerLinalgToGemminiConversionPatterns(
      patterns, accType, fuseTruncation, faQRows, faKVRows, faProfileKVPrefix,
      faPipelined, hardwareTarget, accRows, bankRows);
  if (failed(applyPartialConversion(module, target, std::move(patterns))))
    signalPassFailure();
}

namespace mlir {
namespace npu {
void registerLowerLinalgToGemminiPass() {
  PassRegistration<LowerLinalgToGemminiPass>();
  PassRegistration<LowerTVelaAttentionPass>();
  PassRegistration<PipelineTVelaAttentionPass>();
}
} // namespace npu
} // namespace mlir
