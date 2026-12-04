//===-- TVela.td - T-Vela dialect operation definitions -------*- tablegen -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TVELA_OPS
#define TVELA_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TVela_Dialect : Dialect {
  let name = "tvela";
  let cppNamespace = "::npu::tvela";
  let summary = "Operations implemented by the T-Vela target";
  let description = [{
    The T-Vela dialect preserves target-specific operations that must not be
    decomposed into generic tensor arithmetic before instruction selection.
  }];
}

class TVela_Op<string mnemonic, list<Trait> traits = []>
    : Op<TVela_Dialect, mnemonic, traits>;

def VFRopeQ15ChunkOp : TVela_Op<"vfrope_q15_chunk", [Pure]> {
  let summary = "Apply one F-Vela Q1.15 RoPE chunk";
  let description = [{
    Applies the F-Vela RoPE operation to four adjacent pairs in a tensor of
    eight signed Q1.15 bit patterns. The m and idx configuration values are
    packed into unsigned 16-bit fields for the assembly runtime.
  }];

  let arguments = (ins AnyRankedTensor:$input,
                       I64Attr:$m,
                       I64Attr:$idx);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def VFRopeQ15ChunkBufferOp : TVela_Op<"vfrope_q15_chunk_buffer"> {
  let summary = "Buffer form of the F-Vela Q1.15 RoPE chunk";
  let arguments = (ins
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      I64Attr:$m,
      I64Attr:$idx);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `,` type($output)";
  let hasVerifier = 1;
}

def TernaryMatmulOp : TVela_Op<"ternary_matmul", [Pure]> {
  let summary = "Multiply int8 activations by packed ternary weights";
  let description = [{
    Multiplies a tensor<1x64xi8> activation row by tensor<64x16xi8>
    weights. Each packed weight byte contains four signed 2-bit values and
    produces four adjacent int8 result columns. The result is saturated to
    the int8 range during the Gemmini move-out.
  }];

  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$packedRhs);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $packedRhs attr-dict `:` type($lhs) `,` type($packedRhs) `->` type($result)";
  let hasVerifier = 1;
}

def TernaryMatmulBufferOp : TVela_Op<"ternary_matmul_buffer"> {
  let summary = "Buffer form of the F-Vela ternary matmul";
  let arguments = (ins
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$lhs,
      Arg<AnyMemRef, "", [MemReadAt<1, FullEffect>]>:$packedRhs,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = "$lhs `,` $packedRhs `,` $output attr-dict `:` type($lhs) `,` type($packedRhs) `,` type($output)";
  let hasVerifier = 1;
}

// Profiling modifies accelerator state even when the tensor result is unused.
// Keep this operation effectful so CSE/DCE cannot merge or remove invocations.
def AttentionOp : TVela_Op<"attention", [MemoryEffects<[MemWrite]>]> {
  let summary = "Causal BF16 attention on a Chipyard Gemmini/VPU target";
  let description = [{
    Computes softmax(scale * Q * transpose(K) + causal_mask) * V for
    Q:[Q,D], K/V:[S,D], returning FP32 [Q,D]. Query row i can attend through
    key row query_base+i. The target is exactly "1x16" or "4x8" and selects
    the corresponding BF16 Gemmini / FP32 VPU instruction schedule. Compiler
    lowering creates named Gemmini/VPU intrinsics, translated through LLVM
    intrinsics to hardware instructions without an accelerator runtime call.
    The probability conversion to BF16 matches the hardware PV input format.

    profiler_flags bit 0 enables Gemmini counters, bit 1 enables profiler DMA
    tracing, bit 2 enables VPU counters, and bit 3 enables CPU cycle timing.
    Each bit is independent.
    Trace capacity is the allocated number of 64-bit records per Gemmini.
    The existing profiler ABI
    accepts a destination address without a hardware capacity limit, so the
    compiler rejects tracing unless the capacity covers its conservative bound
    for this attention shape. The operation is effectful to preserve these
    observable accelerator and profiler side effects.
  }];
  let arguments = (ins AnyRankedTensor:$q, AnyRankedTensor:$k,
      AnyRankedTensor:$v, StrAttr:$target, I64Attr:$query_base, F32Attr:$scale,
      I64Attr:$profiler_flags, I64Attr:$trace_capacity);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$q `,` $k `,` $v attr-dict `:` type($q) `,` type($k) "
                       "`,` type($v) `->` type($result)";
  let hasVerifier = 1;
}

def AttentionBufferOp
    : TVela_Op<"attention_buffer", [MemoryEffects<[MemWrite]>]> {
  let summary = "Buffer form of Chipyard causal BF16 attention";
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$q,
      Arg<AnyMemRef, "", [MemReadAt<1, FullEffect>]>:$k,
      Arg<AnyMemRef, "", [MemReadAt<2, FullEffect>]>:$v,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output, StrAttr:$target,
      I64Attr:$query_base, F32Attr:$scale, I64Attr:$profiler_flags,
      I64Attr:$trace_capacity);
  let assemblyFormat = "$q `,` $k `,` $v `,` $output attr-dict `:` type($q) "
                       "`,` type($k) `,` type($v) `,` type($output)";
  let hasVerifier = 1;
}

// A page-packed RHS is always the whole packed weight with its logical
// [K_full, N_full] shape (the packed layout depends on N_full). A matmul over
// a block of it gives the block's position as element offsets
// rhs_block_offset_k/n; the block's K and N come from lhs and the result.
def MatmulOp : TVela_Op<"matmul", [Pure]> {
  let summary = "BF16 matrix multiplication with BF16/FP32 host output";
  let arguments = (ins TensorRankOf<[BF16, F32], [2]>:$lhs,
      TensorRankOf<[BF16, F32], [2]>:$rhs,
      Optional<TensorRankOf<[F32], [2]>>:$accumulator, BoolAttr:$transpose_rhs,
      DefaultValuedAttr<I64Attr, "0">:$memory,
      DefaultValuedAttr<I64Attr, "-1">:$buffer_id,
      DefaultValuedAttr<I64Attr, "1">:$partition,
      DefaultValuedAttr<BoolAttr, "false">:$page_packed_rhs,
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_k,
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_n);
  let results = (outs TensorRankOf<[BF16, F32], [2]>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs (`,` $accumulator^)? attr-dict `:`
    type($lhs) `,` type($rhs) (`,` type($accumulator)^)? `->` type($result)
  }];
  let hasVerifier = 1;
}

def MatmulBufferOp : TVela_Op<"matmul_buffer"> {
  let summary = "Buffer form of BF16 matrix multiplication";
  let arguments = (ins MemRefRankOf<[BF16, F32], [2]>:$lhs,
      MemRefRankOf<[BF16], [2]>:$rhs, MemRefRankOf<[BF16, F32], [2]>:$output,
      Optional<MemRefRankOf<[F32], [2]>>:$accumulator,
      BoolAttr:$transpose_rhs,
      DefaultValuedAttr<I64Attr, "0">:$memory,
      DefaultValuedAttr<I64Attr, "-1">:$buffer_id,
      DefaultValuedAttr<I64Attr, "1">:$partition,
      DefaultValuedAttr<BoolAttr, "false">:$page_packed_rhs,
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_k,
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_n);
  let assemblyFormat = [{
    $lhs `,` $rhs `,` $output (`,` $accumulator^)? attr-dict `:`
    type($lhs) `,` type($rhs) `,` type($output) (`,` type($accumulator)^)?
  }];
  let hasVerifier = 1;
}

def OnlineSoftmaxOp : TVela_Op<"online_softmax", [Pure]> {
  let summary = "Update FP32 online-softmax probabilities and running state";
  let description = [{
    query_row_period is zero for consecutive query positions. Packed GQA
    repeats query_row_period token positions for each head, so score row r
    uses query_base + (r % query_row_period). A nonzero period is a power of
    two, allowing the VPU loop to map rows with its existing integer AND.
  }];
  let arguments = (ins TensorRankOf<[F32], [2]>:$scores,
      TensorRankOf<[F32], [1]>:$maximum,
      TensorRankOf<[F32], [1]>:$denominator, I64Attr:$query_base,
      I64Attr:$key_start, F32Attr:$scale, BoolAttr:$causal,
      DefaultValuedAttr<I64Attr, "1">:$memory,
      DefaultValuedAttr<I64Attr, "0">:$state_id,
      DefaultValuedAttr<I64Attr, "0">:$query_row_period);
  let results = (outs TensorRankOf<[F32], [2]>:$probabilities,
      TensorRankOf<[F32], [1]>:$updated_maximum,
      TensorRankOf<[F32], [1]>:$updated_denominator,
      TensorRankOf<[F32], [1]>:$alpha);
  let assemblyFormat = [{
    $scores `,` $maximum `,` $denominator attr-dict `:`
    type($scores) `,` type($maximum) `,` type($denominator) `->`
    `(` type($probabilities) `,` type($updated_maximum) `,`
    type($updated_denominator) `,` type($alpha) `)`
  }];
}

def OnlineSoftmaxBufferOp : TVela_Op<"online_softmax_buffer"> {
  let summary = "Buffer form of FP32 VPU online-softmax update";
  let arguments = (ins MemRefRankOf<[F32], [2]>:$scores,
      MemRefRankOf<[F32], [1]>:$maximum,
      MemRefRankOf<[F32], [1]>:$denominator,
      MemRefRankOf<[F32], [2]>:$probabilities,
      MemRefRankOf<[F32], [1]>:$updated_maximum,
      MemRefRankOf<[F32], [1]>:$updated_denominator,
      MemRefRankOf<[F32], [1]>:$alpha, I64Attr:$query_base,
      I64Attr:$key_start, F32Attr:$scale, BoolAttr:$causal,
      DefaultValuedAttr<I64Attr, "1">:$memory,
      DefaultValuedAttr<I64Attr, "0">:$state_id,
      DefaultValuedAttr<I64Attr, "0">:$query_row_period);
  let assemblyFormat = [{
    $scores `,` $maximum `,` $denominator `,` $probabilities `,`
    $updated_maximum `,` $updated_denominator `,` $alpha attr-dict `:`
    type($scores) `,` type($maximum) `,` type($denominator) `,`
    type($probabilities) `,` type($updated_maximum) `,`
    type($updated_denominator) `,` type($alpha)
  }];
}

def RowRescaleOp : TVela_Op<"row_rescale", [Pure]> {
  let summary = "Multiply or divide FP32 matrix rows by per-row factors";
  let arguments = (ins TensorRankOf<[F32], [2]>:$input,
      TensorRankOf<[F32], [1]>:$factors, BoolAttr:$divide,
      DefaultValuedAttr<I64Attr, "0">:$memory);
  let results = (outs TensorRankOf<[F32], [2]>:$result);
  let assemblyFormat = [{
    $input `,` $factors attr-dict `:`
    type($input) `,` type($factors) `->` type($result)
  }];
}

def RowRescaleBufferOp : TVela_Op<"row_rescale_buffer"> {
  let summary = "Buffer form of FP32 VPU row rescaling";
  let arguments = (ins MemRefRankOf<[F32], [2]>:$input,
      MemRefRankOf<[F32], [1]>:$factors,
      MemRefRankOf<[F32], [2]>:$output, BoolAttr:$divide,
      DefaultValuedAttr<I64Attr, "1">:$memory);
  let assemblyFormat = [{
    $input `,` $factors `,` $output attr-dict `:`
    type($input) `,` type($factors) `,` type($output)
  }];
}

// Online RMSNorm statistics (block fusion of matmul -> residual add ->
// RMSNorm): every row's sum of squares over one column chunk of a resident
// ACC matrix, added to the running sums of the earlier chunks (in VPU FP
// state, state_id) when an accumulator is given.
def RowSumSquaresOp : TVela_Op<"row_sum_squares", [Pure]> {
  let summary = "Accumulate per-row sums of squares of a resident matrix";
  let arguments = (ins TensorRankOf<[F32], [2]>:$input,
      Optional<TensorRankOf<[F32], [1]>>:$accumulator,
      I64Attr:$state_id);
  let results = (outs TensorRankOf<[F32], [1]>:$sums);
  let assemblyFormat = [{
    $input (`,` $accumulator^)? attr-dict `:` type($input)
    (`,` type($accumulator)^)? `->` type($sums)
  }];
  let hasVerifier = 1;
}

def RowSumSquaresBufferOp : TVela_Op<"row_sum_squares_buffer"> {
  let summary = "Buffer form of per-row sums of squares (in place on sums)";
  let arguments = (ins
      Arg<MemRefRankOf<[F32], [2]>, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemReadAt<0, FullEffect>,
                                          MemWriteAt<0, FullEffect>]>:$sums,
      BoolAttr:$accumulate, I64Attr:$state_id);
  let assemblyFormat = [{
    $input `,` $sums attr-dict `:` type($input) `,` type($sums)
  }];
  let hasVerifier = 1;
}

// The normalization of an online RMSNorm: one column chunk of the resident
// rows, x * rsqrt(sums / columns + epsilon) * weight[column_offset + c],
// where sums are the rows' sums of squares over all `columns` (the host
// RMSNorm's arithmetic: (x * scale) * weight).
def RmsScaleOp : TVela_Op<"rms_scale", [Pure]> {
  let summary = "Normalize a resident column chunk by per-row RMS statistics";
  let arguments = (ins TensorRankOf<[F32], [2]>:$input,
      TensorRankOf<[F32], [1]>:$sums, TensorRankOf<[F32], [1]>:$weight,
      F32Attr:$epsilon, I64Attr:$columns, I64Attr:$column_offset);
  let results = (outs TensorRankOf<[F32], [2]>:$result);
  let assemblyFormat = [{
    $input `,` $sums `,` $weight attr-dict `:` type($input) `,` type($sums)
    `,` type($weight) `->` type($result)
  }];
  let hasVerifier = 1;
}

def RmsScaleBufferOp : TVela_Op<"rms_scale_buffer"> {
  let summary = "Buffer form of the online RMSNorm normalization";
  let arguments = (ins
      Arg<MemRefRankOf<[F32], [2]>, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemReadAt<0, FullEffect>]>:$sums,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon, I64Attr:$columns, I64Attr:$column_offset);
  let assemblyFormat = [{
    $input `,` $sums `,` $weight `,` $output attr-dict `:` type($input) `,`
    type($sums) `,` type($weight) `,` type($output)
  }];
  let hasVerifier = 1;
}

def StoreOp : TVela_Op<"store", [Pure]> {
  let summary = "Move a resident FP32 matrix to FP32 or BF16 host memory";
  let arguments = (ins TensorRankOf<[F32], [2]>:$input,
      DefaultValuedAttr<I64Attr, "0">:$memory);
  let results = (outs TensorRankOf<[F32, BF16], [2]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def StoreBufferOp : TVela_Op<"store_buffer"> {
  let summary = "Store one ACC matrix through a single VPU loop program";
  let arguments = (ins
      Arg<MemRefRankOf<[F32], [2]>, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<MemRefRankOf<[F32, BF16], [2]>, "", [MemWriteAt<0, FullEffect>]>:$output,
      DefaultValuedAttr<I64Attr, "0">:$memory);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `,` type($output)";
}

// Multi-row (prefill) attention kept as one operation through the tensor
// pipeline and bufferization (lower-tvela-attention prefill-loops): Q
// [.., H, M, D] and K/V [.., Hkv, S, D] BF16 (H a multiple of Hkv, every Q
// head reads its group's original K/V rows), FP32 result [.., H, M, N].
// Query blocks of q_block rows attend KV blocks of kv_block keys; causal
// query row i sees keys 0..i (a multiple-of-q_block kv_block, S >= M).
// A chunk after a cached prefix (query_offset P > 0, causal, S >= P + M):
// row i sees keys 0..P+i, any block sizes. lower-gemmini expands it after
// placement into execution-time head, query and KV-block loops.
def PrefillAttentionOp : TVela_Op<"prefill_attention", [Pure]> {
  let arguments = (ins AnyRankedTensor:$q, AnyRankedTensor:$k,
      AnyRankedTensor:$v, F32Attr:$scale, BoolAttr:$causal,
      I64Attr:$q_block, I64Attr:$kv_block,
      DefaultValuedAttr<I64Attr, "0">:$query_offset);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $q `,` $k `,` $v attr-dict `:` type($q) `,` type($k) `,` type($v) `->`
    type($result)
  }];
  let hasVerifier = 1;
}
def PrefillAttentionBufferOp : TVela_Op<"prefill_attention_buffer"> {
  let summary = "Buffer form of compact prefill attention";
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$q,
      Arg<AnyMemRef, "", [MemRead]>:$k, Arg<AnyMemRef, "", [MemRead]>:$v,
      Arg<AnyMemRef, "", [MemWrite]>:$output, F32Attr:$scale,
      BoolAttr:$causal, I64Attr:$q_block, I64Attr:$kv_block,
      DefaultValuedAttr<I64Attr, "0">:$query_offset);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $output attr-dict `:` type($q) `,` type($k) `,`
    type($v) `,` type($output)
  }];
  let hasVerifier = 1;
}
// Decode attention over an execution-time KV length. Every head has one
// query token: q [1,H,1,D] attends over the first `length` rows of the
// caches [1,Hkv,S_max,D] (1 <= length <= S_max), and the H/Hkv query heads
// of a group share their KV head (GQA). `length` is an index, or the
// frontend's one-element i64 tensor before lower-tvela-attention. Rows at
// or beyond `length` are never read (the last block's QK and PV load only
// its valid rows), so they may hold anything. The KV block (kv_block, 0 = the target default) is at most S_max and need not
// divide it (the last block of the cache then holds the rows left); only the
// last block is masked.
def DecodeAttentionOp : TVela_Op<"decode_attention", [Pure]> {
  let arguments = (ins AnyRankedTensor:$q, AnyRankedTensor:$k,
      AnyRankedTensor:$v, AnyTypeOf<[Index, TensorOf<[I64]>]>:$length,
      F32Attr:$scale, DefaultValuedAttr<I64Attr, "0">:$kv_block);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $length attr-dict `:` type($q) `,` type($k) `,`
    type($v) `,` type($length) `->` type($result)
  }];
  let hasVerifier = 1;
}

def DecodeAttentionBufferOp : TVela_Op<"decode_attention_buffer"> {
  let summary = "Buffer form of execution-time-length decode attention";
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$q,
      Arg<AnyMemRef, "", [MemRead]>:$k, Arg<AnyMemRef, "", [MemRead]>:$v,
      Arg<AnyMemRef, "", [MemWrite]>:$output, Index:$length, F32Attr:$scale,
      DefaultValuedAttr<I64Attr, "0">:$kv_block);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $output `,` $length attr-dict `:` type($q) `,`
    type($k) `,` type($v) `,` type($output)
  }];
  let hasVerifier = 1;
}

// A mathematical frontend carrier for ordinary PyTorch attention. Fusion is
// selected later and expands this into independent tensor operations.
// query_offset P (causal): the queries follow P cached keys, row i sees keys
// 0..P+i (a prefill chunk; only the compact prefill-loops form takes it).
def ScaledDotProductAttentionOp : TVela_Op<"scaled_dot_product_attention", [Pure]> {
  let arguments = (ins AnyRankedTensor:$q, AnyRankedTensor:$k,
      AnyRankedTensor:$v, F32Attr:$scale, BoolAttr:$causal,
      DefaultValuedAttr<BoolAttr, "false">:$enable_gqa,
      DefaultValuedAttr<I64Attr, "0">:$query_offset);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $q `,` $k `,` $v attr-dict `:`
    type($q) `,` type($k) `,` type($v) `->` type($result)
  }];
}

def SoftmaxOp : TVela_Op<"softmax", [Pure]> {
  let summary = "Full-row FP32 softmax on the Chipyard VPU";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def SoftmaxBufferOp : TVela_Op<"softmax_buffer"> {
  let summary = "Buffer form of full-row FP32 VPU softmax";
  let arguments = (ins
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `,` type($output)";
  let hasVerifier = 1;
}

def ReluOp : TVela_Op<"relu", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def SigmoidOp : TVela_Op<"sigmoid", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def TanhOp : TVela_Op<"tanh", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def GeluOp : TVela_Op<"gelu", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let summary = "PLENA sigmoid approximation: x * sigmoid(1.702 * x)";
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def SiluOp : TVela_Op<"silu", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def NegOp : TVela_Op<"neg", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def CopyOp : TVela_Op<"copy", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

def AddOp : TVela_Op<"add", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$rhs);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $rhs attr-dict `:` type($input) `,` type($rhs) `->` type($result)
  }];
  let hasVerifier = 1;
}

def MulOp : TVela_Op<"mul", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$rhs);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $rhs attr-dict `:` type($input) `,` type($rhs) `->` type($result)
  }];
  let hasVerifier = 1;
}

def SwigluOp : TVela_Op<"swiglu", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$up);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $up attr-dict `:` type($input) `,` type($up) `->` type($result)
  }];
  let hasVerifier = 1;
}

def RmsNormOp : TVela_Op<"rms_norm", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$weight,
      F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $weight attr-dict `:` type($input) `,` type($weight) `->` type($result)
  }];
  let hasVerifier = 1;
}

def FinalNormOp : TVela_Op<"final_norm", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$weight,
      F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $weight attr-dict `:` type($input) `,` type($weight) `->` type($result)
  }];
  let hasVerifier = 1;
}

def BatchNormOp : TVela_Op<"batch_norm", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$mean,
      AnyRankedTensor:$variance,
      AnyRankedTensor:$weight,
      AnyRankedTensor:$bias,
      F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $mean `,` $variance `,` $weight `,` $bias attr-dict `:` type($input) `,` type($mean) `,` type($variance) `,` type($weight) `,` type($bias) `->` type($result)
  }];
  let hasVerifier = 1;
}

def RopeOp : TVela_Op<"rope", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$cosine,
      AnyRankedTensor:$sine,
      BoolAttr:$interleaved);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $cosine `,` $sine attr-dict `:` type($input) `,` type($cosine) `,` type($sine) `->` type($result)
  }];
  let hasVerifier = 1;
}

def PermuteOp : TVela_Op<"permute", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
      AnyRankedTensor:$indices);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $indices attr-dict `:` type($input) `,` type($indices) `->` type($result)
  }];
  let hasVerifier = 1;
}

def ReluBufferOp : TVela_Op<"relu_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def SigmoidBufferOp : TVela_Op<"sigmoid_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def TanhBufferOp : TVela_Op<"tanh_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def GeluBufferOp : TVela_Op<"gelu_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let summary = "PLENA sigmoid approximation: x * sigmoid(1.702 * x)";
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def SiluBufferOp : TVela_Op<"silu_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def NegBufferOp : TVela_Op<"neg_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def CopyBufferOp : TVela_Op<"copy_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
  let hasVerifier = 1;
}

def AddBufferOp : TVela_Op<"add_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$rhs,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $rhs `,` $output attr-dict `:` type($input) `,` type($rhs) `,` type($output)
  }];
  let hasVerifier = 1;
}

def MulBufferOp : TVela_Op<"mul_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$rhs,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $rhs `,` $output attr-dict `:` type($input) `,` type($rhs) `,` type($output)
  }];
  let hasVerifier = 1;
}

def SwigluBufferOp : TVela_Op<"swiglu_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$up,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $up `,` $output attr-dict `:` type($input) `,` type($up) `,` type($output)
  }];
  let hasVerifier = 1;
}

def RmsNormBufferOp : TVela_Op<"rms_norm_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $weight `,` $output attr-dict `:` type($input) `,` type($weight) `,` type($output)
  }];
  let hasVerifier = 1;
}

def FinalNormBufferOp : TVela_Op<"final_norm_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $weight `,` $output attr-dict `:` type($input) `,` type($weight) `,` type($output)
  }];
  let hasVerifier = 1;
}

def BatchNormBufferOp : TVela_Op<"batch_norm_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$mean,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$variance,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$bias,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $mean `,` $variance `,` $weight `,` $bias `,` $output attr-dict `:` type($input) `,` type($mean) `,` type($variance) `,` type($weight) `,` type($bias) `,` type($output)
  }];
  let hasVerifier = 1;
}

def RopeBufferOp : TVela_Op<"rope_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$cosine,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$sine,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      BoolAttr:$interleaved);
  let assemblyFormat = [{
    $input `,` $cosine `,` $sine `,` $output attr-dict `:` type($input) `,` type($cosine) `,` type($sine) `,` type($output)
  }];
  let hasVerifier = 1;
}

def PermuteBufferOp : TVela_Op<"permute_buffer"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$indices,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $indices `,` $output attr-dict `:` type($input) `,` type($indices) `,` type($output)
  }];
  let hasVerifier = 1;
}

#endif // TVELA_OPS
