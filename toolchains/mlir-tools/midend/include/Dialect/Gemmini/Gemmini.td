//===-- Gemmini.td - Gemmini dialect operation definitions --- tablegen --===//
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
// This file defines the basic operations for the Gemmini dialect.
//
//===----------------------------------------------------------------------===//

#ifndef GEMMINI_OPS
#define GEMMINI_OPS

include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/PatternBase.td"

//===----------------------------------------------------------------------===//
// Gemmini dialect definition
//===----------------------------------------------------------------------===//

def Gemmini_Dialect : Dialect {
  let name = "gemmini";
  let cppNamespace = "::npu::gemmini";
  let summary = "Basic dialect to target RISC-V Gemmini extension";
  let description = [{
    Gemmini is an accelerator based on systolic array architecture.
    For more details about Gemmini,
    please see the [Gemmini repo](https://github.com/ucb-bar/gemmini).
  }];
}

//===----------------------------------------------------------------------===//
// Gemmini operation definitions
//===----------------------------------------------------------------------===//
class Gemmini_Op<string mnemonic, list<Trait> traits = []> :
  Op<Gemmini_Dialect, mnemonic, traits> {}

def  FlushOp : Gemmini_Op<"flush"> {
  let summary = "Flush op";
  let description = [{
    Flush operation flushes the TLB.
    If skip = 1, the current TLB request is skipped.
    Otherwise, the current TLB request is repeated.
  }];
  let arguments = (ins I64:$skip);
  let assemblyFormat = "$skip attr-dict `:` type($skip)";
}

def ConfigStOp : Gemmini_Op<"config_st"> {
  let summary = "Config store operation";
  let description = [{
    TODO: consider the attribute type according to Gemmini spec.
  }];
  let arguments = (ins I64:$stride,
                       DefaultValuedAttr<I64Attr, "0">:$activation,
                       DefaultValuedAttr<F32Attr, "1.0">:$scale);  
  let assemblyFormat = "$stride attr-dict `:` type($stride)";
}

def ConfigLdOp : Gemmini_Op<"config_ld"> {
  let summary = "Config load operation";
  let description = [{
    TODO: consider the attribute type according to Gemmini spec.
  }];
  let arguments = (ins I64:$stride,
                       DefaultValuedAttr<F32Attr, "1.0">:$scale,
                       DefaultValuedAttr<BoolAttr, "false">:$shrunk,
                       DefaultValuedAttr<I64Attr, "0">:$id,
                       DefaultValuedAttr<I64Attr, "-1">:$block_mvin_stride,
                       DefaultValuedAttr<I64Attr, "1">:$pixel_repeats);
  let assemblyFormat = "$stride attr-dict `:` type($stride)";
}

def ConfigExOp : Gemmini_Op<"config_ex"> {
  let summary = "ConfigExOp configures the execute pipeline";
  let description = [{
    ConfigExOp configures the execute pipeline.
    - dataflow: output-stationary (0) or weight-stationary (1) dataflow
    - sysAct: activation function relu (1) or no activation function (0)
    - sysShift: the number of bits by which the accumulated result of a matmul 
                is right-shifted when leaving the systolic array.
    - sysAccScale: the scalar value by which we scale the accType output of the 
                   accumulator down to inputType values when reading from the
                   accumulator.
                   (In the default config, rs1[63:32] is of type float32)
    - cStride: TODO
    - aStride: the stride (in scratchpad addresses) by which the rows of A are 
               fed into the systolic array.  "A" in this context refers to the 
               left-hand matrix A in the matmul represented by A * B = C. 
               If this stride is 1, then we feed consecutive rows in the 
               scratchpad, starting from the starting address of A, into the 
               systolic array as the A matrix. If the stride is 2, then we feed 
               every other row into the systolic array instead.
    - aTranspose: transpose A
    - bTranspose: transpose B
    - setOnlyStrides: TODO
  }];
  let arguments = (ins DefaultValuedAttr<I64Attr, "0">:$dataflow,
                       DefaultValuedAttr<I64Attr, "0">:$sysAct,
                       DefaultValuedAttr<I64Attr, "0">:$sysShift,
                       DefaultValuedAttr<F32Attr, "1.0">:$sysAccScale,
                       DefaultValuedAttr<I64Attr, "1">:$cStride,
                       DefaultValuedAttr<I64Attr, "1">:$aStride,
                       DefaultValuedAttr<BoolAttr, "false">:$aTranspose,
                       DefaultValuedAttr<BoolAttr, "false">:$bTranspose,
                       DefaultValuedAttr<BoolAttr, "false">:$setOnlyStrides);
  let assemblyFormat = "attr-dict";
}

def ConfigNormOp : Gemmini_Op<"config_norm"> {
  let summary = "ConfigNormOp configures normalize pipeline";
  let description = [{
    ConfigNormOp configures normalize pipeline
    -qConst: A constant value used for quantization during normalization.
    -qConstType: Defines the type of the qConst.
    -setStatsIdOnly: A flag to indicate if only the StatsId should be set.
    -actMsg: A message related to the normalization activity.
    -StatsId: An identifier associated with the statistics or metrics of the normalization process.
    -igeluQb: A parameter related to the IGELU function for quantization. Specifies the 'b' value.
    -igeluQc: Another parameter related to the IGELU function for quantization. Specifies the 'c' value.
  }];
  let arguments = (ins DefaultValuedAttr<I64Attr, "0">:$qConst,
                       DefaultValuedAttr<I64Attr, "0">:$qConstType,
                       DefaultValuedAttr<I64Attr, "0">:$setStatsIdOnly,
                       DefaultValuedAttr<I64Attr, "0">:$actMsb,
                       DefaultValuedAttr<I64Attr, "0">:$StatsId,
                       DefaultValuedAttr<I64Attr, "0">:$igeluQb,
                       DefaultValuedAttr<I64Attr, "0">:$igeluQc);
  let assemblyFormat = "attr-dict";
}

def MvinOp : Gemmini_Op<"mvin"> {
  let summary = "Load operation";
  let description = [{
    Move data from main memory to scratchpad
    - MemRef to load in.
      (including DRAM address, number of columns, number of rows)
    - Local scratchpad or accumulator address.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$input, I64:$addr);
  let assemblyFormat = "$input $addr attr-dict `:` type($input) type($addr)";
}

def Mvin2Op : Gemmini_Op<"mvin2"> {
  let summary = "Load operation";
  let description = [{
      Similar to Mvin
          Move data from main memory to scratchpad
      - MemRef to load in.
        (including DRAM address, number of columns, number of rows)
      - Local scratchpad or accumulator address.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$input, I64:$addr);
  let assemblyFormat = "$input $addr attr-dict `:` type($input) type($addr)";
}

def Mvin3Op : Gemmini_Op<"mvin3"> {
  let summary = "Load operation";
  let description = [{
      Similar to Mvin and Mvin2
          Move data from main memory to scratchpad
      - MemRef to load in.
        (including DRAM address, number of columns, number of rows)
      - Local scratchpad or accumulator address.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$input, I64:$addr);
  let assemblyFormat = "$input $addr attr-dict `:` type($input) type($addr)";
}

def MvoutOp : Gemmini_Op<"mvout"> {
  let summary = "Store operation";
  let description = [{
    Move data from scratchpad to L2/DRAM
    - MemRef to store from scratchpad.
      (including DRAM address, number of columns, number of rows)
    - Local scratchpad address.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$output, I64:$addr);
  let assemblyFormat = "$output $addr attr-dict `:` type($output) type($addr)";
}

def PrintOp : Gemmini_Op<"print"> {
  let summary = "Print memref value.";
  let arguments = (ins AnyTypeOf<[I8MemRef, I32MemRef, F32MemRef, F64MemRef]>:$input); 
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

def PreloadZerosOp : Gemmini_Op<"preload_zeros"> {
  let summary = "Preload zeros in scratchpad";
  let description = [{
    - Local scratchpad address.
    - Number of rows
    - Number of columns.
  }];
  let arguments = (ins I64:$addr, I64:$cRows, I64:$cCols);
  let assemblyFormat = [{
    $addr $cRows $cCols attr-dict `:` type($addr) type($cRows) type($cCols)
  }];
}

def PreloadOp : Gemmini_Op<"preload"> {
  let summary = "Preload matrix in scratchpad";
  let description = [{
    - Local scratchpad address of D matrix (when output-stationary),
      or B matrix (when weight-stationary)
    - Local scratchpad address of C matrix. If this is set to all high bits,
      then C will not be written to the scratchpad or accumulator.
    - Number of rows of D/B matrix.
    - Number of columns of D/B matrix.
    - Number of rows of C matrix.
    - Number of columns of C matrix.
  }];
  let arguments = (ins I64:$bdAddr, I64:$cAddr, I64:$bdRows,
                       I64:$bdCols, I64:$cRows, I64:$cCols);
  let assemblyFormat = [{
    $bdAddr $cAddr $bdRows $bdCols $cRows $cCols  attr-dict `:` type($bdAddr) 
    type($cAddr) type($bdRows) type($bdCols) type($cRows) type($cCols)
  }];
}

def ComputePreloadedOp : Gemmini_Op<"compute_preloaded"> {
  let summary = "compute operation";
  let description = [{
    Explicitly Preloaded
    - Local scratchpad address(systolic array single-axis addressed) of A matrix
    - local scratchpad address(systolic array single-axis addressed) of B matrix
      (when output-stationary), or D matrix (when weight-stationary)
    - Number of rows of A matrix
    - Number of columns of A matrix
    - Number of rows of B/D matrix
    - Number of columns of B/D matrix
  }];
  let arguments = (ins I64:$aAddr, I64:$bdAddr, I64:$aRows,
                       I64:$aCols, I64:$bdRows, I64:$bdCols);
  let assemblyFormat = [{
    $aAddr $bdAddr $aRows $aCols $bdRows $bdCols attr-dict `:` type($aAddr)
    type($bdAddr) type($aRows) type($aCols) type($bdRows) type($bdCols)
  }];
}

def ComputeAccumulatedOp : Gemmini_Op<"compute_accumulated"> {
  let summary = "compute accumulated opertion";
  let description = [{
    - Local scratchpad address(systolic array single-axis addressed) of A matrix
    - local scratchpad address(systolic array single-axis addressed) of B matrix
      (when output-stationary), or D matrix (when weight-stationary)
    - Number of rows of A matrix
    - Number of columns of A matrix
    - Number of rows of B/D matrix
    - Number of columns of B/D matrix
  }];
  let arguments = (ins I64:$aAddr, I64:$bdAddr, I64:$aRows,
                       I64:$aCols, I64:$bdRows, I64:$bdCols);
  let assemblyFormat = [{
    $aAddr $bdAddr $aRows $aCols $bdRows $bdCols attr-dict `:` type($aAddr)
    type($bdAddr) type($aRows) type($aCols) type($bdRows) type($bdCols)
  }];
}

def TileMatMulOp : Gemmini_Op<"tile_matmul"> {
  let summary = "Perform matrix multiplication.";
  let description = [{
    TODO: consider the attribute type according to Gemmini spec.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$aArray,
                       MemRefRankOf<[AnyType], [2]>:$bArray,
                       MemRefRankOf<[AnyType], [2]>:$cArray,
                       MemRefRankOf<[AnyType], [2]>:$dArray,
                       DefaultValuedAttr<F32Attr, "1.0">:$aScaleFactor,
                       DefaultValuedAttr<F32Attr, "1.0">:$bScaleFactor,
                       DefaultValuedAttr<F32Attr, "1.0">:$dScaleFactor,
                       DefaultValuedAttr<I64Attr, "0">:$act,
                       DefaultValuedAttr<F32Attr, "1.0">:$accScale,
                       DefaultValuedAttr<F32Attr, "0.0">:$bertScale,
                       DefaultValuedAttr<BoolAttr, "false">:$repeatingBias,
                       DefaultValuedAttr<BoolAttr, "false">:$noBias,
                       DefaultValuedAttr<BoolAttr, "false">:$aTranspose,
                       DefaultValuedAttr<BoolAttr, "false">:$bTranspose,
                       DefaultValuedAttr<BoolAttr, "false">:$fullC,
                       DefaultValuedAttr<BoolAttr, "false">:$lowD,
                       DefaultValuedAttr<I64Attr, "0">:$weightA,
                       DefaultValuedAttr<I64Attr, "1">:$dataflow,
                       DefaultValuedAttr<BoolAttr, "false">:$ternary);
  let assemblyFormat = [{
    $aArray $bArray $cArray $dArray attr-dict `:`
    type($aArray) type($bArray) type($cArray) type($dArray)
  }];
}

def TileConvOp : Gemmini_Op<"tile_conv"> {
  let summary = "Perform convolution.";
  let description = [{
    TODO: consider the attribute type according to Gemmini spec.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [4]>:$input,
                       MemRefRankOf<[AnyType], [2]>:$weights,
                       MemRefRankOf<[AnyType], [1]>:$bias,
                       MemRefRankOf<[AnyType], [2]>:$output,
                       I64:$outRowDim, I64:$outColDim, I64:$kernelDim,
                       DefaultValuedAttr<F32Attr, "1.0">:$scale,
                       DefaultValuedAttr<I64Attr, "1">:$stride,
                       DefaultValuedAttr<I64Attr, "1">:$inputDilation, 
                       DefaultValuedAttr<I64Attr, "1">:$kernelDilation,
                       DefaultValuedAttr<I64Attr, "0">:$padding, 
                       DefaultValuedAttr<BoolAttr, "false">:$wrot180,
                       DefaultValuedAttr<BoolAttr, "false">:$transOutput1203, 
                       DefaultValuedAttr<BoolAttr, "false">:$transInput3120,
                       DefaultValuedAttr<BoolAttr, "false">:$transWeight1203, 
                       DefaultValuedAttr<BoolAttr, "false">:$transWeight0132,
                       DefaultValuedAttr<I64Attr, "0">:$act,
                       DefaultValuedAttr<I64Attr, "0">:$poolSize,
                       DefaultValuedAttr<I64Attr, "0">:$poolStride, 
                       DefaultValuedAttr<I64Attr, "0">:$poolPadding);
  let assemblyFormat = [{
    $input $weights $bias $output $outRowDim $outColDim $kernelDim attr-dict `:` type($input)
    type($weights) type($bias) type($output) type($outRowDim) type($outColDim) type($kernelDim)
  }];
}

// Whole attention lowering owns tiling, the FA schedule and ACC placement.
def AttentionOp : Gemmini_Op<"attention"> {
  let summary = "Execute causal FlashAttention on the selected Gemmini/VPU target";
  let arguments = (ins Arg<MemRefRankOf<[BF16], [2]>, "", [MemRead]>:$q,
      Arg<MemRefRankOf<[BF16], [2]>, "", [MemRead]>:$k,
      Arg<MemRefRankOf<[BF16], [2]>, "", [MemRead]>:$v,
      Arg<MemRefRankOf<[F32, BF16], [2]>, "", [MemWrite]>:$output,
      StrAttr:$target,
      I64Attr:$query_base, F32Attr:$scale,
      I64Attr:$q_block_rows, I64Attr:$kv_block_rows,
      I64Attr:$profiler_flags, I64Attr:$trace_capacity,
      I64Attr:$profile_kv_prefix,
      DefaultValuedAttr<BoolAttr, "true">:$pipelined);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $output attr-dict `:`
    type($q) `,` type($k) `,` type($v) `,` type($output)
  }];
}

// Independent operations retain the requested host/ACC placement.
// No complete attention-pattern recognition is required for lowering.
def MatmulOp : Gemmini_Op<"matmul", [AttrSizedOperandSegments]> {
  let summary = "Perform BF16 matrix multiplication on host or ACC matrices";
  // valid_length (with valid_axis 1 = N columns, 2 = K depth): an
  // execution-time extent (1..static size) of one axis; the operands keep
  // their full static shapes and layouts (e.g. a decode attention block),
  // only that many columns/rows are computed and the rest of the last DIM
  // tile is padding.
  let arguments = (ins Arg<MemRefRankOf<[BF16, F32], [2]>, "", [MemRead]>:$lhs,
      Arg<MemRefRankOf<[BF16], [2]>, "", [MemRead]>:$rhs,
      Arg<MemRefRankOf<[BF16, F32], [2]>, "", [MemWrite]>:$output,
      Arg<Optional<MemRefRankOf<[F32], [2]>>, "", [MemRead]>:$accumulator,
      Optional<I64>:$valid_length,
      // A resident job's host copy of its result: the final K step's
      // LOOP_WS moves C out of the ACC output to these rows (BF16 or FP32,
      // its element type) on the Gemmini store path.
      Arg<Optional<MemRefRankOf<[BF16, F32], [2]>>, "", [MemWrite]>:$store,
      DefaultValuedAttr<I64Attr, "0">:$valid_axis,
      BoolAttr:$transpose_rhs,
      DefaultValuedAttr<I64Attr, "0">:$memory,
      DefaultValuedAttr<I64Attr, "-1">:$buffer_id,
      DefaultValuedAttr<I64Attr, "1">:$partition,
      DefaultValuedAttr<BoolAttr, "false">:$page_packed_rhs,
      // Element offsets of the block in a page-packed RHS (multiples of
      // DIM); the RHS operand keeps the whole packed weight.
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_k,
      DefaultValuedAttr<I64Attr, "0">:$rhs_block_offset_n);
  let assemblyFormat = [{
    $lhs `,` $rhs `,` $output (`,` $accumulator^)? (`valid` $valid_length^)?
    (`store` $store^)? attr-dict `:`
    type($lhs) `,` type($rhs) `,` type($output) (`,` type($accumulator)^)?
    (`store` type($store)^)?
  }];
}

def VpuOnlineSoftmaxOp : Gemmini_Op<"vpu_online_softmax"> {
  let summary = "Update FP32 online-softmax probabilities and running state";
  let arguments = (ins Arg<MemRefRankOf<[F32], [2]>, "", [MemRead]>:$scores,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$maximum,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$denominator,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemWrite]>:$probabilities,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemWrite]>:$updated_maximum,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemWrite]>:$updated_denominator,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemWrite]>:$alpha, I64Attr:$query_base,
      I64Attr:$key_start, F32Attr:$scale, BoolAttr:$causal,
      DefaultValuedAttr<I64Attr, "1">:$memory,
      DefaultValuedAttr<I64Attr, "0">:$state_id,
      DefaultValuedAttr<I64Attr, "0">:$query_row_period,
      // Execution-time count of visible leading columns (1..columns) for
      // every row; the remaining columns get zero probability.
      Optional<I64>:$valid_columns);
  let assemblyFormat = [{
    $scores `,` $maximum `,` $denominator `,` $probabilities `,`
    $updated_maximum `,` $updated_denominator `,` $alpha
    (`valid` $valid_columns^)? attr-dict `:`
    type($scores) `,` type($maximum) `,` type($denominator) `,`
    type($probabilities) `,` type($updated_maximum) `,`
    type($updated_denominator) `,` type($alpha)
  }];
}

// One query token per head attends over the first `length` rows of
// [KV heads, S_max, D] caches. Q/output rows are the query heads, grouped
// per KV head. The scratch operands are the ACC score slots and output and
// the VPU-state running maximum, denominator and rescale factor of one
// group; placement assigns them, then lower-gemmini expands the KV-block
// loop for the execution-time length.
def PrefillAttentionOp : Gemmini_Op<"prefill_attention"> {
  let summary = "Attend query blocks of every head (prefill), compact until "
                "its placed expansion into head/query/KV-block loops";
  let arguments = (ins Arg<MemRefRankOf<[BF16], [3]>, "", [MemRead]>:$q,
      Arg<MemRefRankOf<[BF16], [3]>, "", [MemRead]>:$k,
      Arg<MemRefRankOf<[BF16], [3]>, "", [MemRead]>:$v,
      Arg<MemRefRankOf<[F32, BF16], [3]>, "", [MemWrite]>:$output,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$scores0,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$scores1,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$accumulator,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$maximum,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$denominator,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$alpha,
      F32Attr:$scale, BoolAttr:$causal, I64Attr:$q_block, I64Attr:$kv_block,
      DefaultValuedAttr<BoolAttr, "false">:$pipelined,
      DefaultValuedAttr<I64Attr, "0">:$query_offset);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $output `,` $scores0 `,` $scores1 `,` $accumulator
    `,` $maximum `,` $denominator `,` $alpha attr-dict `:` type($q) `,`
    type($k) `,` type($v) `,` type($output) `,` type($scores0) `,`
    type($scores1) `,` type($accumulator) `,` type($maximum) `,`
    type($denominator) `,` type($alpha)
  }];
}
def DecodeAttentionOp : Gemmini_Op<"decode_attention"> {
  let summary = "Attend one token per head over an execution-time KV length";
  let arguments = (ins Arg<MemRefRankOf<[BF16], [2]>, "", [MemRead]>:$q,
      Arg<MemRefRankOf<[BF16], [3]>, "", [MemRead]>:$k,
      Arg<MemRefRankOf<[BF16], [3]>, "", [MemRead]>:$v,
      Arg<MemRefRankOf<[F32, BF16], [2]>, "", [MemWrite]>:$output,
      Index:$length,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$scores0,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$scores1,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemRead, MemWrite]>:$accumulator,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$maximum,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$denominator,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$alpha,
      F32Attr:$scale, I64Attr:$kv_block,
      DefaultValuedAttr<BoolAttr, "false">:$pipelined);
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` $output `,` $length `,` $scores0 `,` $scores1 `,`
    $accumulator `,` $maximum `,` $denominator `,` $alpha attr-dict `:`
    type($q) `,` type($k) `,` type($v) `,` type($output) `,` type($scores0)
    `,` type($scores1) `,` type($accumulator) `,` type($maximum) `,`
    type($denominator) `,` type($alpha)
  }];
}

def VpuRescaleOp : Gemmini_Op<"vpu_rescale"> {
  let summary = "Multiply or divide FP32 matrix rows by per-row factors";
  let arguments = (ins Arg<MemRefRankOf<[F32], [2]>, "", [MemRead]>:$input,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$factors,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemWrite]>:$output, BoolAttr:$divide,
      DefaultValuedAttr<I64Attr, "1">:$memory);
  let assemblyFormat = [{
    $input `,` $factors `,` $output attr-dict `:`
    type($input) `,` type($factors) `,` type($output)
  }];
}

// The shared ACC's bank mapping for the accelerator work that follows
// (CONFIG_ACC_BANK_MODE, funct 29, rs1[0]: 0 plain, 1 additive swizzle): one
// global register of the shared external memory (SharedExtMem
// accBankSwizzle, reset to the configuration's acc_sub_bank_swizzle), taken
// when the command reaches a Gemmini controller, not ordered against work in
// flight. The lowering therefore drains every RoCC accelerator first (a
// Rocket FENCE stalls while io.rocc.busy, the OR of every Gemmini member and
// the VPU), sets the mode on each member and fences again so that the setting
// precedes the next command. planGemminiAccModes places it only where no ACC
// value is live (values are never read under the other mapping).
def AccBankModeOp : Gemmini_Op<"acc_bank_mode"> {
  let summary = "Set the shared ACC bank mapping at an execution boundary";
  let arguments = (ins I64Attr:$mode);
  let assemblyFormat = "attr-dict";
}

def StoreOp : Gemmini_Op<"store"> {
  let summary = "Store one ACC matrix through a single VPU loop program";
  let arguments = (ins
      Arg<MemRefRankOf<[F32], [2]>, "", [MemReadAt<0, FullEffect>]>:$input,
      // [rows, columns], or [A, B, columns] receiving the ACC rows in (a, b)
      // order through two host strides (e.g. an attention block of A heads x
      // B query rows written straight into a [T, H, D] result).
      Arg<MemRefRankOf<[F32, BF16], [2, 3]>, "", [MemWriteAt<0, FullEffect>]>:$output,
      DefaultValuedAttr<I64Attr, "0">:$memory);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `,` type($output)";
}

def ProfileBeginOp : Gemmini_Op<"profile_begin"> {
  let summary = "Begin a target profiling interval and allocate DMA captures";
  let arguments = (ins StrAttr:$target, I64Attr:$profiler_flags,
      I64Attr:$trace_capacity);
  let results = (outs I64:$begin,
      Variadic<MemRefRankOf<[I64], [1]>>:$trace_buffers);
  let assemblyFormat = "attr-dict `:` functional-type(operands, results)";
}

def ProfileEndOp : Gemmini_Op<"profile_end"> {
  let summary =
      "Check completion status and finish a target profiling interval";
  let arguments = (ins I64:$begin, I64:$status,
      Variadic<MemRefRankOf<[I64], [1]>>:$trace_buffers, StrAttr:$target,
      I64Attr:$profiler_flags, I64Attr:$trace_capacity);
  let assemblyFormat =
      "operands attr-dict `:` functional-type(operands, results)";
}

def VpuSoftmaxOp : Gemmini_Op<"vpu_softmax"> {
  let summary = "Normalize complete FP32 matrix rows on the VPU";
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$input,
      Arg<AnyMemRef, "", [MemWrite]>:$output);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `,` type($output)";
}

def VpuReluOp : Gemmini_Op<"vpu_relu"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuSigmoidOp : Gemmini_Op<"vpu_sigmoid"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuTanhOp : Gemmini_Op<"vpu_tanh"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuGeluOp : Gemmini_Op<"vpu_gelu"> {
  let summary = "PLENA sigmoid approximation: x * sigmoid(1.702 * x)";
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuSiluOp : Gemmini_Op<"vpu_silu"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuNegOp : Gemmini_Op<"vpu_neg"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuCopyOp : Gemmini_Op<"vpu_copy"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $output attr-dict `:` type($input) `,` type($output)
  }];
}

def VpuAddOp : Gemmini_Op<"vpu_add"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$rhs,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $rhs `,` $output attr-dict `:` type($input) `,` type($rhs) `,` type($output)
  }];
}

def VpuMulOp : Gemmini_Op<"vpu_mul"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$rhs,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $rhs `,` $output attr-dict `:` type($input) `,` type($rhs) `,` type($output)
  }];
}

def VpuSwigluOp : Gemmini_Op<"vpu_swiglu"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$up,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $up `,` $output attr-dict `:` type($input) `,` type($up) `,` type($output)
  }];
}

def VpuRmsNormOp : Gemmini_Op<"vpu_rms_norm"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $weight `,` $output attr-dict `:` type($input) `,` type($weight) `,` type($output)
  }];
}

// Residual add fused with RMSNorm on host buffers: sum = input + addend is
// written as the new residual and normalized in the same VPU program.
def VpuAddRmsNormOp : Gemmini_Op<"vpu_add_rms_norm"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$addend,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$sum,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $addend `,` $weight `,` $sum `,` $output attr-dict `:` type($input) `,` type($addend) `,` type($weight) `,` type($sum) `,` type($output)
  }];
}

// Online RMSNorm (block fusion of matmul -> residual add -> RMSNorm):
// per-row sums of squares of a resident ACC [rows, chunk] matrix, written to
// (or, accumulate, added to) [rows] VPU FP-state entries.
def VpuRowSumSquaresOp : Gemmini_Op<"vpu_row_sum_squares"> {
  let arguments = (ins Arg<MemRefRankOf<[F32], [2]>, "", [MemRead]>:$input,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead, MemWrite]>:$sums,
      BoolAttr:$accumulate, I64Attr:$state_id);
  let assemblyFormat = [{
    $input `,` $sums attr-dict `:` type($input) `,` type($sums)
  }];
}

// The online RMSNorm's normalization of one resident column chunk:
// output = (input * rsqrt(sums / columns + epsilon)) * weight[column_offset..]
// (the output may be the input's ACC block).
def VpuRmsScaleOp : Gemmini_Op<"vpu_rms_scale"> {
  let arguments = (ins Arg<MemRefRankOf<[F32], [2]>, "", [MemRead]>:$input,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$sums,
      Arg<MemRefRankOf<[F32], [1]>, "", [MemRead]>:$weight,
      Arg<MemRefRankOf<[F32], [2]>, "", [MemWrite]>:$output,
      F32Attr:$epsilon, I64Attr:$columns, I64Attr:$column_offset);
  let assemblyFormat = [{
    $input `,` $sums `,` $weight `,` $output attr-dict `:` type($input) `,`
    type($sums) `,` type($weight) `,` type($output)
  }];
}

def VpuFinalNormOp : Gemmini_Op<"vpu_final_norm"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$weight,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      F32Attr:$epsilon);
  let assemblyFormat = [{
    $input `,` $weight `,` $output attr-dict `:` type($input) `,` type($weight) `,` type($output)
  }];
}

def VpuBatchNormOp : Gemmini_Op<"vpu_batch_norm"> {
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
}

def VpuRopeOp : Gemmini_Op<"vpu_rope"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$cosine,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$sine,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output,
      BoolAttr:$interleaved);
  let assemblyFormat = [{
    $input `,` $cosine `,` $sine `,` $output attr-dict `:` type($input) `,` type($cosine) `,` type($sine) `,` type($output)
  }];
}

def VpuPermuteOp : Gemmini_Op<"vpu_permute"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$input,
      Arg<AnyMemRef, "", [MemReadAt<0, FullEffect>]>:$indices,
      Arg<AnyMemRef, "", [MemWriteAt<0, FullEffect>]>:$output);
  let assemblyFormat = [{
    $input `,` $indices `,` $output attr-dict `:` type($input) `,` type($indices) `,` type($output)
  }];
}

// VPU operations carry registers and event IDs, not packed command words.

def VpuAddImmediateOp : Gemmini_Op<"vpu_add_immediate"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$immediate,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuClearStatusOp : Gemmini_Op<"vpu_clear_status"> {
  let arguments = (ins I64Attr:$mask,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuFenceOp : Gemmini_Op<"vpu_fence"> {
  let arguments = (ins DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let results = (outs I64:$status);
  let assemblyFormat = "attr-dict `->` type($status)";
}

def VpuLoadStateOp : Gemmini_Op<"vpu_load_state"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$address,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuLoopCalcOp : Gemmini_Op<"vpu_loop_calc"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$calculation,
      BoolAttr:$rhs_register, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuLoopEndOp : Gemmini_Op<"vpu_loop_end"> {
  let arguments = (ins I64Attr:$counter,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuLoopParamOp : Gemmini_Op<"vpu_loop_param"> {
  // `dynamic_value`, when present, replaces `value` as the rs2 payload.
  let arguments = (ins I64Attr:$parameter, I64Attr:$mode, I64Attr:$value,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last,
      Optional<I64>:$dynamic_value);
  let assemblyFormat = "($dynamic_value^)? attr-dict";
  let builders = [
    OpBuilder<(ins "uint64_t":$parameter, "uint64_t":$mode, "uint64_t":$value,
      "uint64_t":$waitEvent, "uint64_t":$produceEvent, "bool":$stageLast), [{
      build($_builder, $_state, parameter, mode, value, waitEvent,
            produceEvent, stageLast, ::mlir::Value());
    }]>
  ];
}

def VpuLoopStartOp : Gemmini_Op<"vpu_loop_start"> {
  let arguments = (ins I64Attr:$counter, I64Attr:$iterations, I64Attr:$mode,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuPrefetchOp : Gemmini_Op<"vpu_prefetch"> {
  let arguments = (ins I64Attr:$vector, I64Attr:$offset, I64Attr:$host,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuReadCounterOp : Gemmini_Op<"vpu_read_counter"> {
  let arguments = (ins I64Attr:$counter, I64Attr:$bank,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let results = (outs I64:$status);
  let assemblyFormat = "attr-dict `->` type($status)";
}

def VpuReduceMaxOp : Gemmini_Op<"vpu_reduce_max"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$mode,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuReduceSumOp : Gemmini_Op<"vpu_reduce_sum"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$mode,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarAddOp : Gemmini_Op<"vpu_scalar_add"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarExpOp : Gemmini_Op<"vpu_scalar_exp"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarMaxOp : Gemmini_Op<"vpu_scalar_max"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarMulOp : Gemmini_Op<"vpu_scalar_mul"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarReciprocalOp : Gemmini_Op<"vpu_scalar_reciprocal"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuScalarSubOp : Gemmini_Op<"vpu_scalar_sub"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuSetLengthOp : Gemmini_Op<"vpu_set_length"> {
  let arguments = (ins I64Attr:$length,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuSetVectorStrideOp : Gemmini_Op<"vpu_set_vector_stride"> {
  let arguments = (ins I64Attr:$stride,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuStoreOp : Gemmini_Op<"vpu_store"> {
  // `bf16` narrows the FP32 vector to BF16 host elements (H_STORE_V funct1
  // bit 1), like Gemmini's full_C=false move-out; the host offset register
  // then counts two-byte elements.
  let arguments = (ins I64Attr:$vector, I64Attr:$offset, I64Attr:$host,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last,
      DefaultValuedAttr<BoolAttr, "false">:$bf16);
  let assemblyFormat = "attr-dict";
}

def VpuStoreStateOp : Gemmini_Op<"vpu_store_state"> {
  let arguments = (ins I64Attr:$address, I64Attr:$src,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuVectorAddVVOp : Gemmini_Op<"vpu_vector_add_vv"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuVectorExpOp : Gemmini_Op<"vpu_vector_exp"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuVectorMulVFOp : Gemmini_Op<"vpu_vector_mul_vf"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuVectorSubVFOp : Gemmini_Op<"vpu_vector_sub_vf"> {
  let arguments = (ins I64Attr:$dst, I64Attr:$src, I64Attr:$rhs,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuWriteFPOp : Gemmini_Op<"vpu_write_fp"> {
  let arguments = (ins I64Attr:$dst, F32Attr:$value,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "attr-dict";
}

def VpuWriteGPOp : Gemmini_Op<"vpu_write_gp"> {
  let arguments = (ins I64:$value, I64Attr:$dst,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}

def VpuWriteHostOp : Gemmini_Op<"vpu_write_host"> {
  let arguments = (ins I64:$address, I64Attr:$base,
      DefaultValuedAttr<I64Attr, "-1">:$wait_event,
      DefaultValuedAttr<I64Attr, "-1">:$produce_event,
      DefaultValuedAttr<BoolAttr, "false">:$stage_last);
  let assemblyFormat = "$address attr-dict `:` type($address)";
}

//===----------------------------------------------------------------------===//
// Gemmini intrinsic operation definitions
//===----------------------------------------------------------------------===//

class Gemmini_IntrOpBase<string mnemonic, list<Trait> traits = [],
                         int numResults = 0>
    : LLVM_IntrOpBase</*Dialect dialect=*/Gemmini_Dialect,
                      /*string opName=*/"intr."#mnemonic,
                      /*string enumName=*/"riscv_"#!subst(".", "_", mnemonic),
                      /*list<int> overloadedResults=*/[],
                      /*list<int> overloadedOperands=*/[],
                      /*list<Trait> traits=*/traits,
                      /*int numResults=*/numResults>;

// Engine selection is an immediate operand; retain the target range checks.
class Gemmini_Engine<int max> : PredOpTrait<
    "engine must be a constant integer in [0, "#max#"]",
    CPred<"[](::mlir::Value value) { "
          "::llvm::APInt engine; "
          "return ::mlir::matchPattern(value, ::mlir::m_ConstantInt(&engine)) "
          "&& engine.ule("#max#"); "
          "}($_op.getOperand(2))">>;

def Gemmini_ChipyardConfigEx_IntrOp
    : Gemmini_IntrOpBase<"chipyard_config_ex", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardConfigSt_IntrOp
    : Gemmini_IntrOpBase<"chipyard_config_st", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardConfigLd_IntrOp
    : Gemmini_IntrOpBase<"chipyard_config_ld", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardFlush_IntrOp
    : Gemmini_IntrOpBase<"chipyard_flush", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWs_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigBounds_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_bounds", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigAddrsAB_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_addrs_ab", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigAddrsDC_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_addrs_dc", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigStridesAB_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_strides_ab", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigStridesDC_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_strides_dc", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardProfileTrace_IntrOp
    : Gemmini_IntrOpBase<"chipyard_profile_trace", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigPartition_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_partition", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigSpad_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_spad", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardLoopWsConfigPageOffsets_IntrOp
    : Gemmini_IntrOpBase<"chipyard_loop_ws_config_page_offsets", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardConfigAccBank_IntrOp
    : Gemmini_IntrOpBase<"chipyard_config_acc_bank", [Gemmini_Engine<3>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardProfileCounter_IntrOp
    : Gemmini_IntrOpBase<"chipyard_profile_counter", [Gemmini_Engine<3>], 1>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)> {
  let results = (outs I64:$res);
}

def Gemmini_ChipyardVpuVectorAddVV_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_add_vv", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorAddVF_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_add_vf", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorSubVV_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_sub_vv", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorSubVF_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_sub_vf", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorMulVV_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_mul_vv", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorMulVF_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_mul_vf", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorExp_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_exp", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorReciprocal_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_reciprocal", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuReduceSum_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_reduce_sum", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuReduceMax_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_reduce_max", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarAdd_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_add", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarSub_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_sub", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarMax_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_max", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarMul_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_mul", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarExp_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_exp", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarReciprocal_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_reciprocal", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuScalarSqrt_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_scalar_sqrt", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuLoadState_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_load_state", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuStoreState_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_store_state", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuAddImmediate_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_add_immediate", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuPrefetch_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_prefetch", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuStore_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_store", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuLoopParam_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_loop_param", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuSetStride_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_set_stride", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuWriteMask_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_write_mask", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuLoopStart_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_loop_start", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuLoopEnd_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_loop_end", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuGather_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_gather", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuSlide_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_slide", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuLoopCalc_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_loop_calc", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorMaxVF_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_max_vf", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuVectorMinVF_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_vector_min_vf", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuSetVectorStride_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_set_vector_stride", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuWriteGP_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_write_gp", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuWriteFP_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_write_fp", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuWriteHost_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_write_host", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuSetLength_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_set_length", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuWait_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_wait", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuClearStatus_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_clear_status", [Gemmini_Engine<0>]>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)>;

def Gemmini_ChipyardVpuFence_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_fence", [Gemmini_Engine<0>], 1>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)> {
  let results = (outs I64:$res);
}

def Gemmini_ChipyardVpuReadCounter_IntrOp
    : Gemmini_IntrOpBase<"chipyard_vpu_read_counter", [Gemmini_Engine<0>], 1>,
      Arguments<(ins I64:$rs1, I64:$rs2, I64:$engine)> {
  let results = (outs I64:$res);
}

def Gemmini_Mvin_IntrOp : Gemmini_IntrOpBase<"mvin">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_Mvin2_IntrOp : Gemmini_IntrOpBase<"mvin2">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_Mvin3_IntrOp : Gemmini_IntrOpBase<"mvin3">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_Mvout_IntrOp : Gemmini_IntrOpBase<"mvout">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_Flush_IntrOp : Gemmini_IntrOpBase<"flush">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ConifgLd_IntrOp : Gemmini_IntrOpBase<"config_ld">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ConfigSt_IntrOp : Gemmini_IntrOpBase<"config_st">, 
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ConfigEX_IntrOp : Gemmini_IntrOpBase<"config_ex">, 
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ConfigNorm_IntrOp : Gemmini_IntrOpBase<"config_norm">, 
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_Preload_IntrOp : Gemmini_IntrOpBase<"preload">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ComputePreloaded_IntrOp: Gemmini_IntrOpBase<"compute_preloaded">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_ComputeAccumulated_IntrOp : Gemmini_IntrOpBase<"compute_accumulated">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWsConfigBounds_IntrOp : Gemmini_IntrOpBase<"loop_ws_config_bounds">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWsConfigAddrsAB_IntrOp : Gemmini_IntrOpBase<"loop_ws_config_addrs_ab">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWsConfigAddrsDC_IntrOp : Gemmini_IntrOpBase<"loop_ws_config_addrs_dc">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWsConfigStridesAB_IntrOp : Gemmini_IntrOpBase<"loop_ws_config_strides_ab">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWsConfigStridesDC_IntrOp : Gemmini_IntrOpBase<"loop_ws_config_strides_dc">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopWs_IntrOp : Gemmini_IntrOpBase<"loop_ws">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWs_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig1_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config1">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig2_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config2">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig3_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config3">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig4_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config4">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig5_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config5">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

def Gemmini_LoopConvWsConfig6_IntrOp : Gemmini_IntrOpBase<"loop_conv_ws_config6">,
  Arguments<(ins LLVM_Type, LLVM_Type)>;

#endif 
