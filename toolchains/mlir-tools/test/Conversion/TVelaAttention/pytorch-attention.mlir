// RUN: npu-opt %s --lower-tvela-attention='fusion=true q-block-rows=16 kv-block-rows=16 prefill-loops=false' --canonicalize | FileCheck %s --check-prefix=FUSED
// RUN: npu-opt %s | npu-opt --lower-tvela-attention='fusion=true q-block-rows=16 kv-block-rows=16 prefill-loops=false' --canonicalize | FileCheck %s --check-prefix=FUSED
// RUN: npu-opt %s --lower-tvela-attention='fusion=false' --canonicalize | FileCheck %s --check-prefix=HOST
// RUN: npu-opt %s --lower-tvela-attention='fusion=true q-block-rows=16 kv-block-rows=16 prefill-loops=false' --canonicalize --pipeline-tvela-attention | FileCheck %s --check-prefix=PIPE
// RUN: npu-opt %s --lower-tvela-attention='fusion=true q-block-rows=16 kv-block-rows=16 prefill-loops=false' --canonicalize --pipeline-tvela-attention --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=4x8 acc_t=f32' --lower-gemmini='target=4x8 dim=8 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=NATIVE
func.func @pytorch_attention(%q: tensor<16x16xbf16>, %k: tensor<48x16xbf16>, %v: tensor<48x16xbf16>) -> tensor<16x16xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.25 : f32, causal = false} : (tensor<16x16xbf16>, tensor<48x16xbf16>, tensor<48x16xbf16>) -> tensor<16x16xf32>
  return %out : tensor<16x16xf32>
}
// FUSED-LABEL: func.func @pytorch_attention
// FUSED-NOT: gemmini.attention
// FUSED: tvela.matmul
// FUSED-SAME: memory = 1 : i64
// FUSED: tvela.online_softmax
// FUSED: tvela.row_rescale
// FUSED: tvela.store
// FUSED-NOT: tvela.softmax
// FUSED: return
// HOST-LABEL: func.func @pytorch_attention
// HOST: tvela.matmul
// Host placement is the default and is elided by the custom assembly.
// HOST-NOT: memory = 1 : i64
// HOST: tvela.softmax
// HOST: tvela.matmul
// HOST-NOT: tvela.online_softmax
// HOST: return
// PIPE-LABEL: func.func @pytorch_attention
// PIPE: tvela.matmul
// PIPE: tvela.matmul
// PIPE: tvela.online_softmax
// PIPE: tvela.row_rescale
// PIPE: tvela.store
// PIPE: return
// NATIVE-LABEL: llvm.func @pytorch_attention
// NATIVE-NOT: gemmini.attention
// NATIVE: gemmini.intr.chipyard_loop_ws
// NATIVE: gemmini.intr.chipyard_vpu_
// NATIVE: llvm.return

// FP32 inputs are converted once with ordinary Linalg casts before tiling.
func.func @pytorch_fp32(%q: tensor<16x16xf32>, %k: tensor<48x16xf32>, %v: tensor<48x16xf32>) -> tensor<16x16xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.25 : f32, causal = false} : (tensor<16x16xf32>, tensor<48x16xf32>, tensor<48x16xf32>) -> tensor<16x16xf32>
  return %out : tensor<16x16xf32>
}
// NATIVE-LABEL: llvm.func @pytorch_fp32
// NATIVE: gemmini.intr.chipyard_loop_ws
// NATIVE: llvm.return

// Output transfer is an independent one-program VPU operation, without an
// attention pattern or a normalization kernel.
func.func @resident_move_out(%a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>) -> tensor<16x16xf32> {
  %product = "tvela.matmul"(%a, %b) {transpose_rhs = false, memory = 1 : i64, buffer_id = 0 : i64} : (tensor<16x16xbf16>, tensor<16x16xbf16>) -> tensor<16x16xf32>
  %host = "tvela.store"(%product) {memory = 0 : i64} : (tensor<16x16xf32>) -> tensor<16x16xf32>
  return %host : tensor<16x16xf32>
}
// NATIVE-LABEL: llvm.func @resident_move_out
// NATIVE-NOT: gemmini.attention
// NATIVE: gemmini.intr.chipyard_loop_ws
// NATIVE: gemmini.intr.chipyard_vpu_loop_start
// NATIVE: gemmini.intr.chipyard_vpu_store
// NATIVE: gemmini.intr.chipyard_vpu_fence
// NATIVE: llvm.return

// GQA (four Q heads per KV head). Prefill - several query rows per head -
// runs head by head: each head's rows are one contiguous Q slice (no packed
// copy, no repeated-token mask period) and every head reads its group's
// original K/V rows. Decode - one row per head - combines the group's heads
// into the rows of one matrix operand.
func.func @gqa_prefill(%q: tensor<1x4x8x16xbf16>, %k: tensor<1x1x8x16xbf16>, %v: tensor<1x1x8x16xbf16>) -> tensor<1x4x8x16xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.25 : f32, causal = true, enable_gqa = true} : (tensor<1x4x8x16xbf16>, tensor<1x1x8x16xbf16>, tensor<1x1x8x16xbf16>) -> tensor<1x4x8x16xf32>
  return %out : tensor<1x4x8x16xf32>
}
// FUSED-LABEL: func.func @gqa_prefill
// FUSED-NOT: linalg.generic
// FUSED: tensor.extract_slice %arg0[0, 0, 0, 0] [1, 1, 8, 16] {{.*}} to tensor<8x16xbf16>
// FUSED: tensor.extract_slice %arg1[0, 0, 0, 0] [1, 1, 8, 16] {{.*}} to tensor<8x16xbf16>
// FUSED: tvela.matmul {{.*}} : tensor<8x16xbf16>, tensor<8x16xbf16> -> tensor<8x8xf32>
// FUSED-NOT: query_row_period
// FUSED: tensor.extract_slice %arg0[0, 1, 0, 0] [1, 1, 8, 16]
// FUSED: tensor.extract_slice %arg1[0, 0, 0, 0] [1, 1, 8, 16]
// FUSED-NOT: query_row_period
// FUSED: tensor.extract_slice %arg0[0, 2, 0, 0] [1, 1, 8, 16]
// FUSED-NOT: query_row_period
// FUSED: tensor.extract_slice %arg0[0, 3, 0, 0] [1, 1, 8, 16]
// FUSED-NOT: query_row_period
// FUSED-NOT: linalg.generic
// FUSED: return

func.func @gqa_decode(%q: tensor<1x4x1x16xbf16>, %k: tensor<1x1x48x16xbf16>, %v: tensor<1x1x48x16xbf16>) -> tensor<1x4x1x16xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.25 : f32, causal = false, enable_gqa = true} : (tensor<1x4x1x16xbf16>, tensor<1x1x48x16xbf16>, tensor<1x1x48x16xbf16>) -> tensor<1x4x1x16xf32>
  return %out : tensor<1x4x1x16xf32>
}
// FUSED-LABEL: func.func @gqa_decode
// FUSED: tensor.extract_slice %arg0[0, 0, 0, 0] [1, 4, 1, 16] {{.*}} to tensor<4x1x16xbf16>
// FUSED: tvela.matmul {{.*}} : tensor<4x16xbf16>, tensor<16x16xbf16> -> tensor<4x16xf32>
// FUSED: return
