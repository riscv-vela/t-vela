// RUN: npu-opt %s --lower-tvela-attention='kv-block-rows=32' --canonicalize | FileCheck %s --check-prefix=TENSOR
// RUN: npu-opt %s --lower-tvela-attention='kv-block-rows=32' --canonicalize --pipeline-tvela-attention --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=4x8 acc_t=f32 fa-kv-rows=32 fa-pipelined=true' | FileCheck %s --check-prefix=GEMMINI
// RUN: npu-opt %s --lower-tvela-attention='kv-block-rows=32' --canonicalize --pipeline-tvela-attention --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=4x8 acc_t=f32 fa-kv-rows=32 fa-pipelined=true' --lower-gemmini='target=4x8 dim=8 acc_rows=8192 bank_rows=4096 addr_len=32 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 host-formats-only=true prefill-chain=false' | FileCheck %s --check-prefix=LOOPS
// RUN: npu-opt %s --lower-tvela-attention='kv-block-rows=24' --canonicalize | FileCheck %s --check-prefix=UNROLLED

// Fused prefill attention (several query rows per head) stays one operation
// (lower-tvela-attention prefill-loops, the default) with its block plan:
// query blocks of 16 rows, KV blocks of 32 keys.
// TENSOR-LABEL: func.func @causal_gqa
// TENSOR: tvela.prefill_attention %arg0, %arg1, %arg2 {causal = true, kv_block = 32 : i64, q_block = 16 : i64, scale = 1.250000e-01 : f32}
// TENSOR-NOT: tvela.matmul
// TENSOR-NOT: tvela.online_softmax

// Bufferized, it reads Q/K/V where they are and gets the scratch of one
// query block: two score slots in opposite ACC halves, O, the VPU state.
// GEMMINI-LABEL: func.func @causal_gqa
// GEMMINI: memref.alloca() {buffer_id = [[S0:[0-9]+]] : i64, buffer_pair = [[S1:[0-9]+]] : i64} : memref<512xf32, 1>
// GEMMINI: memref.alloca() {buffer_id = [[S1]] : i64, buffer_pair = [[S0]] : i64} : memref<512xf32, 1>
// GEMMINI: gemmini.prefill_attention %arg0, %arg1, %arg2, %{{.*}} {causal = true, kv_block = 32 : i64, pipelined = true, q_block = 16 : i64, scale = 1.250000e-01 : f32} : memref<4x64x32xbf16>, memref<2x64x32xbf16>, memref<2x64x32xbf16>, memref<4x64x32xf32>, memref<16x32xf32, 1>, memref<16x32xf32, 1>, memref<16x32xf32, 1>, memref<16xf32, 2>, memref<16xf32, 2>, memref<16xf32, 2>

// With prefill-chain=false, the placed IR has one ACC mode setting and an
// execution-time loop over the 4
// heads (KV head h / 2), the span loop (2 spans of 32 keys), and per span the
// two query blocks unrolled. A query block of span p attends p nominal
// blocks (every key visible: query_base = 31 relative to the block) and its
// boundary block of 16 (j = 0) or 32 (j = 1) visible keys, masked relative to
// the block (query_base = 0 or 16); fully masked blocks are never emitted.
// LOOPS-LABEL: func.func @causal_gqa
// LOOPS-NOT: gemmini.prefill_attention
// LOOPS: gemmini.acc_bank_mode {mode = 1 : i64}
// LOOPS-NEXT: scf.for %[[H:.*]] = %c0 to %c4 step %c1 {
// LOOPS: arith.divui %[[H]], %c2
// LOOPS: scf.for %{{.*}} = %c0{{.*}} to %c2{{.*}} step %c1 {
// LOOPS: gemmini.matmul {{.*}}resident_init = true{{.*}} : memref<16x32xbf16, strided<[32, 1], offset: ?>>, memref<16x32xbf16, strided<[32, 1], offset: ?>>, memref<16x16xf32, 1>
// LOOPS: gemmini.vpu_online_softmax {{.*}}causal = true{{.*}}initial_state_default = true, key_start = 0 : i64{{.*}}query_base = 0 : i64
// LOOPS: gemmini.vpu_online_softmax {{.*}}causal = true{{.*}}key_start = 0 : i64{{.*}}query_base = 31 : i64
// LOOPS: gemmini.vpu_online_softmax {{.*}}causal = true{{.*}}key_start = 0 : i64{{.*}}query_base = 16 : i64
// LOOPS-NOT: gemmini.prefill_attention

// A KV block that is not a whole number of causal query blocks keeps the
// unrolled blocks.
// UNROLLED-LABEL: func.func @causal_gqa
// UNROLLED-NOT: tvela.prefill_attention
// UNROLLED: tvela.matmul
func.func @causal_gqa(%q: tensor<4x64x32xbf16>, %k: tensor<2x64x32xbf16>, %v: tensor<2x64x32xbf16>) -> tensor<4x64x32xf32> {
  %out = tvela.scaled_dot_product_attention %q, %k, %v {scale = 0.125 : f32, causal = true, enable_gqa = true} : tensor<4x64x32xbf16>, tensor<2x64x32xbf16>, tensor<2x64x32xbf16> -> tensor<4x64x32xf32>
  return %out : tensor<4x64x32xf32>
}
