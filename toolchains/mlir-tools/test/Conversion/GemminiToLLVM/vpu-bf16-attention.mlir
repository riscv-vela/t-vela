// RUN: npu-opt %s --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 vpu-bf16-store=true' | FileCheck %s
// RUN: sed 's/"1x16"/"4x8"/' %s | npu-opt --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true' | FileCheck %s --check-prefix=SHARED
// RUN: npu-opt %s --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --verify-diagnostics

// Whole-kernel FlashAttention stores each normalized output row with funct1=2.
// CHECK-LABEL: llvm.func @attention_bf16
// CHECK-COUNT-16: llvm.mlir.constant(8392746 : i64)
// CHECK-NOT: llvm.mlir.constant(8392746 : i64)
// CHECK: llvm.return
// SHARED-LABEL: llvm.func @attention_bf16
// SHARED: llvm.mlir.constant(8392746 : i64)
func.func @attention_bf16(%q: memref<16x16xbf16>, %k: memref<16x16xbf16>, %v: memref<16x16xbf16>, %out: memref<16x16xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.attention %q, %k, %v, %out {target = "1x16", query_base = 0 : i64, scale = 0.25 : f32, q_block_rows = 0 : i64, kv_block_rows = 0 : i64, profiler_flags = 0 : i64, trace_capacity = 0 : i64, profile_kv_prefix = 0 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16> // expected-error {{failed to legalize operation 'gemmini.attention'}}
  return
}
