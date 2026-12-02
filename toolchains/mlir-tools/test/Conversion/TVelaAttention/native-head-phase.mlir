// RUN: npu-opt %s --convert-linalg-to-gemmini='target=4x8' --expand-strided-metadata --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s

// Five depth tiles on the four-engine K partition require two QK job steps.
// Together with one PV step, each head changes the persistent SPAD phase.
// The second head must inherit the first head's phase even after FA init/flush.
func.func @two_heads(%q: memref<1x40xbf16>, %kv: memref<1x40xbf16>, %out0: memref<1x40xf32>, %out1: memref<1x40xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out0 {target = "4x8", query_base = 0 : i64, scale = 0.125 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x40xbf16>, memref<1x40xbf16>, memref<1x40xbf16>, memref<1x40xf32>
  tvela.attention_buffer %q, %kv, %kv, %out1 {target = "4x8", query_base = 0 : i64, scale = 0.125 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x40xbf16>, memref<1x40xbf16>, memref<1x40xbf16>, memref<1x40xf32>
  return
}

// CHECK-LABEL: {{(func.func|llvm.func)}} @two_heads
// CHECK-COUNT-6: gemmini.intr.chipyard_loop_ws"(
// CHECK-NOT: gemmini.attention
