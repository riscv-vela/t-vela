// RUN: npu-opt %s --split-input-file --convert-linalg-to-gemmini='target=1x16' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --verify-diagnostics

// Capacity must cover the compiler's static conservative bound; the original
// profiler hardware has no buffer-limit register. The bound here is 96.
func.func @insufficient_trace(%q: memref<1x16xbf16>, %kv: memref<128x16xbf16>, %out: memref<1x16xf32>) {
  // expected-error@+2 {{trace_capacity is insufficient for the native FA block schedule}}
  // expected-error@+1 {{failed to legalize operation 'gemmini.attention'}}
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 127 : i64, scale = 0.25 : f32, profiler_flags = 3 : i64, trace_capacity = 95 : i64} : memref<1x16xbf16>, memref<128x16xbf16>, memref<128x16xbf16>, memref<1x16xf32>
  return
}
// -----
// KV blocking now supports large sequences. Reject a depth whose one padded
// output row alone cannot fit an ACC half, even with minimum Q/KV blocks.
func.func @oversized_output(%q: memref<1x4096xbf16>, %kv: memref<4096x4096xbf16>, %out: memref<1x4096xf32>) {
  // expected-error@+2 {{native FA planner: reference FlashAttention planner rejected configuration (status 7)}}
  // expected-error@+1 {{failed to legalize operation 'gemmini.attention'}}
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 4095 : i64, scale = 0.25 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x4096xbf16>, memref<4096x4096xbf16>, memref<4096x4096xbf16>, memref<1x4096xf32>
  return
}
