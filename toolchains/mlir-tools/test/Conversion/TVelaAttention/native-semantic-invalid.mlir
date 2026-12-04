// RUN: %python %S/check-native-fa-errors.py %s npu-opt

// Generate a valid block schedule, then independently corrupt semantic facts
// that the common Gemmini lowering must verify before instruction emission.
func.func @native_validation(%q: memref<32x16xbf16>, %kv: memref<64x16xbf16>, %out: memref<32x16xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 16 : i64, scale = 0.25 : f32, profiler_flags = 3 : i64, trace_capacity = 96 : i64} : memref<32x16xbf16>, memref<64x16xbf16>, memref<64x16xbf16>, memref<32x16xf32>
  return
}
