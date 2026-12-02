// RUN: %python %S/check-fa-paths.py %s npu-opt

// Causal attention, 32 queries over 32 keys, lowered by the native FA
// (tvela.attention_buffer) and by explicit stages (SDPA). Sections: 1x16
// native, 1x16 explicit, 4x8 native, 4x8 explicit (see check-fa-paths.py).
func.func @native(%q: memref<32x16xbf16>, %k: memref<32x16xbf16>, %v: memref<32x16xbf16>, %out: memref<32x16xf32>) {
  tvela.attention_buffer %q, %k, %v, %out {target = "1x16", query_base = 0 : i64, scale = 0.25 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<32x16xbf16>, memref<32x16xbf16>, memref<32x16xbf16>, memref<32x16xf32>
  return
}

// -----

func.func @explicit(%q: tensor<32x16xbf16>, %k: tensor<32x16xbf16>, %v: tensor<32x16xbf16>) -> tensor<32x16xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.25 : f32, causal = true} : (tensor<32x16xbf16>, tensor<32x16xbf16>, tensor<32x16xbf16>) -> tensor<32x16xf32>
  return %out : tensor<32x16xf32>
}

// -----

func.func @native(%q: memref<32x64xbf16>, %k: memref<32x64xbf16>, %v: memref<32x64xbf16>, %out: memref<32x64xf32>) {
  tvela.attention_buffer %q, %k, %v, %out {target = "4x8", query_base = 0 : i64, scale = 0.125 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<32x64xbf16>, memref<32x64xbf16>, memref<32x64xbf16>, memref<32x64xf32>
  return
}

// -----

func.func @explicit(%q: tensor<32x64xbf16>, %k: tensor<32x64xbf16>, %v: tensor<32x64xbf16>) -> tensor<32x64xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.125 : f32, causal = true} : (tensor<32x64xbf16>, tensor<32x64xbf16>, tensor<32x64xbf16>) -> tensor<32x64xf32>
  return %out : tensor<32x64xf32>
}
