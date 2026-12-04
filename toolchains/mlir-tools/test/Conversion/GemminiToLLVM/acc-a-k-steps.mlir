// RUN: %python %S/check-acc-a-k-steps.py %s npu-opt

// Native and explicit attention read accumulator-resident P in K steps.
func.func @native(%q: memref<40x128xbf16>, %k: memref<796x128xbf16>, %v: memref<796x128xbf16>, %out: memref<40x128xf32>) {
  tvela.attention_buffer %q, %k, %v, %out {target = "TARGET", query_base = 756 : i64, scale = 0.125 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<40x128xbf16>, memref<796x128xbf16>, memref<796x128xbf16>, memref<40x128xf32>
  return
}

// -----

func.func @explicit(%q: tensor<40x128xbf16>, %k: tensor<796x128xbf16>, %v: tensor<796x128xbf16>) -> tensor<40x128xf32> {
  %out = "tvela.scaled_dot_product_attention"(%q, %k, %v) {scale = 0.125 : f32, causal = false} : (tensor<40x128xbf16>, tensor<796x128xbf16>, tensor<796x128xbf16>) -> tensor<40x128xf32>
  return %out : tensor<40x128xf32>
}
