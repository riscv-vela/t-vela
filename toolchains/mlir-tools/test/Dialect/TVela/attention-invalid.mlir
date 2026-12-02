// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @bad_dtype(%q: tensor<1x8xf32>, %k: tensor<8x8xbf16>, %v: tensor<8x8xbf16>) -> tensor<1x8xf32> {
  // expected-error@+1 {{requires BF16 q/k/v and FP32 output}}
  %out = tvela.attention %q, %k, %v {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : tensor<1x8xf32>, tensor<8x8xbf16>, tensor<8x8xbf16> -> tensor<1x8xf32>
  return %out : tensor<1x8xf32>
}
// -----
func.func @bad_causal_range(%q: tensor<2x8xbf16>, %k: tensor<8x8xbf16>, %v: tensor<8x8xbf16>) -> tensor<2x8xf32> {
  // expected-error@+1 {{requires 0 <= query_base and query_base + Q <= S}}
  %out = tvela.attention %q, %k, %v {target = "4x8", query_base = 7 : i64, scale = 0.5 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : tensor<2x8xbf16>, tensor<8x8xbf16>, tensor<8x8xbf16> -> tensor<2x8xf32>
  return %out : tensor<2x8xf32>
}
// -----
func.func @unbounded_trace(%q: tensor<1x8xbf16>, %k: tensor<8x8xbf16>, %v: tensor<8x8xbf16>) -> tensor<1x8xf32> {
  // expected-error@+1 {{requires positive trace_capacity when Gemmini trace is enabled}}
  %out = tvela.attention %q, %k, %v {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 3 : i64, trace_capacity = 0 : i64} : tensor<1x8xbf16>, tensor<8x8xbf16>, tensor<8x8xbf16> -> tensor<1x8xf32>
  return %out : tensor<1x8xf32>
}
// -----
func.func @bad_layout(%q: memref<1x8xbf16, strided<[8, 1], offset: 1>>, %kv: memref<8x8xbf16>, %out: memref<1x8xf32>) {
  // expected-error@+1 {{requires identity-layout buffers in default memory space}}
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x8xbf16, strided<[8, 1], offset: 1>>, memref<8x8xbf16>, memref<8x8xbf16>, memref<1x8xf32>
  return
}
// -----
func.func @bad_flags(%q: tensor<1x8xbf16>, %kv: tensor<8x8xbf16>) -> tensor<1x8xf32> {
  // expected-error@+1 {{requires profiler_flags to be in [0, 15]}}
  %out = tvela.attention %q, %kv, %kv {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 16 : i64, trace_capacity = 8 : i64} : tensor<1x8xbf16>, tensor<8x8xbf16>, tensor<8x8xbf16> -> tensor<1x8xf32>
  return %out : tensor<1x8xf32>
}
// -----
func.func @trace_guard_overflow(%q: tensor<1x8xbf16>, %kv: tensor<8x8xbf16>) -> tensor<1x8xf32> {
  // expected-error@+1 {{trace_capacity must leave room for the guard record}}
  %out = tvela.attention %q, %kv, %kv {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 3 : i64, trace_capacity = 9223372036854775807 : i64} : tensor<1x8xbf16>, tensor<8x8xbf16>, tensor<8x8xbf16> -> tensor<1x8xf32>
  return %out : tensor<1x8xf32>
}
