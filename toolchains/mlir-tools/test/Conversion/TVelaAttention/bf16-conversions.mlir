// RUN: npu-opt %s --split-input-file --pipeline-tvela-attention='enabled=false' | FileCheck %s --check-prefix=PRESERVE
// RUN: npu-opt %s --split-input-file --pipeline-tvela-attention='enabled=false bf16-intermediate-rounding=elide' | FileCheck %s --check-prefix=ELIDE

// Exact rewrites always apply; dropping a BF16 rounding between operations
// requires bf16-intermediate-rounding=elide.

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// truncf(extf(x)) == x.
// PRESERVE-LABEL: func.func @widen_then_round
// PRESERVE-NEXT: return %arg0
// ELIDE-LABEL: func.func @widen_then_round
// ELIDE-NEXT: return %arg0
func.func @widen_then_round(%x: tensor<1x4x8xbf16>) -> tensor<1x4x8xbf16> {
  %e = tensor.empty() : tensor<1x4x8xf32>
  %w = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x : tensor<1x4x8xbf16>) outs(%e : tensor<1x4x8xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %v = arith.extf %in : bf16 to f32
    linalg.yield %v : f32
  } -> tensor<1x4x8xf32>
  %e2 = tensor.empty() : tensor<1x4x8xbf16>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%w : tensor<1x4x8xf32>) outs(%e2 : tensor<1x4x8xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %v = arith.truncf %in : f32 to bf16
    linalg.yield %v : bf16
  } -> tensor<1x4x8xbf16>
  return %r : tensor<1x4x8xbf16>
}

// -----

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// extf(truncf(x)) drops a rounding: elide only.
// PRESERVE-LABEL: func.func @round_then_widen
// PRESERVE: arith.truncf
// PRESERVE: arith.extf
// ELIDE-LABEL: func.func @round_then_widen
// ELIDE: %[[N:.*]] = tvela.relu %arg0
// ELIDE-NEXT: return %[[N]]
func.func @round_then_widen(%x: tensor<1x4x8xf32>) -> tensor<1x4x8xf32> {
  %n = tvela.relu %x : tensor<1x4x8xf32> -> tensor<1x4x8xf32>
  %e = tensor.empty() : tensor<1x4x8xbf16>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%n : tensor<1x4x8xf32>) outs(%e : tensor<1x4x8xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %v = arith.truncf %in : f32 to bf16
    linalg.yield %v : bf16
  } -> tensor<1x4x8xbf16>
  %e2 = tensor.empty() : tensor<1x4x8xf32>
  %w = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%r : tensor<1x4x8xbf16>) outs(%e2 : tensor<1x4x8xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %v = arith.extf %in : bf16 to f32
    linalg.yield %v : f32
  } -> tensor<1x4x8xf32>
  return %w : tensor<1x4x8xf32>
}

// -----

#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// The extension moves through the head split and transpose; with elide the
// matmul moves out FP32 (full_C) and no conversion remains.
// PRESERVE-LABEL: func.func @projection_to_rope
// PRESERVE: tvela.matmul {{.*}} -> tensor<4x64xbf16>
// PRESERVE: arith.extf
// ELIDE-LABEL: func.func @projection_to_rope
// ELIDE: %[[M:.*]] = tvela.matmul {{.*}} -> tensor<4x64xf32>
// ELIDE-NOT: arith.extf
// ELIDE: tensor.expand_shape %[[M]]
// ELIDE: linalg.transpose
// ELIDE: tvela.rope
func.func @projection_to_rope(%x: tensor<4x128xbf16>, %w: tensor<128x64xbf16>, %c: tensor<1x1x4x32xf32>, %s: tensor<1x1x4x32xf32>) -> tensor<1x2x4x32xf32> {
  %m = tvela.matmul %x, %w {transpose_rhs = false} : tensor<4x128xbf16>, tensor<128x64xbf16> -> tensor<4x64xbf16>
  %h = tensor.expand_shape %m [[0, 1], [2, 3]] : tensor<4x64xbf16> into tensor<1x4x2x32xbf16>
  %e = tensor.empty() : tensor<1x2x4x32xbf16>
  %t = linalg.transpose ins(%h : tensor<1x4x2x32xbf16>) outs(%e : tensor<1x2x4x32xbf16>) permutation = [0, 2, 1, 3]
  %e2 = tensor.empty() : tensor<1x2x4x32xf32>
  %f = linalg.generic {indexing_maps = [#map4, #map4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%t : tensor<1x2x4x32xbf16>) outs(%e2 : tensor<1x2x4x32xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %v = arith.extf %in : bf16 to f32
    linalg.yield %v : f32
  } -> tensor<1x2x4x32xf32>
  %r = tvela.rope %f, %c, %s {interleaved = false} : tensor<1x2x4x32xf32>, tensor<1x1x4x32xf32>, tensor<1x1x4x32xf32> -> tensor<1x2x4x32xf32>
  return %r : tensor<1x2x4x32xf32>
}

// -----

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// A matmul reads the FP32 accelerator result its A operand was rounded from
// (exact: Gemmini rounds the A operand the same way).
// PRESERVE-LABEL: func.func @norm_to_projection
// PRESERVE: %[[N:.*]] = tvela.rms_norm
// PRESERVE: %[[C:.*]] = tensor.collapse_shape %[[N]]
// PRESERVE-NEXT: tvela.matmul %[[C]], %arg2 {{.*}} : tensor<4x128xf32>, tensor<128x64xbf16>
// PRESERVE-NOT: arith.truncf
func.func @norm_to_projection(%x: tensor<1x4x128xf32>, %w: tensor<128xf32>, %p: tensor<128x64xbf16>) -> tensor<4x64xbf16> {
  %n = tvela.rms_norm %x, %w {epsilon = 1.0e-06 : f32} : tensor<1x4x128xf32>, tensor<128xf32> -> tensor<1x4x128xf32>
  %e = tensor.empty() : tensor<1x4x128xbf16>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%n : tensor<1x4x128xf32>) outs(%e : tensor<1x4x128xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %v = arith.truncf %in : f32 to bf16
    linalg.yield %v : bf16
  } -> tensor<1x4x128xbf16>
  %c = tensor.collapse_shape %r [[0, 1], [2]] : tensor<1x4x128xbf16> into tensor<4x128xbf16>
  %m = tvela.matmul %c, %p {transpose_rhs = false} : tensor<4x128xbf16>, tensor<128x64xbf16> -> tensor<4x64xbf16>
  return %m : tensor<4x64xbf16>
}

// -----

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// Head outputs assembled into one tensor: each head gets its own truncation
// next to its producer, and the uninitialized destination is just BF16.
// PRESERVE-LABEL: func.func @assembled_heads
// PRESERVE-DAG: %[[H0:.*]] = linalg.generic {{.*}} ins(%arg0 : tensor<1x4x8xf32>)
// PRESERVE-DAG: %[[H1:.*]] = linalg.generic {{.*}} ins(%arg1 : tensor<1x4x8xf32>)
// PRESERVE-DAG: %[[E:.*]] = tensor.empty() : tensor<2x4x8xbf16>
// PRESERVE: %[[I0:.*]] = tensor.insert_slice %[[H0]] into %[[E]]
// PRESERVE: tensor.insert_slice %[[H1]] into %[[I0]]
// PRESERVE-NOT: tensor<2x4x8xf32>
func.func @assembled_heads(%a: tensor<1x4x8xf32>, %b: tensor<1x4x8xf32>) -> tensor<2x4x8xbf16> {
  %e = tensor.empty() : tensor<2x4x8xf32>
  %i0 = tensor.insert_slice %a into %e[0, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<1x4x8xf32> into tensor<2x4x8xf32>
  %i1 = tensor.insert_slice %b into %i0[1, 0, 0] [1, 4, 8] [1, 1, 1] : tensor<1x4x8xf32> into tensor<2x4x8xf32>
  %e2 = tensor.empty() : tensor<2x4x8xbf16>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%i1 : tensor<2x4x8xf32>) outs(%e2 : tensor<2x4x8xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %v = arith.truncf %in : f32 to bf16
    linalg.yield %v : bf16
  } -> tensor<2x4x8xbf16>
  return %r : tensor<2x4x8xbf16>
}

// -----

// A fused Q/K/V projection of a linear layer on a 3-D input: the BF16
// result is expanded to [1, 1, 128] before its column slices. The Q and K
// slices widen (for RoPE), V stays BF16 (for the KV cache): with elide the
// projection produces FP32, Q/K read it directly and V is the
// round-to-nearest-even of the FP32 columns (what the BF16 move-out did).
// The one-row slices become slices of the flat vector, so their buffers
// stay views.
// ELIDE-LABEL: func.func @fused_projection_3d
// ELIDE: %[[R:.*]] = tvela.matmul %arg0, %arg1 {transpose_rhs = true} : tensor<1x64xbf16>, tensor<128x64xbf16> -> tensor<1x128xf32>
// ELIDE: %[[E:.*]] = tensor.expand_shape %[[R]] {{.*}} into tensor<1x1x128xf32>
// ELIDE: tensor.extract_slice %{{.*}}[0] [64] [1] : tensor<128xf32> to tensor<64xf32>
// ELIDE: tensor.extract_slice %{{.*}}[64] [32] [1] : tensor<128xf32> to tensor<32xf32>
// ELIDE: tensor.extract_slice %{{.*}}[96] [32] [1] : tensor<128xf32> to tensor<32xf32>
// ELIDE: arith.truncf
// ELIDE-NOT: arith.extf
// ELIDE: return
func.func @fused_projection_3d(%x: tensor<1x64xbf16>, %w: tensor<128x64xbf16>) -> (tensor<1x1x64xf32>, tensor<1x1x32xf32>, tensor<1x1x32xbf16>) {
  %qkv = tvela.matmul %x, %w {transpose_rhs = true} : tensor<1x64xbf16>, tensor<128x64xbf16> -> tensor<1x128xbf16>
  %e = tensor.expand_shape %qkv [[0], [1, 2]] : tensor<1x128xbf16> into tensor<1x1x128xbf16>
  %q = tensor.extract_slice %e[0, 0, 0] [1, 1, 64] [1, 1, 1] : tensor<1x1x128xbf16> to tensor<1x1x64xbf16>
  %k = tensor.extract_slice %e[0, 0, 64] [1, 1, 32] [1, 1, 1] : tensor<1x1x128xbf16> to tensor<1x1x32xbf16>
  %v = tensor.extract_slice %e[0, 0, 96] [1, 1, 32] [1, 1, 1] : tensor<1x1x128xbf16> to tensor<1x1x32xbf16>
  %eq = tensor.empty() : tensor<1x1x64xf32>
  %qf = linalg.generic {indexing_maps = [affine_map<(a, b, c) -> (a, b, c)>, affine_map<(a, b, c) -> (a, b, c)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%q : tensor<1x1x64xbf16>) outs(%eq : tensor<1x1x64xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %r = arith.extf %in : bf16 to f32
    linalg.yield %r : f32
  } -> tensor<1x1x64xf32>
  %ek = tensor.empty() : tensor<1x1x32xf32>
  %kf = linalg.generic {indexing_maps = [affine_map<(a, b, c) -> (a, b, c)>, affine_map<(a, b, c) -> (a, b, c)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%k : tensor<1x1x32xbf16>) outs(%ek : tensor<1x1x32xf32>) {
  ^bb0(%in: bf16, %out: f32):
    %r = arith.extf %in : bf16 to f32
    linalg.yield %r : f32
  } -> tensor<1x1x32xf32>
  return %qf, %kf, %v : tensor<1x1x64xf32>, tensor<1x1x32xf32>, tensor<1x1x32xbf16>
}
