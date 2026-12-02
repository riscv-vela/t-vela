// RUN: npu-opt %s --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=1x16' | FileCheck %s

func.func @second_head(%queries: tensor<2x3x8xbf16>, %keys: tensor<2x17x8xbf16>, %values: tensor<2x17x8xbf16>) -> tensor<3x8xf32> {
  %q = tensor.extract_slice %queries[1, 0, 0] [1, 3, 8] [1, 1, 1] : tensor<2x3x8xbf16> to tensor<3x8xbf16>
  %k = tensor.extract_slice %keys[1, 0, 0] [1, 17, 8] [1, 1, 1] : tensor<2x17x8xbf16> to tensor<17x8xbf16>
  %v = tensor.extract_slice %values[1, 0, 0] [1, 17, 8] [1, 1, 1] : tensor<2x17x8xbf16> to tensor<17x8xbf16>
  %out = tvela.attention %q, %k, %v {target = "1x16", query_base = 0 : i64, scale = 0.5 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : tensor<3x8xbf16>, tensor<17x8xbf16>, tensor<17x8xbf16> -> tensor<3x8xf32>
  return %out : tensor<3x8xf32>
}

// CHECK-LABEL: func.func @second_head
// CHECK: memref.subview
// CHECK: memref.subview
// CHECK: memref.subview
// CHECK: %[[Q:.*]] = memref.alloc() {{.*}} : memref<3x8xbf16>
// CHECK: memref.copy %{{.*}}, %[[Q]] : memref<3x8xbf16, strided<[8, 1], offset: 24>> to memref<3x8xbf16>
// CHECK: memref.copy {{.*}} to memref<17x8xbf16>
// CHECK: memref.copy {{.*}} to memref<17x8xbf16>
// CHECK: gemmini.attention %[[Q]], {{.*}}query_base = 0 : i64{{.*}}target = "1x16"
// CHECK-NOT: gemmini.intr.
// CHECK-NOT: call @tvela_attention
