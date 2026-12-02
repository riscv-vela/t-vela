// RUN: npu-opt %s --canonicalize --cse | FileCheck %s --check-prefix=EFFECT
// RUN: npu-opt %s --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=1x16' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=LOWER --implicit-check-not=tvela_attention_
// RUN: not npu-opt %s --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --convert-linalg-to-gemmini='target=4x8' 2>&1 | FileCheck %s --check-prefix=MISMATCH
// RUN: not npu-opt %s --convert-linalg-to-gemmini='target=1x16' 2>&1 | FileCheck %s --check-prefix=UNBUFFERIZED

module {
  func.func @attention(%q: tensor<3x32xbf16>, %k: tensor<17x32xbf16>, %v: tensor<17x32xbf16>) -> tensor<3x32xf32> {
    %unused = tvela.attention %q, %k, %v {target = "1x16", query_base = 14 : i64, scale = 0.1767767 : f32, profiler_flags = 15 : i64, trace_capacity = 144 : i64} : tensor<3x32xbf16>, tensor<17x32xbf16>, tensor<17x32xbf16> -> tensor<3x32xf32>
    %out = tvela.attention %q, %k, %v {target = "1x16", query_base = 14 : i64, scale = 0.1767767 : f32, profiler_flags = 15 : i64, trace_capacity = 144 : i64} : tensor<3x32xbf16>, tensor<17x32xbf16>, tensor<17x32xbf16> -> tensor<3x32xf32>
    return %out : tensor<3x32xf32>
  }
}
// EFFECT-LABEL: func.func @attention
// EFFECT-COUNT-2: tvela.attention
// LOWER-DAG: llvm.mlir.global external @__tvela_trace_0_engine3(dense<-1> : tensor<145xi64>) {{.*}} : !llvm.array<145 x i64>
// LOWER-DAG: llvm.mlir.global external @__tvela_trace_1_engine3(dense<-1> : tensor<145xi64>) {{.*}} : !llvm.array<145 x i64>
// LOWER-DAG: llvm.func @llvm.readcyclecounter() -> i64
// LOWER-LABEL: {{(func.func|llvm.func)}} @attention
// LOWER: gemmini.intr.chipyard_profile_counter"({{.*}}, %{{[^)]+}})
// LOWER: gemmini.intr.chipyard_profile_trace"({{.*}}, %{{[^)]+}})
// LOWER: gemmini.intr.chipyard_loop_ws"({{.*}})
// LOWER: gemmini.intr.chipyard_vpu_vector_mul_vf"({{.*}})
// LOWER: gemmini.intr.chipyard_vpu_fence"({{.*}})
// LOWER: llvm.call @printf
// LOWER-NOT: tvela.
// MISMATCH: attention target does not match
// UNBUFFERIZED: failed to legalize operation 'tvela.attention'
