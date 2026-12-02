// RUN: npu-opt %s --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --buffer-results-to-out-params --convert-linalg-to-gemmini='target=1x16' -o %t.gemmini.mlir
// RUN: FileCheck %s --check-prefix=OPS < %t.gemmini.mlir
// RUN: npu-opt %t.gemmini.mlir --lower-gemmini='target=1x16 dim=16 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 vpu-bf16-store=true' | FileCheck %s --check-prefix=LOWER --implicit-check-not=tvela. --implicit-check-not=gemmini.vpu_silu --implicit-check-not=gemmini.vpu_rms_norm
// RUN: not npu-opt %t.gemmini.mlir --lower-gemmini='target=1x16 dim=16 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' 2>&1 | FileCheck %s --check-prefix=OLD

// A tensor-level VPU result may be BF16 when it stays in host memory. The
// result buffer keeps that type, so the VPU program writes BF16 directly and
// no CPU truncation loop is created.

// OPS-LABEL: func.func @silu_bf16
// OPS: gemmini.vpu_silu %{{.*}}, %{{.*}} : memref<3x131xf32>, memref<3x131xbf16>
// OPS-NOT: arith.truncf
// LOWER-LABEL: llvm.func @silu_bf16
// LOWER: llvm.mlir.constant(109 : i64)
// LOWER: llvm.mlir.constant(15514858 : i64)
// OLD: BF16 host output requires a target with vpu-bf16-store
func.func @silu_bf16(%x: tensor<3x131xf32>) -> tensor<3x131xbf16> {
  %y = tvela.silu %x : tensor<3x131xf32> -> tensor<3x131xbf16>
  return %y : tensor<3x131xbf16>
}

// OPS-LABEL: func.func @rms_norm_bf16
// OPS: gemmini.vpu_rms_norm %{{.*}}, %{{.*}}, %{{.*}} {epsilon = {{.*}}} : memref<2x200xf32>, memref<200xf32>, memref<2x200xbf16>
// LOWER-LABEL: llvm.func @rms_norm_bf16
// LOWER: llvm.mlir.constant(400 : i64)
// LOWER: llvm.mlir.constant(14192874 : i64)
func.func @rms_norm_bf16(%x: tensor<2x200xf32>, %w: tensor<200xf32>) -> tensor<2x200xbf16> {
  %y = tvela.rms_norm %x, %w {epsilon = 1.0e-5 : f32} : tensor<2x200xf32>, tensor<200xf32> -> tensor<2x200xbf16>
  return %y : tensor<2x200xbf16>
}
