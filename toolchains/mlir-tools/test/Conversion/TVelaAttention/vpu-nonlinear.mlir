// RUN: npu-opt %s --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' --buffer-results-to-out-params --convert-linalg-to-gemmini='target=1x16' -o %t.gemmini.mlir
// RUN: FileCheck %s --check-prefix=OPS < %t.gemmini.mlir
// RUN: npu-opt %t.gemmini.mlir --lower-gemmini='target=1x16 dim=16 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=LOWER --implicit-check-not=tvela. --implicit-check-not=gemmini.vpu_
// RUN: npu-opt %t.gemmini.mlir --lower-gemmini='target=4x8 dim=8 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=LOWER --implicit-check-not=tvela. --implicit-check-not=gemmini.vpu_
// RUN: npu-opt %t.gemmini.mlir --lower-gemmini='target=1x16 vpu_vlen=64 vpu_spad_elements=16384 vpu_bank_elements=4096 vpu_dma_max_rows=32' | FileCheck %s --check-prefix=LOWER --implicit-check-not=tvela. --implicit-check-not=gemmini.vpu_
// RUN: not npu-opt %t.gemmini.mlir --lower-gemmini='target=1x16 vpu_bank_elements=0' 2>&1 | FileCheck %s --check-prefix=ZERO

// ZERO: requires configured external VPU memory

// Tensor/buffer registration, independent kernels and named instruction paths.
// Tail vectors, rank > 2, both RoPE layouts, cross-bank reductions and bounded
// streaming replay are checked without linking any C implementation.

// OPS-LABEL: func.func @relu
// OPS: gemmini.vpu_relu
// LOWER-LABEL: llvm.func @relu
// LOWER: gemmini.intr.chipyard_vpu_vector_max_vf
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @relu(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.relu %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @sigmoid
// OPS: gemmini.vpu_sigmoid
// LOWER-LABEL: llvm.func @sigmoid
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @sigmoid(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.sigmoid %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @tanh
// OPS: gemmini.vpu_tanh
// LOWER-LABEL: llvm.func @tanh
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @tanh(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.tanh %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @gelu
// OPS: gemmini.vpu_gelu
// LOWER-LABEL: llvm.func @gelu
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @gelu(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.gelu %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @silu
// OPS: gemmini.vpu_silu
// LOWER-LABEL: llvm.func @silu
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @silu(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.silu %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @neg
// OPS: gemmini.vpu_neg
// LOWER-LABEL: llvm.func @neg
// LOWER: gemmini.intr.chipyard_vpu_vector_mul_vf
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @neg(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.neg %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @copy
// OPS: gemmini.vpu_copy
// LOWER-LABEL: llvm.func @copy
// LOWER: gemmini.intr.chipyard_vpu_store
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @copy(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.copy %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @add
// OPS: gemmini.vpu_add
// LOWER-LABEL: llvm.func @add
// LOWER: gemmini.intr.chipyard_vpu_vector_add_vv
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @add(%x0: tensor<3x131xf32>, %x1: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.add %x0 , %x1 : tensor<3x131xf32>, tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @mul
// OPS: gemmini.vpu_mul
// LOWER-LABEL: llvm.func @mul
// LOWER: gemmini.intr.chipyard_vpu_vector_mul_vv
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @mul(%x0: tensor<3x131xf32>, %x1: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.mul %x0 , %x1 : tensor<3x131xf32>, tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @swiglu
// OPS: gemmini.vpu_swiglu
// LOWER-LABEL: llvm.func @swiglu
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @swiglu(%x0: tensor<3x131xf32>, %x1: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.swiglu %x0 , %x1 : tensor<3x131xf32>, tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @rms_norm
// OPS: gemmini.vpu_rms_norm
// LOWER-LABEL: llvm.func @rms_norm
// LOWER: gemmini.intr.chipyard_vpu_scalar_sqrt
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @rms_norm(%x0: tensor<3x131xf32>, %x1: tensor<131xf32>) -> tensor<3x131xf32> {
  %y = tvela.rms_norm %x0 , %x1 {epsilon = 1.0e-5 : f32} : tensor<3x131xf32>, tensor<131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @final_norm
// OPS: gemmini.vpu_final_norm
// LOWER-LABEL: llvm.func @final_norm
// LOWER: gemmini.intr.chipyard_vpu_scalar_sqrt
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @final_norm(%x0: tensor<3x131xf32>, %x1: tensor<131xf32>) -> tensor<3x131xf32> {
  %y = tvela.final_norm %x0 , %x1 {epsilon = 1.0e-5 : f32} : tensor<3x131xf32>, tensor<131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @batch_norm
// OPS: gemmini.vpu_batch_norm
// LOWER-LABEL: llvm.func @batch_norm
// LOWER: gemmini.intr.chipyard_vpu_scalar_sqrt
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @batch_norm(%x0: tensor<1x3x131xf32>, %x1: tensor<3xf32>, %x2: tensor<3xf32>, %x3: tensor<3xf32>, %x4: tensor<3xf32>) -> tensor<1x3x131xf32> {
  %y = tvela.batch_norm %x0 , %x1 , %x2 , %x3 , %x4 {epsilon = 1.0e-5 : f32} : tensor<1x3x131xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32> -> tensor<1x3x131xf32>
  return %y : tensor<1x3x131xf32>
}

// OPS-LABEL: func.func @rope
// OPS: gemmini.vpu_rope
// LOWER-LABEL: llvm.func @rope
// LOWER: gemmini.intr.chipyard_vpu_slide
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @rope(%x0: tensor<3x64xf32>, %x1: tensor<64xf32>, %x2: tensor<64xf32>) -> tensor<3x64xf32> {
  %y = tvela.rope %x0 , %x1 , %x2 {interleaved = true} : tensor<3x64xf32>, tensor<64xf32>, tensor<64xf32> -> tensor<3x64xf32>
  return %y : tensor<3x64xf32>
}

// OPS-LABEL: func.func @rope_neox
// OPS: gemmini.vpu_rope
// LOWER-LABEL: llvm.func @rope_neox
// LOWER: gemmini.intr.chipyard_vpu_slide
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @rope_neox(%x0: tensor<3x64xf32>, %x1: tensor<64xf32>, %x2: tensor<64xf32>) -> tensor<3x64xf32> {
  %y = tvela.rope %x0 , %x1 , %x2 {interleaved = false} : tensor<3x64xf32>, tensor<64xf32>, tensor<64xf32> -> tensor<3x64xf32>
  return %y : tensor<3x64xf32>
}

// OPS-LABEL: func.func @permute
// OPS: gemmini.vpu_permute
// LOWER-LABEL: llvm.func @permute
// LOWER: gemmini.intr.chipyard_vpu_gather
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @permute(%x0: tensor<3x64xf32>, %x1: tensor<64xi32>) -> tensor<3x64xf32> {
  %y = tvela.permute %x0 , %x1 : tensor<3x64xf32>, tensor<64xi32> -> tensor<3x64xf32>
  return %y : tensor<3x64xf32>
}

// OPS-LABEL: func.func @softmax
// OPS: gemmini.vpu_softmax
// LOWER-LABEL: llvm.func @softmax
// LOWER: gemmini.intr.chipyard_vpu_store
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @softmax(%x0: tensor<3x131xf32>) -> tensor<3x131xf32> {
  %y = tvela.softmax %x0 : tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// OPS-LABEL: func.func @softmax_cross_bank
// OPS: gemmini.vpu_softmax
// LOWER-LABEL: llvm.func @softmax_cross_bank
// LOWER: gemmini.intr.chipyard_vpu_store
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @softmax_cross_bank(%x0: tensor<2x20003xf32>) -> tensor<2x20003xf32> {
  %y = tvela.softmax %x0 : tensor<2x20003xf32> -> tensor<2x20003xf32>
  return %y : tensor<2x20003xf32>
}

// OPS-LABEL: func.func @softmax_full_capacity
// OPS: gemmini.vpu_softmax
// LOWER-LABEL: llvm.func @softmax_full_capacity
// LOWER: gemmini.intr.chipyard_vpu_store
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @softmax_full_capacity(%x0: tensor<1x49152xf32>) -> tensor<1x49152xf32> {
  %y = tvela.softmax %x0 : tensor<1x49152xf32> -> tensor<1x49152xf32>
  return %y : tensor<1x49152xf32>
}

// OPS-LABEL: func.func @softmax_streaming
// OPS: gemmini.vpu_softmax
// LOWER-LABEL: llvm.func @softmax_streaming
// LOWER: gemmini.intr.chipyard_vpu_store
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @softmax_streaming(%x0: tensor<2x100003xf32>) -> tensor<2x100003xf32> {
  %y = tvela.softmax %x0 : tensor<2x100003xf32> -> tensor<2x100003xf32>
  return %y : tensor<2x100003xf32>
}

// OPS-LABEL: func.func @rms_norm_full_capacity
// OPS: gemmini.vpu_rms_norm
// LOWER-LABEL: llvm.func @rms_norm_full_capacity
// LOWER: gemmini.intr.chipyard_vpu_scalar_sqrt
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @rms_norm_full_capacity(%x0: tensor<1x32768xf32>, %x1: tensor<32768xf32>) -> tensor<1x32768xf32> {
  %y = tvela.rms_norm %x0 , %x1 {epsilon = 1.0e-5 : f32} : tensor<1x32768xf32>, tensor<32768xf32> -> tensor<1x32768xf32>
  return %y : tensor<1x32768xf32>
}

// OPS-LABEL: func.func @rms_norm_hybrid
// OPS: gemmini.vpu_rms_norm
// LOWER-LABEL: llvm.func @rms_norm_hybrid
// LOWER: gemmini.intr.chipyard_vpu_scalar_sqrt
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @rms_norm_hybrid(%x0: tensor<1x40003xf32>, %x1: tensor<40003xf32>) -> tensor<1x40003xf32> {
  %y = tvela.rms_norm %x0 , %x1 {epsilon = 1.0e-5 : f32} : tensor<1x40003xf32>, tensor<40003xf32> -> tensor<1x40003xf32>
  return %y : tensor<1x40003xf32>
}

// The gate/up column slices of a fused projection feed SwiGLU in place (no
// dense copies): the row program runs once from the CPU, in a VPU hardware
// loop over the 3 rows (no CPU loop), with the host bases at row 0 (the up
// slice 524 bytes into it) and the row offsets advancing by the row strides
// in elements: GP12 (gate/up) += 262 (0x22 | 12 << 6 | 12 << 10 | 262 << 14
// = 4305698), GP13 (output) += 131 (2160482).
// OPS-LABEL: func.func @swiglu_slices
// OPS: %[[G:.*]] = memref.subview %arg0[0, 0] [3, 131] [1, 1]
// OPS: %[[U:.*]] = memref.subview %arg0[0, 131] [3, 131] [1, 1]
// OPS-NOT: copy
// OPS: gemmini.vpu_swiglu %[[G]], %[[U]], %{{.*}} {{.*}}: memref<3x131xf32, strided<[262, 1]>>, memref<3x131xf32, strided<[262, 1], offset: 131>>, memref<3x131xf32>
// LOWER-LABEL: llvm.func @swiglu_slices
// LOWER-NOT: llvm.cond_br
// LOWER: llvm.mlir.constant(524 : i64)
// LOWER-COUNT-3: gemmini.intr.chipyard_vpu_write_host
// LOWER: gemmini.intr.chipyard_vpu_loop_start
// LOWER: gemmini.intr.chipyard_vpu_vector_reciprocal
// LOWER: llvm.mlir.constant(4305698 : i64)
// LOWER: llvm.mlir.constant(2160482 : i64)
// LOWER: gemmini.intr.chipyard_vpu_loop_end
// LOWER-NOT: llvm.cond_br
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @swiglu_slices(%x0: tensor<3x262xf32>) -> tensor<3x131xf32> {
  %g = tensor.extract_slice %x0[0, 0] [3, 131] [1, 1] : tensor<3x262xf32> to tensor<3x131xf32>
  %u = tensor.extract_slice %x0[0, 131] [3, 131] [1, 1] : tensor<3x262xf32> to tensor<3x131xf32>
  %y = tvela.swiglu %g, %u : tensor<3x131xf32>, tensor<3x131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}

// One row (decode) is the flat program at the slice offsets: no row loop.
// OPS-LABEL: func.func @swiglu_row_slices
// OPS-NOT: copy
// OPS: gemmini.vpu_swiglu
// LOWER-LABEL: llvm.func @swiglu_row_slices
// LOWER: llvm.mlir.constant(32768 : i64)
// LOWER-NOT: llvm.cond_br
// LOWER-COUNT-3: gemmini.intr.chipyard_vpu_write_host
// LOWER-NOT: llvm.cond_br
// LOWER: gemmini.intr.chipyard_vpu_fence
func.func @swiglu_row_slices(%x0: tensor<1x16384xf32>) -> tensor<1x8192xf32> {
  %g = tensor.extract_slice %x0[0, 0] [1, 8192] [1, 1] : tensor<1x16384xf32> to tensor<1x8192xf32>
  %u = tensor.extract_slice %x0[0, 8192] [1, 8192] [1, 1] : tensor<1x16384xf32> to tensor<1x8192xf32>
  %y = tvela.swiglu %g, %u : tensor<1x8192xf32>, tensor<1x8192xf32> -> tensor<1x8192xf32>
  return %y : tensor<1x8192xf32>
}
