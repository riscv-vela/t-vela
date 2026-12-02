// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 vpu_vlen=128 vpu_spad_elements=65536 vpu_bank_elements=16384 vpu_loop_entries=256 vpu_loop_depth=4 vpu_dma_max_rows=128 vpu_external_memory=true' | FileCheck %s

// Host row views (gate/up column slices of a fused projection) longer than
// two batches of 64 VLEN rows (8192 elements). Words: C_LOOP_START
// 0x2f | counter << 6 | iterations << 10, S_ADDI_INT
// 0x22 | rd << 6 | rs1 << 10 | imm << 14.

// Six batches per row: the rows run in a hardware loop (counter 14, 2 rows:
// 2991) and the uniform batches 0-4, each prefetching its uniform successor,
// in an inner loop (counter 11, 5 iterations: 5871) with one formula body
// (buffer bases GP6/GP7 swapped per batch), before the last batch 5. Loads
// and stores take their row offsets from GP14/GP15, set from the row
// offsets GP12/GP13 and advanced by each batch (GP14 += 8192: 134232994,
// GP15 += 8192: 134234082); the input row offset advances by the
// 98304-element row stride (1610625826).
// CHECK-LABEL: llvm.func @add_long_rows
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.mlir.constant(2991 : i64)
// CHECK: llvm.mlir.constant(134232994 : i64)
// CHECK: llvm.mlir.constant(5871 : i64)
// CHECK: chipyard_vpu_vector_add_vv
// CHECK: llvm.mlir.constant(134234082 : i64)
// CHECK: chipyard_vpu_loop_end
// CHECK: chipyard_vpu_vector_add_vv
// CHECK-NOT: chipyard_vpu_vector_add_vv
// CHECK: llvm.mlir.constant(1610625826 : i64)
// CHECK: chipyard_vpu_loop_end
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
func.func @add_long_rows(%gu: memref<2x98304xf32>, %y: memref<2x49152xf32>) {
  %g = memref.subview %gu[0, 0] [2, 49152] [1, 1] : memref<2x98304xf32> to memref<2x49152xf32, strided<[98304, 1]>>
  %u = memref.subview %gu[0, 49152] [2, 49152] [1, 1] : memref<2x98304xf32> to memref<2x49152xf32, strided<[98304, 1], offset: 49152>>
  gemmini.vpu_add %g, %u, %y : memref<2x49152xf32, strided<[98304, 1]>>, memref<2x49152xf32, strided<[98304, 1], offset: 49152>>, memref<2x49152xf32>
  return
}

// -----

// Three SwiGLU batches: the hardware row loop (2991), the first two
// batches in the batch loop (counter 11, 2 iterations: 2799, one formula
// body: one exp), then the last batch (the second exp).
// CHECK-LABEL: llvm.func @swiglu_three_batches
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.mlir.constant(2991 : i64)
// CHECK: llvm.mlir.constant(2799 : i64)
// CHECK: chipyard_vpu_vector_exp
// CHECK: chipyard_vpu_vector_exp
// CHECK-NOT: chipyard_vpu_vector_exp
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
func.func @swiglu_three_batches(%gu: memref<2x49152xf32>, %y: memref<2x24576xf32>) {
  %g = memref.subview %gu[0, 0] [2, 24576] [1, 1] : memref<2x49152xf32> to memref<2x24576xf32, strided<[49152, 1]>>
  %u = memref.subview %gu[0, 24576] [2, 24576] [1, 1] : memref<2x49152xf32> to memref<2x24576xf32, strided<[49152, 1], offset: 24576>>
  gemmini.vpu_swiglu %g, %u, %y : memref<2x24576xf32, strided<[49152, 1]>>, memref<2x24576xf32, strided<[49152, 1], offset: 24576>>, memref<2x24576xf32>
  return
}

// -----

// Six SwiGLU batches: the same two formula bodies as three batches, only
// the batch loop count grows (counter 11, 5 iterations: 5871); the rows stay
// in the hardware row loop (2991), no CPU row loop.
// CHECK-LABEL: llvm.func @swiglu_long_rows
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.mlir.constant(2991 : i64)
// CHECK: llvm.mlir.constant(5871 : i64)
// CHECK: chipyard_vpu_vector_exp
// CHECK: chipyard_vpu_vector_exp
// CHECK-NOT: chipyard_vpu_vector_exp
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
func.func @swiglu_long_rows(%gu: memref<2x98304xf32>, %y: memref<2x49152xf32>) {
  %g = memref.subview %gu[0, 0] [2, 49152] [1, 1] : memref<2x98304xf32> to memref<2x49152xf32, strided<[98304, 1]>>
  %u = memref.subview %gu[0, 49152] [2, 49152] [1, 1] : memref<2x98304xf32> to memref<2x49152xf32, strided<[98304, 1], offset: 49152>>
  gemmini.vpu_swiglu %g, %u, %y : memref<2x49152xf32, strided<[98304, 1]>>, memref<2x49152xf32, strided<[98304, 1], offset: 49152>>, memref<2x49152xf32>
  return
}
