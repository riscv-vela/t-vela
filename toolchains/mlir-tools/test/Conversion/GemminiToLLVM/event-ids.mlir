// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 event-ids=16' | FileCheck %s
// RUN: not npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' 2>&1 | FileCheck %s --check-prefix=EIGHT
// RUN: not npu-opt %s --lower-gemmini='target=1x16 event-ids=12' 2>&1 | FileCheck %s --check-prefix=OPTION

// Gemmini's EventTracker has IDs 0..15. Each ID keeps its low three bits at
// the original position and puts bit 3 in a separate, previously unused bit
// (Gemmini LOOP_WS: produce 40, wait 41; VPU: wait 42, produce 43), so no ID
// overlaps a valid or seal flag. The default event-ids=8 matches bitstreams
// with three ID bits and rejects IDs 8..15.

// OPTION: event-ids must be 8 or 16

// VPU words: wait 7 = [34:32] 7 + valid 35; produce 8 = bit 43 + valid 40 +
// seal 41; ID 15 sets both low and high bits.
// CHECK-LABEL: llvm.func @vpu_event_words
// CHECK: %[[W78:.*]] = llvm.mlir.constant(12159052466282 : i64)
// CHECK: gemmini.intr.chipyard_vpu_store"(%[[W78]],
// CHECK: %[[W15:.*]] = llvm.mlir.constant(17519171651690 : i64)
// CHECK: gemmini.intr.chipyard_vpu_store"(%[[W15]],
// EIGHT: error: 'gemmini.vpu_store' op event IDs must be -1 (disabled) or 0 through 7
func.func @vpu_event_words() {
  gemmini.vpu_store {vector = 1 : i64, offset = 2 : i64, host = 3 : i64, wait_event = 7 : i64, produce_event = 8 : i64}
  gemmini.vpu_store {vector = 1 : i64, offset = 2 : i64, host = 3 : i64, wait_event = 15 : i64, produce_event = 15 : i64}
  return
}

// -----

// Sixteen ACC results stay live until their VPU consumers, so placement
// assigns registration events 0..15 in order. LOOP_WS produce 7/8/15 and the
// first VPU command waiting on 7/8/15 carry the split ID fields.
// CHECK-LABEL: llvm.func @sixteen_live_events
// CHECK: llvm.mlir.constant(281479271678200 : i64)
// CHECK-NEXT: llvm.mlir.constant(0 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_loop_ws"(
// CHECK: llvm.mlir.constant(282574488338624 : i64)
// CHECK-NEXT: llvm.mlir.constant(0 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_loop_ws"(
// CHECK: llvm.mlir.constant(282578783305976 : i64)
// CHECK-NEXT: llvm.mlir.constant(0 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_loop_ws"(
// CHECK: %[[V7:.*]] = llvm.mlir.constant(64424509495 : i64)
// CHECK: gemmini.intr.chipyard_vpu_set_vector_stride"(%[[V7]],
// CHECK: %[[V8:.*]] = llvm.mlir.constant(4432406249527 : i64)
// CHECK: gemmini.intr.chipyard_vpu_set_vector_stride"(%[[V8]],
// CHECK: %[[V15:.*]] = llvm.mlir.constant(4462471020599 : i64)
// CHECK: gemmini.intr.chipyard_vpu_set_vector_stride"(%[[V15]],
// EIGHT: error: 'gemmini.matmul' op resident program exceeds 8 live registration events
func.func @sixteen_live_events(%a: memref<16x16xbf16>, %b: memref<16x16xbf16>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<16x16xf32, 1>
  %c1 = memref.alloca() {buffer_id = 1 : i64} : memref<16x16xf32, 1>
  %c2 = memref.alloca() {buffer_id = 2 : i64} : memref<16x16xf32, 1>
  %c3 = memref.alloca() {buffer_id = 3 : i64} : memref<16x16xf32, 1>
  %c4 = memref.alloca() {buffer_id = 4 : i64} : memref<16x16xf32, 1>
  %c5 = memref.alloca() {buffer_id = 5 : i64} : memref<16x16xf32, 1>
  %c6 = memref.alloca() {buffer_id = 6 : i64} : memref<16x16xf32, 1>
  %c7 = memref.alloca() {buffer_id = 7 : i64} : memref<16x16xf32, 1>
  %c8 = memref.alloca() {buffer_id = 8 : i64} : memref<16x16xf32, 1>
  %c9 = memref.alloca() {buffer_id = 9 : i64} : memref<16x16xf32, 1>
  %c10 = memref.alloca() {buffer_id = 10 : i64} : memref<16x16xf32, 1>
  %c11 = memref.alloca() {buffer_id = 11 : i64} : memref<16x16xf32, 1>
  %c12 = memref.alloca() {buffer_id = 12 : i64} : memref<16x16xf32, 1>
  %c13 = memref.alloca() {buffer_id = 13 : i64} : memref<16x16xf32, 1>
  %c14 = memref.alloca() {buffer_id = 14 : i64} : memref<16x16xf32, 1>
  %c15 = memref.alloca() {buffer_id = 15 : i64} : memref<16x16xf32, 1>
  %d0 = memref.alloca() {buffer_id = 16 : i64} : memref<16x16xf32, 1>
  %d1 = memref.alloca() {buffer_id = 17 : i64} : memref<16x16xf32, 1>
  %d2 = memref.alloca() {buffer_id = 18 : i64} : memref<16x16xf32, 1>
  %d3 = memref.alloca() {buffer_id = 19 : i64} : memref<16x16xf32, 1>
  %d4 = memref.alloca() {buffer_id = 20 : i64} : memref<16x16xf32, 1>
  %d5 = memref.alloca() {buffer_id = 21 : i64} : memref<16x16xf32, 1>
  %d6 = memref.alloca() {buffer_id = 22 : i64} : memref<16x16xf32, 1>
  %d7 = memref.alloca() {buffer_id = 23 : i64} : memref<16x16xf32, 1>
  %d8 = memref.alloca() {buffer_id = 24 : i64} : memref<16x16xf32, 1>
  %d9 = memref.alloca() {buffer_id = 25 : i64} : memref<16x16xf32, 1>
  %d10 = memref.alloca() {buffer_id = 26 : i64} : memref<16x16xf32, 1>
  %d11 = memref.alloca() {buffer_id = 27 : i64} : memref<16x16xf32, 1>
  %d12 = memref.alloca() {buffer_id = 28 : i64} : memref<16x16xf32, 1>
  %d13 = memref.alloca() {buffer_id = 29 : i64} : memref<16x16xf32, 1>
  %d14 = memref.alloca() {buffer_id = 30 : i64} : memref<16x16xf32, 1>
  %d15 = memref.alloca() {buffer_id = 31 : i64} : memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c1 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c2 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c3 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c4 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c5 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c6 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c7 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c8 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c9 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c10 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c11 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c12 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c13 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c14 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c15 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c0, %d0 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c1, %d1 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c2, %d2 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c3, %d3 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c4, %d4 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c5, %d5 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c6, %d6 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c7, %d7 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c8, %d8 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c9, %d9 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c10, %d10 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c11, %d11 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c12, %d12 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c13, %d13 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c14, %d14 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c15, %d15 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  return
}
