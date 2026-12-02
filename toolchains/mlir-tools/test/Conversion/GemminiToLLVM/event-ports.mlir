// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 event-ids=16 host-formats-only=true' | FileCheck %s
// RUN: npu-opt %s --split-input-file --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 event-ids=16 host-formats-only=true' | FileCheck %s --check-prefix=SLOTS

// Gemmini and the VPU admit commands to the EventTracker independently. A
// registration ID is reused only by a producer whose consumers wait at the
// ports that consumed its previous registration: a waiter at another port
// could reach the tracker before the previous consumer, find the previous
// registration sealed and complete, and start before its own producer. The
// Gemmini port is the Gemmini on 1x16 (oldest waiting loop first) and the
// group slot of the job's first LOOP_WS on 4x8 (its SPAD parity).

// The ReLU reusing ID 0 for a matmul consumer (the VPU consumed ID 0 before)
// takes a fresh ID instead.
// CHECK-LABEL: func.func @other_port
// CHECK: gemmini.matmul {{.*}}produce_event = 0
// CHECK: gemmini.vpu_relu {{.*}}produce_event = -1{{.*}}wait_event = 0
// CHECK: gemmini.vpu_relu {{.*}}produce_event = 1{{.*}}wait_event = -1
// CHECK: gemmini.matmul {{.*}}produce_event = -1{{.*}}wait_event = 1
func.func @other_port(%a: memref<16x16xbf16>, %b: memref<16x16xbf16>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<16x16xf32, 1>
  %c1 = memref.alloca() {buffer_id = 1 : i64} : memref<16x16xf32, 1>
  %c2 = memref.alloca() {buffer_id = 2 : i64} : memref<16x16xf32, 1>
  %c3 = memref.alloca() {buffer_id = 3 : i64} : memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c0, %c1 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c2, %c3 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c2 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  return
}

// -----

// A producer whose consumer waits at the same port reuses the ID: the
// second matmul (writing the rows %c0 had, after the first ReLU read them on
// ID 1) registers ID 0 again for the second ReLU.
// CHECK-LABEL: func.func @same_port
// CHECK: gemmini.matmul {{.*}}produce_event = 0{{.*}}wait_event = -1
// CHECK: gemmini.vpu_relu {{.*}}produce_event = 1{{.*}}wait_event = 0
// CHECK: gemmini.matmul {{.*}}produce_event = 0{{.*}}wait_event = 1
// CHECK: gemmini.vpu_relu {{.*}}produce_event = -1{{.*}}wait_event = 0
func.func @same_port(%a: memref<16x16xbf16>, %b: memref<16x16xbf16>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<16x16xf32, 1>
  %c1 = memref.alloca() {buffer_id = 1 : i64} : memref<16x16xf32, 1>
  %c2 = memref.alloca() {buffer_id = 2 : i64} : memref<16x16xf32, 1>
  %c3 = memref.alloca() {buffer_id = 3 : i64} : memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c0, %c1 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c2 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c2, %c3 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  return
}

// -----

// A host move-out ends with fences that consume every registration: after
// it any port may take ID 0 again.
// CHECK-LABEL: func.func @after_fence
// CHECK: gemmini.matmul {{.*}}produce_event = 0
// CHECK: gemmini.vpu_relu {{.*}}wait_event = 0
// CHECK: gemmini.vpu_relu {{.*}}produce_event = 0{{.*}}wait_event = -1
// CHECK: gemmini.matmul {{.*}}produce_event = -1{{.*}}wait_event = 0
func.func @after_fence(%a: memref<16x16xbf16>, %b: memref<16x16xbf16>, %h: memref<16x16xf32>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<16x16xf32, 1>
  %c2 = memref.alloca() {buffer_id = 2 : i64} : memref<16x16xf32, 1>
  %c3 = memref.alloca() {buffer_id = 3 : i64} : memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c0, %h : memref<16x16xf32, 1>, memref<16x16xf32>
  gemmini.vpu_relu %c2, %c3 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c2 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  return
}

// -----

// Two VPU reads each followed by a matmul overwriting the rows (the first
// matmul's rows are reused by the second ReLU's output, ID 1). The first
// matmul's job takes SPAD parity 0, the second parity 1: one Gemmini port on
// 1x16 (the second ReLU reuses ID 0 for the second matmul), two group slots
// on 4x8 (a fresh ID 2).
// CHECK-LABEL: func.func @group_slots
// CHECK: gemmini.vpu_relu {{.*}}produce_event = 0{{.*}}wait_event = -1
// CHECK: gemmini.matmul {{.*}}produce_event = 1{{.*}}wait_event = 0
// CHECK: gemmini.vpu_relu {{.*}}produce_event = 0{{.*}}wait_event = 1
// CHECK: gemmini.matmul {{.*}}produce_event = -1{{.*}}wait_event = 0
// SLOTS-LABEL: func.func @group_slots
// SLOTS: gemmini.vpu_relu {{.*}}produce_event = 0{{.*}}wait_event = -1
// SLOTS: gemmini.matmul {{.*}}produce_event = 1{{.*}}spad_parity = 0{{.*}}wait_event = 0
// SLOTS: gemmini.vpu_relu {{.*}}produce_event = 2{{.*}}wait_event = 1
// SLOTS: gemmini.matmul {{.*}}produce_event = -1{{.*}}spad_parity = 1{{.*}}wait_event = 2
func.func @group_slots(%a: memref<16x16xbf16>, %b: memref<16x16xbf16>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<16x16xf32, 1>
  %c1 = memref.alloca() {buffer_id = 1 : i64} : memref<16x16xf32, 1>
  %c2 = memref.alloca() {buffer_id = 2 : i64} : memref<16x16xf32, 1>
  %c3 = memref.alloca() {buffer_id = 3 : i64} : memref<16x16xf32, 1>
  gemmini.vpu_relu %c0, %c1 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  gemmini.vpu_relu %c2, %c3 : memref<16x16xf32, 1>, memref<16x16xf32, 1>
  gemmini.matmul %a, %b, %c2 {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xf32, 1>
  return
}
