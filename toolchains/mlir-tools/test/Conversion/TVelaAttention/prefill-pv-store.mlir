// RUN: npu-opt %s --lower-tvela-attention='fusion=true prefill-loops=true' --canonicalize --pipeline-tvela-attention='enabled=true bf16-intermediate-rounding=elide' --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops' --drop-equivalent-buffer-results --buffer-results-to-out-params --buffer-deallocation-pipeline --convert-linalg-to-gemmini='target=4x8 acc_t=f32 fp32-cpu=true expand-copies=true fa-pipelined=true' --canonicalize | FileCheck %s --check-prefix=OUTPARAM
// RUN: npu-opt %s --lower-tvela-attention='fusion=true prefill-loops=true' --canonicalize --pipeline-tvela-attention='enabled=true bf16-intermediate-rounding=elide' --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops' --drop-equivalent-buffer-results --buffer-results-to-out-params --buffer-deallocation-pipeline --convert-linalg-to-gemmini='target=4x8 acc_t=f32 fp32-cpu=true expand-copies=true fa-pipelined=true' --canonicalize --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu_vlen=128 vpu_spad_elements=65536 vpu_bank_elements=16384 vpu_state_entries=2048 vpu_loop_entries=512 vpu_loop_depth=4 vpu_dma_max_rows=128 vpu_external_memory=true event-ids=16 vpu-bf16-store=true acc-a-stride=true host-formats-only=true' | FileCheck %s
// RUN: npu-opt %s --lower-tvela-attention='fusion=true prefill-loops=true' --canonicalize --pipeline-tvela-attention='enabled=true bf16-intermediate-rounding=elide' --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops' --drop-equivalent-buffer-results --buffer-results-to-out-params --buffer-deallocation-pipeline --convert-linalg-to-gemmini='target=4x8 acc_t=f32 fp32-cpu=true expand-copies=true fa-pipelined=true forward-results=false' --canonicalize | FileCheck %s --check-prefix=COPY

// A BF16 prefill result (pd-scenario's output format): the FP32 attention
// writes the function's out-param directly (forward-results: no local
// allocation copied into it), and host format finalization folds the
// FP32->BF16 conversion into the move-out. With the PV store (the
// default), each unit's last PV stores its rows as BF16 through its
// LOOP_WS; no VPU normalization of O or VPU store follows.

// OUTPARAM-LABEL: func.func @prefill
// OUTPARAM-SAME: %[[OUT:arg3]]: memref<2x64x32xbf16>
// OUTPARAM-NOT: memref.copy
// OUTPARAM: memref.alloc() {{.*}} : memref<2x64x32xf32>
// OUTPARAM: gemmini.prefill_attention
// OUTPARAM: linalg.generic {{.*}} outs(%[[OUT]] : memref<2x64x32xbf16>)
// OUTPARAM-NOT: linalg.copy
// OUTPARAM: return

// COPY-LABEL: func.func @prefill
// COPY: %[[LOCAL:.*]] = memref.alloc() {{.*}} : memref<2x64x32xbf16>
// COPY: linalg.copy ins(%[[LOCAL]] : memref<2x64x32xbf16>) outs(%arg3

// CHECK-LABEL: func.func @prefill
// CHECK-SAME: %[[OUT:arg3]]: memref<2x64x32xbf16>
// CHECK-NOT: memref.alloc()
// CHECK-NOT: linalg.generic
// CHECK-NOT: gemmini.store
// The units are one block sequence g = 0..5 (head 0: query block 0 with
// block 0, query block 1 with blocks 1-2; head 1 likewise): block g uses
// score slot g % 2 (ACC 0 / 32768) and QK event 0 / 3. Block 0: its
// softmax, the lookahead QK of block 1 (the next unit's QK_0; no PV before
// it), P /= l producing R, and the PV storing the unit's rows (its event
// for block 2's QK).
// CHECK: gemmini.matmul {{.*}}{buffer_address_2 = 0 : i64, {{.*}}produce_event = 0 : i64
// CHECK: %[[O0:.*]] = memref.subview %[[OUT]][%{{.*}}, 0, 0] [1, 32, 32]
// CHECK: gemmini.vpu_online_softmax {{.*}}{buffer_address_0 = 0 : i64, {{.*}}initial_state_default = true, {{.*}}produce_event = -1 : i64
// CHECK: gemmini.matmul {{.*}}{buffer_address_2 = 32768 : i64, {{.*}}produce_event = 3 : i64, {{.*}}wait_event = -1 : i64}
// CHECK-NEXT: gemmini.vpu_rescale {{.*}}divide = true, {{.*}}produce_event = 1 : i64
// CHECK: gemmini.matmul {{.*}} store %[[O0]] {{.*}}produce_event = 2 : i64, {{.*}}wait_event = 1 : i64} {{.*}} store memref<32x32xbf16
// Query block 1: the QK of block 2 (slot 0) waits for PV_0; PV_1 has two
// consumers (rescale, the lookahead).
// CHECK: %[[O1:.*]] = memref.subview %[[OUT]][%{{.*}}, 32, 0] [1, 32, 32]
// CHECK: gemmini.matmul {{.*}}{buffer_address_2 = 0 : i64, {{.*}}produce_event = 0 : i64, {{.*}}wait_event = 2 : i64}
// CHECK-NEXT: gemmini.vpu_online_softmax {{.*}}{buffer_address_0 = 32768 : i64, {{.*}}wait_event = 3 : i64}
// CHECK: gemmini.matmul {{.*}}{buffer_address_0 = 32768 : i64, {{.*}}dual_consumers = true, {{.*}}produce_event = 2 : i64
// CHECK: gemmini.vpu_online_softmax {{.*}}{buffer_address_0 = 0 : i64, {{.*}}initial_state_default = false,
// After the last softmax: head 1's first QK (block 3, slot 1) waits for
// PV_1, then R' (O *= alpha, O /= l), P /= l, and the storing PV.
// CHECK: gemmini.matmul {{.*}}{buffer_address_2 = 32768 : i64, {{.*}}produce_event = 3 : i64, {{.*}}wait_event = 2 : i64}
// CHECK-NEXT: gemmini.vpu_rescale {{.*}}divide = false, {{.*}}wait_event = 2 : i64}
// CHECK-NEXT: gemmini.vpu_rescale {{.*}}divide = true, {{.*}}produce_event = -1 : i64
// CHECK-NEXT: gemmini.vpu_rescale {{.*}}divide = true, {{.*}}produce_event = 1 : i64
// CHECK: gemmini.matmul {{.*}} store %[[O1]] {{.*}}wait_event = 1 : i64} {{.*}} store memref<32x32xbf16
// The last storing PV has no QK waiting for it: no event.
// CHECK: gemmini.matmul {{.*}} store %{{.*}} {{.*}}produce_event = -1 : i64, {{.*}}wait_event = 1 : i64}
// CHECK-NOT: gemmini.store
// CHECK: llvm.fence
// CHECK-NEXT: return
func.func @prefill(%q: tensor<2x64x32xbf16>, %k: tensor<1x64x32xbf16>, %v: tensor<1x64x32xbf16>) -> tensor<2x64x32xbf16> {
  %o = tvela.prefill_attention %q, %k, %v {causal = true, kv_block = 32 : i64, q_block = 32 : i64, query_offset = 0 : i64, scale = 0.125 : f32} : tensor<2x64x32xbf16>, tensor<1x64x32xbf16>, tensor<1x64x32xbf16> -> tensor<2x64x32xbf16>
  return %o : tensor<2x64x32xbf16>
}
