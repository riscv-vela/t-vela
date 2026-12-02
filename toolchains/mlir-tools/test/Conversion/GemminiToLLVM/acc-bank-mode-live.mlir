// RUN: npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 host-formats-only=true' | FileCheck %s
// RUN: npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 ' | FileCheck %s --check-prefix=LLVM

// acc-mode-policy=region on placed IR (acc-bank-mode.mlir: the policy).
// A dense matmul inside an ACC value's lifetime (placed IR) keeps add: the
// value is never read under the other mapping; plain after its last reader.
// CHECK-LABEL: func.func @live_across
// CHECK: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.matmul {{.*}}resident = true
// CHECK-NEXT: gemmini.matmul %arg4
// CHECK-NEXT: gemmini.vpu_rms_norm
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul %arg4
// LLVM-LABEL: llvm.func @live_across
// LLVM-COUNT-4: "gemmini.intr.chipyard_config_acc_bank"
// LLVM: "gemmini.intr.chipyard_loop_ws"
// LLVM-NOT: "gemmini.intr.chipyard_config_acc_bank"
// LLVM: "gemmini.intr.chipyard_loop_ws"
// LLVM-NOT: "gemmini.intr.chipyard_config_acc_bank"
// LLVM: "gemmini.intr.chipyard_vpu_
// LLVM-COUNT-4: "gemmini.intr.chipyard_config_acc_bank"
// LLVM: "gemmini.intr.chipyard_loop_ws"
// LLVM: llvm.return
func.func @live_across(%arg0: memref<1x64xbf16>, %arg1: memref<64x336xbf16>, %arg2: memref<336xf32>, %arg3: memref<1x336xf32>, %x: memref<16x64xbf16>, %w2: memref<64x64xbf16>, %o2: memref<16x64xf32>) {
  %alloca = memref.alloca() {address = 0 : i64, buffer_id = 0 : i64, managed, reduction_scratch = 2688 : i64} : memref<1x336xf32, 1>
  gemmini.matmul %arg0, %arg1, %alloca {buffer_address_2 = 0 : i64, buffer_id = 0 : i64, dual_consumers = false, memory = 1 : i64, produce_event = 0 : i64, reduction_scratch_2 = 2688 : i64, resident = true, resident_init = true, spad_parity = 0 : i64, transpose_rhs = false, wait_event = -1 : i64} : memref<1x64xbf16>, memref<64x336xbf16>, memref<1x336xf32, 1>
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  gemmini.vpu_rms_norm %alloca, %arg2, %arg3 {buffer_address_0 = 0 : i64, dual_consumers = false, epsilon = 9.99999974E-6 : f32, produce_event = -1 : i64, reduction_scratch_0 = 2688 : i64, resident = true, resident_init = false, spad_parity = 1 : i64, wait_event = 0 : i64} : memref<1x336xf32, 1>, memref<336xf32>, memref<1x336xf32>
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}
