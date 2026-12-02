// RUN: npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 host-formats-only=true' | FileCheck %s
// RUN: npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16' | FileCheck %s --check-prefix=LLVM
// RUN: npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 acc-mode-policy=resident-add' | FileCheck %s --check-prefix=RESIDENT
// RUN: sed 's/"4x8"/"1x16"/' %s | npu-opt --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16' | FileCheck %s --check-prefix=FIXED --implicit-check-not=config_acc_bank
// RUN: not npu-opt %s --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true event-ids=16 acc-mode-policy=add' 2>&1 | FileCheck %s --check-prefix=BAD

// ACC bank modes (lower-gemmini acc-mode-policy=region, the default): the
// shared 4x8 ACC mapping is one global register, so the planner sets it per
// execution region on the placed IR - plain where only dense matmuls
// exchange host data, the additive swizzle where the VPU, attention or a
// resident value uses the ACC (from the producer on) - and only where the
// required mode changes. A function starts unknown (the caller's or an
// earlier run's mode is not trusted) and records its exit mode; a call makes
// the mode unknown. gemmini.acc_bank_mode lowers to a fence, the setting on
// the four engines and a fence (Rocket's fence waits until every RoCC unit
// is idle: no ACC access is in flight across the switch).
// BAD: acc-mode-policy must be region, resident-add or none
// FIXED: gemmini.acc_mode_policy = "fixed"

// Dense -> Dense: one plain setting for both.
// CHECK-LABEL: func.func @dense_dense
// CHECK-SAME: attributes {gemmini.acc_mode_exit = 0 : i64, gemmini.acc_mode_transitions = 1 : i64}
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: return
// RESIDENT-LABEL: llvm.func @dense_dense
// RESIDENT-NOT: config_acc_bank
// RESIDENT: llvm.return
func.func @dense_dense(%x: memref<16x64xbf16>, %w1: memref<64x64xbf16>, %w2: memref<64x64xbf16>, %o1: memref<16x64xf32>, %o2: memref<16x64xf32>) {
  gemmini.matmul %x, %w1, %o1 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}

// Dense -> VPU -> Dense with host operands: plain, add, plain.
// CHECK-LABEL: func.func @dense_vpu_dense
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.vpu_silu
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// The setting: a fence, rs1 = mode (rs2 = 0) on engines 0-3, a fence.
// LLVM-LABEL: llvm.func @dense_vpu_dense
// LLVM: llvm.fence seq_cst
// LLVM: %[[Ea0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Za0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Ma0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Ma0]], %[[Za0]], %[[Ea0]])
// LLVM-NEXT: %[[Ea1:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: %[[Za1:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Ma1:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Ma1]], %[[Za1]], %[[Ea1]])
// LLVM-NEXT: %[[Ea2:.*]] = llvm.mlir.constant(2 : i64)
// LLVM-NEXT: %[[Za2:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Ma2:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Ma2]], %[[Za2]], %[[Ea2]])
// LLVM-NEXT: %[[Ea3:.*]] = llvm.mlir.constant(3 : i64)
// LLVM-NEXT: %[[Za3:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Ma3:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Ma3]], %[[Za3]], %[[Ea3]])
// LLVM-NEXT: llvm.fence seq_cst
// LLVM: "gemmini.intr.chipyard_loop_ws"
// LLVM: llvm.fence seq_cst
// LLVM: %[[Eb0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Zb0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mb0:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mb0]], %[[Zb0]], %[[Eb0]])
// LLVM-NEXT: %[[Eb1:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: %[[Zb1:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mb1:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mb1]], %[[Zb1]], %[[Eb1]])
// LLVM-NEXT: %[[Eb2:.*]] = llvm.mlir.constant(2 : i64)
// LLVM-NEXT: %[[Zb2:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mb2:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mb2]], %[[Zb2]], %[[Eb2]])
// LLVM-NEXT: %[[Eb3:.*]] = llvm.mlir.constant(3 : i64)
// LLVM-NEXT: %[[Zb3:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mb3:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mb3]], %[[Zb3]], %[[Eb3]])
// LLVM-NEXT: llvm.fence seq_cst
// LLVM: "gemmini.intr.chipyard_vpu_
// LLVM: llvm.fence seq_cst
// LLVM: %[[Ec0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Zc0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mc0:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mc0]], %[[Zc0]], %[[Ec0]])
// LLVM-NEXT: %[[Ec1:.*]] = llvm.mlir.constant(1 : i64)
// LLVM-NEXT: %[[Zc1:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mc1:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mc1]], %[[Zc1]], %[[Ec1]])
// LLVM-NEXT: %[[Ec2:.*]] = llvm.mlir.constant(2 : i64)
// LLVM-NEXT: %[[Zc2:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mc2:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mc2]], %[[Zc2]], %[[Ec2]])
// LLVM-NEXT: %[[Ec3:.*]] = llvm.mlir.constant(3 : i64)
// LLVM-NEXT: %[[Zc3:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: %[[Mc3:.*]] = llvm.mlir.constant(0 : i64)
// LLVM-NEXT: "gemmini.intr.chipyard_config_acc_bank"(%[[Mc3]], %[[Zc3]], %[[Ec3]])
// LLVM-NEXT: llvm.fence seq_cst
// LLVM: "gemmini.intr.chipyard_loop_ws"
// LLVM: llvm.return
func.func @dense_vpu_dense(%x: memref<16x64xbf16>, %w1: memref<64x64xbf16>, %w2: memref<64x64xbf16>, %a: memref<1x16x64xf32>, %o1: memref<16x64xf32>, %o2: memref<16x64xf32>, %s: memref<1x16x64xf32>) {
  gemmini.matmul %x, %w1, %o1 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  gemmini.vpu_silu %a, %s : memref<1x16x64xf32>, memref<1x16x64xf32>
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}

// Dense -> FA -> Dense: the whole attention runs in add (its own
// initialization sets nothing).
// CHECK-LABEL: func.func @dense_fa_dense
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.attention
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// LLVM-LABEL: llvm.func @dense_fa_dense
// LLVM-COUNT-12: "gemmini.intr.chipyard_config_acc_bank"
// LLVM-NOT: "gemmini.intr.chipyard_config_acc_bank"
// LLVM: llvm.return
func.func @dense_fa_dense(%x: memref<16x64xbf16>, %w1: memref<64x64xbf16>, %w2: memref<64x64xbf16>, %o1: memref<16x64xf32>, %o2: memref<16x64xf32>, %q: memref<16x16xbf16>, %k: memref<16x16xbf16>, %v: memref<16x16xbf16>, %out: memref<16x16xbf16>) {
  gemmini.matmul %x, %w1, %o1 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  gemmini.attention %q, %k, %v, %out {target = "4x8", query_base = 0 : i64, scale = 0.25 : f32, q_block_rows = 0 : i64, kv_block_rows = 0 : i64, profiler_flags = 0 : i64, trace_capacity = 0 : i64, profile_kv_prefix = 0 : i64} : memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16>
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}

// Standalone VPU programs: add, set once.
// CHECK-LABEL: func.func @standalone_vpu
// CHECK-SAME: gemmini.acc_mode_exit = 1 : i64
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.vpu_rms_norm
// CHECK-NEXT: gemmini.vpu_add
// RESIDENT-LABEL: llvm.func @standalone_vpu
// RESIDENT-NOT: config_acc_bank
// RESIDENT: llvm.return
func.func @standalone_vpu(%s: memref<2x200xf32>, %w: memref<200xf32>, %n: memref<2x200xf32>, %t: memref<2x200xf32>) {
  gemmini.vpu_rms_norm %s, %w, %n {epsilon = 1.0e-05 : f32} : memref<2x200xf32>, memref<200xf32>, memref<2x200xf32>
  gemmini.vpu_add %n, %s, %t : memref<2x200xf32>, memref<2x200xf32>, memref<2x200xf32>
  return
}

// A loop of dense matmuls: set before the loop, not per iteration.
// CHECK-LABEL: func.func @dense_loop
// CHECK: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: scf.for
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: {{^ +}}}
func.func @dense_loop(%x: memref<16x64xbf16>, %w: memref<64x64xbf16>, %o: memref<16x64xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    gemmini.matmul %x, %w, %o {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  }
  return
}

// A body needing both modes sets its first mode per iteration (the back edge
// arrives in add); after the loop (maybe no iteration) the mode is unknown.
// CHECK-LABEL: func.func @mixed_loop
// CHECK: scf.for
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.vpu_silu
// CHECK-NEXT: {{^ +}}}
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.vpu_silu
func.func @mixed_loop(%x: memref<16x64xbf16>, %w: memref<64x64xbf16>, %o: memref<16x64xf32>, %a: memref<1x16x64xf32>, %s: memref<1x16x64xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    gemmini.matmul %x, %w, %o {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
    gemmini.vpu_silu %a, %s : memref<1x16x64xf32>, memref<1x16x64xf32>
  }
  gemmini.vpu_silu %a, %s : memref<1x16x64xf32>, memref<1x16x64xf32>
  return
}

// Branch arms set their own modes; the join of add and plain is unknown.
// CHECK-LABEL: func.func @branch
// CHECK: scf.if
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 1 : i64}
// CHECK-NEXT: gemmini.vpu_silu
// CHECK-NEXT: } else {
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: {{^ +}}}
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
func.func @branch(%x: memref<16x64xbf16>, %w: memref<64x64xbf16>, %o: memref<16x64xf32>, %a: memref<1x16x64xf32>, %s: memref<1x16x64xf32>, %c: i1) {
  scf.if %c {
    gemmini.vpu_silu %a, %s : memref<1x16x64xf32>, memref<1x16x64xf32>
  } else {
    gemmini.matmul %x, %w, %o {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  }
  gemmini.matmul %x, %w, %o {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}

// A call leaves the mode unknown: set again after it.
// CHECK-LABEL: func.func @calls
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
// CHECK-NEXT: call @dense_dense
// CHECK-NEXT: gemmini.acc_bank_mode {mode = 0 : i64}
// CHECK-NEXT: gemmini.matmul
func.func @calls(%x: memref<16x64xbf16>, %w1: memref<64x64xbf16>, %w2: memref<64x64xbf16>, %o1: memref<16x64xf32>, %o2: memref<16x64xf32>) {
  gemmini.matmul %x, %w1, %o1 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  func.call @dense_dense(%x, %w1, %w2, %o1, %o2) : (memref<16x64xbf16>, memref<64x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>, memref<16x64xf32>) -> ()
  gemmini.matmul %x, %w2, %o2 {transpose_rhs = false} : memref<16x64xbf16>, memref<64x64xbf16>, memref<16x64xf32>
  return
}
