// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16' | FileCheck %s --implicit-check-not=gemmini.intr. --implicit-check-not=llvm.riscv.
// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16 fa-pipelined=false' | FileCheck %s --check-prefix=OPTION
// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16 fa-pipelined=false' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s --check-prefix=NONPIPE --implicit-check-not=gemmini.intr.chipyard_vpu_fence

// The original wave order issues two QKs ahead, then overlaps subsequent QK
// jobs with softmax/rescale. ACC parity follows KV blocks; SPAD parity follows
// every matrix job step. Q and KV tails are matrix blocks, not scalar queries.
func.func @native_blocks(%q: memref<32x16xbf16>, %kv: memref<64x16xbf16>, %out: memref<32x16xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 16 : i64, scale = 0.25 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<32x16xbf16>, memref<64x16xbf16>, memref<64x16xbf16>, memref<32x16xf32>
  return
}

// CHECK-LABEL: func.func @native_blocks
// CHECK: gemmini.attention {{.*}}kv_block_rows = 16 : i64{{.*}}q_block_rows = 16 : i64
// CHECK-NOT: gemmini.tile_matmul
// CHECK-NOT: gemmini.profile_

// OPTION: gemmini.attention {{.*}}pipelined = false

// QK/PV are distinguished by LOOP_WS rs2=2/0. No QK lookahead or fence may
// intervene between a QK and its VPU softmax. Later QKs have no PV event wait,
// and PV0 produces a single registration receipt consumed by rescale1.
// NONPIPE-LABEL: {{(func.func|llvm.func)}} @native_blocks
// NONPIPE-DAG: %[[QK:.*]] = llvm.mlir.constant(2 : i64) : i64
// NONPIPE-DAG: %[[PV:.*]] = llvm.mlir.constant(0 : i64) : i64
// NONPIPE-DAG: %[[NOLOOK:.*]] = llvm.mlir.constant(281474976710848 : i64) : i64
// NONPIPE-DAG: %[[NODUAL:.*]] = llvm.mlir.constant(281994667753672 : i64) : i64
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"(%[[NODUAL]], %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"(%[[NOLOOK]], %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"(%[[NOLOOK]], %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"(%[[NOLOOK]], %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_vpu_fence"
