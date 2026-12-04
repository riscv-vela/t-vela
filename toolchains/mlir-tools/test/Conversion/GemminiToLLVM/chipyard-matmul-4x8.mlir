// RUN: npu-opt %s --convert-linalg-to-gemmini='target=4x8' --expand-strided-metadata --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s --implicit-check-not=gemmini.attention

// Both QK and PV use the existing C kernel's target matrix commands.
func.func @attention_matmuls(%q: memref<1x16xbf16>, %kv: memref<16x16xbf16>, %out: memref<1x16xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out {target = "4x8", query_base = 15 : i64, scale = 0.25 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16>, memref<1x16xf32>
  return
}
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad
// CHECK: gemmini.intr.chipyard_loop_ws_config_partition
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_vpu_vector_exp
// CHECK: gemmini.intr.chipyard_loop_ws"(

// Ordinary matmul needs no attention recognition or FA planner. Arbitrary
// initial C is loaded as D on the first K step; tails and multiple K steps
// use the ported shared matmul planner.
func.func @standalone_matmul(%a: memref<17x1041xbf16>, %b: memref<1041x41xbf16>, %c: memref<17x41xf32>) {
  linalg.matmul ins(%a, %b : memref<17x1041xbf16>, memref<1041x41xbf16>) outs(%c : memref<17x41xf32>)
  return
}
// CHECK-LABEL: llvm.func @standalone_matmul
// CHECK-NOT: gemmini.intr.chipyard_vpu
// CHECK: gemmini.intr.chipyard_loop_ws_config_partition
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK-NOT: gemmini.intr.chipyard_vpu
// CHECK: llvm.return

// Shared partition descriptors provide member offsets. Packed B keeps the
// full-buffer base; page offsets carry the common K/J step before partitioning.
func.func @page_packed_weight(%a: memref<17x1041xbf16>, %b: memref<1041x273xbf16>, %out: memref<17x273xf32>) {
  gemmini.matmul %a, %b, %out {transpose_rhs = false, page_packed_rhs = true} : memref<17x1041xbf16>, memref<1041x273xbf16>, memref<17x273xf32>
  return
}
// CHECK-LABEL: llvm.func @page_packed_weight
// CHECK-DAG: %[[PACKED:.*]] = llvm.mlir.constant(2147483921 : i64)
// CHECK-DAG: %[[DMA:.*]] = llvm.mlir.constant(512 : i64)
// CHECK: gemmini.intr.chipyard_config_ld"({{.*}}, %[[DMA]],
// CHECK: gemmini.intr.chipyard_loop_ws_config_partition
// CHECK: gemmini.intr.chipyard_loop_ws_config_strides_ab"({{.*}}, %[[PACKED]],
// CHECK: gemmini.intr.chipyard_loop_ws_config_page_offsets
// CHECK: gemmini.intr.chipyard_loop_ws"(

// The C shared planner selects K=84 for 85 K tiles, preserving its partition
// quantum. Both host and ACC jobs use that planner; two K steps also advance
// the next resident job's SPAD parity twice, rather than once with K=85.
func.func @resident_common_steps(%a: memref<17x673xbf16>, %b: memref<41x673xbf16>) {
  %c0 = memref.alloca() {buffer_id = 0 : i64} : memref<17x41xf32, 1>
  %c1 = memref.alloca() {buffer_id = 1 : i64} : memref<17x41xf32, 1>
  gemmini.matmul %a, %b, %c0 {transpose_rhs = true, memory = 1 : i64, partition = 2 : i64} : memref<17x673xbf16>, memref<41x673xbf16>, memref<17x41xf32, 1>
  gemmini.matmul %a, %b, %c1 {transpose_rhs = true, memory = 1 : i64, partition = 2 : i64} : memref<17x673xbf16>, memref<41x673xbf16>, memref<17x41xf32, 1>
  return
}
// CHECK-LABEL: llvm.func @resident_common_steps
// CHECK-DAG: %[[MAIN:.*]] = llvm.mlir.constant(360777646083 : i64)
// CHECK-DAG: %[[LOW:.*]] = llvm.mlir.constant(536870912 : i64)
// CHECK-DAG: %[[HIGH:.*]] = llvm.mlir.constant(1073750016 : i64)
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad"({{.*}}, %[[LOW]],
// CHECK: gemmini.intr.chipyard_loop_ws_config_bounds"({{.*}}, %[[MAIN]],
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad"({{.*}}, %[[HIGH]],
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad"({{.*}}, %[[LOW]],
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad"({{.*}}, %[[HIGH]],
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK-NOT: gemmini.intr.chipyard_loop_ws"(
// CHECK: llvm.return

// Negative mask immediates are 32-bit bit patterns, with the upper payload
// bits cleared. Sign-extension would make the hardware loop malformed.
func.func @negative_loop_payload() {
  gemmini.vpu_loop_calc {dst = 3 : i64, src = 3 : i64, calculation = 6 : i64, rhs_register = false, rhs = -16 : i64}
  return
}
// CHECK-LABEL: llvm.func @negative_loop_payload
// CHECK: %[[MASK:.*]] = llvm.mlir.constant(4294967280 : i64)
// CHECK: gemmini.intr.chipyard_vpu_loop_calc"(%{{.*}}, %[[MASK]],
// CHECK: llvm.return

// Partition is a matmul attribute, independent of QK/PV roles.
func.func @standalone_k_partition(%a: memref<17x1041xbf16>, %b: memref<41x1041xbf16>, %c: memref<17x41xf32>) {
  "gemmini.matmul"(%a, %b, %c) {transpose_rhs = true, partition = 2 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0>} : (memref<17x1041xbf16>, memref<41x1041xbf16>, memref<17x41xf32>) -> ()
  return
}
// CHECK-LABEL: llvm.func @standalone_k_partition
// CHECK-DAG: %[[ROW1:.*]] = llvm.mlir.constant(1312 : i64)
// CHECK-NOT: gemmini.intr.chipyard_vpu
// CHECK: gemmini.intr.chipyard_loop_ws_config_partition
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK-NOT: gemmini.intr.chipyard_vpu
// CHECK: llvm.return
