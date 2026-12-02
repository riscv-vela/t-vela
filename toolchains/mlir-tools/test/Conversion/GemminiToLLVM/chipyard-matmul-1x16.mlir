// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s --implicit-check-not=gemmini.attention

// Both QK and PV use the existing C kernel's target matrix commands.
func.func @attention_matmuls(%q: memref<1x16xbf16>, %kv: memref<16x16xbf16>, %out: memref<1x16xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 15 : i64, scale = 0.25 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x16xbf16>, memref<16x16xbf16>, memref<16x16xbf16>, memref<1x16xf32>
  return
}
// CHECK: gemmini.intr.chipyard_loop_ws_config_spad
// CHECK: gemmini.intr.chipyard_loop_ws"(
// CHECK: gemmini.intr.chipyard_vpu_vector_exp
// CHECK: gemmini.intr.chipyard_loop_ws"(

// A packed weight retains the full B base. Page offsets select each K/J
// step, stride bit 31 selects B packing, and DMA uses the physical page width.
func.func @page_packed_weight(%a: memref<17x1041xbf16>, %b: memref<1041x273xbf16>, %out: memref<17x273xf32>) {
  gemmini.matmul %a, %b, %out {transpose_rhs = false, page_packed_rhs = true} : memref<17x1041xbf16>, memref<1041x273xbf16>, memref<17x273xf32>
  return
}
// CHECK-LABEL: llvm.func @page_packed_weight
// CHECK-DAG: %[[PACKED:.*]] = llvm.mlir.constant(2147483921 : i64)
// CHECK-DAG: %[[DMA:.*]] = llvm.mlir.constant(256 : i64)
// CHECK: gemmini.intr.chipyard_config_ld"({{.*}}, %[[DMA]],
// CHECK: gemmini.intr.chipyard_loop_ws_config_strides_ab"({{.*}}, %[[PACKED]],
// CHECK: gemmini.intr.chipyard_loop_ws_config_page_offsets
// CHECK: gemmini.intr.chipyard_loop_ws"(
