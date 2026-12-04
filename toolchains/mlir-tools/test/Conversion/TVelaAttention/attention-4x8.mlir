// RUN: npu-opt %s --convert-linalg-to-gemmini='target=4x8' --expand-strided-metadata --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s --implicit-check-not=tvela_attention_
// RUN: npu-opt %s --convert-linalg-to-gemmini='target=4x8 fa-kv-rows=16 fa-pipelined=false' --expand-strided-metadata --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32' --canonicalize --cse | FileCheck %s --check-prefix=NONPIPE --implicit-check-not=gemmini.intr.chipyard_vpu_fence

func.func @decode(%q: memref<1x64xbf16>, %k: memref<41x64xbf16>, %v: memref<41x64xbf16>, %out: memref<1x64xf32>) {
  tvela.attention_buffer %q, %k, %v, %out {target = "4x8", query_base = 40 : i64, scale = 0.125 : f32, profiler_flags = 0 : i64, trace_capacity = 0 : i64} : memref<1x64xbf16>, memref<41x64xbf16>, memref<41x64xbf16>, memref<1x64xf32>
  return
}

// CHECK-LABEL: {{(func.func|llvm.func)}} @decode
// The existing kernel selects add-swizzle and configures all four members.
// Only the final member broadcasts each collective matrix launch. The VPU
// fences once after the complete event-ordered schedule.
// CHECK: %[[MODE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: gemmini.intr.chipyard_config_acc_bank"(%[[MODE]], {{.*}}, %{{[^)]+}})
// CHECK: gemmini.intr.chipyard_config_acc_bank"(%[[MODE]], {{.*}}, %{{[^)]+}})
// CHECK: gemmini.intr.chipyard_config_acc_bank"(%[[MODE]], {{.*}}, %{{[^)]+}})
// CHECK: gemmini.intr.chipyard_config_acc_bank"(%[[MODE]], {{.*}}, %{{[^)]+}})
// CHECK: gemmini.intr.chipyard_loop_ws"({{.*}})
// CHECK-NOT: gemmini.intr.chipyard_vpu_fence
// CHECK: gemmini.intr.chipyard_loop_ws"({{.*}})
// CHECK-NOT: gemmini.intr.chipyard_vpu_fence
// CHECK: gemmini.intr.chipyard_vpu_fence"({{.*}})
// CHECK-NOT: tvela.attention

// NONPIPE-LABEL: {{(func.func|llvm.func)}} @decode
// NONPIPE-DAG: %[[QK:.*]] = llvm.mlir.constant(2 : i64) : i64
// NONPIPE-DAG: %[[PV:.*]] = llvm.mlir.constant(0 : i64) : i64
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[QK]],
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"
// NONPIPE: gemmini.intr.chipyard_vpu_vector_exp"
// NONPIPE: gemmini.intr.chipyard_loop_ws"({{.*}}, %[[PV]],
// NONPIPE: gemmini.intr.chipyard_vpu_fence"
