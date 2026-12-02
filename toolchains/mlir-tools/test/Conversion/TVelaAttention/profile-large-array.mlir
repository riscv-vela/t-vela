// RUN: npu-opt %s --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' | FileCheck %s

// A large uint64 array is legal; funct23 still receives only its address.
// CHECK: llvm.mlir.global external @__tvela_trace_0_engine3(
// CHECK-SAME: alignment = 64
// CHECK-SAME: !llvm.array<4194305 x i64>
// CHECK-LABEL: llvm.func @large_profiler_array
// CHECK: llvm.mlir.addressof @__tvela_trace_0_engine3
// CHECK: gemmini.intr.chipyard_profile_trace"({{.*}}, %{{[^)]+}})
// CHECK: llvm.call @write
func.func @large_profiler_array() {
  %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 4194304 : i64} : () -> (i64, memref<4194305xi64>)
  %status = arith.constant 0 : i64
  gemmini.profile_end %begin, %status, %trace {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 4194304 : i64} : (i64, i64, memref<4194305xi64>) -> ()
  return
}
