// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --verify-diagnostics

// Reject an unrepresentable array before adding its guard or constructing a type.
func.func @unrepresentable_trace_array() {
  // expected-error@+1 {{invalid profiler flags, trace capacity, or buffer count}}
  %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 9223372036854775807 : i64} : () -> (i64, memref<1xi64>) // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  return
}
// -----

// Editing both the capacity and buffer type must not bypass the DMA bound.
func.func @edited_trace_capacity(%q: memref<1x16xbf16>, %k: memref<16x16xbf16>) {
  // expected-error@+1 {{trace_capacity is insufficient for enclosed tile_matmul operations on engine 3}}
  %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 1 : i64} : () -> (i64, memref<2xi64>) // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %acc = memref.alloc() : memref<1x16xf32>
  gemmini.tile_matmul %q %k %acc %acc {target = "1x16", engine = 3 : i64, bTranspose = true, noBias = true} : memref<1x16xbf16> memref<16x16xbf16> memref<1x16xf32> memref<1x16xf32>
  %status = arith.constant 0 : i64
  gemmini.profile_end %begin, %status, %trace {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 1 : i64} : (i64, i64, memref<2xi64>) -> ()
  return
}
// -----
func.func @mismatched_settings() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %status = arith.constant 0 : i64
  // expected-error@+1 {{must match profile_begin target, profiler_flags, and trace_capacity}}
  gemmini.profile_end %begin, %status {target = "1x16", profiler_flags = 1 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func @mismatched_token() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %status = arith.constant 0 : i64
  // expected-error@+1 {{must use the matching profile_begin token and trace buffers}}
  gemmini.profile_end %status, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func @mismatched_trace_buffer(%unrelated: memref<7xi64>) {
  %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 6 : i64} : () -> (i64, memref<7xi64>) // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %status = arith.constant 0 : i64
  // expected-error@+1 {{must use the matching profile_begin token and trace buffers}}
  gemmini.profile_end %begin, %status, %unrelated {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 6 : i64} : (i64, i64, memref<7xi64>) -> ()
  return
}
// -----
func.func @nested_hardware() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %status = arith.constant 0 : i64
  %yes = arith.constant true
  scf.if %yes {
    // expected-error@+1 {{nested-region accelerator operations or calls are not supported inside a profiling interval}}
    gemmini.vpu_set_length {length = 16 : i64}
  }
  gemmini.profile_end %begin, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func @nested_interval() {
  %outer = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  // expected-error@+1 {{profiling intervals must not overlap or nest}}
  %inner = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64
  %status = arith.constant 0 : i64
  gemmini.profile_end %inner, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  gemmini.profile_end %outer, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func private @hidden_work()
func.func @opaque_call() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  // expected-error@+1 {{calls or inline assembly are not supported inside a profiling interval}}
  func.call @hidden_work() : () -> ()
  %status = arith.constant 0 : i64
  gemmini.profile_end %begin, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func @raw_hardware() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %status = arith.constant 0 : i64
  %engine1 = llvm.mlir.constant(3 : i64) : i64
  // expected-error@+1 {{unsupported accelerator operation inside a profiling interval}}
  "gemmini.intr.chipyard_loop_ws"(%status, %status, %engine1) : (i64, i64, i64) -> ()
  gemmini.profile_end %begin, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
// -----
func.func @unpaired_end() {
  %status = arith.constant 0 : i64
  // expected-error@+1 {{requires one matching profile_begin earlier in the same function}}
  gemmini.profile_end %status, %status {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> () // expected-error {{failed to legalize operation 'gemmini.profile_end'}}
  return
}
// -----

// Typed loop bounds must not bypass the trace storage check after lowering.
func.func @lowered_trace_capacity() {
  // expected-error@+1 {{trace_capacity is insufficient for enclosed tile_matmul operations on engine 3}}
  %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 1 : i64} : () -> (i64, memref<2xi64>) // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %zero = arith.constant 0 : i64
  %bounds = arith.constant 4295032833 : i64
  %engine = llvm.mlir.constant(3 : i64) : i64
  "gemmini.intr.chipyard_loop_ws_config_bounds"(%zero, %bounds, %engine) : (i64, i64, i64) -> ()
  "gemmini.intr.chipyard_loop_ws"(%zero, %zero, %engine) : (i64, i64, i64) -> ()
  gemmini.profile_end %begin, %zero, %trace {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 1 : i64} : (i64, i64, memref<2xi64>) -> ()
  return
}
// -----

func.func @lowered_wrong_engine() {
  %begin = gemmini.profile_begin {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : () -> i64 // expected-error {{failed to legalize operation 'gemmini.profile_begin'}}
  %zero = arith.constant 0 : i64
  %bounds = arith.constant 4295032833 : i64
  %engine = llvm.mlir.constant(0 : i64) : i64
  // expected-error@+1 {{accelerator target must match its profiling interval}}
  "gemmini.intr.chipyard_loop_ws_config_bounds"(%zero, %bounds, %engine) : (i64, i64, i64) -> ()
  gemmini.profile_end %begin, %zero {target = "1x16", profiler_flags = 0 : i64, trace_capacity = 0 : i64} : (i64, i64) -> ()
  return
}
