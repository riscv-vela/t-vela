// RUN: not npu-translate %s --npu-to-llvmir 2>&1 | FileCheck %s

// Even with the surrounding function already converted to LLVM, semantic
// Gemmini operations cannot skip lower-gemmini and translate to LLVM IR.
// stage-boundaries.mlir checks the complete attention lowering sequence.
llvm.func @requires_gemmini_lowering() {
  gemmini.vpu_set_length {length = 16 : i64}
  llvm.return
}

// CHECK: LLVM Translation failed for operation: gemmini.vpu_set_length
