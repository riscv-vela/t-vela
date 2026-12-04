// RUN: npu-opt %s --split-input-file --verify-diagnostics
module {
  llvm.func @invalid_engine(%a: i64) {
    %engine1 = llvm.mlir.constant(4 : i64) : i64
    // expected-error @+1 {{engine must be a constant integer in [0, 3]}}
    "gemmini.intr.chipyard_loop_ws"(%a, %a, %engine1) : (i64, i64, i64) -> ()
    llvm.return
  }
}
// -----
module {
  llvm.func @invalid_vpu_engine(%a: i64) {
    %engine2 = llvm.mlir.constant(1 : i64) : i64
    // expected-error @+1 {{engine must be a constant integer in [0, 0]}}
    %v = "gemmini.intr.chipyard_vpu_fence"(%a, %a, %engine2) : (i64, i64, i64) -> i64
    llvm.return
  }
}
// -----
module {
  llvm.func @nonconstant_engine(%a: i64) {
    // expected-error @+1 {{engine must be a constant integer in [0, 3]}}
    "gemmini.intr.chipyard_loop_ws"(%a, %a, %a) : (i64, i64, i64) -> ()
    llvm.return
  }
}
// -----
module {
  llvm.func @negative_engine(%a: i64) {
    %engine = llvm.mlir.constant(-1 : i64) : i64
    // expected-error @+1 {{engine must be a constant integer in [0, 3]}}
    "gemmini.intr.chipyard_loop_ws"(%a, %a, %engine) : (i64, i64, i64) -> ()
    llvm.return
  }
}
