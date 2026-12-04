// RUN: %python %S/check-compact-commands.py npu-opt | FileCheck %s
// CHECK: compact packets and runtime-stride loops preserve all command operands
// CHECK: load boundary preserved; compact LLVM pipeline passes
