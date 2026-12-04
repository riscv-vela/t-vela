// RUN: npu-translate --npu-to-llvmir %s | FileCheck %s --check-prefix=VPU --implicit-check-not=llvm.riscv.chipyard.vpu.issue
// RUN: npu-translate --npu-to-llvmir %s | FileCheck %s --check-prefix=LLVM
// RUN: npu-translate --npu-to-llvmir %s | npu-llc -mtriple=riscv64-unknown-elf -mattr=+npuext -o - | FileCheck %s --check-prefix=ASM
// RUN: npu-translate --npu-to-llvmir %s | npu-llc -mtriple=riscv64-unknown-elf -mattr=+npuext -filetype=obj -o %t
// RUN: llvm-readobj --hex-dump=.text %t | FileCheck %s --check-prefix=ENCODING
// RUN: npu-opt %s --canonicalize --cse | FileCheck %s --check-prefix=EFFECT

// Commands cover all four custom opcodes, named instructions, result-bearing
// responses, and duplicate commands whose effects must never be eliminated.
module {
  llvm.func @commands(%a: i64, %b: i64) -> i64 {
    %engine1 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_config_ld"(%a, %b, %engine1) : (i64, i64, i64) -> ()
    %engine2 = llvm.mlir.constant(1 : i64) : i64
    "gemmini.intr.chipyard_loop_ws"(%a, %b, %engine2) : (i64, i64, i64) -> ()
    %engine3 = llvm.mlir.constant(2 : i64) : i64
    "gemmini.intr.chipyard_loop_ws_config_page_offsets"(%a, %b, %engine3) : (i64, i64, i64) -> ()
    %engine4 = llvm.mlir.constant(3 : i64) : i64
    "gemmini.intr.chipyard_profile_trace"(%a, %b, %engine4) : (i64, i64, i64) -> ()
    %engine5 = llvm.mlir.constant(3 : i64) : i64
    "gemmini.intr.chipyard_profile_trace"(%a, %b, %engine5) : (i64, i64, i64) -> ()
    %engine6 = llvm.mlir.constant(0 : i64) : i64
    %v = "gemmini.intr.chipyard_profile_counter"(%a, %b, %engine6) : (i64, i64, i64) -> i64
    %engine7 = llvm.mlir.constant(1 : i64) : i64
    %w = "gemmini.intr.chipyard_profile_counter"(%a, %b, %engine7) : (i64, i64, i64) -> i64
    %engine8 = llvm.mlir.constant(2 : i64) : i64
    %x = "gemmini.intr.chipyard_profile_counter"(%a, %b, %engine8) : (i64, i64, i64) -> i64
    %engine9 = llvm.mlir.constant(3 : i64) : i64
    %y = "gemmini.intr.chipyard_profile_counter"(%a, %b, %engine9) : (i64, i64, i64) -> i64
    llvm.return %y : i64
  }
  llvm.func @vpu_commands(%word: i64, %payload: i64) -> i64 {
    %engine10 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_vector_mul_vf"(%word, %payload, %engine10) : (i64, i64, i64) -> ()
    %engine11 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_vector_exp"(%word, %payload, %engine11) : (i64, i64, i64) -> ()
    %engine12 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_reduce_max"(%word, %payload, %engine12) : (i64, i64, i64) -> ()
    %engine13 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_reduce_sum"(%word, %payload, %engine13) : (i64, i64, i64) -> ()
    %engine14 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_load_state"(%word, %payload, %engine14) : (i64, i64, i64) -> ()
    %engine15 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_store_state"(%word, %payload, %engine15) : (i64, i64, i64) -> ()
    %engine16 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_loop_param"(%word, %payload, %engine16) : (i64, i64, i64) -> ()
    %engine17 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_loop_calc"(%word, %payload, %engine17) : (i64, i64, i64) -> ()
    %engine18 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_loop_start"(%word, %payload, %engine18) : (i64, i64, i64) -> ()
    %engine19 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_loop_end"(%word, %payload, %engine19) : (i64, i64, i64) -> ()
    %engine20 = llvm.mlir.constant(0 : i64) : i64
    "gemmini.intr.chipyard_vpu_wait"(%word, %payload, %engine20) : (i64, i64, i64) -> ()
    %engine21 = llvm.mlir.constant(0 : i64) : i64
    %status = "gemmini.intr.chipyard_vpu_fence"(%word, %payload, %engine21) : (i64, i64, i64) -> i64
    %engine22 = llvm.mlir.constant(0 : i64) : i64
    %counter = "gemmini.intr.chipyard_vpu_read_counter"(%word, %payload, %engine22) : (i64, i64, i64) -> i64
    llvm.return %counter : i64
  }
}
// LLVM-NOT: llvm.riscv.rocc
// LLVM: call void @llvm.riscv.chipyard.config.ld(i64 %{{.*}}, i64 %{{.*}}, i64 0)
// LLVM: call void @llvm.riscv.chipyard.loop.ws(i64 %{{.*}}, i64 %{{.*}}, i64 1)
// LLVM: call void @llvm.riscv.chipyard.loop.ws.config.page.offsets(i64 %{{.*}}, i64 %{{.*}}, i64 2)
// LLVM-COUNT-2: call void @llvm.riscv.chipyard.profile.trace(i64 %{{.*}}, i64 %{{.*}}, i64 3)
// LLVM: call i64 @llvm.riscv.chipyard.profile.counter(i64 %{{.*}}, i64 %{{.*}}, i64 0)
// LLVM: call i64 @llvm.riscv.chipyard.profile.counter(i64 %{{.*}}, i64 %{{.*}}, i64 1)
// LLVM: call i64 @llvm.riscv.chipyard.profile.counter(i64 %{{.*}}, i64 %{{.*}}, i64 2)
// LLVM: call i64 @llvm.riscv.chipyard.profile.counter(i64 %{{.*}}, i64 %{{.*}}, i64 3)
// LLVM: declare void @llvm.riscv.chipyard.config.ld(i64, i64, i64 immarg)
// LLVM: declare i64 @llvm.riscv.chipyard.profile.counter(i64, i64, i64 immarg)
// ASM-LABEL: commands:
// ASM: chipyard.config.ld.e0
// ASM: chipyard.loop.ws.e1
// ASM: chipyard.loop.ws.config.page.offsets.e2
// ASM-COUNT-2: chipyard.profile.trace.e3
// ASM: chipyard.profile.counter.e0
// ASM: chipyard.profile.counter.e1
// ASM: chipyard.profile.counter.e2
// ASM: chipyard.profile.counter.e3
// EFFECT-COUNT-9: gemmini.intr.chipyard_
// The first four commands use rs1=a0, rs2=a1, xd=0/xs1=1/xs2=1.
// Check actual encoded opcode/function fields, not only assembly mnemonics.
// ENCODING: 0b30b500 2b30b510 5b30b538 7b30b52e
// Responses retain xd=1 even when their result is discarded (rd=zero).
// ENCODING: 7b30b52e 0b70b5fc 2b70b5fc 5b70b5fc
// ENCODING: 7b75b5fc

// VPU-LABEL: define i64 @vpu_commands
// VPU: call void @llvm.riscv.chipyard.vpu.vector.mul.vf(
// VPU: call void @llvm.riscv.chipyard.vpu.vector.exp(
// VPU: call void @llvm.riscv.chipyard.vpu.reduce.max(
// VPU: call void @llvm.riscv.chipyard.vpu.reduce.sum(
// VPU: call void @llvm.riscv.chipyard.vpu.load.state(
// VPU: call void @llvm.riscv.chipyard.vpu.store.state(
// VPU: call void @llvm.riscv.chipyard.vpu.loop.param(
// VPU: call void @llvm.riscv.chipyard.vpu.loop.calc(
// VPU: call void @llvm.riscv.chipyard.vpu.loop.start(
// VPU: call void @llvm.riscv.chipyard.vpu.loop.end(
// VPU: call void @llvm.riscv.chipyard.vpu.wait(
// VPU: call i64 @llvm.riscv.chipyard.vpu.fence(
// VPU: call i64 @llvm.riscv.chipyard.vpu.read.counter(
