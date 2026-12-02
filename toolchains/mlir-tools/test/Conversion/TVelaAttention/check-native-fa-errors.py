"""Reject inconsistent native FA intermediate IR without executing hardware."""
import re
import subprocess
import sys
from pathlib import Path

fixture, compiler = sys.argv[1:]
conversion = "--convert-linalg-to-gemmini=target=1x16 fa-q-rows=16 fa-kv-rows=16"
lowering = "--lower-gemmini=target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32"
source = Path(fixture).read_text()
semantic = subprocess.run([compiler, "-", conversion], input=source, text=True,
                          capture_output=True, check=True).stdout


assert "gemmini.attention" in semantic
assert "gemmini.tile_matmul" not in semantic
assert "gemmini.profile_" not in semantic
assert "gemmini.intr." not in semantic

cases = [
    ("shape", semantic.replace("memref<32x16xbf16>", "memref<32x17xbf16>"),
     "requires Q/output[M,D] and K/V[S,D]"),
    ("profiler flags", semantic.replace("profiler_flags = 3", "profiler_flags = 16", 1),
     "invalid profiler flags or trace capacity"),
    ("block", semantic.replace("q_block_rows = 16", "q_block_rows = 17", 1),
     "planner rejected configuration"),
    ("trace capacity", semantic.replace("trace_capacity = 96", "trace_capacity = 1"),
     "trace_capacity is insufficient for the native FA block schedule"),
]
for label, mutated, diagnostic in cases:
    assert mutated != semantic, label
    result = subprocess.run([compiler, "-", "--expand-strided-metadata", lowering],
                            input=mutated, text=True, capture_output=True)
    if result.returncode == 0 or diagnostic not in result.stderr:
        raise AssertionError(f"{label}: expected rejection containing {diagnostic!r}\n"
                             f"exit={result.returncode}\n{result.stderr[:3000]}")
    print(f"PASS: rejects invalid native FA {label}")

# VPU hardware options affect planning and instruction lowering in one pass.
result = subprocess.run(
    [compiler, "-", "--expand-strided-metadata", lowering + " vpu_state_entries=96"],
    input=semantic, text=True, capture_output=True, check=True)
large_query = subprocess.run(
    [compiler, "-", conversion.replace("fa-q-rows=16", "fa-q-rows=32")],
    input=source, text=True, capture_output=True, check=True).stdout
result = subprocess.run(
    [compiler, "-", "--expand-strided-metadata", lowering + " vpu_state_entries=48"],
    input=large_query, text=True, capture_output=True)
assert result.returncode and "planner rejected configuration" in result.stderr
print("PASS: VPU state capacity constrains planning in lower-gemmini")

for options, diagnostic in [
    ("vpu_vlen=63", "invalid VPU geometry"),
    ("vpu_bank_elements=0", "invalid VPU geometry"),
    ("vpu_state_entries=2", "invalid VPU geometry"),
    ("vpu_loop_depth=0", "invalid VPU geometry"),
    ("vpu_loop_entries=1", "exceeds VPU loop capacity"),
]:
    result = subprocess.run(
        [compiler, "-", "--expand-strided-metadata", lowering + " " + options],
        input=semantic, text=True, capture_output=True)
    assert result.returncode and diagnostic in result.stderr, (options, result.stderr)
print("PASS: invalid VPU geometry and insufficient loop capacity are rejected")

# Each profiling feature must be controlled by its own flag. In particular,
# trace-only profiling must not issue rdcycle or Gemmini/VPU counter reads.
translator = str(Path(compiler).with_name("npu-translate"))
for flags in range(16):
    profiled = semantic.replace("profiler_flags = 3", f"profiler_flags = {flags}")
    result = subprocess.run(
        [compiler, "-", "--expand-strided-metadata", lowering, "--lower-affine",
         "--convert-scf-to-cf", "--expand-strided-metadata",
         "--finalize-memref-to-llvm", "--convert-arith-to-llvm",
         "--convert-index-to-llvm", "--convert-cf-to-llvm",
         "--convert-func-to-llvm", "--reconcile-unrealized-casts"],
        input=profiled, text=True, capture_output=True, check=True)
    llvm = subprocess.run([translator, "-", "--npu-to-llvmir"],
                          input=result.stdout, text=True, capture_output=True,
                          check=True).stdout
    for present, feature in [
        (bool(flags & 8), "llvm.readcyclecounter"),
        (bool(flags & 1), "llvm.riscv.chipyard.profile.counter"),
        (bool(flags & 8), "TVELA_PROFILE cycles="),
        (bool(flags & 1), "TVELA_GEMMINI engine="),
        (bool(flags & 2), "llvm.riscv.chipyard.profile.trace"),
        (bool(flags & 2), "__tvela_trace_"),
        (bool(flags & 4), "llvm.riscv.chipyard.vpu.read.counter"),
        (bool(flags & 4), "TVELA_VPU counter="),
    ]:
        assert (feature in llvm) == present, (flags, feature, present)
    clear_masks = re.findall(
        r'call void @llvm.riscv.chipyard.vpu.clear.status'
        r'\(i64 \d+, i64 (\d+), i64 0\)', llvm)
    assert clear_masks
    assert any(int(mask) & 4 for mask in clear_masks) == bool(flags & 4)
    if flags == 2:
        assert "call i64 @write" in llvm, "trace-only capture must write CSV"
    print(f"PASS: independent profiler flags {flags}")

# Gemmini dimensions come from the lowering options, not the target name.
# Changing DIM must update trace bounds; changing ACC/SPAD rows must update
# the actual command operands as well as accepting the configuration.
translator = str(Path(compiler).with_name("npu-translate"))
for target, dim, acc_rows, bank_rows in [
    ("1x16", 8, 1024, 128),
    ("4x8", 16, 2048, 256),
]:
    custom_source = source.replace('"1x16"', f'"{target}"').replace(
        "trace_capacity = 96", "trace_capacity = 1024")
    options = (f"--lower-gemmini=target={target} dim={dim} addr_len=24 "
               f"acc_rows={acc_rows} bank_rows={bank_rows} elem_t=bf16 acc_t=f32")
    result = subprocess.run(
        [compiler, "-", f"--convert-linalg-to-gemmini=target={target}",
         "--expand-strided-metadata", options, "--lower-affine",
         "--convert-scf-to-cf", "--expand-strided-metadata",
         "--finalize-memref-to-llvm", "--convert-arith-to-llvm",
         "--convert-index-to-llvm", "--convert-cf-to-llvm",
         "--convert-func-to-llvm", "--reconcile-unrealized-casts"],
        input=custom_source, text=True, capture_output=True, check=True)
    llvm = subprocess.run([translator, "-", "--npu-to-llvmir"],
                          input=result.stdout, text=True, capture_output=True,
                          check=True).stdout
    spad = re.findall(
        r'call void @llvm.riscv.chipyard.loop.ws.config.spad'
        r'\(i64 (\d+), i64 (\d+), i64 (\d+)\)', llvm)
    assert spad, llvm[:1000]
    output_base = acc_rows // 2 - ((32 + dim - 1) // dim) * (
        (16 + dim - 1) // dim) * dim
    assert any(int(acc) == output_base for acc, _, _ in spad), spad
    assert {int(packed) >> 16 for _, packed, _ in spad} == {
        2 * bank_rows, 4 * bank_rows}, spad
    assert {int(engine) for _, _, engine in spad} <= (
        {3} if target == "1x16" else {0, 1, 2, 3}), spad
    print(f"PASS: {target} supplied Gemmini dimensions reach ACC/SPAD commands")

small_dim = lowering.replace("dim=16", "dim=8")
result = subprocess.run(
    [compiler, "-", "--expand-strided-metadata", small_dim],
    input=semantic, text=True, capture_output=True)
assert result.returncode and "trace_capacity is insufficient" in result.stderr
profile = '''module {
  func.func @profile_dimensions(%a: memref<1x16xbf16>, %b: memref<16x16xbf16>, %c: memref<1x16xf32>) {
    %begin, %trace = gemmini.profile_begin {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 6 : i64} : () -> (i64, memref<7xi64>)
    gemmini.tile_matmul %a %b %c %c {target = "1x16", engine = 3 : i64, fullC = true, bTranspose = true} : memref<1x16xbf16> memref<16x16xbf16> memref<1x16xf32> memref<1x16xf32>
    %status = arith.constant 0 : i64
    gemmini.profile_end %begin, %status, %trace {target = "1x16", profiler_flags = 3 : i64, trace_capacity = 6 : i64} : (i64, i64, memref<7xi64>) -> ()
    return
  }
}'''
subprocess.run([compiler, "-", lowering], input=profile, text=True,
               capture_output=True, check=True)
result = subprocess.run([compiler, "-", small_dim], input=profile,
                        text=True, capture_output=True)
assert result.returncode and "trace_capacity is insufficient" in result.stderr
# CPU-softmax attention uses ordinary multi-row tile matmuls inside the
# same profiling interval. Trace bounds must include every M tile as well.
multirow = profile.replace("memref<1x16", "memref<17x16").replace(
    "profiler_flags = 3", "profiler_flags = 10").replace(
    "trace_capacity = 6", "trace_capacity = 12").replace(
    "memref<7xi64>", "memref<13xi64>").replace("engine = 3 : i64, ", "")
subprocess.run([compiler, "-", lowering], input=multirow, text=True,
               capture_output=True, check=True)
cpu_loop = multirow.replace("    %status =", """
    %zero = arith.constant 0 : index
    %rows = arith.constant 17 : index
    %one = arith.constant 1 : index
    scf.for %row = %zero to %rows step %one {
      %score = memref.load %c[%row, %zero] : memref<17x16xf32>
      %exp = math.exp %score : f32
      memref.store %exp, %c[%row, %zero] : memref<17x16xf32>
    }
    %status =""")
result = subprocess.run([compiler, "-", lowering], input=cpu_loop, text=True,
                        capture_output=True, check=True)
assert result.stdout.count("llvm.call @llvm.readcyclecounter()") == 2
assert "math.exp" in result.stdout
print("PASS: CPU loops between profile begin/end keep the complete cycle interval")
insufficient = multirow.replace("trace_capacity = 12", "trace_capacity = 11").replace(
    "memref<13xi64>", "memref<12xi64>")
result = subprocess.run([compiler, "-", lowering], input=insufficient,
                        text=True, capture_output=True)
assert result.returncode and "trace_capacity is insufficient" in result.stderr
print("PASS: multi-row CPU matmul profiling accepts sufficient trace storage")

for options in ["dim=0", "dim=12", "bank_rows=0", "bank_rows=65536",
                "acc_rows=0", "acc_rows=63", "addr_len=2", "addr_len=64"]:
    result = subprocess.run(
        [compiler, "-", "--expand-strided-metadata", lowering + " " + options],
        input=semantic, text=True, capture_output=True)
    assert result.returncode and "invalid Gemmini geometry" in result.stderr, (
        options, result.stderr)
for options in ["bank_rows=16", "acc_rows=64"]:
    result = subprocess.run(
        [compiler, "-", "--expand-strided-metadata", lowering + " " + options],
        input=large_query, text=True, capture_output=True)
    assert result.returncode and "planner rejected configuration" in result.stderr
print("PASS: supplied Gemmini dimensions constrain trace bounds and FA planning")

# Check the hardware ABI at the LLVM boundary using nonzero register/event
# fields, float bit patterns, and register vs. immediate loop operands.
vpu = '''module {
  func.func @vpu_fields() {
    gemmini.vpu_vector_exp {dst = 2 : i64, src = 3 : i64, wait_event = 1 : i64, produce_event = 2 : i64, stage_last = true}
    gemmini.vpu_write_fp {dst = 5 : i64, value = -1.5 : f32}
    gemmini.vpu_loop_calc {dst = 1 : i64, src = 2 : i64, calculation = 3 : i64, rhs_register = true, rhs = 2 : i64}
    gemmini.vpu_loop_calc {dst = 1 : i64, src = 2 : i64, calculation = 3 : i64, rhs_register = false, rhs = 64 : i64}
    gemmini.vpu_set_length {length = 64 : i64}
    return
  }
}'''
result = subprocess.run([compiler, "-", "--lower-gemmini=vpu_vlen=64"],
                        input=vpu, text=True, capture_output=True, check=True)
translator = str(Path(compiler).with_name("npu-translate"))
llvm = subprocess.run([translator, "-", "--npu-to-llvmir"], input=result.stdout,
                      text=True, capture_output=True, check=True).stdout
calls = re.findall(r'call void @llvm.riscv.chipyard.vpu.([a-z.]+)\(i64 (\d+), i64 (\d+), i64 0\)', llvm)
# Opcode 0x13: exp; register fields 6/10, event fields 32/35/36/37/40/41.
assert calls == [
    ("vector.exp", str(0x13 | (2 << 6) | (3 << 10) | (1 << 32) |
                       (1 << 35) | (1 << 36) | (2 << 37) | (1 << 40) | (1 << 41)), "0"),
    ("write.fp", str(0x39 | (5 << 6)), str(0xBFC00000)),
    ("loop.calc", str(0x33 | (1 << 6) | (2 << 8) | (3 << 10) | (1 << 13) | (2 << 14)), "0"),
    ("loop.calc", str(0x33 | (1 << 6) | (2 << 8) | (3 << 10)), "64"),
    ("set.length", "59", "64"),
], calls
for mutated, diagnostic in [
    (vpu.replace("length = 64", "length = 65"), "length exceeds configured vpu_vlen"),
    (vpu.replace("dst = 2", "dst = 16"), "dst exceeds its 4-bit instruction field"),
    (vpu.replace("wait_event = 1", "wait_event = 8"), "event IDs must be"),
]:
    result = subprocess.run([compiler, "-", "--lower-gemmini=vpu_vlen=64"],
                            input=mutated, text=True, capture_output=True)
    assert result.returncode and diagnostic in result.stderr, result.stderr
print("PASS: semantic VPU fields lower to the expected instruction ABI")
