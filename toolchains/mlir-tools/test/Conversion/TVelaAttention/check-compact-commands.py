"""Command sequence and runtime-stride equivalence after factoring/unrolling."""
import re, subprocess, sys
npu = sys.argv[1]
lines = ['module {', 'llvm.func @kernel(%base: i64, %stride: i64, %load: !llvm.ptr) {',
         '%z = llvm.mlir.constant(0 : i64) : i64', '%o = llvm.mlir.constant(1 : i64) : i64']
# Two independent runs separated by an actual memory access. Two packet forms
# alternate; offsets include decreasing addresses and runtime descriptor strides.
for segment in range(2):
    for i in range(12):
        name = f's{segment}i{i}'
        lines += [f'%{name} = llvm.mlir.constant({(100 if segment else 0) - i * 32} : i64) : i64',
                  f'%m{name} = llvm.mul %stride, %{name} : i64',
                  f'%a{name} = llvm.add %base, %m{name} : i64']
        for j, cmd in enumerate(['config_ex'] + ['config_ld'] * 6 + ['loop_ws_config_addrs_ab', 'loop_ws']):
            arg = f'%a{name}' if j == 7 else ('%o' if i % 2 else '%z')
            lines.append(f'"gemmini.intr.chipyard_{cmd}"({arg}, %z, %z) : (i64, i64, i64) -> ()')
    if not segment:
        lines += ['%barrier = llvm.load %load : !llvm.ptr -> i64',
                  '"gemmini.intr.chipyard_flush"(%barrier, %z, %z) : (i64, i64, i64) -> ()']
lines += ['llvm.return', '}', '}']
source = '\n'.join(lines)
def lower(flags):
    p = subprocess.run([npu, '-', '--lower-gemmini=command-operand-pool=false compact-min-commands=1 '+flags] + (['--convert-arith-to-llvm', '--canonicalize'] if 'roundtrip=true' in flags else []),
                       input=source, text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return p.stdout
original = lower('compact-command-programs=false')
compact = lower('compact-command-programs=true')
assert re.search(r'gemmini.compact_helpers = 2\b', compact), compact[:300]
assert re.search(r'gemmini.compact_loops = 2\b', compact), compact[:300]
assert compact.count('scf.for') == 2
expanded = lower('compact-command-programs=true compact-command-roundtrip=true')
assert 'scf.for' not in expanded and 'llvm.call @__tvela_issue_' not in expanded
mask = (1 << 64) - 1
var = r'%[\w.]+'
def commands(text, base, stride):
    vals = {'%arg0': base, '%arg1': stride, '%arg2': 0}
    result = []
    for line in text.splitlines():
        c = re.match(r'\s*(%\w+) = llvm.mlir.constant\((-?\d+) : i64\)', line)
        if c: vals[c[1]] = int(c[2]) & mask
        ar = re.match(r'\s*(%\w+) = llvm.(add|sub|mul) (%\w+), (%\w+)', line)
        if ar:
            out, op, a, b = ar.groups(); a, b = vals[a], vals[b]
            vals[out] = (a+b if op=='add' else a-b if op=='sub' else a*b) & mask
        load = re.match(r'\s*(%\w+) = llvm.load', line)
        if load: vals[load[1]] = 123; result.append(('load',))
        cmd = re.search(r'"(gemmini.intr.[^"]+)"\(([^)]*)\)', line)
        if cmd: result.append((cmd[1], *[vals[v] for v in re.findall(var, cmd[2])]))
    return result
for base, stride in [(1000, 128), (0x123456789abcdef0, 320), (0xffffffffffffffff, 0xfffffffffffffffb)]:
    assert commands(original, base, stride) == commands(expanded, base, stride)
# Verify the actual compact path lowers all the way through the common LLVM pipeline.
p = subprocess.run([npu, '-', '--convert-scf-to-cf', '--convert-arith-to-llvm', '--convert-index-to-llvm', '--convert-cf-to-llvm',
                    '--reconcile-unrealized-casts'], input=compact, text=True, capture_output=True)
assert p.returncode == 0, p.stderr
assert 'scf.for' not in p.stdout
print('compact packets and runtime-stride loops preserve all command operands')
print('load boundary preserved; compact LLVM pipeline passes')
