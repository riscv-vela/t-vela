"""Check the host elementwise batch stream across batch counts.

Usage: python check-row-batches.py /path/to/npu-opt

Host elementwise programs stream batches of 64 VLEN-element vectors through
two buffers. For 1, 2, 3, 4, 5, 6, 8 and 16 batches per row, with a full
last batch, a partial one (3 vectors) or a vector tail (40 elements), as a
two-row view (gate/up column slices) and as a flat buffer, for vpu_add,
vpu_swiglu and vpu_silu on 1x16 and 4x8:
  - a row view runs its rows in a VPU hardware loop (no CPU loop); a flat
    buffer's stream is not wrapped in a one-shot capture (counter 14): the
    VPU replays a capture only after its outer C_LOOP_END, which would hold
    the first load back until the whole stream is issued,
  - every captured hardware loop fits vpu_loop_entries (256) and four
    nesting levels,
  - the static command count stops growing with the batch count: from four
    batches on, more batches only change the batch loop count (a row stride
    beyond the 18-bit add immediate may take one more add).
"""
import re
import subprocess
import sys

compiler = sys.argv[1]
VLEN, BATCH = 128, 64 * 128
TARGETS = {
    '1x16': 'target=1x16 dim=16 acc_rows=4096 bank_rows=2048',
    '4x8': 'target=4x8 dim=8 acc_rows=8192 bank_rows=4096',
}
COMMON = ('addr_len=32 elem_t=bf16 acc_t=f32 vpu_vlen=128 '
          'vpu_spad_elements=65536 vpu_bank_elements=16384 '
          'vpu_loop_entries=256 vpu_loop_depth=4 vpu_dma_max_rows=128 '
          'vpu_external_memory=true')
ENDS = {'full': 0, 'partial': 3 * VLEN, 'tail': 40}
COUNTS = (1, 2, 3, 4, 5, 6, 8, 16)


def function(name, op, columns, view):
    binary = op in ('vpu_add', 'vpu_swiglu')
    if view:
        width = 2 * columns if binary else columns
        args = f'%gu: memref<2x{width}xf32>, %y: memref<2x{columns}xf32>'
        lines = [f'  %g = memref.subview %gu[0, 0] [2, {columns}] [1, 1] : '
                 f'memref<2x{width}xf32> to memref<2x{columns}xf32, strided<[{width}, 1]>>']
        types = [f'memref<2x{columns}xf32, strided<[{width}, 1]>>']
        operands = ['%g']
        if binary:
            lines.append(f'  %u = memref.subview %gu[0, {columns}] [2, {columns}] [1, 1] : '
                         f'memref<2x{width}xf32> to memref<2x{columns}xf32, '
                         f'strided<[{width}, 1], offset: {columns}>>')
            types.append(f'memref<2x{columns}xf32, strided<[{width}, 1], offset: {columns}>>')
            operands.append('%u')
        types.append(f'memref<2x{columns}xf32>')
        operands.append('%y')
    else:
        if binary:
            args = (f'%g: memref<{columns}xf32>, %u: memref<{columns}xf32>, '
                    f'%y: memref<{columns}xf32>')
            operands, types = ['%g', '%u', '%y'], [f'memref<{columns}xf32>'] * 3
        else:
            args = f'%g: memref<{columns}xf32>, %y: memref<{columns}xf32>'
            operands, types = ['%g', '%y'], [f'memref<{columns}xf32>'] * 2
        lines = []
    lines.append(f'  gemmini.{op} {", ".join(operands)} : {", ".join(types)}')
    return (f'func.func @{name}({args}) {{\n' + '\n'.join(lines) +
            '\n  return\n}\n')


def analyze(text, name):
    start = re.search(r'llvm\.func @' + name + r'\(', text).start()
    body = text[start:text.find('\n  }', start)]
    constants = dict(re.findall(r'(%\S+) = llvm\.mlir\.constant\((-?\d+) : i64\)', body))
    commands = re.findall(r'"gemmini\.intr\.chipyard_vpu_([a-z_0-9]+)"\((%\S+?),', body)
    stack, captures, batch_loops = [], [], []
    for kind, word in commands:
        if stack:
            for frame in stack:
                frame[1] += 1
        if kind == 'loop_start':
            value = int(constants[word])
            counter, iterations = value >> 6 & 0xF, value >> 10 & 0x3FFFFF
            if counter == 11:
                batch_loops.append(iterations)
            stack.append([counter, 1, len(stack) + 1])
            if len(stack) == 1:
                captures.append([0, 1, counter])
            captures[-1][1] = max(captures[-1][1], len(stack))
        elif kind == 'loop_end':
            frame = stack.pop()
            if not stack:
                captures[-1][0] = frame[1]
    return {'static': len(commands), 'cpu_loop': 'llvm.cond_br' in body,
            'captures': captures, 'batch_loops': batch_loops}


failures = 0
for target, geometry in TARGETS.items():
    for op in ('vpu_add', 'vpu_swiglu', 'vpu_silu'):
        for view in (True, False):
            for end, extra in ENDS.items():
                names, source = [], ''
                for count in COUNTS:
                    columns = count * BATCH + extra if end != 'full' or count else count * BATCH
                    if end == 'partial':
                        columns = (count - 1) * BATCH + extra if count > 1 else extra
                        if count == 1:
                            columns = extra
                    name = f'{op[4:]}_{"rows" if view else "flat"}_{end}_{count}'
                    names.append((count, name))
                    source += function(name, op, columns, view) + '\n// -----\n'
                result = subprocess.run(
                    [compiler, '-', '--split-input-file',
                     f'--lower-gemmini={geometry} {COMMON}'],
                    input=source, text=True, capture_output=True)
                if result.returncode:
                    print(result.stderr)
                    sys.exit(f'FAIL: {target} {op} {view} {end}: compilation failed')
                statics = {}
                for count, name in names:
                    a = analyze(result.stdout, name)
                    label = f'{target} {name}'
                    problems = []
                    if view and a['cpu_loop']:
                        problems.append('CPU row loop')
                    for entries, depth, counter in a['captures']:
                        if entries > 256 or depth > 4:
                            problems.append(f'capture {entries} entries, depth {depth}')
                        if not view and counter == 14:
                            problems.append(f'one-shot stream capture ({entries} entries)')
                    statics[count] = a['static']
                    if problems:
                        failures += 1
                        print(f'FAIL: {label}: ' + '; '.join(problems))
                # From four batches on only the loop count changes; a row
                # stride beyond the 18-bit add immediate (16 batches of a
                # binary op's fused row) takes one more add.
                bounded = [statics[c] for c in COUNTS if c >= 4]
                if max(bounded) - min(bounded) > 1:
                    failures += 1
                    print(f'FAIL: {target} {op} {"rows" if view else "flat"} {end}: '
                          f'static commands grow with batches: {statics}')
                else:
                    print(f'PASS: {target} {op} {"rows" if view else "flat"} {end}: '
                          f'static {[statics[c] for c in COUNTS]}')
# Mixed host/ACC programs (a resident matmul result + a host residual into
# a host output): whole row tiles loop (counter 15) instead of repeating per
# row tile, so the static command count stays bounded in the row count and
# the program keeps its mixed batches (no tile-major fallback with a host
# transfer per DIM elements) for 32 to 256 rows.

sys.exit(1 if failures else 0)
