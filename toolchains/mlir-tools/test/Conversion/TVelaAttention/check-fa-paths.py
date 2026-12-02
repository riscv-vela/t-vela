"""Compare the native FA lowering with the explicit FA stages.

Usage: python check-fa-paths.py fa-paths.mlir /path/to/npu-opt

The fixture holds, per target, a causal native FA (tvela.attention_buffer)
and the same attention as tvela.scaled_dot_product_attention lowered to
explicit QK / online-softmax / PV / rescale stages with the same blocks. The
two emitters are separate code, so one path can lose an optimization the
other keeps; this checks the conditions both must share:
  - the same QK/PV jobs (fully masked KV blocks skipped alike);
  - QK score slots of several KV blocks at the two ACC halves (0 and
    H = acc_rows / 2);
  - each online-softmax reduction and causal mask add inside a VPU program
    with a row loop (never one CPU-issued program per row);
  - one max and one sum reduction pass per block.
The output move-out differs: the explicit store runs in a hardware row loop,
the native one issues one store per row. That divergence is pinned here so a
change to either side is noticed.
"""
import re
import subprocess
import sys
from pathlib import Path

fixture, compiler = sys.argv[1:]
sections = Path(fixture).read_text().split("// -----")
targets = {
    "1x16": ("dim=16 acc_rows=4096 bank_rows=2048", 4096, 16),
    "4x8": ("dim=8 acc_rows=8192 bank_rows=4096", 8192, 32),
}


def lower(source, passes):
    return subprocess.run([compiler, "-", *passes], input=source, text=True,
                          capture_output=True, check=True).stdout


def commands(text, function):
    """(name, words, loop depth) of every Gemmini/VPU intrinsic in order."""
    start = re.search(r"llvm\.func @" + function + r"\(", text).start()
    body = text[start:text.find("\n  }", start)]
    constants = dict(re.findall(r"(%\S+) = llvm\.mlir\.constant\((-?\d+) : i64\)",
                                body))
    depth, result = 0, []
    for name, args in re.findall(r'"gemmini\.intr\.chipyard_([a-z_0-9]+)"\(([^)]*)\)',
                                 body):
        words = [int(constants[a.strip()]) if a.strip() in constants else None
                 for a in args.split(",")]
        if name == "vpu_loop_end":
            depth -= 1
        result.append((name, words, depth))
        if name == "vpu_loop_start":
            depth += 1
    return result


def features(stream):
    jobs, spad = [], None
    for name, words, _ in stream:
        if name == "loop_ws_config_spad":
            spad = words[0]
        if name == "loop_ws":
            jobs.append(("QK" if words[1] == 2 else "PV", spad))
    return {
        "jobs": [kind for kind, _ in jobs],
        "slots": sorted({address for kind, address in jobs if kind == "QK"}),
        "reductions": [(name, depth) for name, _, depth in stream
                       if name in ("vpu_reduce_max", "vpu_reduce_sum")],
        "masks": [depth for name, _, depth in stream
                  if name == "vpu_vector_add_vv"],
        "stores": [depth for name, _, depth in stream if name == "vpu_store"],
    }


for target, (geometry, accRows, block) in targets.items():
    lowering = (f"--lower-gemmini=target={target} {geometry} addr_len=32 "
                "elem_t=bf16 acc_t=f32")
    native_source = sections[0 if target == "1x16" else 2]
    explicit_source = sections[1 if target == "1x16" else 3]
    native = features(commands(lower(native_source, [
        f"--convert-linalg-to-gemmini=target={target}" +
        (" fa-q-rows=16 fa-kv-rows=16" if target == "1x16" else ""),
        "--expand-strided-metadata", lowering]), "native"))
    explicit = features(commands(lower(explicit_source, [
        # The explicit blocks unrolled (prefill-loops=false): this check reads
        # the job order from the lowered IR text; prefill-loops.mlir checks the compact form.
        f"--lower-tvela-attention=fusion=true q-block-rows={block} "
        f"kv-block-rows={block} prefill-loops=false", "--canonicalize",
        "--pipeline-tvela-attention",
        "--one-shot-bufferize=bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map",
        f"--convert-linalg-to-gemmini=target={target} acc_t=f32", lowering]),
        "explicit"))
    half = accRows // 2
    for label, path in (("native", native), ("explicit", explicit)):
        assert path["jobs"], f"{target} {label}: no matrix jobs"
        # A single KV block has no slot pair; its score may sit anywhere.
        if path["jobs"].count("QK") > 1:
            assert path["slots"] == [0, half], \
                f"{target} {label}: QK slots {path['slots']} not at 0 / {half}"
        for name, depth in path["reductions"]:
            assert depth >= 2, f"{target} {label}: {name} outside a row loop"
        for depth in path["masks"]:
            assert depth >= 3, f"{target} {label}: mask add outside a row loop"
        print(f"PASS: {target} {label} jobs={''.join(k[0] for k in path['jobs'])} "
              f"slots={path['slots']} reductions={len(path['reductions'])} "
              f"masks={len(path['masks'])}")
    keys = ["jobs", "reductions", "masks"]
    if native["jobs"].count("QK") > 1:
        keys.append("slots")
    for key in keys:
        assert native[key] == explicit[key], \
            f"{target}: {key} differ: native {native[key]} explicit {explicit[key]}"
    print(f"PASS: {target} native and explicit FA share jobs, slots, "
          "reductions and masks")
    assert explicit["stores"] and min(explicit["stores"]) >= 2, \
        f"{target}: explicit move-out outside a row loop {explicit['stores']}"
    # Native: one store per output row (at most inside its column-tile loop).
    rows = 32
    assert len(native["stores"]) == rows and max(native["stores"]) < 2, \
        f"{target}: native move-out changed: {native['stores']}"
    print(f"KNOWN: {target} native move-out issues one store per row "
          f"({rows}); explicit {len(explicit['stores'])} in a row loop")
