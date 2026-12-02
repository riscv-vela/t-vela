"""Check ACC A K steps (lower-gemmini acc-a-stride) in the LOOP_WS stream.

Usage: python check-acc-a-k-steps.py acc-a-k-steps.mlir /path/to/npu-opt

An ACC-resident A operand read in K steps keeps its source layout: every
step's LOOP_WS_CONFIG_SPADDR A start is the source base plus the step's K
origin (base + (m_origin * LDA + k_origin) * DIM rows, m_origin = 0 for a
resident job), LOOP_WS_CONFIG_BOUNDS rs1[63:48] carries LDA (the source's
padded K tiles; zero for a single step), the step K sizes add up to the
source K with the K padding on the last step only, the first step
overwrites its output unless an accumulator exists (accumulate bit 0), the
wait event is taken by the first step, and only the last step attaches and
seals the produced event (a shared group admits each step's event on its
own: an earlier producer step could find the event sealed by a later step
admitted while the first one still waited). Without acc-a-stride the same
functions emit no stride bits.

Native and explicit FA each emit PV with Bc = 512 and D = 128. The P
operand stays in the accumulator with its original Bc row stride.
"""
import re
import subprocess
import sys
from pathlib import Path

fixture, compiler = sys.argv[1:]
sections = Path(fixture).read_text().split("// -----")
targets = {
    "1x16": ("dim=16 acc_rows=4096 bank_rows=2048", 16, 2048),
    "4x8": ("dim=8 acc_rows=8192 bank_rows=4096", 8, 4096),
}
def lower(source, passes):
    result = subprocess.run([compiler, "-", *passes], input=source, text=True,
                            capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr)
    return result.stdout


def steps(text, function):
    """LOOP_WS steps of `function`: [(members, run)], each member a dict of
    command name -> (rs1, rs2) (None for an execution-time word)."""
    start = re.search(r"llvm\.func @" + function + r"\(", text).start()
    body = text[start:text.find("\n  }", start)]
    constants = dict(re.findall(
        r"(%\S+) = llvm\.mlir\.constant\((-?\d+) : i64\)", body))
    result, members, member = [], [], None
    for name, args in re.findall(
            r'"gemmini\.intr\.chipyard_(loop_ws[a-z_]*)"\(([^)]*)\)', body):
        words = [int(constants[a.strip()]) % (1 << 64)
                 if a.strip() in constants else None
                 for a in args.split(",")][:2]
        if name == "loop_ws_config_spad":
            member = {}
            members.append(member)
        if name == "loop_ws":
            result.append((members, tuple(words)))
            members = []
            continue
        member[name[len("loop_ws_config_"):]] = tuple(words)
    return result


def acc_a_jobs(stream):
    """Group ACC A steps (A DRAM address 0) into jobs: a job ends at a
    sealed step, a host-A step, or where the next A start does not follow
    the previous step's K tiles."""
    jobs, current, follows = [], [], None
    for members, run in stream:
        if members[0]["addrs_ab"][0] != 0:
            if current:
                jobs.append(current)
            current, follows = [], None
            continue
        start = members[0]["spad"][1] & 0xFFFF
        if current and start != follows:
            jobs.append(current)
            current = []
        current.append((members, run))
        follows = start + (members[0]["bounds"][1] >> 32 & 0xFFFF) * dim_of[0]
        if run[0] >> 7 & 1:
            jobs.append(current)
            current, follows = [], None
    if current:
        jobs.append(current)
    return jobs


dim_of = [0]


def check_job(label, job, dim, ldas, first_accumulate=False):
    """One ACC A job of len(job) K steps over a source of `ldas` K tiles."""
    base = job[0][0][0]["spad"][1] & 0xFFFF
    origin = 0
    for index, (members, run) in enumerate(job):
        pads, sizes = members[0]["bounds"]
        k, pad_k = sizes >> 32 & 0xFFFF, pads >> 32 & 0xFFFF
        expect_stride = ldas if len(job) > 1 else 0
        for member in members:
            assert member["spad"][1] & 0xFFFF == base + origin * dim, \
                f"{label}: step {index} A start {member['spad'][1] & 0xFFFF} " \
                f"!= {base} + {origin} * {dim}"
            assert member["bounds"][0] >> 48 == expect_stride, \
                f"{label}: step {index} stride {member['bounds'][0] >> 48} " \
                f"!= {expect_stride}"
        last = index + 1 == len(job)
        assert last or pad_k == 0, f"{label}: K padding before the last step"
        accumulate = run[0] & 1
        assert accumulate == (index > 0 or first_accumulate), \
            f"{label}: step {index} accumulate bit {accumulate}"
        assert bool(run[0] >> 7 & 1) == (last and bool(run[0] >> 6 & 1)), \
            f"{label}: step {index} seal bit"
        assert last or not (run[0] >> 6 & 1 or run[0] >> 39 & 1), \
            f"{label}: step {index} attaches the produced event before the last step"
        assert not (run[0] >> 38 & 1) or index == 0, \
            f"{label}: step {index} waits (only the first step may)"
        origin += k
    assert origin == ldas, f"{label}: K steps cover {origin} of {ldas} tiles"
    return [members[0]["bounds"][1] >> 32 & 0xFFFF for members, _ in job]


for target, (geometry, dim, bank) in targets.items():
    dim_of[0] = dim
    # Attention PV: Bc = 512 at D = 128 needs two V parts per KV block.
    lowering = (f"--lower-gemmini=target={target} {geometry} addr_len=32 "
                "elem_t=bf16 acc_t=f32 acc-a-stride=true")
    native = lower(sections[0].replace("TARGET", target), [
        f"--convert-linalg-to-gemmini=target={target} fa-q-rows=32 "
        "fa-kv-rows=512", "--expand-strided-metadata", lowering])
    explicit = lower(sections[1], [
        "--lower-tvela-attention=fusion=true q-block-rows=32 "
        "kv-block-rows=512", "--canonicalize", "--pipeline-tvela-attention",
        "--one-shot-bufferize=bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map",
        f"--convert-linalg-to-gemmini=target={target} acc_t=f32", lowering])
    for label, text, function in (("native", native, "native"),
                                  ("explicit", explicit, "explicit")):
        jobs = acc_a_jobs(steps(text, function))
        # Query blocks of 32 rows (two row tiles on 1x16) end at keys 788
        # and 796 (native: causal, query_base 756; explicit: all keys); each
        # has a full and a tail KV block. Each PV accumulates into its query
        # block's rescaled O except the first.
        blocks = [512, (788 if label == "native" else 796) - 512, 512,
                  796 - 512]
        assert len(jobs) == len(blocks), \
            f"{target} {label}: {len(jobs)} PV jobs, expected {len(blocks)}"
        for index, (job, keys) in enumerate(zip(jobs, blocks)):
            tiles = -(-keys // dim)
            sizes = check_job(f"{target} {label} PV{index}", job, dim, tiles,
                              first_accumulate=index % 2 == 1)
            assert len(sizes) == 2, f"{target} {label} PV{index}: {sizes}"
            print(f"PASS: {target} {label} PV{index} K steps {sizes} of "
                  f"{tiles} tiles")
