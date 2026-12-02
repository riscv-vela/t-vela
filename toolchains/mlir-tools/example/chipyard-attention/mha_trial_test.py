"""Llama 2 7B MHA kernel trial: prepared per-head BF16 inputs, one timed interval.

Input preparation is outside the measured workload. All 32 attention heads
are expressed in PyTorch and lowered by the existing T-Vela Makefile/pass flow.
"""

from pathlib import Path
import argparse
import re
import torch
from attention import attention, ProfilerConfig, _add_main, trace_record_bound
from torch_mlir import fx
from torch_mlir.ir import (
    IntegerType,
    IntegerAttr,
    StringAttr,
    MemRefType,
    InsertionPoint,
    Location,
    Operation,
)
from torch_mlir.dialects import arith


class MultiHeadAttention(torch.nn.Module):
    def __init__(self, heads, target, query_base):
        super().__init__()
        self.heads = heads
        self.target = target
        self.query_base = query_base

    def forward(self, *prepared_qkv):
        result = []
        for h in range(self.heads):
            q, k, v = prepared_qkv[3 * h : 3 * h + 3]
            result.append(
                attention(
                    q,
                    k,
                    v,
                    target=self.target,
                    query_base=self.query_base,
                    profiler=ProfilerConfig(profiler_trace=False, cycle_measure=False),
                )
            )
        return tuple(result)


class MultiHeadSelfTest(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        outputs = self.model(*args[:-1])
        reference = args[-1]
        total = None
        for h, y in enumerate(outputs):
            ref = reference[h]
            bad = ((y - ref).abs() > 0.001 + 0.01 * ref.abs()) | (y != y)
            count = torch.sum(bad.to(torch.int32), dtype=torch.int32)
            total = count if total is None else total + count
        return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target", choices=["1x16", "4x8"], required=True)
    p.add_argument("--runtime", choices=["linux", "baremetal"], default="linux")
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--sequence", type=int, default=4096)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--query-base", type=int, default=3840)
    p.add_argument("--trace-capacity", type=int, default=12582912)
    p.add_argument(
        "--cycle-measure", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--profiler-trace", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument(
        "--vpu-counters", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--gemmini-counter", action="store_true")
    a = p.parse_args()
    if (a.rows, a.sequence, a.dim, a.heads, a.query_base) != (256, 4096, 128, 32, 3840):
        p.error("this example uses Q=256, KV=4096, D=128, H=32 and query base 3840")
    torch.set_num_threads(4)
    data = torch.load(a.inputs, map_location="cpu", weights_only=True)
    q, k, v = data["q"], data["k"], data["v"]
    expected = data["expected_fp32"]
    if (
        q.shape != (32, 256, 128)
        or k.shape != (32, 4096, 128)
        or v.shape != k.shape
        or expected.shape != q.shape
    ):
        p.error("the prepared tensors do not match the example geometry")
    if (
        any(t.dtype != torch.bfloat16 for t in (q, k, v))
        or expected.dtype != torch.float32
    ):
        p.error("expected BF16 Q, K, V and an FP32 reference")
    prepared = tuple(t[h].contiguous() for h in range(a.heads) for t in (q, k, v))
    profile = ProfilerConfig(
        gemmini_counter=a.gemmini_counter,
        profiler_trace=a.profiler_trace,
        cycle_measure=a.cycle_measure,
        vpu_counters=a.vpu_counters,
        trace_capacity=a.trace_capacity,
    )
    if a.profiler_trace:
        bound = a.heads * trace_record_bound(a.target, a.rows, a.sequence, a.dim)
        if a.trace_capacity < bound:
            p.error(f"tracing all heads requires at least {bound} records per engine")
    model = MultiHeadAttention(a.heads, a.target, a.query_base).eval()
    module = fx.export_and_import(
        MultiHeadSelfTest(model).eval(),
        *prepared,
        expected,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        decomposition_table={},
        func_name="attention_self_test",
    )
    module.context.allow_unregistered_dialects = True
    with module.context, Location.unknown():
        f = next(
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and str(op.attributes["sym_name"]) == '"attention_self_test"'
        )
        block = f.regions[0].blocks[0]
        ops = list(block.operations)
        kernels = [op for op in ops if op.operation.name == "tvela.attention"]
        if len(kernels) != a.heads:
            raise RuntimeError(
                f"expected {a.heads} attention operations, got {len(kernels)}"
            )
        i64 = IntegerType.get_signless(64)
        attrs = {
            "target": StringAttr.get(a.target),
            "profiler_flags": IntegerAttr.get(i64, profile.flags),
            "trace_capacity": IntegerAttr.get(i64, a.trace_capacity),
        }
        results = [i64]
        if a.profiler_trace:
            results += [MemRefType.get([a.trace_capacity + 1], i64)] * (
                1 if a.target == "1x16" else 4
            )
        with InsertionPoint.at_block_begin(block):
            begin = Operation.create(
                "gemmini.profile_begin", results=results, attributes=attrs
            )
        with InsertionPoint(ops[ops.index(kernels[-1]) + 1]):
            zero = arith.ConstantOp(i64, 0)
            Operation.create(
                "gemmini.profile_end",
                operands=[begin.results[0], zero.result, *list(begin.results)[1:]],
                attributes=attrs,
            )
    _add_main(module, prepared, expected, a.runtime)
    text = str(module)
    # Same torch-mlir/new-MLIR printed-shape compatibility as attention.py;
    # the trial contains no concatenation: its outputs remain a tuple of heads.
    text = re.sub(
        r"(tensor\.expand_shape[^\n]*?) output_shape \[[0-9, ]+\]", r"\1", text
    )
    assert "tensor.concat" not in text, "head-output tuple should need no concatenation"
    a.output.write_text(text + "\n")
    print(
        "RVSS_INPUT model=Llama-2-7B-MHA heads=32 kv_heads=32 head_dim=128 query=256 kv=4096 query_base=3840"
    )
    print(
        "RVSS_MEASUREMENT prepared_input_buffers=true all_heads_one_interval=true output_head_stores_included=true correctness_check_outside_interval=true"
    )
    print("Wrote", a.output)


if __name__ == "__main__":
    main()
