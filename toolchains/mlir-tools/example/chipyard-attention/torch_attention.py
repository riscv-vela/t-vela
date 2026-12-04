"""Ordinary PyTorch attention; recognition and fusion happen in the compiler."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import Attention, ProfilerConfig, TARGETS, example_inputs, export_linalg_mlir


class TorchAttention(Attention):
    export_op_name = "tvela.scaled_dot_product_attention"
    external_profile = True
    # Keep these mathematical operations intact until the frontend's pattern
    # recognition runs. They are ordinary PyTorch operators, not custom ops.
    backend_legal_ops = ["aten.matmul", "aten.mm", "aten.bmm",
                         "aten.softmax.int", "aten._softmax",
                         "aten.scaled_dot_product_attention"]

    def __init__(self, target="1x16", profiler=ProfilerConfig(
            profiler_trace=True, cycle_measure=True), style="matmul", causal=False):
        super().__init__(target, profiler, 0)
        self.style = style
        self.causal = causal
        if style not in ("matmul", "sdpa"):
            raise ValueError("style must be matmul or sdpa")
        if style == "matmul" and causal:
            raise ValueError("use style=sdpa for causal attention")

    def forward(self, q, k, v):
        if self.style == "sdpa":
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=self.causal,
                enable_gqa=q.ndim >= 3 and q.shape[-3] != k.shape[-3]).float()
        if q.ndim > 2:
            return torch.stack([self.forward(q[i], k[i], v[i])
                                for i in range(q.shape[0])])
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2))
        probabilities = torch.softmax(scores * (q.shape[-1] ** -0.5), dim=-1)
        return torch.matmul(probabilities, v.float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--runtime", choices=("baremetal", "linux"), default="baremetal")
    parser.add_argument("--style", choices=("matmul", "sdpa"), default="matmul")
    parser.add_argument("--causal", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--sequence", type=int, default=64)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=0)
    parser.add_argument("--query-base", type=int, default=0)
    parser.add_argument("--trace-capacity", type=int, default=4096)
    parser.add_argument("--gemmini-counter", action="store_true")
    parser.add_argument("--cycle-measure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profiler-trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vpu-counters", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.query_base:
        parser.error("ordinary SDPA uses query_base=0; shifted causal masks are not supported")
    kv_heads = args.kv_heads or args.heads
    if kv_heads <= 0 or args.heads <= 0 or args.heads % kv_heads:
        parser.error("heads must be a positive multiple of kv-heads")
    if kv_heads != args.heads and args.style != "sdpa":
        parser.error("native GQA requires --style=sdpa")
    profile = ProfilerConfig(gemmini_counter=args.gemmini_counter,
                             profiler_trace=args.profiler_trace,
                             vpu_counters=args.vpu_counters,
                             trace_capacity=args.trace_capacity,
                             cycle_measure=args.cycle_measure)
    model = TorchAttention(args.target, profile, args.style, args.causal)
    inputs = example_inputs(args.rows, args.sequence, args.dim, heads=args.heads)
    if kv_heads != args.heads:
        inputs = (inputs[0], inputs[1][:kv_heads].contiguous(),
                  inputs[2][:kv_heads].contiguous())
    export_linalg_mlir(model, inputs, args.output,
                       runtime=args.runtime)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
