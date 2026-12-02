"""Single Gemmini QK/PV with full-row VPU softmax, expressed in PyTorch."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from attention import ProfilerConfig, example_inputs, export_linalg_mlir


@torch.library.custom_op("tvela::softmax", mutates_args=())
def vpu_softmax(scores: torch.Tensor) -> torch.Tensor:
    """The CPU reference; compilation preserves this op for VPU lowering."""
    if scores.ndim < 1 or scores.dtype != torch.float32 or min(scores.shape) <= 0:
        raise ValueError('VPU softmax requires a nonempty FP32 tensor')
    return torch.softmax(scores, dim=-1)


@vpu_softmax.register_fake
def _vpu_softmax_fake(scores):
    if scores.ndim < 1 or scores.dtype != torch.float32 or min(scores.shape) <= 0:
        raise ValueError('VPU softmax requires a nonempty FP32 tensor')
    return torch.empty_like(scores, memory_format=torch.contiguous_format)


class SingleVpuSoftmaxAttention(torch.nn.Module):
    """Materialize QK, normalize complete score rows on VPU, then run PV.

    QK/PV use the existing BF16-input, FP32-output single matmul lowering.
    Scale and causal mask use ordinary PyTorch operations. VPU softmax writes
    FP32 probabilities; the ordinary BF16 conversion supplies the PV input.
    There is no online softmax, output rescaling, or fused FA scheduling.
    """
    def __init__(self, query_base=0,
                 profiler=ProfilerConfig(profiler_trace=True, cycle_measure=True),
                 stage_cycles=False):
        super().__init__()
        self.query_base, self.profiler = query_base, profiler
        self.stage_cycles = stage_cycles

    def forward(self, q, k, v):
        if q.ndim < 2 or k.ndim != q.ndim or v.ndim != q.ndim:
            raise ValueError('Q, K, V must have matching rank >= 2')
        if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2]:
            raise ValueError('batch and head dimensions must match')
        if q.ndim > 2:
            return torch.stack([self(q[i], k[i], v[i])
                                for i in range(q.shape[0])])
        scores = torch.matmul(q.float(), k.transpose(0, 1).contiguous().float())
        scores = scores * (1.0 / math.sqrt(q.shape[1]))
        row = torch.arange(q.shape[0], device=q.device) + self.query_base
        column = torch.arange(k.shape[0], device=q.device)
        scores = scores.masked_fill(column[None, :] > row[:, None], -math.inf)
        probabilities = vpu_softmax(scores).to(torch.bfloat16)
        return torch.matmul(probabilities.float(), v.float())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=16)
    parser.add_argument('--sequence', type=int, default=32)
    parser.add_argument('--dim', type=int, default=32)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--query-base', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', choices=('baremetal', 'linux'), default='baremetal')
    parser.add_argument('--gemmini-counter', action='store_true')
    parser.add_argument('--cycle-measure', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--stage-cycles', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--profiler-trace', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--vpu-counters', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--trace-capacity', type=int, default=4096)
    args = parser.parse_args()
    if min(args.rows, args.sequence, args.dim, args.heads) <= 0 or not 0 <= args.query_base <= args.sequence - args.rows:
        parser.error('require positive dimensions/heads and 0 <= query-base <= sequence - rows')
    if args.stage_cycles and not args.cycle_measure:
        parser.error('--stage-cycles requires --cycle-measure')
    profile = ProfilerConfig(gemmini_counter=args.gemmini_counter,
                             profiler_trace=args.profiler_trace,
                             vpu_counters=args.vpu_counters,
                             trace_capacity=args.trace_capacity,
                             cycle_measure=args.cycle_measure)
    model = SingleVpuSoftmaxAttention(args.query_base, profile, args.stage_cycles)
    export_linalg_mlir(model,
           example_inputs(args.rows, args.sequence, args.dim, heads=args.heads), args.output,
           profiler=model.profiler, runtime=args.runtime)


if __name__ == '__main__':
    main()
