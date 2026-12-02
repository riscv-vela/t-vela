"""Generate the BF16 tensors and FP32 reference for the Llama 2 7B attention example."""

import argparse
from pathlib import Path

import torch

from attention import Attention, ProfilerConfig, example_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    q, k, v = example_inputs(256, 4096, 128, seed=7, heads=32)
    model = Attention(
        "1x16", ProfilerConfig(profiler_trace=False, cycle_measure=False), 3840
    )
    with torch.no_grad():
        reference = model.eval()(q, k, v)
    torch.save({"q": q, "k": k, "v": v, "expected_fp32": reference}, args.output)


if __name__ == "__main__":
    main()
