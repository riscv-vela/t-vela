# Chipyard BF16 attention

T-Vela compiles PyTorch attention to a RISC-V ELF for a Rocket CPU, Gemmini and a VPU. The CPU issues matrix and vector instructions. Gemmini computes the QK and PV products with BF16 inputs and FP32 accumulation. Fused attention keeps scores and the accumulated output in accelerator memory. The VPU performs online softmax, rescales the output between KV blocks, and normalizes and stores each completed query block.

## Build

Build the T-Vela tools and the pinned torch-mlir frontend as described in the [main README](../../../../README.md). Run the commands below from this example directory. Set `RISCV_BIN` to the directory containing the RISC-V cross compiler if using a standalone checkout. Use `RUNTIME=linux` for a Linux guest or `RUNTIME=baremetal` for an HTIF target.

~~~bash
make MODEL=torch-sdpa TARGET=1x16 RUNTIME=linux HEADS=2 ROWS=32 SEQUENCE=64 DIM=64 \
  Q_BLOCK_ROWS=16 KV_BLOCK_ROWS=32 FUSE_ATTENTION=1 PIPELINED=1 PREFILL_LOOPS=0 \
  PROFILER_TRACE=0 CYCLE_MEASURE=1
~~~

The build writes `attention.elf` and the intermediate tensor, Gemmini and LLVM IR to `build/<TARGET>-<MODEL>/`. Override `BUILD_DIR` to keep multiple configurations.

| Model | PyTorch input |
| --- | --- |
| `torch-sdpa` | Static `torch.nn.functional.scaled_dot_product_attention` with zero dropout and optional causal masking. Set `KV_HEADS` to a divisor of `HEADS` for grouped-query attention. |
| `torch-attention` | Scaled `Q @ K.transpose(-2, -1)`, last-axis softmax, and `P @ V`. |
| `fa` | Native causal `tvela::attention`. `QUERY_BASE` gives the position of the first query in the KV sequence. |
| `llama2-mha` | Llama 2 7B attention geometry with 32 query heads, 32 KV heads and head dimension 128. The example prepares deterministic BF16 tensors and a PyTorch reference for a 256-query window ending at KV position 4095. |
| `vpu-softmax` | Single-Gemmini QK, full-row VPU softmax and PV. |

Tensor axes are heads, sequence and head dimension. `ROWS` counts query tokens and `SEQUENCE` counts KV tokens. An ordinary PyTorch attention expression is recognized by torch-mlir as `tvela.scaled_dot_product_attention`. The attention pass selects host intermediates or blocked online softmax. In the latter form the scheduler can issue independent Gemmini and VPU work early. The native operator already expresses fused attention and lowers to `gemmini.attention`. Both paths emit RISC-V instructions through T-Vela's LLVM backend.

## Target and scheduling options

| Option | Effect |
| --- | --- |
| `TARGET=1x16` or `4x8` | Select one 16×16 Gemmini array or four 8×8 arrays sharing accelerator memory. |
| `FUSE_ATTENTION=0/1` | For ordinary PyTorch inputs, choose separate QK, full-row softmax and PV with host intermediates, or blocked online softmax. |
| `PIPELINED=0/1` | For fused attention, issue one KV block's stages in order or overlap eligible matrix and vector stages from adjacent blocks. |
| `Q_BLOCK_ROWS`, `KV_BLOCK_ROWS` | Set the query and KV block lengths. A value of zero selects the lowering's default. |
| `PREFILL_LOOPS=0/1` | For ordinary fused prefill, emit explicit stages or use compact loops. Use explicit stages for whole-call profiling of multi-head prefill. |
| `EVENT_IDS`, `VPU_LOOP_ENTRIES`, `VPU_BF16_STORE`, `ACC_A_STRIDE` | Match the event count, VPU loop capacity and instruction capabilities of the selected hardware. |

For example, this builds the native 32-head attention kernel for four Gemmini arrays. Its input preparation and numerical check run outside the whole-attention timer.

~~~bash
make MODEL=llama2-mha TARGET=4x8 RUNTIME=linux PIPELINED=1 \
  VPU_LOOP_ENTRIES=512 EVENT_IDS=16 ACC_MODE_POLICY=resident-add \
  PROFILER_TRACE=0 CYCLE_MEASURE=1
~~~

## Profiling

| Option | Measurement |
| --- | --- |
| `PROFILER_TRACE=1` | Starts and stops the hardware profiler, then writes one CSV row per Gemmini load, execute or store event. The fields are engine, event type, start cycle and end cycle. |
| `CYCLE_MEASURE=1` | Reads the CPU cycle counter around the attention interval, including the final completion fence. |
| `GEMMINI_COUNTER=1` | Reads the Gemmini performance counters. |
| `VPU_COUNTERS=1` | Reads the VPU performance counters. |

Set each option to zero to disable its measurement. Tracing requires profiler-capable hardware. `TRACE_CAPACITY` counts 64-bit records per Gemmini engine. The frontend checks the requested capacity against a bound for the input shape. For the native 32-head single-Gemmini example use `TRACE_CAPACITY=12582912` when tracing. The whole-call profile uses one begin/end pair for all heads. Complete runs print `TVELA_CHECK mismatches=0` when the accelerator output passes the PyTorch reference check.

## Standalone VPU kernels

`MODEL=vpu-kernels` compiles a vector operation independently of attention. The frontend exports a typed T-Vela operation, bufferization assigns its input and output buffers, and the Gemmini lowering emits the VPU instructions. Standalone examples produce `vpu.elf`.

~~~bash
make MODEL=vpu-kernels TARGET=1x16 VPU_KERNEL=rms_norm VPU_NATIVE_TORCH=1 ROWS=3 DIM=64
~~~

| Family | Values of `VPU_KERNEL` |
| --- | --- |
| Activations and arithmetic | `relu`, `sigmoid`, `tanh`, `gelu`, `silu`, `swiglu`, `neg`, `add`, `mul` |
| Normalization | `rms_norm`, `final_norm`, `batch_norm`, `softmax` |
| Position encoding and data movement | `rope`, `rope_neox`, `copy`, `permute` |

These examples use static FP32 tensors. Binary arithmetic takes equal-shape operands. RMSNorm and softmax operate on the last axis. BatchNorm uses inference statistics. The custom GELU implements `x * sigmoid(1.702*x)`. `VPU_NATIVE_TORCH=1` exercises standard PyTorch operators supported by the frontend, including weighted RMSNorm, SiLU and last-axis softmax.
