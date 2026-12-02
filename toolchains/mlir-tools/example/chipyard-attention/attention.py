"""PyTorch frontend for the Chipyard BF16 Gemmini / FP32 VPU targets.

Like the upstream ternary example, this uses a preserved torch.library op,
torch-mlir Linalg export, and T-Vela target lowering. No C program is generated.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import torch

# Trace buffer sizing for the existing, unmodified Gemmini profiler.
#
# The profiler writes at most one 64-bit record per completed move/compute
# command. It has no buffer-capacity input and cannot stop at a software limit.
#
# The compiler uses the original FlashAttention block scheduler. Each QK/PV
# phase contains at most ceil(M/DIM)*ceil(S/DIM)*ceil(D/DIM) tile products.
# Loads, preload/compute, and output transfers fit within six records per
# product for either multiplication. Both phases therefore fit within twelve
# records per tile product. This entire bound is allocated to every engine;
# collective partitioning is not assumed to divide traffic evenly.
# Counting masked future keys and commands that do not emit records makes this
# a conservative allocation, independent of trace drops under queue pressure.
#
# Full query and KV blocks are DIM-aligned, so subdividing the matrices does
# not increase the number of padded tile products. This bound applies to the
# native contiguous BF16 attention schedule, with no other concurrent
# accelerator operation in the profiling interval.
# Each attention invocation stops and drains tracing before reusing its buffer.

TRACE_RECORDS_PER_TILE_PRODUCT = 12
TARGET_DIMS = {"1x16": 16, "4x8": 8}


def validate_trace_capacity(capacity: int) -> None:
    """Check representability of a uint64 array plus its guard record.

    The original profiler receives only the array address. There is no
    hardware record-count limit; memory allocation determines buffer size.
    """
    if (type(capacity) is not int or capacity <= 0
            or capacity > ((1 << 63) - 1) // 8 - 1):
        raise ValueError("trace_capacity must be a positive integer whose uint64 "
                         "buffer and guard fit signed 64-bit addressing")


def trace_record_bound(target: str, rows: int, sequence: int, dim: int) -> int:
    """Conservative record capacity per engine, with arbitrary-precision math."""
    block = TARGET_DIMS[target]
    if any(not isinstance(n, int) or not 1 <= n <= 2147483647
           for n in (rows, sequence, dim)):
        raise ValueError("attention dimensions must fit positive signed 32-bit integers")
    bound = TRACE_RECORDS_PER_TILE_PRODUCT
    for n in (rows, sequence, dim):
        bound *= (n + block - 1) // block
    return bound



TARGETS = {"1x16": 0, "4x8": 1}


@dataclass(frozen=True)
class ProfilerConfig:
    """Hardware instrumentation configured as part of the PyTorch program.

    Trace requires the matching *ProfilerRocketConfig bitstream/simulator.
    gemmini_counter, profiler_trace, vpu_counters, and cycle_measure each
    select an independent measurement; cycle_measure reads the CPU cycle CSR.
    The existing profiler has no hardware capacity limit. Trace capacity must
    cover the conservative record bound for this attention shape; insufficient
    buffers are rejected before tracing starts. funct23 uses only its address.
    """

    gemmini_counter: bool = False
    profiler_trace: bool = False
    vpu_counters: bool = False
    trace_capacity: int = 4096
    cycle_measure: bool = False

    def __post_init__(self):
        validate_trace_capacity(self.trace_capacity)

    @property
    def flags(self) -> int:
        return ((1 if self.gemmini_counter else 0)
                | (2 if self.profiler_trace else 0)
                | (4 if self.vpu_counters else 0)
                | (8 if self.cycle_measure else 0))


def _validate(q, k, v, target, query_base, scale, profiler_flags, trace_capacity):
    if target not in (0, 1):
        raise ValueError("target must be 1x16 or 4x8")
    if any(t.dtype != torch.bfloat16 or t.ndim != 2 for t in (q, k, v)):
        raise ValueError("attention requires rank-2 BF16 Q, K, V")
    if any(not t.is_contiguous() for t in (q, k, v)):
        raise ValueError("attention requires contiguous Q, K, V")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q, K, V must use the same device")
    if q.shape[1] != k.shape[1] or tuple(k.shape) != tuple(v.shape):
        raise ValueError("expected Q[M,D] and K,V[S,D] with equal head dimensions")
    if min(*q.shape, *k.shape) <= 0 or query_base < 0 or query_base + q.shape[0] > k.shape[0]:
        raise ValueError("require nonempty tensors and 0 <= query_base <= S-M")
    if max(*q.shape, *k.shape) > 2147483647:
        raise ValueError("attention dimensions must fit positive signed 32-bit integers")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    if not 0 <= profiler_flags <= 15:
        raise ValueError("invalid profiler flags")
    validate_trace_capacity(trace_capacity)
    if profiler_flags & 2:
        bound = trace_record_bound("1x16" if target == 0 else "4x8",
                                   q.shape[0], k.shape[0], q.shape[1])
        if trace_capacity < bound:
            raise ValueError(f"trace_capacity must be at least {bound} records per engine "
                             "for this shape; the existing profiler has no hardware limit")


@torch.library.custom_op("tvela::attention", mutates_args=())
def _attention_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  target: int, query_base: int, scale: float,
                  profiler_flags: int, trace_capacity: int) -> torch.Tensor:
    _validate(q, k, v, target, query_base, scale, profiler_flags, trace_capacity)
    rows = torch.arange(q.shape[0], device=q.device) + query_base
    columns = torch.arange(k.shape[0], device=q.device)
    mask = columns.unsqueeze(0) <= rows.unsqueeze(1)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(scores.masked_fill(~mask, -math.inf), dim=-1), v.float())


@_attention_op.register_fake
def _attention_fake(q, k, v, target, query_base, scale, profiler_flags, trace_capacity):
    _validate(q, k, v, target, query_base, scale, profiler_flags, trace_capacity)
    return torch.empty((q.shape[0], v.shape[1]), dtype=torch.float32, device=q.device)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
              target: str = "1x16", query_base: int = 0,
              scale: float | None = None, is_causal: bool = True,
              profiler: ProfilerConfig = ProfilerConfig(profiler_trace=True, cycle_measure=True)) -> torch.Tensor:
    """Causal attention, BF16 inputs and FP32 output, optionally batched.

    Leading batch/head dimensions must match. query_base supports decode and
    chunked prefill. Dropout, arbitrary masks, GQA, and dynamic shapes are not
    part of this target's initial contract.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose {tuple(TARGETS)}")
    if not is_causal:
        raise ValueError("the accelerator lowering currently supports causal attention only")
    if q.ndim < 2 or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError("Q, K, V must have matching rank >= 2")
    if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2]:
        raise ValueError("batch and head dimensions must match")
    if q.ndim > 2:
        return torch.stack([
            attention(q[i], k[i], v[i], target=target, query_base=query_base,
                      scale=scale, profiler=profiler)
            for i in range(q.shape[0])
        ])
    scale = float(scale if scale is not None else q.shape[-1] ** -0.5)
    return _attention_op(q, k, v, TARGETS[target], query_base, scale,
                         profiler.flags, profiler.trace_capacity)


class Attention(torch.nn.Module):
    def __init__(self, target="1x16", profiler=ProfilerConfig(profiler_trace=True, cycle_measure=True), query_base=0):
        super().__init__()
        self.target, self.profiler, self.query_base = target, profiler, query_base

    def forward(self, q, k, v):
        return attention(q, k, v, target=self.target, profiler=self.profiler,
                         query_base=self.query_base)


class AttentionSelfTest(torch.nn.Module):
    def __init__(self, model, atol, rtol):
        super().__init__()
        self.model, self.atol, self.rtol = model, atol, rtol

    def forward(self, q, k, v, expected):
        actual = self.model(q, k, v)
        failures = ((actual - expected).abs() > self.atol + self.rtol * expected.abs()) | (actual != actual)
        return torch.sum(failures.to(torch.int32), dtype=torch.int32)


def _add_main(module, inputs, expected, runtime):
    """Embed PyTorch-produced test tensors and main directly in MLIR."""
    import numpy as np
    from torch_mlir.dialects import arith, func, llvm, tensor
    from torch_mlir.ir import (Attribute, DenseElementsAttr, F32Type, InsertionPoint,
                               IntegerType, Location, Module, RankedTensorType)

    def bf16_literal(t):
        bits = t.detach().cpu().contiguous().view(torch.uint16).tolist()
        def nested(x):
            if isinstance(x, list):
                return "[" + ", ".join(nested(v) for v in x) + "]"
            return f"0x{x:04X}"
        shape = "x".join(str(x) for x in t.shape)
        return Attribute.parse(f"dense<{nested(bits)}> : tensor<{shape}xbf16>")

    with module.context, Location.unknown():
        i32 = IntegerType.get_signless(32)
        status_type = RankedTensorType.get((), i32)
        # Keep diagnostics in the compiler input too: the only final object is
        # attention.o, linked with the selected runtime libraries. No C wrapper or
        # separately compiled LLVM accelerator adapter is needed.
        diagnostics = Module.parse(r'''module {
          llvm.mlir.global private constant @tvela_check_format("TVELA_CHECK mismatches=%d\0A\00")
          llvm.func @printf(!llvm.ptr, ...) -> i32
          func.func private @tvela_report_mismatches(%count: i32) -> i32 {
            %format = llvm.mlir.addressof @tvela_check_format : !llvm.ptr
            %printed = llvm.call @printf(%format, %count) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
            %zero = arith.constant 0 : i32
            %failed = arith.cmpi ne, %count, %zero : i32
            %status = arith.extui %failed : i1 to i32
            return %status : i32
          }
        }''')
        for operation in list(diagnostics.body.operations):
            operation.operation.detach_from_parent()
            module.body.append(operation)
        if runtime == "linux":
            # Pin current and future pages before accelerator DMA, as in the
            # existing Gemmini Linux tests. Use libc directly; no C wrapper.
            linux = Module.parse(r'''module {
              llvm.mlir.global private constant @tvela_mlock_error("mlockall\00")
              llvm.func @mlockall(i32) -> i32
              llvm.func @perror(!llvm.ptr)
              llvm.func @exit(i32)
              func.func private @tvela_lock_memory() {
                %flags = arith.constant 3 : i32
                %status = llvm.call @mlockall(%flags) : (i32) -> i32
                %zero = arith.constant 0 : i32
                %failed = arith.cmpi ne, %status, %zero : i32
                scf.if %failed {
                  %message = llvm.mlir.addressof @tvela_mlock_error : !llvm.ptr
                  llvm.call @perror(%message) : (!llvm.ptr) -> ()
                  %code = arith.constant 73 : i32
                  llvm.call @exit(%code) : (i32) -> ()
                }
                return
              }
            }''')
            for operation in list(linux.body.operations):
                operation.operation.detach_from_parent()
                module.body.append(operation)
        with InsertionPoint(module.body):
            main = func.FuncOp("main", ([], [i32]))
            with InsertionPoint(main.add_entry_block()):
                if runtime == "linux":
                    func.CallOp([], "tvela_lock_memory", [])
                values = []
                for t in inputs:
                    attr = bf16_literal(t)
                    values.append(arith.ConstantOp(attr.type, attr).result)
                array = np.asarray(expected.detach().cpu().numpy(), dtype=np.float32)
                ty = RankedTensorType.get(array.shape, F32Type.get())
                attr = DenseElementsAttr.get(array, type=F32Type.get(), shape=array.shape)
                values.append(arith.ConstantOp(ty, attr).result)
                call = func.CallOp([status_type], "attention_self_test", values)
                status = tensor.ExtractOp(call.result, [], results=[i32])
                checked = func.CallOp([i32], "tvela_report_mismatches", [status.result])
                func.ReturnOp([checked.result])


def export_linalg_mlir(model: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: Path,
           *, atol: float = 0.04, rtol: float = 0.04,
           profiler: ProfilerConfig | None = None, runtime: str = "baremetal"):
    """Compile a PyTorch module to Linalg/T-Vela with a self-test.

    The tolerance accommodates BF16 probabilities in the accelerator's PV
    stage. NaN always fails. Inputs and CPU reference are embedded as constants;
    the exported function remains a separate, callable model implementation.
    """
    from torch_mlir import fx
    if runtime not in ("baremetal", "linux"):
        raise ValueError("runtime must be baremetal or linux")
    if len(inputs) != 3 or any(t.dtype != torch.bfloat16 for t in inputs):
        raise ValueError("provide exactly three BF16 tensors (Q, K, V)")
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    with torch.no_grad():
        expected = model.eval()(*inputs)
    if not torch.isfinite(expected).all():
        raise ValueError("the CPU attention reference must be finite")
    module = fx.export_and_import(
        AttentionSelfTest(model, atol, rtol).eval(), *inputs, expected,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        decomposition_table={}, func_name="attention_self_test",
        backend_legal_ops=getattr(model, "backend_legal_ops", None),
    )
    if profiler is not None and inputs[0].ndim > 2:
        # The single host-output matmul requires identity-layout buffers.
        # Head slices are contiguous views with offsets; use standard
        # bufferization allocations to materialize their BF16 contents.
        from torch_mlir.dialects import bufferization
        from torch_mlir.ir import BF16Type, InsertionPoint, RankedTensorType
        with module.context:
            function = next(op for op in module.body.operations
                            if op.operation.name == "func.func"
                            and str(op.attributes["sym_name"]) == '"attention_self_test"')
            operations = list(function.regions[0].blocks[0].operations)
            for index, op in enumerate(operations):
                if op.operation.name != "tensor.collapse_shape":
                    continue
                source = op.results[0]
                ty = RankedTensorType(source.type)
                if ty.rank != 2 or ty.element_type != BF16Type.get():
                    continue
                with InsertionPoint(operations[index + 1]), op.location:
                    copied = bufferization.AllocTensorOp(ty, [], copy=source)
                source.replace_all_uses_with(copied.result)
                copied.operation.operands[0] = source
    fused = isinstance(model, Attention)
    profile = profiler if profiler is not None else (
        model.profiler if fused and (inputs[0].ndim > 2 or getattr(model, "external_profile", False)) else None)
    if profile is not None and profile.flags:
        # One profiling interval covers all heads, before output validation.
        # Fused heads use this interval instead of starting their own trace.
        from torch_mlir.dialects import arith
        from torch_mlir.ir import (IntegerAttr, IntegerType, InsertionPoint,
                                   Location, MemRefType, Operation, StringAttr)
        heads = math.prod(inputs[0].shape[:-2])
        target = model.target if fused else "1x16"
        if profile.profiler_trace:
            bound = heads * trace_record_bound(target, inputs[0].shape[-2],
                                               inputs[1].shape[-2], inputs[0].shape[-1])
            if profile.trace_capacity < bound:
                raise ValueError(f"trace_capacity must be at least {bound} records per engine")
        module.context.allow_unregistered_dialects = True
        with module.context, Location.unknown():
            function = next(op for op in module.body.operations
                            if op.operation.name == "func.func"
                            and str(op.attributes["sym_name"]) == '"attention_self_test"')
            block = function.regions[0].blocks[0]
            operations = list(block.operations)
            name = getattr(model, "export_op_name", "tvela.attention") if fused else "linalg.matmul"
            accelerators = [op for op in operations if op.operation.name == name]
            expected_accelerators = heads if fused else 2 * heads
            batched_sdpa = (name == "tvela.scaled_dot_product_attention" and
                            len(accelerators) == 1)
            if len(accelerators) != expected_accelerators and not batched_sdpa:
                raise ValueError("profiling requires one attention or two matmuls per head")
            i64 = IntegerType.get_signless(64)
            if fused and not getattr(model, "external_profile", False):
                for op in accelerators:
                    op.attributes["profiler_flags"] = IntegerAttr.get(i64, 0)
            attributes = {
                "target": StringAttr.get(target),
                "profiler_flags": IntegerAttr.get(i64, profile.flags),
                "trace_capacity": IntegerAttr.get(i64, profile.trace_capacity),
            }
            results = [i64]
            if profile.profiler_trace:
                results.extend([MemRefType.get([profile.trace_capacity + 1], i64)] *
                               (4 if target == "4x8" else 1))
            with InsertionPoint.at_block_begin(block):
                begin = Operation.create("gemmini.profile_begin", results=results,
                                         attributes=attributes)
            with InsertionPoint(operations[operations.index(accelerators[-1]) + 1]):
                status = arith.ConstantOp(i64, 0)
                Operation.create("gemmini.profile_end",
                                 operands=[begin.results[0], status.result,
                                           *list(begin.results)[1:]],
                                 attributes=attributes)
            if getattr(model, "stage_cycles", False):
                if fused or not profile.cycle_measure:
                    raise ValueError("stage timing requires single VPU softmax and cycle_measure")
                from torch_mlir.dialects import llvm
                from torch_mlir.ir import (BF16Type, FlatSymbolRefAttr, Module,
                                           RankedTensorType, Type, TypeAttr)
                softmaxes = [op for op in operations
                            if op.operation.name == "tvela.softmax"]
                if len(softmaxes) != heads:
                    raise ValueError("stage timing requires one VPU softmax per head")
                labels = ("qk_prepare", "qk", "scale_mask", "softmax",
                          "bf16", "pv_prepare", "pv")
                declarations = Module.parse(r'''module {
                  llvm.func @llvm.readcyclecounter() -> i64
                }''')
                for operation in list(declarations.body.operations):
                    operation.operation.detach_from_parent()
                    module.body.append(operation)
                elapsed = [[] for _ in labels]
                for head, softmax in enumerate(softmaxes):
                    qk, pv = accelerators[2 * head:2 * head + 2]
                    conversion = [op for op in operations
                                  if op.operation.name == "linalg.generic"
                                  and op.operands[0] == softmax.results[0]
                                  and RankedTensorType(op.results[0].type).element_type == BF16Type.get()]
                    if len(conversion) != 1:
                        raise ValueError("stage timing requires one FP32-to-BF16 probability conversion")
                    # Keep CPU input preparation separate from QK/PV, and
                    # print only after the complete profiling interval. The
                    # matmul/softmax lowerings supply completion fences.
                    # Sum matching intervals across all heads.
                    prepare = operations[0] if head == 0 else operations[
                        operations.index(accelerators[2 * head - 1]) + 1]
                    checkpoints = [prepare, qk, operations[operations.index(qk) + 1],
                                   softmax, operations[operations.index(softmax) + 1],
                                   operations[operations.index(conversion[0]) + 1],
                                   pv,
                                   status.operation if head == heads - 1 else
                                   operations[operations.index(pv) + 1]]
                    timestamps = []
                    for checkpoint in checkpoints:
                        with InsertionPoint(checkpoint):
                            llvm.FenceOp(llvm.AtomicOrdering.seq_cst)
                            tick = llvm.CallOp(i64, [], [], [], callee="llvm.readcyclecounter")
                            llvm.FenceOp(llvm.AtomicOrdering.seq_cst)
                        timestamps.append(tick.result)
                    for index in range(len(labels)):
                        elapsed[index].append((timestamps[index], timestamps[index + 1]))
                ptr = Type.parse("!llvm.ptr")
                printf_type = TypeAttr.get(Type.parse("!llvm.func<i32 (ptr, ...)>"))
                with InsertionPoint(operations[operations.index(accelerators[-1]) + 1]):
                    for label, intervals in zip(labels, elapsed):
                        cycles = arith.SubIOp(intervals[0][1], intervals[0][0]).result
                        for first, last in intervals[1:]:
                            cycles = arith.AddIOp(cycles, arith.SubIOp(last, first).result).result
                        symbol = "__tvela_stage_" + label
                        declaration = Module.parse(
                            'module { llvm.mlir.global private constant @' + symbol +
                            '("TVELA_STAGE ' + label + r' cycles=%lu\0A\00") }')
                        global_op = declaration.body.operations[0]
                        global_op.operation.detach_from_parent()
                        module.body.append(global_op)
                        address = Operation.create("llvm.mlir.addressof", results=[ptr],
                                                   attributes={"global_name": FlatSymbolRefAttr.get(symbol)})
                        llvm.CallOp(IntegerType.get_signless(32), [address.results[0], cycles],
                                    [], [], callee="printf", var_callee_type=printf_type)
    _add_main(module, inputs, expected, runtime)
    module.operation.verify()
    output.parent.mkdir(parents=True, exist_ok=True)
    return write_linalg_mlir(module, output)


def write_linalg_mlir(module, output):
    """Save tensor IR in the pinned backend's assembly syntax."""
    output.parent.mkdir(parents=True, exist_ok=True)
    # Adapt the pinned frontend's tensor assembly to the backend MLIR version.
    from torch_mlir.dialects import tensor
    from torch_mlir.ir import (DenseI64ArrayAttr, InsertionPoint, IntegerAttr,
                               Operation, RankedTensorType)
    import re

    operations = []

    def collect(op):
        for region in op.regions:
            for block in region.blocks:
                for child in list(block.operations):
                    collect(child.operation)
        operations.append(op)

    collect(module.operation)
    expansion_count = 0
    with module.context:
        for op in operations:
            if op.name == "tensor.expand_shape":
                result = RankedTensorType(op.results[0].type)
                if not result.has_static_shape or len(op.operands) != 1:
                    raise ValueError("backend requires statically shaped tensor.expand_shape")
                if "static_output_shape" in op.attributes:
                    dimensions = tuple(DenseI64ArrayAttr(op.attributes["static_output_shape"]))
                    if dimensions != tuple(result.shape):
                        raise ValueError("expand_shape output dimensions disagree with its result type")
                expansion_count += 1
            if op.name != "tensor.concat":
                continue
            result_type = RankedTensorType(op.results[0].type)
            axis = IntegerAttr(op.attributes["dim"]).value
            sources = list(op.operands)
            if not result_type.has_static_shape or not 0 <= axis < result_type.rank or not sources:
                raise ValueError("backend requires a static nonempty tensor.concat with a valid dimension")
            shape = tuple(result_type.shape)
            source_shapes = []
            for source in sources:
                source_type = RankedTensorType(source.type)
                source_shape = tuple(source_type.shape)
                if (not source_type.has_static_shape or source_type.rank != result_type.rank
                        or source_type.element_type != result_type.element_type
                        or any(a != b for i, (a, b) in enumerate(zip(source_shape, shape)) if i != axis)):
                    raise ValueError("concat source shape/type is incompatible with its result")
                source_shapes.append(source_shape)
            if sum(source_shape[axis] for source_shape in source_shapes) != shape[axis]:
                raise ValueError("concat dimensions do not sum to the result dimension")
            with InsertionPoint(op), op.location:
                value = Operation.create("tensor.empty", results=[result_type]).results[0]
                offset = 0
                for source, source_shape in zip(sources, source_shapes):
                    offsets = [0] * result_type.rank
                    offsets[axis] = offset
                    value = tensor.InsertSliceOp(
                        source, value, [], [], [], static_offsets=offsets,
                        static_sizes=source_shape, static_strides=[1] * result_type.rank,
                        results=[result_type]).result
                    offset += source_shape[axis]
                op.results[0].replace_all_uses_with(value)
            op.erase()
        module.operation.verify()
        # Keep custom assembly for other operations: generic printing exposes
        # newer default attributes such as arith.overflow<none>, also absent
        # in the pinned backend. All matches below correspond to expansions
        # whose operands, dimensions and result types were checked above.
        text, replaced = re.subn(
            r"(\btensor\.expand_shape[^\n]*?) output_shape \[[0-9, ]+\]",
            r"\1", str(module))
        if replaced != expansion_count:
            raise ValueError("unexpected expand_shape assembly; refusing an unchecked compatibility rewrite")
    output.write_text(text + "\n", encoding="utf-8")
    return module


def example_inputs(rows=16, sequence=32, dim=32, seed=7, heads=1):
    if type(heads) is not int or heads <= 0:
        raise ValueError("heads must be a positive integer")
    generator = torch.Generator().manual_seed(seed)
    prefix = (heads,) if heads > 1 else ()
    return tuple((torch.randn(shape, generator=generator) * 0.5).to(torch.bfloat16)
                 for shape in (prefix + (rows, dim), prefix + (sequence, dim),
                               prefix + (sequence, dim)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--runtime", choices=("baremetal", "linux"), default="baremetal")
    parser.add_argument("--gemmini-counter", action="store_true")
    parser.add_argument("--cycle-measure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profiler-trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vpu-counters", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--trace-capacity", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--query-base", type=int, default=0)
    args = parser.parse_args()
    if args.heads <= 0:
        parser.error("heads must be positive")
    profile = ProfilerConfig(gemmini_counter=args.gemmini_counter,
                             profiler_trace=args.profiler_trace,
                             vpu_counters=args.vpu_counters,
                             trace_capacity=args.trace_capacity,
                             cycle_measure=args.cycle_measure)
    export_linalg_mlir(Attention(args.target, profile, args.query_base),
           example_inputs(args.rows, args.sequence, args.dim, heads=args.heads), args.output,
           runtime=args.runtime)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
