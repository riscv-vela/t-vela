"""PyTorch self-tests for the standalone kernels ported from vpu_kernels.h."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from single_vpu_softmax import vpu_softmax
from attention import write_linalg_mlir


@torch.library.custom_op("tvela::relu", mutates_args=())
def relu(input: torch.Tensor) -> torch.Tensor:
    return torch.relu(input)


@torch.library.custom_op("tvela::sigmoid", mutates_args=())
def sigmoid(input: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(input)


@torch.library.custom_op("tvela::tanh", mutates_args=())
def tanh(input: torch.Tensor) -> torch.Tensor:
    return torch.tanh(input)


@torch.library.custom_op("tvela::gelu", mutates_args=())
def gelu(input: torch.Tensor) -> torch.Tensor:
    """The C kernel's sigmoid approximation, distinct from F.gelu."""
    return input * torch.sigmoid(1.702 * input)


@torch.library.custom_op("tvela::silu", mutates_args=())
def silu(input: torch.Tensor) -> torch.Tensor:
    return F.silu(input)


@torch.library.custom_op("tvela::neg", mutates_args=())
def neg(input: torch.Tensor) -> torch.Tensor:
    return -input


@torch.library.custom_op("tvela::copy", mutates_args=())
def copy(input: torch.Tensor) -> torch.Tensor:
    return input.clone()


@torch.library.custom_op("tvela::add", mutates_args=())
def add(input: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return input + rhs


@torch.library.custom_op("tvela::mul", mutates_args=())
def mul(input: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return input * rhs


@torch.library.custom_op("tvela::swiglu", mutates_args=())
def swiglu(input: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(input) * up


@torch.library.custom_op("tvela::rms_norm", mutates_args=())
def rms_norm(input: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    return input * torch.rsqrt(input.square().mean(dim=-1, keepdim=True) + epsilon) * weight


@torch.library.custom_op("tvela::final_norm", mutates_args=())
def final_norm(input: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    return input * torch.rsqrt(input.square().mean(dim=-1, keepdim=True) + epsilon) * weight


@torch.library.custom_op("tvela::batch_norm", mutates_args=())
def batch_norm(input: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor,
               weight: torch.Tensor, bias: torch.Tensor, epsilon: float) -> torch.Tensor:
    return F.batch_norm(input, mean, variance, weight, bias, training=False, eps=epsilon)


@torch.library.custom_op("tvela::rope", mutates_args=())
def rope(input: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor,
         interleaved: bool) -> torch.Tensor:
    if interleaved:
        rotated = torch.stack((-input[..., 1::2], input[..., ::2]), dim=-1).flatten(-2)
    else:
        half = input.shape[-1] // 2
        rotated = torch.cat((-input[..., half:], input[..., :half]), dim=-1)
    return input * cosine + rotated * sine


@torch.library.custom_op("tvela::permute", mutates_args=())
def permute(input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Tile-local gather; out-of-range raw i32 indices produce +0, as in C."""
    valid = (indices >= 0) & (indices < input.shape[-1])
    selected = input[..., indices.clamp(0, input.shape[-1] - 1).long()]
    return torch.where(valid, selected, 0.0)


def _fake(input, *parameters):
    return torch.empty_like(input, memory_format=torch.contiguous_format)


for _operation in (relu, sigmoid, tanh, gelu, silu, neg, copy, add, mul,
                   swiglu, rms_norm, final_norm, batch_norm, rope, permute):
    _operation.register_fake(_fake)


KERNELS = ("relu", "sigmoid", "tanh", "gelu", "silu", "neg", "copy", "add", "mul",
           "swiglu", "rms_norm", "final_norm", "batch_norm", "rope", "rope_neox",
           "permute", "softmax", "chain")


class VpuNonlinear(torch.nn.Module):
    # Keeping these standard Torch operations lets ConvertTVelaOps recognize
    # them before torch-mlir decomposes them into generic scalar operations.
    backend_legal_ops = ["aten.relu", "aten.sigmoid", "aten.tanh", "aten.silu",
                         "aten.neg", "aten.clone", "aten.add.Tensor", "aten.mul.Tensor",
                         "aten.rms_norm", "aten.batch_norm", "aten.softmax.int",
                         "aten._softmax"]

    def __init__(self, kernel="silu", native_torch=False):
        super().__init__()
        self.kernel, self.native_torch = kernel, native_torch

    def forward(self, input, *parameters):
        if self.kernel == "chain":
            # An ordinary PyTorch graph: placement is selected by the compiler,
            # rather than by a fused custom op in the model.
            probability = torch.sigmoid(F.silu(input))
            return torch.relu(torch.tanh(probability) * parameters[0] + probability)
        if self.native_torch:
            operations = {"relu": torch.relu, "sigmoid": torch.sigmoid,
                          "tanh": torch.tanh, "silu": F.silu,
                          "neg": torch.neg, "copy": torch.clone,
                          "add": torch.add, "mul": torch.mul}
            if self.kernel in operations:
                return operations[self.kernel](input, *parameters)
            if self.kernel == "softmax":
                return torch.softmax(input, dim=-1)
            if self.kernel == "rms_norm":
                return F.rms_norm(input, (input.shape[-1],), parameters[0], eps=1e-5)
            if self.kernel == "batch_norm":
                return F.batch_norm(input, *parameters, training=False, eps=1e-5)
            raise ValueError("this kernel uses its explicit T-Vela custom op")
        if self.kernel in ("rms_norm", "final_norm", "batch_norm"):
            return globals()[self.kernel](input, *parameters, 1e-5)
        if self.kernel in ("rope", "rope_neox"):
            return rope(input, *parameters, self.kernel == "rope")
        if self.kernel == "softmax":
            return vpu_softmax(input)
        return globals()[self.kernel](input, *parameters)


class CpuNonlinear(torch.nn.Module):
    """The same FP32 formulas, lowered through torch-mlir's CPU Linalg path."""
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, input, *parameters):
        if self.kernel == "chain":
            probability = torch.sigmoid(F.silu(input))
            return torch.relu(torch.tanh(probability) * parameters[0] + probability)
        operations = {"relu": torch.relu, "sigmoid": torch.sigmoid,
                      "tanh": torch.tanh, "silu": F.silu,
                      "neg": torch.neg, "copy": torch.clone,
                      "add": torch.add, "mul": torch.mul}
        if self.kernel in operations:
            return operations[self.kernel](input, *parameters)
        if self.kernel == "gelu":
            return input * torch.sigmoid(1.702 * input)
        if self.kernel == "swiglu":
            return F.silu(input) * parameters[0]
        if self.kernel in ("rms_norm", "final_norm"):
            return input * torch.rsqrt(input.square().mean(dim=-1, keepdim=True) + 1e-5) * parameters[0]
        if self.kernel == "batch_norm":
            return F.batch_norm(input, *parameters, training=False, eps=1e-5)
        if self.kernel in ("rope", "rope_neox"):
            dim = input.shape[-1]
            positions = torch.arange(dim, dtype=torch.int64)
            if self.kernel == "rope":
                even = positions % 2 == 0
                indices = positions + torch.where(even, 1, -1)
                signs = torch.where(even, -1.0, 1.0)
            else:
                indices = (positions + dim // 2) % dim
                signs = torch.where(positions < dim // 2, -1.0, 1.0)
            rotated = torch.index_select(input, -1, indices) * signs
            return input * parameters[0] + rotated * parameters[1]
        if self.kernel == "permute":
            indices = parameters[0]
            valid = torch.logical_and(indices >= 0, indices < input.shape[-1])
            selected = torch.index_select(input, -1, indices.clamp(0, input.shape[-1] - 1).long())
            return torch.where(valid, selected, 0.0)
        return torch.softmax(input, dim=-1)


class VpuNonlinearSelfTest(torch.nn.Module):
    def __init__(self, model, atol=0.004, rtol=0.004):
        super().__init__()
        self.model, self.atol, self.rtol = model, atol, rtol

    def forward(self, *values):
        expected = values[-1]
        output = self.model(*values[:-1])
        bad = (output - expected).abs() > self.atol + self.rtol * expected.abs()
        count = (bad | torch.isnan(output) | torch.isinf(output)).sum()
        if self.model.kernel == "softmax":
            # Small probabilities need a strict absolute tolerance. Check
            # normalization too, so an all-zero large-row output cannot pass.
            count = count + ((output.sum(dim=-1) - 1).abs() > 0.001).sum()
        return count.to(torch.int32)


def example_inputs(kernel, rows=3, dim=131):
    generator = torch.Generator().manual_seed(7)
    input = torch.randn((rows, dim), generator=generator)
    if kernel in ("add", "mul", "swiglu", "chain"):
        return input, torch.randn(input.shape, generator=generator)
    if kernel in ("rms_norm", "final_norm"):
        return input, torch.randn((dim,), generator=generator) * 0.2 + 1
    if kernel == "batch_norm":
        # N,C,... channel slices, with nontrivial shared parameters.
        input = input.unsqueeze(0)
        parameters = (torch.randn((rows,), generator=generator) * 0.2,
                      torch.rand((rows,), generator=generator) + 0.5,
                      torch.rand((rows,), generator=generator) + 0.5,
                      torch.randn((rows,), generator=generator) * 0.2)
        return input, *parameters
    if kernel in ("rope", "rope_neox"):
        angle = torch.randn((dim // 2,), generator=generator)
        angle = angle.repeat_interleave(2) if kernel == "rope" else angle.repeat(2)
        return input, angle.cos(), angle.sin()
    if kernel == "permute":
        indices = torch.randperm(dim, generator=generator).to(torch.int32)
        indices[0], indices[-1] = dim + 1, -1
        return input, indices
    return (input,)


def _export_model(model, inputs, name, cpu_only):
    from torch_mlir import fx
    from torch_mlir.compiler_utils import run_pipeline_with_repro_report

    if not cpu_only:
        return fx.export_and_import(
            model.eval(), *inputs, output_type=fx.OutputType.LINALG_ON_TENSORS,
            decomposition_table={},
            backend_legal_ops=getattr(model, "backend_legal_ops", VpuNonlinear.backend_legal_ops),
            func_name=name)
    # The upstream Linalg pipeline, without ConvertTVelaOps, gives the CPU
    # baseline. Its scalar arithmetic uses the same backend and linker.
    module = fx.export_and_import(model.eval(), *inputs,
                                  output_type=fx.OutputType.TORCH, func_name=name)
    run_pipeline_with_repro_report(module, "builtin.module("
        "func.func(torch-restructure-non-constant-axes,torch-fuse-quantized-ops,"
        "convert-torch-to-tmtensor,canonicalize,convert-torch-to-linalg,canonicalize,"
        "convert-torch-to-scf,convert-torch-to-arith,convert-torch-to-tensor),"
        "convert-torch-conversion-to-mlprogram,func.func(memref-expand,canonicalize,"
        "resolve-shaped-type-result-dims,cse),torch-func-backend-type-conversion,"
        "func.func(canonicalize,torch-finalizing-backend-type-conversion),"
        "torch-verify-linalg-on-tensors-backend-contract)", "Lower CPU reference to Linalg")
    return module


def export_linalg_mlir(model, inputs, output, runtime="baremetal",
                       cycle_measure=False, repeats=1, cpu_only=False):
    import numpy as np
    from torch_mlir import fx
    from torch_mlir.dialects import arith, func, tensor
    from torch_mlir.ir import (DenseElementsAttr, InsertionPoint, IntegerType,
                               Location, Module, RankedTensorType, Type,
                               FlatSymbolRefAttr, Operation, TypeAttr, FunctionType)

    with torch.no_grad():
        expected = model.eval()(*inputs)
    test = (VpuNonlinearSelfTest(model, atol=2e-7, rtol=0.008)
            if model.kernel == "softmax" else VpuNonlinearSelfTest(model))
    if cycle_measure:
        module = _export_model(model, inputs, "vpu_kernel", cpu_only)
        identity = torch.nn.Identity()
        identity.kernel = model.kernel
        validator = VpuNonlinearSelfTest(identity, test.atol, test.rtol)
        # Distinct examples prevent torch.export from treating the actual and
        # expected inputs as aliases and dropping the actual-output argument.
        validation = _export_model(validator, (expected.clone(), expected), "vpu_self_test", cpu_only)
        with module.context:
            validation = Module.parse(str(validation))
            for operation in list(validation.body.operations):
                operation.operation.detach_from_parent()
                module.body.append(operation)
    else:
        module = _export_model(test, (*inputs, expected), "vpu_self_test", cpu_only)
    with module.context, Location.unknown():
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
        if cycle_measure:
            backend = "cpu" if cpu_only else "vpu"
            timing = Module.parse('module { llvm.func @llvm.readcyclecounter() -> i64 '
                'llvm.mlir.global private constant @tvela_kernel_format('
                '"TVELA_KERNEL kernel=' + model.kernel + ' backend=' + backend +
                ' rows=' + str(inputs[0].shape[-2]) + ' dim=' + str(inputs[0].shape[-1]) +
                r' repeat=%d cycles=%lu\0A\00") }')
            for operation in list(timing.body.operations):
                operation.operation.detach_from_parent()
                module.body.append(operation)
            from torch_mlir.dialects import llvm
            kernel = next(op for op in module.body.operations
                          if op.operation.name == "func.func"
                          and str(op.attributes["sym_name"]) == '"vpu_kernel"')
            block = kernel.regions[0].blocks[0]
            signature = FunctionType(kernel.attributes["function_type"].value)
            i64 = IntegerType.get_signless(64)
            kernel.attributes["function_type"] = TypeAttr.get(
                FunctionType.get(list(signature.inputs), [*signature.results, i64]))
            # Returning the elapsed cycles keeps timing inside the function.
            # Buffer-results-to-out-params prepares its output buffer in main,
            # before this start tick, rather than measuring malloc/mlock work.
            with InsertionPoint.at_block_begin(block):
                llvm.FenceOp(llvm.AtomicOrdering.seq_cst)
                begin = llvm.CallOp(i64, [], [], [], callee="llvm.readcyclecounter")
                llvm.FenceOp(llvm.AtomicOrdering.seq_cst)
            terminator = list(block.operations)[-1]
            with InsertionPoint(terminator):
                llvm.FenceOp(llvm.AtomicOrdering.seq_cst)
                end = llvm.CallOp(i64, [], [], [], callee="llvm.readcyclecounter")
                elapsed = arith.SubIOp(end.result, begin.result).result
                func.ReturnOp([*terminator.operands, elapsed])
            terminator.operation.erase()
        if runtime == "linux":
            lock = Module.parse(r'''module {
              llvm.func @mlockall(i32) -> i32
              llvm.func @exit(i32)
              func.func private @tvela_lock_memory() {
                %flags = arith.constant 3 : i32
                %status = llvm.call @mlockall(%flags) : (i32) -> i32
                %zero = arith.constant 0 : i32
                %failed = arith.cmpi ne, %status, %zero : i32
                scf.if %failed {
                  %code = arith.constant 73 : i32
                  llvm.call @exit(%code) : (i32) -> ()
                }
                return
              }
            }''')
            for operation in list(lock.body.operations):
                operation.operation.detach_from_parent()
                module.body.append(operation)
        i32 = IntegerType.get_signless(32)
        with InsertionPoint(module.body):
            main = func.FuncOp("main", ([], [i32]))
            with InsertionPoint(main.add_entry_block()):
                if runtime == "linux":
                    func.CallOp([], "tvela_lock_memory", [])
                values = []
                for value in (*inputs, expected):
                    array = np.asarray(value.detach().cpu().numpy())
                    attribute = DenseElementsAttr.get(array)
                    values.append(arith.ConstantOp(attribute.type, attribute).result)
                if cycle_measure:
                    result_type = values[-1].type
                    i64 = IntegerType.get_signless(64)
                    # Warm the input pages/cache before measuring either path.
                    func.CallOp([result_type, i64], "vpu_kernel", values[:-1])
                    intervals = []
                    for repeat in range(repeats):
                        computed = func.CallOp([result_type, i64], "vpu_kernel", values[:-1])
                        intervals.append(computed.results[1])
                    # Reporting and numerical validation are outside all intervals.
                    for repeat, elapsed in enumerate(intervals):
                        address = Operation.create("llvm.mlir.addressof", results=[Type.parse("!llvm.ptr")],
                            attributes={"global_name": FlatSymbolRefAttr.get("tvela_kernel_format")})
                        index = arith.ConstantOp(i32, repeat)
                        llvm.CallOp(i32, [address.results[0], index.result, elapsed], [], [],
                            callee="printf", var_callee_type=TypeAttr.get(Type.parse("!llvm.func<i32 (ptr, ...)>")))
                    values = [computed.results[0], values[-1]]
                result = func.CallOp([RankedTensorType.get((), i32)], "vpu_self_test", values)
                count = tensor.ExtractOp(result.result, [], results=[i32])
                status = func.CallOp([i32], "tvela_report_mismatches", [count.result])
                func.ReturnOp([status.result])
    module.operation.verify()
    output.parent.mkdir(parents=True, exist_ok=True)
    return write_linalg_mlir(module, output)


def prepare_cycle_measurement(input_path, output_path):
    """Prepare the example's static work buffers outside its kernel interval."""
    from torch_mlir.ir import Context, Module, MemRefType, IntegerAttr, IntegerType
    from torch_mlir.dialects import arith, func, llvm, memref, linalg
    import re

    with Context() as context:
        context.allow_unregistered_dialects = True
        # Generic Gemmini ops can be read without registering the backend
        # dialect. LLVM calls use custom assembly to bridge the two pinned
        # MLIR versions' different internal operand-bundle properties.
        lines = []
        for line in input_path.read_text().splitlines():
            match = re.fullmatch(r'(\s*(?:%\w+ = )?)"llvm.call"\((.*?)\) <\{(.*)\}> : (.*)', line)
            if match:
                prefix, operands, properties, signature = match.groups()
                callee = re.search(r'callee = (@[\w.]+)', properties)
                if not callee or callee[1] not in ('@llvm.readcyclecounter', '@printf', '@mlockall', '@exit'):
                    raise ValueError("unexpected LLVM call in cycle example")
                vararg = re.search(r'(?:var_)?callee_type = (!llvm.func<.*?>)', properties)
                line = prefix + 'llvm.call ' + callee[1] + '(' + operands + ')'
                if vararg:
                    line += ' vararg(' + vararg[1] + ')'
                line += ' : ' + signature
            lines.append(line)
        module = Module.parse('\n'.join(lines))
        for function in module.body.operations:
            if function.operation.name == "func.func" and str(function.attributes["sym_name"]) == '"main"':
                for op in function.regions[0].blocks[0].operations:
                    if op.operation.name == "memref.alloc":
                        op.attributes["alignment"] = IntegerAttr.get(IntegerType.get_signless(64), 64)
        kernel = next(op for op in module.body.operations
                      if op.operation.name == "func.func"
                      and str(op.attributes["sym_name"]) == '"vpu_kernel"')
        block = kernel.regions[0].blocks[0]
        operations = list(block.operations)
        ticks = [op for op in operations if op.operation.name == "llvm.call"
                 and str(op.attributes["callee"]) == '@llvm.readcyclecounter']
        if len(ticks) != 2:
            raise ValueError("kernel timing requires exactly two cycle reads")
        begin, end = ticks
        # The pinned out-parameter pass copies a returned allocation into a
        # fresh caller buffer. Write directly to that caller buffer instead;
        # this is safe for these self-tests, whose main allocates every output.
        copies = [op for op in operations if op.operation.name == "memref.copy"
                  and op.operands[1] in block.arguments]
        for copy in copies:
            source, destination = copy.operands
            owner = source.owner
            if not hasattr(owner, "operation") or owner.operation.name != "memref.alloc":
                continue
            if source.type != destination.type:
                raise ValueError("kernel output buffers must have matching static types")
            frees = [op for op in operations if op.operation.name == "memref.dealloc"
                     and op.operands[0] == source]
            source.replace_all_uses_with(destination)
            copy.operation.erase()
            for free in frees:
                free.operation.erase()
            owner.operation.erase()
        operations = list(block.operations)
        first = operations[operations.index(begin) - 1]
        for op in operations:
            if op.operation.name != "memref.alloc":
                continue
            type = MemRefType(op.results[0].type)
            if not type.has_static_shape or len(op.operands):
                raise ValueError("cycle example requires static operand-free work allocations")
            op.operation.move_before(first)
        # Keep scalar math, CPU work-buffer traffic and any required physical
        # copy inside the interval; frees and reporting remain outside it.
        operations = list(block.operations)
        ret = operations[-1]
        elapsed = next(op for op in operations if op.operation.name == "arith.subi"
                       and op.operands[0] == end.results[0])
        end_fence = operations[operations.index(end) - 1]
        for op in operations:
            if op.operation.name == "memref.dealloc":
                op.operation.move_before(ret)
        end_fence.operation.move_before(ret)
        end.operation.move_before(ret)
        elapsed.operation.move_before(ret)
        # Move the deallocations after the end tick again, preserving order.
        for op in list(block.operations):
            if op.operation.name == "memref.dealloc":
                op.operation.move_before(ret)
        module.operation.verify()
        write_linalg_mlir(module, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=KERNELS, default="silu")
    parser.add_argument("--native-torch", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--cycle-measure", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prepare-cycle-measurement", type=Path)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--dim", type=int, default=131)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=("baremetal", "linux"), default="baremetal")
    args = parser.parse_args()
    if args.prepare_cycle_measurement:
        prepare_cycle_measurement(args.prepare_cycle_measurement, args.output)
        return
    if min(args.rows, args.dim, args.repeats) <= 0:
        parser.error("rows, dim and repeats must be positive")
    if args.kernel in ("rope", "rope_neox") and args.dim % 2:
        parser.error("RoPE requires an even dim")
    if args.cpu_only and args.native_torch:
        parser.error("--cpu-only and --native-torch are mutually exclusive")
    model = CpuNonlinear(args.kernel) if args.cpu_only else VpuNonlinear(args.kernel, args.native_torch)
    export_linalg_mlir(model, example_inputs(args.kernel, args.rows, args.dim),
                       args.output, args.runtime, args.cycle_measure, args.repeats, args.cpu_only)


if __name__ == "__main__":
    main()
