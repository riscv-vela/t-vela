import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "toolchains/mlir-tools/example/chipyard-attention"
sys.path.insert(0, str(EXAMPLE_DIR))
NPU_OPT = Path(os.environ.get("NPU_BIN", REPO_ROOT / "toolchains/mlir-tools/build/bin")) / "npu-opt"

from attention import Attention, ProfilerConfig, attention, example_inputs
from attention import export_linalg_mlir, trace_record_bound
from torch_attention import TorchAttention
from single_vpu_softmax import SingleVpuSoftmaxAttention, vpu_softmax
from vpu_nonlinear import VpuNonlinear, CpuNonlinear, KERNELS
from vpu_nonlinear import example_inputs as nonlinear_inputs
from vpu_nonlinear import export_linalg_mlir as export_nonlinear


class GqaAndNonlinearFusionTest(unittest.TestCase):
    def export(self, model, inputs, rounding="elide"):
        from torch_mlir import fx
        from torch_mlir.extras.fx_importer import FxImporterHooks
        from torch_mlir.ir import UnitAttr

        class PreserveBf16(FxImporterHooks):
            def prepare_module(self, module_op):
                with module_op.context:
                    module_op.attributes["tvela.preserve_bf16_rounding"] = UnitAttr.get()

        return str(fx.export_and_import(
            model.eval(), *inputs, output_type=fx.OutputType.LINALG_ON_TENSORS,
            backend_legal_ops=VpuNonlinear.backend_legal_ops + TorchAttention.backend_legal_ops,
            hooks=PreserveBf16() if rounding == "preserve" else None))

    def test_preserve_bf16_swiglu_boundary(self):
        class Model(torch.nn.Module):
            def forward(self, x, up):
                return torch.nn.functional.silu(x) * up
        for dtype in (torch.float32, torch.bfloat16):
            inputs = (torch.randn(3, 17).to(dtype), torch.randn(3, 17).to(dtype))
            text = self.export(Model(), inputs, "preserve")
            if dtype == torch.bfloat16:
                self.assertNotIn('"tvela.swiglu"', text)
                self.assertEqual(text.count('"tvela.silu"'), 1)
                self.assertEqual(text.count('"tvela.mul"'), 1)
                self.assertGreaterEqual(text.count('arith.truncf'), 2)
            else:
                self.assertEqual(text.count('"tvela.swiglu"'), 1)

    def test_preserve_bf16_rope_products(self):
        class Model(torch.nn.Module):
            def forward(self, x, cosine, sine):
                rotated = torch.cat((-x[..., 8:], x[..., :8]), dim=-1)
                return x * cosine + rotated * sine
        for dtype in (torch.float32, torch.bfloat16):
            inputs = tuple(torch.randn(3, 16).to(dtype) for _ in range(3))
            text = self.export(Model(), inputs, "preserve")
            if dtype == torch.bfloat16:
                self.assertNotIn('"tvela.rope"', text)
                self.assertEqual(text.count('"tvela.mul"'), 2)
                self.assertGreaterEqual(text.count('arith.truncf'), 3)
            else:
                self.assertEqual(text.count('"tvela.rope"'), 1)

    def test_swiglu_fuses_fp32_and_bf16_with_one_output_rounding(self):
        class Model(torch.nn.Module):
            def forward(self, x, up):
                return torch.nn.functional.silu(x) * up
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                text = self.export(Model(), (torch.randn(3, 17).to(dtype),
                                             torch.randn(3, 17).to(dtype)))
                self.assertEqual(text.count('"tvela.swiglu"'), 1)
                self.assertNotIn('"tvela.silu"', text)
                self.assertNotIn('"tvela.mul"', text)
                self.assertEqual(text.count('arith.truncf'), int(dtype == torch.bfloat16))

    def test_swiglu_does_not_remove_an_activation_with_another_reader(self):
        class Model(torch.nn.Module):
            def forward(self, x, up):
                activation = torch.nn.functional.silu(x)
                return activation * up, activation
        text = self.export(Model(), (torch.randn(3, 17), torch.randn(3, 17)))
        self.assertNotIn('"tvela.swiglu"', text)
        self.assertIn('"tvela.silu"', text)

    def test_native_gqa_keeps_original_kv_heads_through_fusion(self):
        class Model(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True)
        inputs = (torch.randn(2, 6, 3, 16).bfloat16(),
                  torch.randn(2, 2, 7, 16).bfloat16(),
                  torch.randn(2, 2, 7, 16).bfloat16())
        torch.testing.assert_close(Model()(*inputs),
            torch.nn.functional.scaled_dot_product_attention(
                inputs[0], inputs[1].repeat_interleave(3, dim=1),
                inputs[2].repeat_interleave(3, dim=1)), atol=0, rtol=0)
        text = self.export(Model(), inputs)
        self.assertIn('enable_gqa = true', text)
        self.assertIn('tensor<2x2x7x16xbf16>', text)
        self.assertNotIn('tensor<2x6x7x16xbf16>', text)
        optimizer = NPU_OPT
        for fusion in (False, True):
            result = subprocess.run([str(optimizer),
                '--lower-tvela-attention=fusion=' + str(fusion).lower() +
                ' q-block-rows=3 kv-block-rows=4 prefill-loops=false', '--canonicalize'],
                input=text, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('tvela.scaled_dot_product_attention', result.stdout)
            self.assertNotIn('tensor<2x6x7x16xbf16>', result.stdout)
            self.assertIn('tvela.matmul', result.stdout)

    def test_native_gqa_rejects_invalid_head_ratio(self):
        optimizer = NPU_OPT
        for enabled, heads in ((True, 3), (False, 4)):
            source = f'''func.func @bad(%q: tensor<1x{heads}x3x16xbf16>,
                %k: tensor<1x2x7x16xbf16>, %v: tensor<1x2x7x16xbf16>)
                -> tensor<1x{heads}x3x16xbf16> {{
              %r = tvela.scaled_dot_product_attention %q, %k, %v
                {{scale = 0.25 : f32, causal = false, enable_gqa = {str(enabled).lower()}}}
                : tensor<1x{heads}x3x16xbf16>, tensor<1x2x7x16xbf16>,
                  tensor<1x2x7x16xbf16> -> tensor<1x{heads}x3x16xbf16>
              return %r : tensor<1x{heads}x3x16xbf16>
            }}'''
            result = subprocess.run([str(optimizer), '--lower-tvela-attention'],
                input=source, text=True, capture_output=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Q heads divisible by KV heads', result.stderr)

    def test_gqa_decode_combines_heads_into_matrix_rows(self):
        source = '''func.func @decode(%q: tensor<1x4x1x16xbf16>,
            %k: tensor<1x1x48x16xbf16>, %v: tensor<1x1x48x16xbf16>)
            -> tensor<1x4x1x16xf32> {
          %out = "tvela.scaled_dot_product_attention"(%q, %k, %v)
            {scale = 0.25 : f32, causal = false, enable_gqa = true}
            : (tensor<1x4x1x16xbf16>, tensor<1x1x48x16xbf16>,
               tensor<1x1x48x16xbf16>) -> tensor<1x4x1x16xf32>
          return %out : tensor<1x4x1x16xf32>
        }'''
        optimizer = NPU_OPT
        result = subprocess.run([str(optimizer),
            '--lower-tvela-attention=fusion=true q-block-rows=16 kv-block-rows=16',
            '--canonicalize'], input=source, text=True, capture_output=True,
            timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Three QK/PV pairs serve all four heads, not three pairs per head.
        self.assertEqual(result.stdout.count('tvela.matmul '), 6)
        self.assertIn('tensor<4x16xbf16>', result.stdout)
        self.assertIn('tensor<4x16xf32>', result.stdout)
        self.assertNotIn('query_row_period', result.stdout)
        self.assertNotIn('tensor<1x4x48x16xbf16>', result.stdout)

    def test_gqa_prefill_runs_each_head_on_original_kv(self):
        optimizer = NPU_OPT
        source = '''func.func @prefill(%q: tensor<2x6x7x16xbf16>,
            %k: tensor<2x2x7x16xbf16>, %v: tensor<2x2x7x16xbf16>)
            -> tensor<2x6x7x16xf32> {
          %out = "tvela.scaled_dot_product_attention"(%q, %k, %v)
            {scale = 0.25 : f32, causal = true, enable_gqa = true}
            : (tensor<2x6x7x16xbf16>, tensor<2x2x7x16xbf16>,
               tensor<2x2x7x16xbf16>) -> tensor<2x6x7x16xf32>
          return %out : tensor<2x6x7x16xf32>
        }'''
        for fusion in (False, True):
            result = subprocess.run([str(optimizer),
                '--lower-tvela-attention=fusion=' + str(fusion).lower() +
                ' q-block-rows=4 kv-block-rows=4 prefill-loops=false', '--canonicalize'],
                input=source, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            text = result.stdout
            # Every Q head reads its group's original K/V head; no Q rows of
            # several heads are packed into one operand.
            self.assertIn('tensor<2x2x7x16xbf16>', text)
            self.assertNotIn('query_row_period', text)
            self.assertNotIn('arith.remui', text)
            if fusion:
                # Per head: query rows 0-3 (one causal KV block) and the
                # 3-row tail 4-6 (two KV blocks), a QK and a PV per KV block.
                self.assertEqual(text.count('tvela.matmul '), 2 * 6 * 3 * 2)
                self.assertIn('tensor<4x16xbf16>', text)
                self.assertIn('tensor<3x16xbf16>', text)
                self.assertIn('query_base = 4', text)
                self.assertNotIn('tensor<8x16xbf16>', text)
            else:
                self.assertEqual(text.count('tvela.matmul '), 2 * 6 * 2)
                self.assertIn('tensor<7x16xbf16>', text)
                self.assertNotIn('tensor<21x16xbf16>', text)

    def test_gqa_large_head_groups_respect_query_block_budget(self):
        optimizer = NPU_OPT
        source = '''func.func @decode(%q: tensor<6x1x16xbf16>,
            %k: tensor<1x16x16xbf16>, %v: tensor<1x16x16xbf16>)
            -> tensor<6x1x16xf32> {
          %out = "tvela.scaled_dot_product_attention"(%q, %k, %v)
            {scale = 0.25 : f32, causal = false, enable_gqa = true}
            : (tensor<6x1x16xbf16>, tensor<1x16x16xbf16>,
               tensor<1x16x16xbf16>) -> tensor<6x1x16xf32>
          return %out : tensor<6x1x16xf32>
        }'''
        result = subprocess.run([str(optimizer),
            '--lower-tvela-attention=fusion=true q-block-rows=4 kv-block-rows=16',
            '--canonicalize'], input=source, text=True, capture_output=True,
            timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('tvela.matmul '), 4)
        self.assertIn('tensor<4x16xbf16>', result.stdout)
        self.assertIn('tensor<2x16xbf16>', result.stdout)


class AttentionLinalgExportTest(unittest.TestCase):

    def test_cpu_comparison_uses_the_same_kernel_formulas(self):
        for kernel in KERNELS:
            with self.subTest(kernel=kernel):
                inputs = nonlinear_inputs(kernel, 3, 128)
                torch.testing.assert_close(CpuNonlinear(kernel)(*inputs),
                                           VpuNonlinear(kernel)(*inputs))

    def test_timed_kernel_validation_reads_the_actual_output(self):
        for cpu_only in (False, True):
            with self.subTest(cpu_only=cpu_only), tempfile.TemporaryDirectory() as directory:
                model = CpuNonlinear('silu') if cpu_only else VpuNonlinear('silu')
                module = export_nonlinear(model, nonlinear_inputs('silu', 3, 131),
                                          Path(directory) / 'timed.mlir',
                                          cycle_measure=True, cpu_only=cpu_only)
                check = next(op for op in module.body.operations
                             if op.operation.name == 'func.func'
                             and str(op.attributes['sym_name']) == '"vpu_self_test"')
                self.assertTrue(list(check.regions[0].blocks[0].arguments[0].uses))

    def test_vpu_kernels_export_through_the_existing_frontend(self):
        for kernel in KERNELS:
            dim = 128 if kernel in ('rope', 'rope_neox', 'permute') else 131
            with self.subTest(kernel=kernel), tempfile.TemporaryDirectory() as directory:
                module = export_nonlinear(VpuNonlinear(kernel), nonlinear_inputs(kernel, 3, dim),
                                          Path(directory) / 'nonlinear.mlir')
                name = 'rope' if kernel == 'rope_neox' else kernel
                names = ('silu', 'sigmoid', 'tanh', 'mul', 'add', 'relu') if kernel == 'chain' else (name,)
                for name in names:
                    self.assertIn('"tvela.' + name + '"', str(module))
                self.assertNotIn('torch.operator', str(module))

    def test_standard_pytorch_nonlinear_operations_are_recognized(self):
        for kernel in ('relu', 'sigmoid', 'tanh', 'silu', 'neg', 'add', 'mul',
                       'rms_norm', 'batch_norm', 'softmax'):
            with self.subTest(kernel=kernel), tempfile.TemporaryDirectory() as directory:
                module = export_nonlinear(VpuNonlinear(kernel, native_torch=True),
                                          nonlinear_inputs(kernel, 3, 131),
                                          Path(directory) / 'nonlinear.mlir')
                self.assertIn('"tvela.' + kernel + '"', str(module))

    def test_vpu_gelu_preserves_the_c_kernel_approximation(self):
        from vpu_nonlinear import gelu
        input = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
        torch.testing.assert_close(gelu(input), input * torch.sigmoid(1.702 * input))
        self.assertFalse(torch.equal(gelu(input), torch.nn.functional.gelu(input)))

    def test_vpu_softmax_supports_a_last_axis_at_any_static_rank(self):
        for shape in ((17,), (3, 131), (2, 3, 131)):
            input = torch.randn(shape)
            torch.testing.assert_close(vpu_softmax(input), torch.softmax(input, dim=-1))

    def test_standard_softmax_variant_reaches_the_vpu(self):
        from torch_mlir import fx

        class Model(torch.nn.Module):
            def forward(self, input):
                return torch.ops.aten._softmax(input, -1, False)

        module = fx.export_and_import(
            Model().eval(), torch.randn((2, 3, 131)),
            output_type=fx.OutputType.LINALG_ON_TENSORS, decomposition_table={},
            backend_legal_ops=VpuNonlinear.backend_legal_ops)
        self.assertIn('"tvela.softmax"', str(module))


    def test_ordinary_pytorch_attention_has_no_custom_python_ops(self):
        inputs = example_inputs(rows=16, sequence=64, dim=32)
        for style in ('matmul', 'sdpa'):
            model = TorchAttention(style=style)
            graph = torch.export.export(model, inputs).graph
            self.assertFalse(any(str(node.target).startswith('tvela.') for node in graph.nodes))

    def test_ordinary_pytorch_attention_is_recognized_before_linalg(self):
        for style, causal in (('matmul', False), ('sdpa', False), ('sdpa', True)):
            for heads in (1, 2):
                inputs = example_inputs(rows=16, sequence=64, dim=32, heads=heads)
                model = TorchAttention('4x8', style=style, causal=causal)
                with self.subTest(style=style, causal=causal, heads=heads), tempfile.TemporaryDirectory() as directory:
                    module = export_linalg_mlir(model, inputs, Path(directory) / 'attention.mlir')
                    function = next(op for op in module.body.operations if op.operation.name == 'func.func' and str(op.attributes['sym_name']) == '\"attention_self_test\"')
                    names = [op.operation.name for op in function.regions[0].blocks[0].operations]
                    self.assertEqual(names.count('tvela.scaled_dot_product_attention'),
                                     1 if style == 'sdpa' else heads)
                    self.assertEqual(names.count('gemmini.profile_begin'), 1)
                    self.assertEqual(names.count('gemmini.profile_end'), 1)
                    self.assertNotIn('tvela.attention', names)

    def test_ordinary_attention_accepts_bf16_and_fp32_inputs(self):
        from torch_mlir import fx

        class PlainAttention(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.matmul(torch.softmax(
                    torch.matmul(q, k.transpose(-1, -2)) * 0.25, dim=-1), v)

        for dtype in (torch.bfloat16, torch.float32):
            inputs = tuple(value.to(dtype) for value in example_inputs(16, 32, 16))
            for model in (PlainAttention(), TorchAttention(style='sdpa')):
                with self.subTest(dtype=dtype, model=type(model).__name__):
                    module = fx.export_and_import(
                        model.eval(), *inputs,
                        output_type=fx.OutputType.LINALG_ON_TENSORS,
                        decomposition_table={},
                        backend_legal_ops=TorchAttention.backend_legal_ops)
                    self.assertIn('tvela.scaled_dot_product_attention', str(module))


    def test_single_vpu_stage_cycles_cover_all_heads_and_defer_prints(self):
        inputs = example_inputs(rows=3, sequence=131, dim=16, heads=2)
        model = SingleVpuSoftmaxAttention(query_base=128, stage_cycles=True)
        with tempfile.TemporaryDirectory() as directory:
            module = export_linalg_mlir(model, inputs, Path(directory) / 'attention.mlir',
                                       profiler=model.profiler)
            function = next(op for op in module.body.operations
                            if op.operation.name == 'func.func'
                            and str(op.attributes['sym_name']) == '"attention_self_test"')
            operations = list(function.regions[0].blocks[0].operations)
            stages = []
            for op in operations:
                if op.operation.name == 'llvm.call':
                    stages.append(str(op.attributes['callee']))
                elif op.operation.name in ('linalg.matmul', 'tvela.softmax',
                                           'gemmini.profile_end'):
                    stages.append(op.operation.name)
            per_head = ['@llvm.readcyclecounter', '@llvm.readcyclecounter', 'linalg.matmul',
                        '@llvm.readcyclecounter', '@llvm.readcyclecounter',
                        'tvela.softmax', '@llvm.readcyclecounter',
                        '@llvm.readcyclecounter', '@llvm.readcyclecounter', 'linalg.matmul',
                        '@llvm.readcyclecounter']
            self.assertEqual(stages, per_head * 2 + ['gemmini.profile_end'] + ['@printf'] * 7)
            text = str(module)
            for label in ('qk_prepare', 'qk', 'scale_mask', 'softmax', 'bf16', 'pv_prepare', 'pv'):
                self.assertIn('TVELA_STAGE ' + label + ' cycles=%lu', text)

    def test_single_vpu_softmax_matches_cpu_attention(self):
        inputs = example_inputs(rows=3, sequence=131, dim=16, heads=2)
        actual = SingleVpuSoftmaxAttention(query_base=128)(*inputs)
        q, k, v = inputs
        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
        mask = torch.arange(k.shape[-2]) > (128 + torch.arange(q.shape[-2]))[:, None]
        probabilities = scores.masked_fill(mask, -math.inf).softmax(-1).to(torch.bfloat16)
        reference = probabilities.float() @ v.float()
        torch.testing.assert_close(actual, reference)
        self.assertEqual(actual.dtype, torch.float32)
        scores = torch.tensor([[1000.0, 1001.0, -math.inf],
                               [-1000.0, -1001.0, -1002.0]])
        torch.testing.assert_close(vpu_softmax(scores), torch.softmax(scores, dim=-1))

    def test_single_vpu_softmax_export_preserves_separate_stages(self):
        model = SingleVpuSoftmaxAttention(query_base=128)
        inputs = example_inputs(rows=3, sequence=131, dim=16, heads=2)
        with tempfile.TemporaryDirectory() as directory:
            module = export_linalg_mlir(model, inputs, Path(directory) / 'attention.mlir',
                                       profiler=model.profiler)
            function = next(op for op in module.body.operations
                            if op.operation.name == 'func.func'
                            and str(op.attributes['sym_name']) == '"attention_self_test"')
            names = [op.operation.name for op in function.regions[0].blocks[0].operations]
            self.assertNotIn('tvela.attention', names)
            stages = [name for name in names if name in
                      ('gemmini.profile_begin', 'linalg.matmul',
                       'tvela.softmax', 'gemmini.profile_end')]
            self.assertEqual(stages, ['gemmini.profile_begin'] +
                             ['linalg.matmul', 'tvela.softmax', 'linalg.matmul'] * 2 +
                             ['gemmini.profile_end'])


    def test_prefill_matches_pytorch_sdpa(self):
        q, k, v = example_inputs()
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True)
        for target in ("1x16", "4x8"):
            torch.testing.assert_close(attention(q, k, v, target=target), reference)

    def test_decode_offset(self):
        q, k, v = example_inputs(rows=1)
        reference = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
        torch.testing.assert_close(attention(q, k, v, query_base=31), reference)

    def test_multihead(self):
        q, k, v = (t.unsqueeze(0).repeat(2, 1, 1) for t in example_inputs())
        actual = attention(q, k, v)
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True)
        torch.testing.assert_close(actual, reference)

    def test_multihead_inputs(self):
        q, k, v = example_inputs(rows=3, sequence=7, dim=16, heads=2)
        self.assertEqual(tuple(q.shape), (2, 3, 16))
        self.assertEqual(tuple(k.shape), (2, 7, 16))
        self.assertEqual(tuple(v.shape), (2, 7, 16))
        self.assertFalse(torch.equal(q[0], q[1]))
        for heads in (0, -1, 1.5, True):
            with self.subTest(heads=heads), self.assertRaises(ValueError):
                example_inputs(heads=heads)


    def test_multihead_export_profiles_all_heads(self):
        inputs = example_inputs(rows=3, sequence=7, dim=16, heads=2)
        for model in (Attention('4x8', query_base=4),
                      SingleVpuSoftmaxAttention(query_base=4),
                      SingleVpuSoftmaxAttention(query_base=4, profiler=ProfilerConfig())):
            with self.subTest(model=type(model).__name__, flags=model.profiler.flags), tempfile.TemporaryDirectory() as directory:
                single = isinstance(model, SingleVpuSoftmaxAttention)
                module = export_linalg_mlir(model, inputs, Path(directory) / 'attention.mlir',
                                           profiler=model.profiler if single else None)
                function = next(op for op in module.body.operations
                                if op.operation.name == 'func.func'
                                and str(op.attributes['sym_name']) == '"attention_self_test"')
                names = [op.operation.name for op in function.regions[0].blocks[0].operations]
                if single:
                    self.assertEqual(names.count('linalg.matmul'), 4)
                    self.assertEqual(names.count('tvela.softmax'), 2)
                    if not model.profiler.flags:
                        self.assertNotIn('gemmini.profile_begin', names)
                        self.assertNotIn('gemmini.profile_end', names)
                        continue
                    self.assertEqual(names.count('gemmini.profile_begin'), 1)
                    self.assertEqual(names.count('gemmini.profile_end'), 1)
                    intervals = [name for name in names if name in
                                 ('gemmini.profile_begin', 'linalg.matmul', 'gemmini.profile_end')]
                    self.assertEqual(intervals, ['gemmini.profile_begin'] +
                                     ['linalg.matmul'] * 4 + ['gemmini.profile_end'])
                else:
                    self.assertEqual(names.count('tvela.attention'), 2)
                    self.assertEqual(names.count('gemmini.profile_begin'), 1)
                    self.assertEqual(names.count('gemmini.profile_end'), 1)
                    calls = [op for op in function.regions[0].blocks[0].operations
                             if op.operation.name == 'tvela.attention']
                    for call in calls:
                        self.assertIn('profiler_flags = 0', str(call))
                self.assertEqual(names[0], 'gemmini.profile_begin')
                accelerator = 'linalg.matmul' if single else 'tvela.attention'
                last = max(i for i, name in enumerate(names) if name == accelerator)
                self.assertEqual(names.index('gemmini.profile_end'), last + 2)

    def test_multihead_trace_requires_total_capacity(self):
        inputs = example_inputs(rows=3, sequence=7, dim=16, heads=2)
        for target, fused in (('4x8', True), ('1x16', False)):
            bound = trace_record_bound(target, 3, 7, 16)
            profile = ProfilerConfig(profiler_trace=True, cycle_measure=True,
                                     trace_capacity=bound)
            model = (Attention(target, profile, query_base=4) if fused else
                     SingleVpuSoftmaxAttention(query_base=4, profiler=profile))
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, f'at least {2 * bound}'):
                    export_linalg_mlir(model, inputs, Path(directory) / 'attention.mlir',
                                       profiler=None if fused else profile)

    def test_profiler_survives_export(self):
        for target, target_id in (("1x16", 0), ("4x8", 1)):
            model = Attention(target, ProfilerConfig(True, True, True, 1024, cycle_measure=True))
            graph = torch.export.export(model, example_inputs()).graph
            calls = [n for n in graph.nodes if n.op == "call_function"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].target, torch.ops.tvela.attention.default)
            self.assertEqual(calls[0].args[3], target_id)
            self.assertEqual(calls[0].args[-2:], (15, 1024))

    def test_trace_and_cycles_default_survives_export(self):
        for target in ("1x16", "4x8"):
            graph = torch.export.export(Attention(target), example_inputs()).graph
            calls = [n for n in graph.nodes if n.op == "call_function"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].args[-2:], (10, 4096))

    def test_profiler_flags_are_independent(self):
        for flags in range(16):
            profile = ProfilerConfig(gemmini_counter=bool(flags & 1),
                                     profiler_trace=bool(flags & 2),
                                     vpu_counters=bool(flags & 4),
                                     cycle_measure=bool(flags & 8))
            self.assertEqual(profile.flags, flags)
            graph = torch.export.export(Attention("1x16", profile),
                                        example_inputs()).graph
            calls = [n for n in graph.nodes if n.op == "call_function"]
            self.assertEqual(calls[0].args[-2:], (flags, 4096))

    def test_trace_requires_sufficient_buffer(self):
        q, k, v = example_inputs(rows=17, sequence=41, dim=32)
        for target, bound in (("1x16", 144), ("4x8", 864)):
            self.assertEqual(trace_record_bound(target, 17, 41, 32), bound)
            with self.assertRaisesRegex(ValueError, f"at least {bound}"):
                attention(q, k, v, target=target, query_base=24,
                          profiler=ProfilerConfig(True, True, True, bound - 1))
            expected = attention(q, k, v, target=target, query_base=24)
            actual = attention(q, k, v, target=target, query_base=24,
                               profiler=ProfilerConfig(True, True, True, bound))
            torch.testing.assert_close(actual, expected)
            # Counter-only profiling does not start the DMA writer.
            actual = attention(q, k, v, target=target, query_base=24,
                               profiler=ProfilerConfig(True, False, True, 1))
            torch.testing.assert_close(actual, expected)

    def test_trace_bound_does_not_wrap_large_dimensions(self):
        self.assertGreater(trace_record_bound("4x8", 2147483647,
                                             2147483647, 2147483647), 2**64)

    def test_large_profiler_array_survives_export(self):
        # The large 4x8 case needs more than the former artificial 1M cap.
        # Export exercises both the public config and custom-op fake validator.
        self.assertEqual(trace_record_bound("4x8", 256, 4096, 128), 3145728)
        profile = ProfilerConfig(gemmini_counter=True, profiler_trace=True,
                                 vpu_counters=False, trace_capacity=4194304)
        model = Attention("4x8", profile, query_base=3840)
        graph = torch.export.export(model, example_inputs(256, 4096, 128)).graph
        calls = [n for n in graph.nodes if n.op == "call_function"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].target, torch.ops.tvela.attention.default)
        self.assertEqual(calls[0].args[-2:], (3, 4194304))

    def test_profiler_array_rejects_unrepresentable_storage(self):
        for capacity in (0, -1, 1.5, True, (1 << 63) // 8):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                ProfilerConfig(trace_capacity=capacity)

    def test_collective_trace_bound_covers_each_engine(self):
        # The same model has a smaller physical tile size on 4x8. A four-way
        # partition does not permit dividing the worst-case DMA capture by 4.
        self.assertEqual(trace_record_bound("1x16", 16, 32, 32), 48)
        self.assertEqual(trace_record_bound("4x8", 16, 32, 32), 384)

    def test_reject_unsupported(self):
        q, k, v = example_inputs()
        cases = [dict(target="gemmini"), dict(query_base=-1), dict(query_base=32),
                 dict(scale=0), dict(scale=float("nan")), dict(is_causal=False)]
        for options in cases:
            with self.assertRaises(ValueError):
                attention(q, k, v, **options)
        with self.assertRaises(ValueError):
            attention(q.float(), k, v)
        with self.assertRaises(ValueError):
            attention(q, k, v[:, :16].contiguous())
        with self.assertRaises(ValueError):
            attention(q[:, ::2], k[:, ::2], v[:, ::2])
        with self.assertRaises(ValueError):
            ProfilerConfig(trace_capacity=0)


if __name__ == "__main__":
    unittest.main()
