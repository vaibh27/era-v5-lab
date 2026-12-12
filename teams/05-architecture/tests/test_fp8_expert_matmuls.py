"""CPU checks for lab5/fp8_expert_matmuls/fp8_bench.py (design task 8): the reference fp8 quantizers, the
operand layout of each GEMM role, PyTorch's scale-shape contract, and the crossover rule. The GPU timings
themselves are not run here."""

import ast
import json
import re
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "fp8_expert_matmuls"))
import fp8_bench as fb  # noqa: E402


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


class QuantizerTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(256, 512, generator=g)
        self.w = torch.randn(384, 512, generator=g) / 512**0.5

    def test_round_trip_error_is_e4m3_rounding(self):
        # e4m3 keeps 3 mantissa bits: relative rounding error per normal value is at most 2^-4.
        for kind, t in (("tensor", self.x), ("row", self.x), ("1x128", self.x), ("128x128", self.w)):
            q, s = fb.QUANT[kind](t)
            self.assertEqual(q.dtype, fb.E4M3)
            back = fb.dequant(q, s, kind)
            self.assertLess(_rel(back, t), 2**-4, kind)
            big = t.abs() > t.abs().amax() / 16  # well inside the normal range
            elem = ((back - t).abs() / t.abs())[big]
            self.assertLessEqual(float(elem.max()), 2**-4 + 1e-6, kind)

    def test_e5m2_round_trip(self):
        # e5m2 (torchao's tensorwise gradient format) keeps 2 mantissa bits: rounding error at most 2^-3.
        q, s = fb.quant_tensorwise(self.x, fb.E5M2)
        self.assertEqual(q.dtype, fb.E5M2)
        back = fb.dequant(q, s, "tensor")
        big = self.x.abs() > self.x.abs().amax() / 16
        self.assertLessEqual(float(((back - self.x).abs() / self.x.abs())[big].max()), 2**-3 + 1e-6)
        self.assertGreater(_rel(back, self.x), _rel(fb.dequant(*fb.quant_tensorwise(self.x), "tensor"), self.x))

    def test_scale_shapes(self):
        self.assertEqual(fb.quant_tensorwise(self.x)[1].shape, torch.Size([]))
        self.assertEqual(fb.quant_rowwise(self.x)[1].shape, (256, 1))
        self.assertEqual(fb.quant_1x128(self.x)[1].shape, (256, 4))
        self.assertEqual(fb.quant_128x128(self.w)[1].shape, (3, 4))

    def test_amax_maps_to_fp8_max(self):
        q, s = fb.quant_1x128(self.x)
        tiles = q.float().reshape(256, 4, 128).abs().amax(-1)
        self.assertTrue(torch.allclose(tiles, torch.full_like(tiles, fb.FP8_MAX)))
        q, _ = fb.quant_tensorwise(self.x)
        self.assertEqual(float(q.float().abs().max()), fb.FP8_MAX)
        q, _ = fb.quant_tensorwise(self.x, fb.E5M2)
        self.assertEqual(float(q.float().abs().max()), float(torch.finfo(fb.E5M2).max))
        q, _ = fb.quant_rowwise(self.x)
        rows = q.float().abs().amax(-1)
        self.assertTrue(torch.allclose(rows, torch.full_like(rows, fb.FP8_MAX)))
        q, _ = fb.quant_128x128(self.w)
        blocks = q.float().reshape(3, 128, 4, 128).abs().amax(dim=(1, 3))
        self.assertTrue(torch.allclose(blocks, torch.full_like(blocks, fb.FP8_MAX)))

    def test_rowwise_power_of_2_scales_match_torchao(self):
        # torchao amax_to_scale with round_scales_to_power_of_2: multiplier = 2^floor(log2(fp8_max / amax)).
        q, s = fb.quant_rowwise(self.x, pow2=True)
        mult = 1.0 / s
        self.assertTrue(torch.equal(mult, torch.exp2(torch.round(torch.log2(mult)))))  # powers of 2
        amax = self.x.abs().amax(-1, keepdim=True).double()
        want = torch.exp2(torch.floor(torch.log2((fb.FP8_MAX / amax).float())))
        self.assertTrue(torch.equal(mult, want))
        self.assertLessEqual(float(q.float().abs().max()), fb.FP8_MAX)  # rounding down never overflows
        self.assertGreater(float(q.float().abs().amax(-1).min()), fb.FP8_MAX / 2 - 1e-3)
        self.assertLess(_rel(fb.dequant(q, s, "row"), self.x), 2**-4)
        self.assertTrue(fb.recipe_pow2("fp8_row"))
        self.assertFalse(fb.recipe_pow2("fp8_tensor") or fb.recipe_pow2("fp8_block"))

    def test_block_scales_are_local(self):
        # A large value in one 1x128 tile (or one 128x128 block) changes only that tile's scale.
        x2 = self.x.clone()
        x2[5, 130] = 1e4
        s1, s2 = fb.quant_1x128(self.x)[1], fb.quant_1x128(x2)[1]
        changed = (s1 != s2).nonzero().tolist()
        self.assertEqual(changed, [[5, 1]])
        w2 = self.w.clone()
        w2[200, 300] = 1e4
        b1, b2 = fb.quant_128x128(self.w)[1], fb.quant_128x128(w2)[1]
        self.assertEqual((b1 != b2).nonzero().tolist(), [[1, 2]])

    def test_zero_tiles_give_zeros_not_nan(self):
        # Idle experts and padding tokens give all-zero rows, tiles and blocks.
        z = torch.zeros(128, 256)
        for kind in fb.QUANT:
            q, s = fb.QUANT[kind](z)
            back = fb.dequant(q, s, kind)
            self.assertFalse(torch.isnan(back).any(), kind)
            self.assertEqual(float(back.abs().max()), 0.0, kind)

    def test_block_quantizers_refuse_uneven_shapes(self):
        with self.assertRaises(ValueError):
            fb.quant_1x128(torch.randn(4, 200))
        with self.assertRaises(ValueError):
            fb.quant_128x128(torch.randn(200, 256))


class GemmLayoutTests(unittest.TestCase):
    def setUp(self):
        self.x, self.w, self.g = fb.make_inputs(256, 512, 768, "gauss", seed=1, device="cpu", dtype=torch.float32)

    def test_roles_compute_the_training_products(self):
        want = {"fwd": self.x @ self.w.t(), "dgrad": self.g @ self.w, "wgrad": self.g.t() @ self.x}
        dims = {"fwd": (256, 512, 768), "dgrad": (256, 768, 512), "wgrad": (768, 256, 512)}
        for role in fb.ROLES:
            a, bt = fb.gemm_operands(role, self.x, self.w, self.g)
            self.assertEqual((a.shape[0], a.shape[1], bt.shape[0]), dims[role], role)
            self.assertEqual(a.shape[1], bt.shape[1], role)
            self.assertTrue(torch.allclose(a @ bt.t(), want[role], rtol=1e-5, atol=1e-4), role)

    def test_recipe_is_deepseek_v3(self):
        self.assertEqual(fb.recipe_kinds("fp8_block", "fwd"), ("1x128", "128x128"))
        self.assertEqual(fb.recipe_kinds("fp8_block", "dgrad"), ("1x128", "128x128"))
        self.assertEqual(fb.recipe_kinds("fp8_block", "wgrad"), ("1x128", "1x128"))
        self.assertEqual(fb.recipe_kinds("fp8_block_triton", "wgrad"), ("1x128", "1x128"))
        self.assertEqual(fb.recipe_kinds("fp8_tensor", "wgrad"), ("tensor", "tensor"))
        self.assertEqual(fb.recipe_kinds("fp8_row", "fwd"), ("row", "row"))

    def test_recipe_dtypes_match_torchao(self):
        # torchao tensorwise: output gradient in e5m2 (dY in dgrad, dY.T in wgrad), the rest e4m3.
        self.assertEqual(fb.recipe_dtypes("fp8_tensor", "fwd"), (fb.E4M3, fb.E4M3))
        self.assertEqual(fb.recipe_dtypes("fp8_tensor", "dgrad"), (fb.E5M2, fb.E4M3))
        self.assertEqual(fb.recipe_dtypes("fp8_tensor", "wgrad"), (fb.E5M2, fb.E4M3))
        for arm in ("fp8_row", "fp8_block", "fp8_block_triton"):
            for role in fb.ROLES:
                self.assertEqual(fb.recipe_dtypes(arm, role), (fb.E4M3, fb.E4M3), (arm, role))

    def test_scale_shapes_meet_the_scaled_mm_contract(self):
        # PyTorch's meta kernel for _scaled_mm checks the scale shapes of every scaling recipe.
        m, k, n = 256, 512, 768
        a8 = torch.empty(m, k, dtype=fb.E4M3, device="meta")
        bt8 = torch.empty(n, k, dtype=fb.E4M3, device="meta")
        x, w = torch.randn(m, k), torch.randn(n, k)
        cases = {
            "tensor": (fb.quant_tensorwise(x)[1], fb.quant_tensorwise(w)[1]),
            "row": (fb.quant_rowwise(x)[1], fb.quant_rowwise(w)[1].t().contiguous()),
            "1x128,128x128": (fb.quant_1x128(x)[1], fb.quant_128x128(w)[1].t()),
            "1x128,1x128": (fb.quant_1x128(x)[1], fb.quant_1x128(w)[1].t()),
        }
        for name, (sa, sb) in cases.items():
            out = torch._scaled_mm(a8, bt8.t(), scale_a=sa.float().to("meta"), scale_b=sb.float().to("meta"),
                                   out_dtype=torch.bfloat16)
            self.assertEqual(tuple(out.shape), (m, n), name)
        with self.assertRaises(Exception):  # a wrong (untransposed) block scale is refused
            torch._scaled_mm(a8, bt8.t(), scale_a=cases["1x128,128x128"][0].to("meta"),
                             scale_b=fb.quant_128x128(w)[1].float().to("meta"), out_dtype=torch.bfloat16)

    def test_emulation_matches_pytorch_scaled_mm_on_cpu(self):
        # The dequantization convention (x ~= q * s) is the one torch._scaled_mm uses.
        qa, sa = fb.quant_tensorwise(self.x)
        qb, sb = fb.quant_tensorwise(self.w)
        try:
            got = torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
        except (RuntimeError, NotImplementedError) as e:
            self.skipTest(f"CPU _scaled_mm unavailable: {e}")
        want = fb.emulated_gemm(self.x, self.w, "tensor", "tensor")
        self.assertLess(_rel(got, want), 1e-5)

    def test_block_scaling_keeps_the_small_tokens_that_per_tensor_loses(self):
        # Token rows whose magnitudes differ by up to 2^16. e4m3's exponent range covers most of that, so the
        # whole-tensor error barely moves; but one per-tensor scale pushes the smallest rows into the e4m3
        # subnormals, and their own (row-relative) error grows. 1x128 tiles keep every row at e4m3 rounding.
        # Measured on the reference math (fp32 products of the dequantized operands).
        x, w, g = fb.make_inputs(512, 512, 768, "rowscale", seed=7, device="cpu", dtype=torch.float32)
        ref = {"fwd": x @ w.t(), "dgrad": g @ w, "wgrad": g.t() @ x}
        for role in ("fwd", "dgrad"):
            a, bt = fb.gemm_operands(role, x, w, g)
            out_t = fb.emulated_gemm(a, bt, *fb.recipe_kinds("fp8_tensor", role))
            out_b = fb.emulated_gemm(a, bt, *fb.recipe_kinds("fp8_block", role))
            self.assertLess(_rel(out_t, ref[role]), 0.06, role)  # the global error hides it
            worst_t, worst_b = fb.worst_row_rel(out_t, ref[role]), fb.worst_row_rel(out_b, ref[role])
            self.assertLess(worst_b, 0.06, role)
            self.assertLess(worst_b * 4, worst_t, role)

    def test_gaussian_inputs_all_recipes_close(self):
        for role in fb.ROLES:
            a, bt = fb.gemm_operands(role, self.x, self.w, self.g)
            ref = a @ bt.t()
            for arm in ("fp8_tensor", "fp8_row", "fp8_block"):
                self.assertLess(_rel(fb.emulated_gemm(a, bt, *fb.recipe_kinds(arm, role)), ref), 0.06, (role, arm))


class InputAndRuleTests(unittest.TestCase):
    def test_outlier_channels(self):
        x, _, _ = fb.make_inputs(64, 1000, 128, "outlier", seed=3, device="cpu", dtype=torch.float32)
        col = x.abs().mean(0)
        self.assertEqual(int((col > 10).sum()), 10)

    def test_rowscale_spread(self):
        x, _, g = fb.make_inputs(4096, 128, 128, "rowscale", seed=3, device="cpu", dtype=torch.float32)
        r = x.norm(dim=1)
        self.assertGreater(float(r.max() / r.min()), 2**12)

    def test_inputs_are_seeded(self):
        a = fb.make_inputs(32, 128, 128, "gauss", seed=5, device="cpu")
        b = fb.make_inputs(32, 128, 128, "gauss", seed=5, device="cpu")
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))

    def test_crossover_rule(self):
        self.assertEqual(fb.crossover_m([(128, 0.5), (256, 0.9), (512, 1.1), (1024, 1.3)]), 512)
        # One noisy win at a small M does not count: fp8 must stay faster at every larger M.
        self.assertEqual(fb.crossover_m([(128, 1.2), (256, 0.9), (512, 1.1), (1024, 1.3)]), 512)
        self.assertIsNone(fb.crossover_m([(128, 0.5), (1024, 0.95)]))
        # A win must clear the threshold (1.05 by default): 1.01 is parity, not a win.
        self.assertEqual(fb.crossover_m([(128, 1.01), (256, 1.2)]), 256)
        self.assertEqual(fb.crossover_m([(128, 1.01), (256, 1.2)], threshold=1.0), 128)
        self.assertIsNone(fb.crossover_m([(128, 1.04), (256, 1.03)]))
        self.assertIsNone(fb.crossover_m([(128, 1.5), (256, None)]))

    def test_shape_list(self):
        class A:  # argparse stand-in
            shapes, smoke = ["design30B:2560:1024"], False
        shapes = fb.linear_shapes(A)
        names = {(s[0], s[1]) for s in shapes}
        self.assertIn(("design30B", "up"), names)
        self.assertIn(("T2-dryrun2", "down"), names)
        self.assertIn(("T2-dryrun2", "down", 768, 512, fb.M_SWEEP), shapes)
        self.assertIn(("T2-dense-fastpath", "gate_up_all_experts", 512, 12288, [2048, 16384]), shapes)
        for name, kind, d_in, d_out, ms in shapes:
            self.assertEqual(d_in % 128, 0, name)
            self.assertEqual(d_out % 128, 0, name)
            self.assertTrue(all(m % 128 == 0 for m in ms), name)

    def test_report_finds_the_crossover(self):
        import contextlib
        import io
        import json

        import fp8_report as report

        env = {"level": "env", "gpu": "class A", "torch": "x", "cuda": "y"}
        rows = [env]
        key = {"shape": "S", "linear": "up", "d_in": 512, "d_out": 768, "gpu": "class A"}
        for m, fp8_ms in ((128, 2.0), (256, 1.2), (512, 0.8), (1024, 0.6)):
            rows.append({**key, "level": "linear", "arm": "bf16", "M": m, "status": "ok", "ms": 9.0,
                         "gpu_ms": 1.0, "peak_mb": 4})
            rows.append({**key, "level": "linear", "arm": "fp8_block", "M": m, "status": "ok", "ms": 9.0 * 4,
                         "gpu_ms": fp8_ms, "peak_mb": 3})
        rows.append({**key, "level": "linear", "arm": "fp8_row", "M": 128, "status": "error",
                     "error": "RuntimeError: rowwise requires compatible hardware"})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fake.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                report.main([str(p)])
        text = buf.getvalue()
        lines = [ln for ln in text.splitlines() if ln.startswith("| class A | S | up")]
        # Order: GPU-time fp8 table, its bf16 reference, eager fp8 table, its bf16 reference.
        self.assertEqual(len(lines), 4, lines)
        kernel, eager = lines[0], lines[2]
        self.assertTrue(kernel.rstrip().endswith("| 512 |"), kernel)  # 1.0/0.8 > 1 from M = 512 on
        self.assertIn("1.25", kernel)
        self.assertIn("0.25", eager)  # eager fp8 is 4x slower here
        self.assertIn("not within 1024", eager)
        self.assertIn("rowwise requires compatible hardware", text)

    def test_chart_combines_gate_up_down(self):
        import json

        import fp8_chart

        rows = []
        for gpu in ("class A", "class B"):
            for m in (128, 1024, 16384):
                for lin, t_bf16 in (("up", 1.0), ("down", 2.0)):
                    key = {"level": "linear", "status": "ok", "shape": "T2-dryrun2", "linear": lin, "M": m,
                           "gpu": gpu, "finite_first": True, "finite_last": True}
                    rows.append({**key, "arm": "bf16", "gpu_ms": t_bf16})
                    rows.append({**key, "arm": "fp8_tensor", "gpu_ms": t_bf16 / 2})
                    if gpu == "class B":
                        rows.append({**key, "arm": "fp8_block", "gpu_ms": t_bf16})
                    rows.append({**key, "arm": "fp8_block_triton", "gpu_ms": t_bf16 * 2})
                    rows.append({**key, "arm": "fp8_row", "gpu_ms": t_bf16, "finite_last": False})
        data, kern = fp8_chart.expert_speedups(rows)
        a, b = "class A", "class B"
        self.assertEqual(data[a]["T2-dryrun2"]["fp8_tensor"], [(128, 2.0), (1024, 2.0), (16384, 2.0)])
        self.assertEqual(data[a]["T2-dryrun2"]["fp8_block"][0], (128, 0.5))  # Triton where cuBLAS is absent
        self.assertEqual(data[b]["T2-dryrun2"]["fp8_block"][0], (128, 1.0))  # cuBLAS where it runs
        self.assertEqual(kern, {a: "Triton kernel", b: "cuBLAS kernel"})
        self.assertNotIn("fp8_row", data[a]["T2-dryrun2"])  # non-finite rows are left out
        # A GPU whose full step was timed by the profiler's kernel sum (the earlier method) is flagged.
        flagged = [dict(r, gpu_ms_source="profiler") if r["gpu"] == "class A" else r for r in rows]
        _, kern2 = fp8_chart.expert_speedups(flagged)
        self.assertIn("profiler kernel sum", kern2[a])
        self.assertEqual(kern2[b], "cuBLAS kernel")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows))
            fp8_chart.main([str(p), "--out", str(Path(d) / "c")])
            for theme in ("light", "dark"):
                text = (Path(d) / f"c-{theme}.svg").read_text()
                self.assertTrue(text.startswith("<svg"))
                self.assertIn("per-tensor 2.00x", text)

    def test_only_filter(self):
        class A:
            shapes, smoke, only = None, False, "DeepSeek-V3,T2-dense-fastpath"
        names = [(s[0], s[1]) for s in fb.linear_shapes(A)]
        self.assertEqual(names, [("DeepSeek-V3", "up"), ("DeepSeek-V3", "down"),
                                 ("T2-dense-fastpath", "gate_up_all_experts")])

    def test_expert_weighting_and_fast_accum_choice(self):
        import fp8_report as report

        rows = []
        key = {"status": "ok", "shape": "S", "M": 1024, "gpu": "G"}
        # Linear level, deliberately not proportional: an expert is 2 x up + 1 x down.
        for arm, up, down in (("bf16", 1.0, 10.0), ("fp8_tensor", 2.0, 1.0)):
            rows.append({**key, "level": "linear", "arm": arm, "linear": "up", "gpu_ms": up,
                         "gpu_ms_rounds": [up, up * 1.1], "finite_first": True, "finite_last": True})
            rows.append({**key, "level": "linear", "arm": arm, "linear": "down", "gpu_ms": down,
                         "gpu_ms_rounds": [down, down], "finite_first": True, "finite_last": True})
        t = report.expert_times(rows, "linear")[("G", "S", 1024)]
        self.assertAlmostEqual(t["bf16"][0], 12.0)
        self.assertAlmostEqual(t["fp8_tensor"][0], 5.0)
        self.assertEqual(t["bf16"][1], [12.0, 12.2])
        self.assertEqual(report._ratio_cell(t["bf16"], t["fp8_tensor"]), "2.40 (2.26-2.40)")  # round 2: 12.2 / 5.4
        # GEMM level: torchao runs the per-tensor forward GEMM with use_fast_accum=True, the rest off.
        rows = []
        for lin in ("up", "down"):
            for role in fb.ROLES:
                g = {**key, "level": "gemm", "linear": lin, "role": role}
                rows.append({**g, "arm": "bf16", "fast_accum": False, "gpu_ms": 1.0})
                rows.append({**g, "arm": "fp8_tensor", "fast_accum": False, "gpu_ms": 1.0})
                rows.append({**g, "arm": "fp8_tensor", "fast_accum": True, "gpu_ms": 0.5})
                rows.append({**g, "arm": "fp8_block", "fast_accum": False, "gpu_ms": 2.0})
        off = report.expert_times(rows, "gemm")[("G", "S", 1024)]
        asto = report.expert_times(rows, "gemm_torchao")[("G", "S", 1024)]
        self.assertAlmostEqual(off["fp8_tensor"][0], 9.0)   # 3 GEMMs x (2 up + 1 down), all off
        self.assertAlmostEqual(asto["fp8_tensor"][0], 7.5)  # the 3 forward GEMMs at 0.5
        self.assertAlmostEqual(asto["fp8_block"][0], 18.0)  # blockwise: off everywhere
        self.assertAlmostEqual(asto["bf16"][0], 9.0)

    def test_numerics_table_drops_nan_rows(self):
        import fp8_report as report

        base = {"level": "numerics", "status": "ok", "gpu": "G", "dist": "gauss", "arm": "fp8_tensor",
                "relfro_y": 0.04, "relfro_dx": 0.06, "worstrow_y": 0.05, "worstrow_dx": 0.07}
        text = report.numerics_table([{**base, "relfro_dw": float("nan")}, {**base, "relfro_dw": 0.059}])
        line = next(ln for ln in text.splitlines() if "| fp8_tensor |" in ln)
        self.assertIn("5.90e-02", line)
        self.assertNotIn("nan", line.lower())

    def test_grad_coverage(self):
        import torch as T
        st = {"y": T.ones(2, 2), "dx": T.ones(2, 3), "dw": T.zeros(2, 3)}
        self.assertEqual(fb.grad_coverage(st), {"weight": "zero", "input": "covered"})
        st["dw"] = None
        self.assertEqual(fb.grad_coverage(st)["weight"], "none")
        x, w, g = fb.make_inputs(64, 128, 256, "gauss", seed=2, device="cpu", dtype=T.float32)
        mod, _ = fb.build_linear("bf16", w, "none")
        step, st = fb.linear_step(mod, x, g)
        step()
        self.assertEqual(fb.grad_coverage(st), {"weight": "covered", "input": "covered"})

    def test_report_skip_drops_one_shape_of_one_file(self):
        import json

        import fp8_report as report

        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            a.write_text("\n".join(json.dumps({"level": "gemm", "shape": s}) for s in ("X", "Y")))
            b.write_text(json.dumps({"level": "gemm", "shape": "X"}))
            rows = report.load([a, b], ["a.jsonl:X"])
        self.assertEqual([(r["_file"], r["shape"]) for r in rows], [("a.jsonl", "Y"), ("b.jsonl", "X")])

    def test_crossover_threshold_is_strict(self):
        self.assertIsNone(fb.crossover_m([(128, 1.05), (256, 1.05)]))  # exactly 1.05 is parity, not a win
        self.assertEqual(fb.crossover_m([(128, 1.0501)]), 128)

    def test_torchao_fast_accum_choice(self):
        import fp8_report as report
        self.assertTrue(report._torchao_fast_accum("fp8_tensor", "fwd"))
        self.assertTrue(report._torchao_fast_accum("fp8_row", "fwd"))
        for arm in ("fp8_tensor", "fp8_row"):
            for role in ("dgrad", "wgrad"):
                self.assertFalse(report._torchao_fast_accum(arm, role))
        for arm in ("bf16", "fp8_block", "fp8_block_triton"):
            self.assertFalse(report._torchao_fast_accum(arm, "fwd"))

    def test_coverage_table_reports_uncovered_and_coverage_rows(self):
        import fp8_report as report
        rows = [
            {"level": "linear", "status": "ok", "gpu": "G", "arm": "bf16", "shape": "S", "M": 128,
             "grad_coverage": {"weight": "covered", "input": "covered"}},
            {"level": "coverage", "status": "ok", "gpu": "G", "arm": "fp8_tensor", "shape": "S",
             "M": 2048, "grad_coverage": {"weight": "zero", "input": "covered"}},
        ]
        text = report.coverage_table(rows)
        line = next(ln for ln in text.splitlines() if "| fp8_tensor |" in ln)
        self.assertIn("zero", line)  # a level='coverage' row is read, and 'zero' is reported, not hidden
        self.assertIn("| bf16 | covered | covered |", text)
        self.assertIn("S: M 128, 2048", text)  # the caption says exactly which shapes and M were checked


class ReportGuardTests(unittest.TestCase):
    def test_unmatched_skip_fails_loudly(self):
        import json

        import fp8_report as report

        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.jsonl"
            a.write_text(json.dumps({"level": "gemm", "shape": "X"}))
            with self.assertRaises(SystemExit):
                report.load([a], ["a.jsonl:Typo"])

    def test_no_ratio_across_timing_methods(self):
        import fp8_report as report

        key = {"level": "linear", "status": "ok", "gpu": "G", "shape": "S", "linear": "up",
               "d_in": 512, "d_out": 768, "M": 128}
        rows = [{**key, "arm": "bf16", "gpu_ms": 1.0, "gpu_ms_source": "cuda_graph"},
                {**key, "arm": "fp8_tensor", "gpu_ms": 0.5, "gpu_ms_source": "profiler"},
                {**key, "M": 256, "arm": "bf16", "gpu_ms": 1.0, "gpu_ms_source": "cuda_graph"},
                {**key, "M": 256, "arm": "fp8_tensor", "gpu_ms": 0.5, "gpu_ms_source": "cuda_graph"}]
        sp, _ = report._speedups(rows, "linear", ("shape", "linear", "d_in", "d_out"))
        self.assertEqual(sp[("G", "S", "up", 512, 768, "fp8_tensor")], {128: None, 256: 2.0})

    def test_whole_expert_needs_one_timer_for_bf16_and_fp8(self):
        import fp8_report as report

        def row(arm, linear, src):
            return {"level": "linear", "status": "ok", "gpu": "G", "shape": "X", "M": 128,
                    "arm": arm, "linear": linear, "gpu_ms": 1.0, "gpu_ms_source": src}

        rows = [row("bf16", l, "cuda_graph") for l in ("up", "down")]
        rows += [row("fp8_tensor", l, "cuda_graph") for l in ("up", "down")]
        rows += [row("fp8_block", l, "profiler_kernel_sum") for l in ("up", "down")]
        t = report.expert_times(rows, "linear")
        self.assertEqual(sorted(t[("G", "X", 128)]), ["bf16", "fp8_tensor"])

    def test_label_separates_files(self):
        import json

        import fp8_report as report

        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            row = {"level": "linear", "gpu": "G", "shape": "X"}
            a.write_text(json.dumps(row))
            b.write_text(json.dumps(row))
            rows = report.load([a, b], labels=["a.jsonl:G dynamic", "b.jsonl:G static"])
            self.assertEqual([report.gpu_label(r) for r in rows], ["G dynamic", "G static"])
            with self.assertRaises(SystemExit):
                report.load([a], labels=["c.jsonl:x"])

    def test_env_table_leaves_out_the_card_name(self):
        import fp8_report as report

        smi = "FixtureCard, 600.1, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22"
        row = {"level": "env", "_file": "f.jsonl", "_label": "class A, run", "gpu": "FixtureCard",
               "torch": "t", "cuda": "c", "torchao": "a", "triton": "r", "nvidia_smi": smi}
        text = report.env_table([row])
        self.assertIn("class A, run", text)
        self.assertIn("| 600.1, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22 |", text)
        self.assertNotIn("FixtureCard", text)
        self.assertEqual(report.smi_without_name("unavailable: boom"), "unavailable: boom")
        self.assertIsNone(report.smi_without_name(None))
        telemetry = report.smi_without_name(row.pop("nvidia_smi"))
        row.update(gpu="one cloud GPU (class A)", gpu_telemetry=telemetry)
        self.assertEqual(report.env_table([row]), text)

    def test_env_table_keeps_only_the_first_gpu_line(self):
        import fp8_report as report

        two = ("FixtureCard, 600.1, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22\n"
               "OtherFixtureCard, 601.2, 210 MHz, 1410 MHz, 55.00 W, 400.00 W, 30.00")
        self.assertEqual(report.smi_without_name(two), "600.1, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22")
        row = {"level": "env", "_file": "f.jsonl", "_label": "class A, run", "gpu": "FixtureCard",
               "torch": "t", "cuda": "c", "torchao": "a", "triton": "r", "nvidia_smi": two}
        text = report.env_table([row])
        self.assertIn("| 600.1, 345 MHz, 1980 MHz, 67.70 W, 700.00 W, 24.22 |", text)
        self.assertNotIn("FixtureCard", text)
        self.assertNotIn("OtherFixtureCard", text)
        self.assertNotIn("601.2", text)

    def test_ratio_format_near_threshold(self):
        import fp8_report as report
        self.assertEqual(report.fmt_ratio(1.0487), "1.049")
        self.assertEqual(report.fmt_ratio(1.0512), "1.051")
        self.assertEqual(report.fmt_ratio(1.2), "1.20")


class RunScriptTests(unittest.TestCase):
    """run_fp8_bench.py with a stand-in for the subprocess call: it names the raw files with the prefix, runs one
    process per shape (or per shape and M), joins the parts in order and logs a failure. No GPU is needed."""

    PATH = TEAM / "lab5" / "fp8_expert_matmuls" / "run_fp8_bench.py"

    def setUp(self):
        import run_fp8_bench as rb
        self.rb = rb
        self.calls = []
        self.fail_shapes = set()
        self.nan_rc = 0

    def fake_run(self, cmd, capture_output=True, text=True):
        # cmd: [python, script, "--out", path, "--only", shape, *argv, *extra]
        self.calls.append(cmd)
        if "--out" not in cmd:  # nan_repro.py prints its rows
            return types.SimpleNamespace(returncode=self.nan_rc, stdout='{"x": 1}\n', stderr="boom" if self.nan_rc else "")
        out, shape = cmd[cmd.index("--out") + 1], cmd[cmd.index("--only") + 1]
        m = cmd[cmd.index("--ms") + 1] if "--ms" in cmd else None
        Path(out).write_text(json.dumps({"shape": shape, "M": m}) + "\n")
        return types.SimpleNamespace(returncode=1 if shape in self.fail_shapes else 0, stdout="out",
                                     stderr="kernel.py uses sm_" + "123 at /fixture-private/worker.py:123")

    def run_main(self, argv):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(self.rb.subprocess, "run", self.fake_run):
            raw = Path(d) / "raw"
            raw.mkdir()
            rc = self.rb.main(argv, raw=raw)
            files = {p.name: p.read_text() for p in raw.glob("*") if p.is_file()}
        return rc, files

    def test_options_become_benchmark_arguments(self):
        args = self.rb.parse(["--smoke", "--arms", "bf16,fp8_tensor", "--shapes", "x:256:128,y:512:256", "--ms", "128",
                              "--compile-mode", "static", "--fast-accum-both", "--skip-gemm", "--skip-numerics",
                              "--coverage-only"])
        argv = self.rb.build_argv(args)
        self.assertEqual(argv, ["--coverage-only", "--ms", "128", "--skip-gemm", "--skip-numerics", "--smoke",
                                "--arms", "bf16,fp8_tensor", "--shapes", "x:256:128", "y:512:256",
                                "--compile", "static", "--fast-accum-both"])
        self.assertEqual(self.rb.build_argv(self.rb.parse(["--no-compile"])), ["--no-compile"])
        self.assertEqual(self.rb.build_argv(self.rb.parse([])), ["--compile", "dynamic"])  # fast-accum is explicit
        for bad in (["--ms", "512", "--ms-each", "512"], ["--compile-mode", "bogus"]):  # refused with exit code 2
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as cm:
                self.rb.parse(bad)
            self.assertEqual(cm.exception.code, 2)

    def test_run_id_uses_the_neutral_prefix_and_has_no_gpu_option(self):
        a = self.rb.parse([])
        self.assertEqual(a.prefix, "gpu")
        self.assertFalse(hasattr(a, "gpu"))
        self.assertEqual(self.rb.run_id_for(self.rb.parse(["--prefix", "class-a", "--smoke"]), "S"), "class-a-smoke-S")
        self.assertEqual(self.rb.run_id_for(self.rb.parse(["--prefix", "class-a", "--tag", "full"]), "S"), "class-a-full-S")
        self.assertEqual(self.rb.run_shapes_for(self.rb.parse(["--smoke"])), ["T2-dryrun2", "Qwen3-30B-A3B"])
        self.assertEqual(self.rb.run_shapes_for(self.rb.parse(["--only", "A1-design,B3-design"])), ["A1-design", "B3-design"])
        self.assertEqual(self.rb.run_shapes_for(self.rb.parse(["--shapes", "x:1:2"])), self.rb.SHAPES + ["x"])

    def test_one_process_per_shape_and_the_parts_are_joined_in_order(self):
        rc, files = self.run_main(["--prefix", "class-a", "--tag", "t", "--only", "B3-design,A1-design"])
        self.assertEqual(rc, 0)
        self.assertEqual([c[c.index("--only") + 1] for c in self.calls], ["B3-design", "A1-design"])
        (name,) = [n for n in files if n.endswith(".jsonl")]
        self.assertTrue(name.startswith("class-a-t-"))
        self.assertEqual([json.loads(l)["shape"] for l in files[name].splitlines()], ["B3-design", "A1-design"])
        log = json.loads(files[name[:-len(".jsonl")] + ".log"])
        self.assertEqual([e["shape"] for e in log], ["B3-design", "A1-design"])
        self.assertEqual([e["rc"] for e in log], [0, 0])

    def test_ms_each_runs_one_process_per_shape_and_m_in_order(self):
        rc, files = self.run_main(["--prefix", "class-a", "--only", "A1-design,B3-design", "--ms-each", "512,2048"])
        self.assertEqual(rc, 0)
        seen = [(c[c.index("--only") + 1], c[c.index("--ms") + 1]) for c in self.calls]
        self.assertEqual(seen, [("A1-design", "512"), ("A1-design", "2048"), ("B3-design", "512"), ("B3-design", "2048")])
        (name,) = [n for n in files if n.endswith(".jsonl")]
        rows = [json.loads(l) for l in files[name].splitlines()]
        self.assertEqual([(r["shape"], r["M"]) for r in rows], seen)

    def test_a_failed_process_is_logged_and_main_returns_nonzero(self):
        self.fail_shapes = {"A1-design"}
        rc, files = self.run_main(["--only", "A1-design,B3-design"])
        self.assertEqual(rc, 1)
        (logname,) = [n for n in files if n.endswith(".log")]
        entries = json.loads(files[logname])
        self.assertEqual([e["rc"] for e in entries], [1, 0])
        self.assertEqual(entries[0]["stderr"], "kernel.py uses a compatible GPU at worker.py:123")
        self.assertEqual(len(self.calls), 2)  # the next shape still ran

    def test_nan_repro_writes_a_prefixed_file(self):
        rc, files = self.run_main(["--nan-repro", "--prefix", "class-c"])
        self.assertEqual(rc, 0)
        (name,) = files
        self.assertRegex(name, r"^nan-repro-class-c-\d{8}-\d{6}\.jsonl$")
        self.assertTrue(self.calls[0][1].endswith("nan_repro.py"))
        self.nan_rc = 2  # a failing nan_repro.py: main returns nonzero and the file records the return code
        rc, files = self.run_main(["--nan-repro", "--prefix", "class-c"])
        self.assertEqual(rc, 1)
        self.assertIn("rc 2", list(files.values())[0])

    def test_a_real_process_gets_the_arguments_and_its_return_code_is_logged(self):
        with tempfile.TemporaryDirectory() as d:
            stub = Path(d) / "stub_bench.py"  # stands in for fp8_bench.py: writes its own argv as one row
            stub.write_text("import json, sys\n"
                            "a = sys.argv[1:]\n"
                            "open(a[a.index('--out') + 1], 'w').write(json.dumps(a) + '\\n')\n"
                            "sys.exit(3 if 'B3-design' in a else 0)\n")
            res = self.rb.bench(["--compile", "static"], "class-a-t-S", ["A1-design", "B3-design"], [512],
                                raw=Path(d) / "raw", script=stub)
            self.assertEqual([e["rc"] for e in res["log"]], [0, 3])
            argvs = [json.loads(l) for l in self.rb.assemble(res, ["A1-design", "B3-design"], [512]).splitlines()]
            self.assertEqual([a[2:] for a in argvs], [["--only", s, "--compile", "static", "--ms", "512"]
                                                     for s in ("A1-design", "B3-design")])
            self.assertTrue(argvs[0][1].endswith("class-a-t-S.parts/A1-design__M512.jsonl"))

    def test_the_file_has_no_cloud_code_no_gpu_model_and_no_money(self):
        text = self.PATH.read_text()
        imported = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Import)}
        imported |= {n.module.split(".")[0] for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(imported, {"argparse", "json", "pathlib", "subprocess", "sys", "time",
                                       "fp8_diagnostics"})  # standard library and local diagnostics
        self.assertIsNone(re.search(r"\b[HAB]\d{2,3}\b|\bL\d{1,2}(?:0S)?\b", text))  # card model names
        self.assertIsNone(re.search(r"\$\s?\d|\bUSD\b|pricing|0\.000\d", text, re.I))  # amounts, a price table
        self.assertNotIn("GPU_CLASS", text)  # no GPU class is chosen here: the script runs on the GPU it is started on


class FakeCudaTests(unittest.TestCase):
    """The timing loops with fake CUDA events and graphs: rotation, per-round values and the capture error path."""

    def setUp(self):
        self.clock = [0.0]
        self.order = []
        clock = self.clock

        class Event:
            def __init__(self, enable_timing=True):
                self.t = None

            def record(self, *a):
                self.t = clock[0]

            def elapsed_time(self, other):
                return other.t - self.t

        self._saved = (fb.torch.cuda.Event, fb.torch.cuda.synchronize)
        fb.torch.cuda.Event = Event
        fb.torch.cuda.synchronize = lambda *a: None

    def tearDown(self):
        fb.torch.cuda.Event, fb.torch.cuda.synchronize = self._saved

    def graph(self, key, ms):
        test = self

        class Graph:
            def replay(self):
                test.clock[0] += ms
                test.order.append(key)
        return Graph()

    def test_interleaved_rounds_rotate_and_time_each_graph(self):
        graphs = {"a": self.graph("a", 1.0), "b": self.graph("b", 2.0), "c": self.graph("c", 3.0)}
        out = fb.interleaved_rounds(graphs, calls=1, rounds=3, reps=1)
        self.assertEqual(out, {"a": [1.0] * 3, "b": [2.0] * 3, "c": [3.0] * 3})
        self.assertEqual(self.order, ["a", "b", "c", "b", "c", "a", "c", "a", "b"])

    def test_rotating_rounds_rotate_and_drop_a_failed_capture(self):
        built = []
        failing = {"b": 2}  # b's capture fails in round 2 (0-based)

        def fake_capture(fn, calls):
            key, rnd = fn()
            if failing.get(key) == rnd:
                return None, None, "RuntimeError: capture failed"
            return self.graph(key, {"a": 1.0, "b": 2.0}[key]), None, None

        saved = fb.capture
        fb.capture = fake_capture
        try:
            rounds = {"n": -1}

            def maker(key):
                def make():
                    if key == "a":
                        rounds["n"] += 1
                    built.append(key)
                    return lambda: (key, rounds["n"])
                return make

            timed, errs, checks = fb.rotating_rounds({"a": maker("a"), "b": maker("b")}, calls=1, rounds=3,
                                                     check=lambda k, fn, last: k)
        finally:
            fb.capture = saved
        self.assertEqual(timed, {"a": [1.0, 1.0, 1.0]})  # b dropped although two of its rounds were timed
        self.assertIn("b", errs)
        self.assertEqual(built, ["a", "b", "b", "a", "a", "b"])  # the order rotates each round
        self.assertEqual(checks, {"a": "a"})  # the check runs in the last round only, for surviving keys

    def test_cli_refuses_without_cuda(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA present")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(fb.main(["--out", str(Path(d) / "x.jsonl"), "--smoke"]), 2)


if __name__ == "__main__":
    unittest.main()
