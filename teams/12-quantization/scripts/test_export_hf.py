#!/usr/bin/env python3
"""Tests for export_hf.py on small random G5 models (CPU, a few seconds):  python test_export_hf.py

Needs torch, transformers, safetensors and numpy. The models are random; the tests check the export, not a score.
"""
import contextlib, io, json, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_hf  # noqa: E402

sys.path.insert(0, str(export_hf.HARNESS))
from week2.model import LanguageModel  # noqa: E402


def spec(**over):
    m = dict(vocab_size=300, n_embd=32, n_layer=2, n_head=4, n_kv_head=2, block_size=24, rope_theta=10000.0,
             norm_eps=1e-5, mtp=False, moe=dict(num_experts=4, num_shared=1, top_k=2, ffn_hidden=48, bias=False))
    moe = over.pop('moe', {})
    m.update(over)
    m['moe'].update(moe)
    return m


def random_model(m, seed=0):
    """A LanguageModel whose every weight is random (norm weights too, or a swapped norm would go unseen)."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 256, (m['vocab_size'], 8), dtype=np.uint8)
    lengths = rng.integers(1, 9, m['vocab_size'], dtype=np.int16)
    torch.manual_seed(seed)
    model = LanguageModel(m, rows, lengths)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(('n1.weight', 'n2.weight', 'norm.weight')):
                p.uniform_(0.5, 1.5)
            elif 'sink' not in name:
                p.normal_(std=0.3)
    return model


def save_run(folder: Path, m, model, as_safetensors=False):
    folder.mkdir(parents=True, exist_ok=True)
    if as_safetensors:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / 'model.safetensors'))
    else:
        torch.save({'model': model.state_dict(), 'step': 3}, folder / 'checkpoint.pt')
    (folder / 'manifest.json').write_text(json.dumps({'config': {'model': m}}), encoding='utf-8')
    return folder


def quiet_export(*args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return export_hf.export(*args, **kw)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, m, **kw):
        run = save_run(self.dir / 'run', m, random_model(m), **kw)
        report = quiet_export(run, self.dir / 'hf', dtype='fp32', n_verify=4, tol=1e-4)
        self.assertTrue(report['verify']['passed'], report['verify'])
        return report

    def test_default_block_matches_g5(self):
        report = self.check(spec())
        self.assertEqual(report['verify']['same_top1'], report['verify']['positions'])
        cfg = json.loads((self.dir / 'hf/config.json').read_text())
        self.assertEqual(cfg['architectures'], ['GraniteMoeSharedForCausalLM'])
        self.assertAlmostEqual(cfg['attention_multiplier'], 8 ** -0.5)
        self.assertEqual((cfg['intermediate_size'], cfg['shared_intermediate_size']), (48, 48))

    def test_several_shared_experts_merge(self):
        self.check(spec(moe=dict(num_shared=3)))
        self.assertEqual(json.loads((self.dir / 'hf/config.json').read_text())['shared_intermediate_size'], 144)

    def test_no_shared_expert(self):
        self.check(spec(moe=dict(num_shared=0)))

    def test_mqa_and_mtp_head_dropped(self):
        report = self.check(spec(n_kv_head=1, mtp=True))
        self.assertIn('mtp_head.weight', report['dropped'])

    def test_safetensors_checkpoint(self):
        self.check(spec(), as_safetensors=True)

    def test_reloads_from_disk_in_bf16(self):
        from transformers import AutoModelForCausalLM
        m = spec()
        model = random_model(m)
        quiet_export(save_run(self.dir / 'run', m, model), self.dir / 'hf')
        hf = AutoModelForCausalLM.from_pretrained(self.dir / 'hf', dtype=torch.float32).eval()
        ids = torch.randint(0, 300, (1, 16), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            diff = (model(ids, torch.ones_like(ids, dtype=torch.bool)) - hf(input_ids=ids).logits).abs().max().item()
        self.assertLess(diff, 0.5)      # bf16 rounding of random 0.3-std weights, not a wiring error
        self.assertGreater(diff, 0.0)

    def test_a_wrong_rewrite_is_caught(self):
        """Without the q/k row reordering the logits differ, so A1 is a real test of 9.4."""
        m = spec()
        run = save_run(self.dir / 'run', m, random_model(m))
        keep = export_hf.to_halves
        export_hf.to_halves = lambda w, n: w
        try:
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                export_hf.export(run, self.dir / 'hf', dtype='fp32', n_verify=4, tol=1e-4)
        finally:
            export_hf.to_halves = keep
        self.assertFalse((self.dir / 'hf').exists())

    def refused(self, m, text, spec_file=None, edit=None):
        model = random_model(m)
        run = save_run(self.dir / 'run', m, model)
        if edit:
            state = model.state_dict()
            edit(state)
            torch.save({'model': state}, run / 'checkpoint.pt')
        with self.assertRaises(SystemExit) as e:
            quiet_export(run, self.dir / 'hf', spec_path=spec_file)
        self.assertIn(text, str(e.exception))
        self.assertFalse((self.dir / 'hf').exists())

    def test_refuses_attention_gate(self):
        self.refused(spec(attn_gate=True, attn_gate_input='normalized', attn_gate_bias=False, attn_gate_init='zero'), 'attn-4')

    def test_refuses_partial_rope(self):
        self.refused(spec(rotary_fraction=0.5), 'attn-3')

    def test_refuses_window_layers(self):
        self.refused(spec(attn_pattern=['L', 'G'], attn_window=8), 'attn-2')

    def test_refuses_spec_that_contradicts_the_tensors(self):
        wrong = self.dir / 'wrong.json'
        wrong.write_text(json.dumps(dict(spec(), n_layer=5)), encoding='utf-8')
        self.refused(spec(), 'n_layer = 5', spec_file=wrong)

    def test_refuses_missing_spec(self):
        empty = self.dir / 'empty.json'
        empty.write_text('{}', encoding='utf-8')
        self.refused(spec(), 'n_head', spec_file=empty)

    def test_refuses_unknown_tensor(self):
        self.refused(spec(), 'unknown tensors', edit=lambda s: s.update({'extra.weight': torch.zeros(1)}))


class RouterBiasTests(unittest.TestCase):
    """G5 #748: a router_bias buffer picks the experts when moe.bias_gamma is not 0; Granite has no such bias."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_folder(self, gamma=0.001, bias=None, old=False):  # gamma None: the manifest has no bias_gamma
        """bias: value added to the experts of every layer, as [0, x, 0, ...]. old: the state has no router_bias (before #748)."""
        m = spec(moe={} if gamma is None else dict(bias_gamma=gamma))
        model = random_model(m)
        state = model.state_dict()
        keys = [k for k in state if k.endswith('.router_bias')]
        self.assertTrue(keys, 'this harness has no router_bias: the tests need G5 #748')
        with torch.no_grad():
            for k in keys:
                if bias: state[k][1] = bias
        if old:
            state = {k: v for k, v in state.items() if k not in keys}
        folder = self.dir / 'run'; folder.mkdir(exist_ok=True)
        torch.save({'model': state, 'step': 3}, folder / 'checkpoint.pt')
        (folder / 'manifest.json').write_text(json.dumps({'config': {'model': m}}), encoding='utf-8')
        return folder

    def export(self, folder, **kw):
        return quiet_export(folder, self.dir / 'hf', dtype='fp32', n_verify=4, tol=1e-4, **kw)

    def test_checkpoint_from_before_router_bias_exports_and_passes_a1(self):
        r = self.export(self.run_folder(old=True))
        self.assertTrue(r['verify']['passed']); self.assertEqual(r['router_bias']['action'], 'absent from the checkpoint')

    def test_zero_router_bias_is_dropped_and_noted(self):
        r = self.export(self.run_folder())
        self.assertTrue(r['verify']['passed']); self.assertEqual(r['router_bias']['action'], 'dropped: all zero')
        self.assertTrue(any(k.endswith('.router_bias') for k in r['dropped']))

    def test_nonzero_router_bias_is_refused_with_layer_and_size(self):
        with self.assertRaises(SystemExit) as c:
            self.export(self.run_folder(bias=0.5))
        msg = str(c.exception)
        for part in ('blocks.', '.router_bias', '0.5', 'no selection bias', '--drop-router-bias'):
            self.assertIn(part, msg)

    def test_flag_exports_anyway_and_the_report_says_routing_differs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r = export_hf.export(self.run_folder(bias=0.5), self.dir / 'hf', dtype='fp32', n_verify=4, tol=1e-4, drop_router_bias=True)
        self.assertEqual(r['router_bias']['action'], 'dropped with --drop-router-bias')
        self.assertAlmostEqual(r['router_bias']['max_abs'], 0.5); self.assertIn('routing differs', r['router_bias']['warning'])
        self.assertFalse(r['verify']['passed'])   # a bias of 0.5 changes the experts, so A1 sees it, and it did not stop the export
        self.assertTrue((self.dir / 'hf' / 'model.safetensors').exists()); self.assertIn('WARNING', out.getvalue())
        self.assertTrue(r['verify_zero_router_bias']['passed'])   # with the bias zeroed in G5 too, the wiring is exact

    def test_flag_still_stops_on_a_wiring_error(self):
        real = export_hf.convert_state

        def broken(*args, **kw):
            s = real(*args, **kw); s['lm_head.weight'] = s['lm_head.weight'] * 1.01; return s
        export_hf.convert_state = broken
        try:
            with self.assertRaises(SystemExit) as c, contextlib.redirect_stdout(io.StringIO()):
                export_hf.export(self.run_folder(bias=0.5), self.dir / 'hf', dtype='fp32', n_verify=4, tol=1e-4, drop_router_bias=True)
            self.assertEqual(c.exception.code, 1)
        finally:
            export_hf.convert_state = real

    def test_nonzero_bias_with_gamma_zero_never_routed_so_it_is_dropped(self):
        r = self.export(self.run_folder(gamma=0.0, bias=0.5))
        self.assertTrue(r['verify']['passed']); self.assertIn('bias_gamma is 0', r['router_bias']['action'])

    def test_nonzero_bias_without_bias_gamma_never_routed_so_it_is_dropped(self):
        r = self.export(self.run_folder(gamma=None, bias=0.5))
        self.assertTrue(r['verify']['passed']); self.assertIn('bias_gamma is 0 or not set', r['router_bias']['action'])

    def test_a_really_missing_weight_still_fails(self):
        m = spec(); model = random_model(m); state = model.state_dict()
        del state['blocks.0.attn.q.weight']
        with self.assertRaises(RuntimeError):
            export_hf.load_reference(random_model(m), state)


FIXTURE = HERE.parents[1] / '04-ke2/fixtures/kas_v2'


class KasV2Tests(unittest.TestCase):
    """G5 #717: the KAS V2 input codec and head fold into a plain embedding table and a linear head (bias = unigram)."""
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(FIXTURE))
        import check_kas_v2_fixture as fx
        cls.z = np.load(fx.NPZ, allow_pickle=False)
        z, T = cls.z, torch.from_numpy
        cls.state = {'codec.G': T(z['G']), 'codec.Phi': T(z['Phi']), 'embedding.rows': T(z['bytes']), 'embedding.lengths': T(z['lengths']),
                     'embedding.projection.weight': T(z['W_proj'].T.copy()), 'head.W_out': T(z['W_out']), 'head.beta': T(z['beta']),
                     'head.unigram': T(z['unigram']), 'head.tok_u': T(z['tok_u']), 'head.tok_c': T(z['tok_c'])}

    def test_folded_embedding_is_the_fixtures_E(self):
        E = export_hf.fold_ke2(self.state, 32, dtype=torch.float64).numpy()
        self.assertLess(np.abs(E - self.z['E']).max(), 1e-10)

    def test_folded_head_is_the_fixtures_logits_with_the_bias_and_without_it_is_off_by_the_unigram(self):
        W, b = export_hf.fold_kas_head(self.state, dtype=torch.float64)
        h = torch.from_numpy(self.z['h'])
        self.assertLess((h @ W.T + b - torch.from_numpy(self.z['logits'])).abs().max().item(), 1e-10)
        self.assertEqual(tuple(W.shape), (48, 32))   # [V, d], in the fixture's (id) order
        no_bias = h @ W.T - torch.from_numpy(self.z['logits'])
        self.assertLess((no_bias + b).abs().max().item(), 1e-10)   # what dropping the bias costs is exactly -unigram

    def test_other_codec_constants_are_refused(self):
        bad = dict(self.state, **{'codec.G': self.state['codec.G'] * 2})
        with self.assertRaises(SystemExit):
            export_hf.fold_kas_head(bad)

    def test_kas_checkpoint_is_recognised_and_old_one_is_not(self):
        self.assertTrue(export_hf.is_kas(self.state)); self.assertFalse(export_hf.is_kas({'head.weight': 0}))


class KasExportTests(unittest.TestCase):
    """A small random kas_v2 model on the real p1536 vocabulary size (the prior needs 131,072 ids)."""
    @classmethod
    def setUpClass(cls):
        cls.m = spec(vocab_size=131072, head_mode='kas_v2', moe=dict(bias_gamma=0.0))
        cls.model = random_model(cls.m)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        run = self.dir / 'run'; run.mkdir()
        torch.save({'model': self.model.state_dict(), 'step': 3}, run / 'checkpoint.pt')
        (run / 'manifest.json').write_text(json.dumps({'config': {'model': self.m}}), encoding='utf-8')
        self.run = run

    def tearDown(self):
        self.tmp.cleanup()

    def test_without_the_flag_the_output_bias_stops_the_export(self):
        with self.assertRaises(SystemExit) as c:
            quiet_export(self.run, self.dir / 'hf', dtype='fp32')
        for part in ('head.unigram', 'no lm_head bias', '--drop-head-bias'):
            self.assertIn(part, str(c.exception))

    def test_flag_exports_a_table_and_a_head_that_match_g5_without_the_bias(self):
        r = quiet_export(self.run, self.dir / 'hf', dtype='fp32', n_verify=2, tol=1e-4, drop_head_bias=True)
        self.assertTrue(r['verify']['passed'], r['verify'])            # the fold is exact; only the bias is missing
        hb = r['kas_v2']['head_bias']
        self.assertEqual(hb['action'], 'dropped with --drop-head-bias'); self.assertGreater(hb['max_abs'], 0)
        self.assertIn('same_top1', hb['effect']); self.assertIn('warning', hb)
        self.assertGreater(hb['effect']['max_abs_logit_diff'], 0)       # the bias is not nothing
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertEqual(tuple(t['lm_head.weight'].shape), (131072, 32)); self.assertEqual(tuple(t['model.embed_tokens.weight'].shape), (131072, 32))
        self.assertNotIn('lm_head.bias', t)



class FoldHeadBiasTests(unittest.TestCase):
    """--fold-head-bias: the KAS head bias kept in a head that has none, as W + b v^T with v fitted on calibration ids."""
    @classmethod
    def setUpClass(cls):
        cls.m = spec(vocab_size=131072, head_mode='kas_v2', moe=dict(bias_gamma=0.0))
        cls.model = random_model(cls.m)
        g = torch.Generator().manual_seed(1)
        ids = lambda n: torch.randint(0, 131072, (n,), generator=g).tolist()
        cls.ids = ([ids(600), ids(600)], [ids(400), ids(400)])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        run = self.dir / 'run'; run.mkdir()
        torch.save({'model': self.model.state_dict(), 'step': 3}, run / 'checkpoint.pt')
        (run / 'manifest.json').write_text(json.dumps({'config': {'model': self.m}}), encoding='utf-8')
        self.run = run

    def tearDown(self):
        self.tmp.cleanup()

    def export(self, **kw):
        return quiet_export(self.run, self.dir / 'hf', dtype='fp32', n_verify=2, tol=1e-4, fold_head_bias=True, fold_ids=self.ids,
                            fold_window=64, **kw)

    def test_constant_direction_is_found_when_one_exists(self):
        g = torch.Generator().manual_seed(0)
        u = torch.randn(16, generator=g)
        H = 0.1 * torch.randn(500, 16, generator=g) + u                  # every row is the same vector u plus a little noise
        v, fit = export_hf.fit_constant_direction([H])
        self.assertLess(fit['std'], 0.1); self.assertAlmostEqual(fit['mean'], 1.0, delta=0.02)
        self.assertGreater(float(torch.nn.functional.cosine_similarity(v, u, dim=0)), 0.95)   # v is close to u / |u|^2 (the noise and the ridge term move it a little)
        # and with no constant direction (zero-mean rows) the fit says so instead of pretending
        _, bad = export_hf.fit_constant_direction([torch.randn(500, 16, generator=g)])
        self.assertLess(bad['mean'], 0.5)       # h.v cannot reach 1: the mean of h.v, not its spread, shows that the fit failed

    def test_fold_is_written_as_a_rank_one_update_and_no_bias_tensor(self):
        r = self.export()
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertNotIn('lm_head.bias', t)
        v = load_file(str(self.dir / 'hf' / 'head_fold_v.safetensors'))['v']
        W, b = export_hf.fold_kas_head(torch.load(self.run / 'checkpoint.pt')['model'])
        self.assertTrue(torch.allclose(t['lm_head.weight'], W + b[:, None] * v[None, :], atol=1e-5))
        self.assertFalse(torch.allclose(t['lm_head.weight'], W))
        hb = r['kas_v2']['head_bias']
        self.assertIn('folded into lm_head.weight', hb['action']); self.assertIn('fold', hb)
        self.assertEqual(r['fold_head_bias']['v_file'], 'head_fold_v.safetensors'); self.assertEqual(len(r['fold_head_bias']['v_sha256']), 64)

    def test_a_cuda_request_without_cuda_falls_back_to_the_cpu_and_says_so(self):
        r = self.export(fold_device='cuda')
        self.assertEqual(r['kas_v2']['head_bias']['fold']['device'], 'cuda' if torch.cuda.is_available() else 'cpu')

    def test_the_fitted_direction_loads_from_safetensors_and_from_json_alike(self):
        import check_gguf_logits as cg
        self.export()
        from safetensors.torch import load_file
        v = load_file(str(self.dir / 'hf' / 'head_fold_v.safetensors'))['v']
        j = self.dir / 'v.json'; j.write_text(json.dumps({'v': v.tolist()}), encoding='utf-8')
        self.assertTrue(torch.equal(cg.load_fold_v(self.dir / 'hf' / 'head_fold_v.safetensors'), v.float()))
        self.assertTrue(torch.allclose(cg.load_fold_v(j), v.float(), atol=0, rtol=0))

    def test_the_fold_device_is_an_argument_and_v_comes_back_on_the_cpu(self):
        r = self.export(fold_device='cpu')
        from safetensors.torch import load_file
        self.assertEqual(load_file(str(self.dir / 'hf' / 'head_fold_v.safetensors'))['v'].device.type, 'cpu')
        self.assertIn('fold', r['kas_v2']['head_bias'])

    def test_a1_still_tests_the_unfolded_wiring_and_passes(self):
        self.assertTrue(self.export()['verify']['passed'])

    def test_the_fold_is_closer_to_g5_than_dropping_the_bias(self):
        fr = self.export()['kas_v2']['head_bias']['fold']
        self.assertLess(fr['folded']['mean_kl_nats'], fr['dropped']['mean_kl_nats'])
        self.assertGreater(fr['folded']['top1_agreement'], fr['dropped']['top1_agreement'])
        self.assertEqual(fr['held_out_tokens'], 798)

    def test_fold_needs_texts_a_tokenizer_and_a_bias(self):
        with self.assertRaises(SystemExit) as c:
            quiet_export(self.run, self.dir / 'hf', dtype='fp32', fold_head_bias=True)
        self.assertIn('--fold-texts', str(c.exception))
        with self.assertRaises(SystemExit) as c:
            quiet_export(self.run, self.dir / 'hf', dtype='fp32', fold_head_bias=True, fold_texts=self.dir)
        self.assertIn('--tokenizer', str(c.exception))

    def test_fold_texts_are_split_per_language_into_fit_and_score(self):
        import tokenizers
        from tokenizers import Tokenizer, models, pre_tokenizers
        tok = Tokenizer(models.WordLevel({'a': 0, 'b': 1, '[UNK]': 2}, unk_token='[UNK]')); tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tj = self.dir / 'tok.json'; tok.save(str(tj))
        texts = self.dir / 'texts'; texts.mkdir()
        (texts / 'xx.txt').write_text('\n'.join('a b a b' for _ in range(10)), encoding='utf-8')   # 4 ids per document
        (texts / 'empty.txt').write_text('', encoding='utf-8')
        calib, held = export_hf.split_fold_texts(texts, tj, tokens=20, calib_frac=0.3)
        self.assertEqual(len(calib), 1); self.assertEqual(len(calib[0]), 8); self.assertEqual(len(held[0]), 12)   # 20 ids: 2 documents fit, 3 score


class ErnieTargetTests(unittest.TestCase):
    """--target ernie4_5_moe: Ernie4_5_MoeForCausalLM routes as G5 does (selection-only bias), so the router_bias is kept."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_folder(self, m, bias=None, seed=0):
        """bias: value given to expert 1 of every layer's router_bias (G5 #748)."""
        model = random_model(m, seed)
        state = model.state_dict()
        if bias is not None:
            for k in [k for k in state if k.endswith('.router_bias')]:
                state[k][1] = bias
        folder = self.dir / 'run'; folder.mkdir(exist_ok=True)
        torch.save({'model': state, 'step': 3}, folder / 'checkpoint.pt')
        (folder / 'manifest.json').write_text(json.dumps({'config': {'model': m}}), encoding='utf-8')
        model.load_state_dict(state)
        return folder, model.eval()

    def export(self, folder, **kw):
        kw = dict(dict(dtype='fp32', n_verify=4, tol=1e-4, target='ernie4_5_moe'), **kw)
        return quiet_export(folder, self.dir / 'hf', **kw)

    def test_default_block_matches_g5(self):
        r = self.export(self.run_folder(spec(norm_eps=1e-6, rope_theta=50000.0))[0])   # not ERNIE's defaults
        self.assertTrue(r['verify']['passed'], r['verify']); self.assertEqual(r['target'], 'ernie4_5_moe')
        cfg = json.loads((self.dir / 'hf/config.json').read_text())
        self.assertEqual(cfg['architectures'], ['Ernie4_5_MoeForCausalLM'])
        self.assertEqual((cfg['rms_norm_eps'], cfg['rope_theta']), (1e-6, 50000.0))
        self.assertEqual((cfg['moe_intermediate_size'], cfg['moe_num_shared_experts'], cfg['moe_k']), (48, 1, 2))
        self.assertEqual(cfg['intermediate_size'] // cfg['num_key_value_heads'], 48)   # llama.cpp's shared-expert width
        self.assertFalse(cfg['use_bias'])

    def test_active_router_bias_is_kept_and_a1_passes(self):
        r = self.export(self.run_folder(spec(moe=dict(bias_gamma=0.001)), bias=0.5)[0])
        self.assertTrue(r['verify']['passed'], r['verify'])
        self.assertTrue(r['router_bias']['active']); self.assertIn('kept', r['router_bias']['action'])
        self.assertNotIn('warning', r['router_bias'])
        self.assertFalse(any(k.endswith('.router_bias') for k in r['dropped']))
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertEqual(tuple(t['model.layers.0.mlp.moe_statics.e_score_correction_bias'].shape), (1, 4))
        self.assertEqual(t['model.layers.1.mlp.moe_statics.e_score_correction_bias'][0, 1].item(), 0.5)

    def test_without_the_router_bias_a1_fails(self):
        """A1 sees routing: the same export with the bias written as zeros stops (bias 0.5 moves experts)."""
        folder, _ = self.run_folder(spec(moe=dict(bias_gamma=0.001)), bias=0.5)
        keep = export_hf.convert_state_ernie
        export_hf.convert_state_ernie = lambda state, spec, router_bias, head_bias: keep(state, spec, False, head_bias)
        try:
            with self.assertRaises(SystemExit) as c:
                self.export(folder)
        finally:
            export_hf.convert_state_ernie = keep
        self.assertEqual(c.exception.code, 1)   # A1's exit, not a refusal
        self.assertFalse((self.dir / 'hf').exists())

    def test_bias_g5_never_reads_is_written_as_zeros(self):
        for gamma in (0.0, None):
            m = spec(moe={} if gamma is None else dict(bias_gamma=gamma))
            r = self.export(self.run_folder(m, bias=0.5)[0])
            self.assertTrue(r['verify']['passed'], r['verify']); self.assertIn('written as zeros', r['router_bias']['action'])
            from safetensors.torch import load_file
            t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
            self.assertEqual(t['model.layers.0.mlp.moe_statics.e_score_correction_bias'].abs().max().item(), 0.0)

    def test_drop_router_bias_is_refused(self):
        with self.assertRaises(SystemExit) as c:
            self.export(self.run_folder(spec())[0], drop_router_bias=True)
        self.assertIn('selection bias', str(c.exception)); self.assertFalse((self.dir / 'hf').exists())

    def test_shared_experts_merge_and_none(self):
        r = self.export(self.run_folder(spec(moe=dict(num_shared=3)))[0])
        self.assertTrue(r['verify']['passed'], r['verify'])
        cfg = json.loads((self.dir / 'hf/config.json').read_text())
        self.assertEqual(cfg['intermediate_size'] // cfg['num_key_value_heads'], 144)
        self.assertTrue(self.export(self.run_folder(spec(moe=dict(num_shared=0)))[0])['verify']['passed'])

    def test_mqa_and_mtp_head_dropped(self):
        r = self.export(self.run_folder(spec(n_kv_head=1, mtp=True))[0])
        self.assertTrue(r['verify']['passed'], r['verify']); self.assertIn('mtp_head.weight', r['dropped'])

    def test_bf16_keeps_the_router_float32_and_reloads_from_disk(self):
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM
        folder, model = self.run_folder(spec(moe=dict(bias_gamma=0.001)), bias=0.003)
        quiet_export(folder, self.dir / 'hf', target='ernie4_5_moe')
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertEqual(t['model.layers.0.mlp.gate.weight'].dtype, torch.float32)
        self.assertEqual(t['model.layers.0.mlp.moe_statics.e_score_correction_bias'].dtype, torch.float32)
        self.assertEqual(t['model.layers.0.mlp.experts.0.up_proj.weight'].dtype, torch.bfloat16)
        self.assertEqual(t['model.layers.1.mlp.moe_statics.e_score_correction_bias'][0, 1].item(), torch.tensor(0.003).item())
        hf = AutoModelForCausalLM.from_pretrained(self.dir / 'hf', dtype=torch.float32).eval()
        ids = torch.randint(0, 300, (1, 16), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            diff = (model(ids, torch.ones_like(ids, dtype=torch.bool)) - hf(input_ids=ids).logits).abs().max().item()
        self.assertLess(diff, 0.5); self.assertGreater(diff, 0.0)   # bf16 rounding, not a wiring error

    def test_tokenizer_ids_and_the_command_line(self):
        tok = self.dir / 'tokenizer.json'
        tok.write_text(json.dumps({'model': {'type': 'BPE', 'vocab': {f't{i}': i for i in range(290)}, 'merges': []},
                                   'added_tokens': [{'id': 297, 'content': '<|begin_of_text|>'}, {'id': 298, 'content': '<|endoftext|>'},
                                                    {'id': 299, 'content': '<|pad|>'}]}), encoding='utf-8')
        folder, _ = self.run_folder(spec(moe=dict(bias_gamma=0.001)), bias=0.5)
        argv = ['export_hf.py', '--checkpoint', str(folder), '--out', str(self.dir / 'hf'), '--tokenizer', str(tok), '--dtype', 'fp32',
                '--verify', '2', '--verify-tol', '1e-4', '--target', 'ernie4_5_moe']
        keep = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                export_hf.main()
        finally:
            sys.argv = keep
        cfg = json.loads((self.dir / 'hf/config.json').read_text())
        self.assertEqual((cfg['architectures'], cfg['bos_token_id'], cfg['eos_token_id'], cfg['pad_token_id']),
                         (['Ernie4_5_MoeForCausalLM'], 297, 298, 299))
        r = json.loads((self.dir / 'hf/export_report.json').read_text())
        self.assertEqual(r['target'], 'ernie4_5_moe'); self.assertTrue(r['verify']['passed']); self.assertIn('kept', r['router_bias']['action'])
        self.assertTrue((self.dir / 'hf/tokenizer.json').exists())

    def test_fp32_folder_reloads_exactly(self):
        from transformers import AutoModelForCausalLM
        folder, model = self.run_folder(spec(moe=dict(bias_gamma=0.001)), bias=0.5)
        self.export(folder, n_verify=0)
        hf = AutoModelForCausalLM.from_pretrained(self.dir / 'hf', dtype=torch.float32).eval()
        ids = torch.randint(0, 300, (2, 24), generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            a, b = model(ids, torch.ones_like(ids, dtype=torch.bool)), hf(input_ids=ids).logits
        self.assertLess((a - b).abs().max().item(), 1e-4); self.assertTrue(torch.equal(a.argmax(-1), b.argmax(-1)))


class ErnieKasTests(unittest.TestCase):
    """--target ernie4_5_moe on a small random kas_v2 model (p1536 vocabulary size): the unigram goes to lm_head.bias."""
    @classmethod
    def setUpClass(cls):
        cls.m = spec(vocab_size=131072, head_mode='kas_v2', moe=dict(bias_gamma=0.001))
        cls.model = random_model(cls.m)
        with torch.no_grad():
            for k, v in cls.model.state_dict().items():
                if k.endswith('.router_bias'):
                    v[1] = 0.5

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
        run = self.dir / 'run'; run.mkdir()
        torch.save({'model': self.model.state_dict(), 'step': 3}, run / 'checkpoint.pt')
        (run / 'manifest.json').write_text(json.dumps({'config': {'model': self.m}}), encoding='utf-8')
        self.run = run

    def tearDown(self):
        self.tmp.cleanup()

    def test_head_bias_and_router_bias_kept_exact(self):
        r = quiet_export(self.run, self.dir / 'hf', dtype='fp32', n_verify=2, tol=1e-4, target='ernie4_5_moe')
        self.assertTrue(r['verify']['passed'], r['verify'])            # against full G5: both biases live
        self.assertNotIn('head_bias_effect', r['verify'])
        self.assertIn('kept as lm_head.bias', r['kas_v2']['head_bias']['action']); self.assertIn('kept', r['router_bias']['action'])
        self.assertTrue(json.loads((self.dir / 'hf/config.json').read_text())['use_bias'])
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertTrue(torch.equal(t['lm_head.bias'], self.model.state_dict()['head.unigram'].float()))
        zero = [k for k in t if k.endswith('_proj.bias')]
        self.assertTrue(zero); self.assertTrue(all(t[k].abs().max().item() == 0 for k in zero))
        self.assertNotIn('head.unigram', r['dropped']); self.assertIn('head.W_out', r['dropped'])   # kept, not dropped

    def test_bf16_keeps_the_head_bias_float32(self):
        quiet_export(self.run, self.dir / 'hf', target='ernie4_5_moe')
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertEqual(t['lm_head.bias'].dtype, torch.float32); self.assertEqual(t['lm_head.weight'].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(t['lm_head.bias'], self.model.state_dict()['head.unigram'].float()))

    def test_drop_head_bias_gives_the_folder_without_biases(self):
        r = quiet_export(self.run, self.dir / 'hf', dtype='fp32', n_verify=2, tol=1e-4, target='ernie4_5_moe', drop_head_bias=True)
        self.assertTrue(r['verify']['passed'], r['verify'])            # against G5 minus the unigram; routing still exact
        self.assertGreater(r['kas_v2']['head_bias']['effect']['max_abs_logit_diff'], 0)
        self.assertEqual(r['kas_v2']['head_bias']['action'], 'dropped with --drop-head-bias'); self.assertIn('head.unigram', r['dropped'])
        self.assertFalse(json.loads((self.dir / 'hf/config.json').read_text())['use_bias'])
        from safetensors.torch import load_file
        t = load_file(str(self.dir / 'hf' / 'model.safetensors'))
        self.assertFalse([k for k in t if k.endswith('.bias')])
        self.assertIn('model.layers.0.mlp.moe_statics.e_score_correction_bias', t)

if __name__ == '__main__':
    unittest.main(verbosity=1)
