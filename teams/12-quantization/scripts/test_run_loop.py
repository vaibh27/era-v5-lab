#!/usr/bin/env python3
"""Tests for run_loop.py with a fake quantize_eval.py (no llama.cpp, no torch):  python test_run_loop.py"""
import contextlib, hashlib, io, json, struct, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_loop  # noqa: E402

SCORES = {'bf16': 0.80, 'Q8_0': 0.80, 'Q4_K_M': 0.65}
MINI = {'bf16': dict(mmlu=30.0, arc_challenge=26.0), 'Q8_0': dict(mmlu=30.5, arc_challenge=25.0), 'Q4_K_M': dict(mmlu=28.0, arc_challenge=24.5)}


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); d = Path(self.tmp.name); self.d = d
        for n in ('model.safetensors', 'manifest.json', 'tok.json', 'eval.json'): (d / n).write_text(n)
        self.calls, self.minis, self.minibench_commands = [], [], []
        self.keep_run = subprocess.run
        subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, '', '')   # the guard test of eval_mini
        self.keep = run_loop.sh
        run_loop.sh = self.fake_sh

    def tearDown(self):
        run_loop.sh = self.keep; subprocess.run = self.keep_run; self.tmp.cleanup()

    def fake_sh(self, cmd, **kw):
        cmd = [str(c) for c in cmd]
        if 'minibench_gguf.py' in cmd[1] or 'minibench_lab.py' in cmd[1]:
            self.minibench_commands.append(cmd)
            fmt = cmd[cmd.index('--format') + 1] if '--format' in cmd else 'native'
            if fmt != 'native':
                self.minis.append(fmt)
            bpb = {'native': 1.9, 'bf16': 2.0}.get(fmt, 2.1)
            identity = dict.fromkeys(('suite_sha256', 'items_sha256', 'heldout_sha256', 'heldout_sources_sha256',
                                      'tokenizer_sha256'), 'pin')
            doc = dict(identity, schema_version='minibench_cont_v1', suite='minibench_v1', profile='quick',
                       gguf_sha256=fmt + 'sha', heldout={'val/bpb': bpb}, timing_seconds={'tasks': 1},
                       diagnostic_tasks=['diag'],
                       tasks={'fixed': {'gold_bpb': bpb, 'accuracy_points': 50}, 'diag': {'gold_bpb': bpb, 'accuracy_points': 25}},
                       items={'fixed': [{'id': '1', 'gold_nll_nats': bpb, 'utf8_bytes': 2, 'correct': True}],
                              'diag': [{'id': '1', 'gold_nll_nats': bpb, 'utf8_bytes': 2, 'correct': False}]})
            # The device fields each real scorer writes: minibench_lab.py its torch device, minibench_gguf.py n_gpu_layers.
            if fmt == 'native':
                device = cmd[cmd.index('--device') + 1]
                doc.update(device=device, hardware='GPU name' if device == 'cuda' else 'CPU name')
            else:
                doc.update(n_gpu_layers=int(cmd[cmd.index('--n-gpu-layers') + 1]), hardware='CPU name')
            Path(cmd[cmd.index('--out') + 1]).write_text(json.dumps(doc), encoding='utf-8')
            return ' '.join(cmd)
        if 'run_mini_gguf.py' in cmd[1]:
            fmt = cmd[cmd.index('--format') + 1]; self.minis.append(fmt)
            v = MINI[fmt]; d = Path(cmd[cmd.index('--out') + 1]) / fmt; d.mkdir(parents=True, exist_ok=True)
            recs = [dict(task=k, metric='acc', filter='none', primary=True, value=v[k], stderr=1.5, n_items=100) for k in cmd[cmd.index('--tasks') + 1:cmd.index('--n-gpu-layers')]]
            (d / 'summary.json').write_text(json.dumps(dict(records=recs)))
            return ' '.join(cmd)
        fmt = cmd[cmd.index('--formats') + 1]; self.calls.append(fmt)
        gg = self.d / f'{fmt}.gguf'; gg.write_text(fmt)
        row = dict(file=str(gg), score=SCORES[fmt], score_by_kind=dict(mcq=SCORES[fmt]), size_gb=1.0, bpw=8.0, gen_tok_s=5.0, n_items=20, sha256=fmt + 'sha', format=fmt)
        Path(cmd[cmd.index('--scores-out') + 1]).write_text(json.dumps(dict(formats=[row], export_a1=dict(passed=True), gguf_a3=dict(passed=True))))
        return ' '.join(cmd)

    def loop(self, *extra, run_dir=None):
        d = self.d
        source = ['--run-dir', str(run_dir)] if run_dir is not None else ['--weights', str(d / 'model.safetensors')]
        argv = [*source, '--manifest', str(d / 'manifest.json'), '--tokenizer', str(d / 'tok.json'),
                '--eval', str(d / 'eval.json'), '--out', str(d / 'out'), '--formats', 'bf16,Q8_0,Q4_K_M', '--drop-head-bias', '--mini-python', 'py', '--model-note', 'a weak model', '--ctx', '2048', *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_loop.main(argv), 0)

    def plain_table(self):
        table = self.d / 'byte table'
        table.mkdir()
        (table / 'byte_table_lengths.u8').write_bytes(bytes([1, 1]))
        (table / 'byte_table_bytes.bin').write_bytes(b'aa')
        (table / 'byte_table_offsets.u32').write_bytes(struct.pack('<III', 0, 1, 2))
        duplicates = self.d / 'duplicate rows.tsv'
        duplicates.write_bytes(b'id\tfirst_id_with_same_bytes\n1\t0\n')
        flags = ('--minibench-profile', 'quick', '--minibench-cache', str(self.d), '--max-batch-tokens', '64',
                 '--tokenizer-sha256', 'frozen', '--minibench-byte-table', str(table),
                 '--minibench-duplicate-rows', str(duplicates))
        return table, duplicates, flags

    def assert_table_args(self, cmd, table, duplicates, pos_dim):
        cmd = list(map(str, cmd))
        for flag, value in (('--byte-table', table), ('--duplicate-rows', duplicates), ('--pos-dim', pos_dim)):
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value))

    def test_rerun_skips_and_a_changed_stage_reruns_only_what_it_must(self):
        self.loop(); self.assertEqual(self.calls, ['bf16', 'Q8_0', 'Q4_K_M'])
        self.loop(); self.assertEqual(len(self.calls), 3, 'a finished loop reruns nothing')
        run_loop.STAGES['quantize'] += 1
        try:
            self.loop(); self.assertEqual(len(self.calls), 6, 'a new quantize version reruns the format stages')
        finally:
            run_loop.STAGES['quantize'] -= 1
        log = [json.loads(x) for x in (self.d / 'out/loop_log.jsonl').read_text().splitlines()]
        self.assertEqual([x['event'] for x in log if x.get('stage') == 'strip'], ['start', 'done', 'skip', 'skip'])   # strip never reran

    def test_killed_stage_leaves_no_marker_and_the_rerun_resumes_there(self):
        real = self.fake_sh
        def die(cmd, **kw):
            if 'Q8_0' in [str(c) for c in cmd]: raise KeyboardInterrupt
            return real(cmd, **kw)
        run_loop.sh = die
        with self.assertRaises(KeyboardInterrupt): self.loop()
        self.assertTrue((self.d / 'out/stages/q_bf16.json').exists()); self.assertFalse((self.d / 'out/stages/q_Q8_0.json').exists())
        run_loop.sh = real; self.calls.clear(); self.loop()
        self.assertEqual(self.calls, ['Q8_0', 'Q4_K_M'])

    def test_killed_mini_stage_resumes_there_and_keeps_its_gguf(self):
        real = self.fake_sh
        def die(cmd, **kw):
            if 'run_mini_gguf.py' in str(cmd[1]) and 'Q8_0' in [str(c) for c in cmd]: raise KeyboardInterrupt
            return real(cmd, **kw)
        run_loop.sh = die
        with self.assertRaises(KeyboardInterrupt): self.loop()
        self.assertTrue((self.d / 'Q8_0.gguf').exists()); self.assertFalse((self.d / 'out/stages/mini_Q8_0.json').exists())
        run_loop.sh = real; self.calls.clear(); self.minis.clear(); self.loop()
        self.assertEqual((self.calls, self.minis), (['Q4_K_M'], ['Q8_0', 'Q4_K_M']))   # bf16 and both q stages of Q8_0 / bf16 skipped

    def test_gap_and_label(self):
        self.loop()
        g = json.loads((self.d / 'out/gap.json').read_text())
        self.assertEqual([r['gap'] for r in g['formats']], [0.0, 0.0, -0.15])
        self.assertIn('RELAXED: --drop-head-bias', g['guards']); self.assertIn('no watcher score given', g['watcher']['status'])

    def test_mini_stage_per_format_gap_label_keep_then_delete_and_restart(self):
        self.loop()
        self.assertEqual(self.minis, ['bf16', 'Q8_0', 'Q4_K_M'])
        self.assertTrue((self.d / 'bf16.gguf').exists()); self.assertFalse((self.d / 'Q8_0.gguf').exists())   # bf16 stays, a quantized GGUF goes after its mini stage
        g = json.loads((self.d / 'out/gap.json').read_text())
        q = g['eval_mini']['mmlu']['Q4_K_M']
        self.assertEqual((q['gap'], q['gap_se_unpaired']), (-2.0, 2.1213)); self.assertIsNone(g['eval_mini']['mmlu']['bf16']['gap'])
        md = (self.d / 'out/gap.md').read_text()
        self.assertIn('> a weak model', md); self.assertIn('NOT eval-mini', md); self.assertIn('| arc_challenge | acc | Q8_0 |', md)
        self.loop(); self.assertEqual(len(self.minis), 3, 'a finished loop reruns no mini stage')
        self.loop('--mini-tasks', 'mmlu'); self.assertEqual(len(self.minis), 6, 'new tasks rerun the mini stages only')
        self.assertEqual(self.calls, ['bf16', 'Q8_0', 'Q4_K_M', 'Q8_0', 'Q4_K_M'])   # the deleted GGUFs are rebuilt from bf16, which is not re-made

    def test_no_note_without_the_option(self):
        self.loop('--model-note', ''); self.assertNotIn('> ', (self.d / 'out/gap.md').read_text().split('# Gap table')[1][:10])

    def test_changed_checkpoint_reruns_everything(self):
        self.loop(); (self.d / 'model.safetensors').write_text('new weights'); self.loop()
        self.assertEqual(len(self.calls), 6)

    def test_minibench_uses_one_pinned_profile_and_outputs_paired_gaps_and_metrics(self):
        table = self.d / 'table.npz'
        table.write_bytes(b'npz fixture for the mocked scorer')
        args = ('--minibench-profile', 'quick', '--minibench-cache', str(self.d), '--minibench-byte-table',
                str(table), '--tokenizer-sha256', 'frozen', '--step', '1221',
                '--max-batch-tokens', '64')
        self.loop(*args)
        # The stage keys written before folder support have no trailing table options.
        inputs = ('minibench_v1.yaml', 'minibench_gguf.py', 'minibench_lab.py', 'minibench_items.py', 'lm_eval_lab.py')
        legacy_suite_key = run_loop.key_of('quick', 'frozen', run_loop.sha256(self.d / 'manifest.json'),
                                           run_loop.sha256(table), [str(self.d.resolve())],
                                           [run_loop.sha256(run_loop.LAB / name) for name in inputs])
        stages = run_loop.Loop(self.d / 'out')
        native_key = run_loop.key_of(run_loop.sha256(self.d / 'model.safetensors'), 'smoke', [], 'cpu', legacy_suite_key)
        self.assertEqual(stages.marker('score_full')['key'], native_key)
        for fmt in ('bf16', 'Q8_0', 'Q4_K_M'):
            gguf_key = run_loop.key_of(fmt + 'sha', legacy_suite_key, 0, run_loop.sha256(run_loop.EVAL_MINI / 'llamacpp_lm.py'))
            self.assertEqual(stages.marker(f'mini_{fmt}')['key'], gguf_key)
        self.loop(*args)
        self.assertEqual(self.minis, ['bf16', 'Q8_0', 'Q4_K_M'])
        self.assertEqual(len(self.minibench_commands), 4)
        for cmd in self.minibench_commands:
            self.assertNotIn('--duplicate-rows', cmd)
            self.assertNotIn('--pos-dim', cmd)
        report = json.loads((self.d / 'out/gap.json').read_text())
        q8 = report['minibench_v1']['Q8_0']
        self.assertAlmostEqual(q8['paired_gap']['heldout_bpb_delta']['val/bpb'], 0.1)
        self.assertAlmostEqual(report['native_to_bf16_gguf']['heldout_bpb_delta']['val/bpb'], 0.1)
        metrics = json.loads((self.d / 'out/mini/Q8_0/metrics.jsonl').read_text())
        self.assertEqual(metrics, {'step': 1221, 'minibench/val/bpb': 2.1, 'minibench/gold_bpb/fixed': 2.1,
                                   'minibench/accuracy_points/fixed': 50, 'minibench/diagnostic/gold_bpb/diag': 2.1,
                                   'minibench/diagnostic/accuracy_points/diag': 25})
        md = (self.d / 'out/gap.md').read_text()
        self.assertIn('Diagnostic, not cleared for contamination: diag', md)
        self.assertIn('Native weights to bf16 GGUF (pooled bpb, bf16 GGUF minus native): +0.1000', md)

    def test_plain_table_arguments_and_scoring_stage_reuse(self):
        table, duplicates, flags = self.plain_table()
        listing = (
            'rows 2\n'
            f'{hashlib.sha256(bytes([1, 1])).hexdigest()}  byte_table_lengths.u8\n'
            f'{hashlib.sha256(b"aa").hexdigest()}  byte_table_bytes.bin\n'
            f'{hashlib.sha256(struct.pack("<III", 0, 1, 2)).hexdigest()}  byte_table_offsets.u32\n'
        )
        self.assertEqual(run_loop.table_file_sha256(table), hashlib.sha256(listing.encode('ascii')).hexdigest())
        args = (*flags, '--step', '1221', '--keep-gguf')
        self.loop(*args, '--minibench-pos-dim', '4')
        self.assertEqual(len(self.minibench_commands), 4)
        for cmd in self.minibench_commands:
            self.assert_table_args(cmd, table, duplicates, 4)

        self.loop(*args, '--minibench-pos-dim', '4')
        self.assertEqual(len(self.minibench_commands), 4)
        (table / 'byte_table_bytes.bin').write_bytes(b'bb')
        self.loop(*args, '--minibench-pos-dim', '4')
        self.assertEqual(len(self.minibench_commands), 8)
        duplicates.write_bytes(b'id\tfirst_id_with_same_bytes\r\n1\t0\r\n')
        self.loop(*args, '--minibench-pos-dim', '4')
        self.assertEqual(len(self.minibench_commands), 12)
        self.loop(*args, '--minibench-pos-dim', '8')
        self.assertEqual(len(self.minibench_commands), 16)
        for cmd in self.minibench_commands[-4:]:
            self.assert_table_args(cmd, table, duplicates, 8)
        self.assertEqual(self.calls, ['bf16', 'Q8_0', 'Q4_K_M'])

    def test_plain_table_arguments_reach_store_checkpoint_scorer(self):
        table, duplicates, flags = self.plain_table()
        store = self.d / 'store'
        checkpoint = store / 'commits' / '1221'
        checkpoint.mkdir(parents=True)
        (store / 'latest.json').write_text(json.dumps(dict(step=1221, path='commits/1221')), encoding='utf-8')
        (checkpoint / 'MANIFEST.json').write_text('{}', encoding='utf-8')
        with mock.patch.object(run_loop, 'strip', return_value=dict(files=[], weights_sha256='test')) as strip:
            with mock.patch.object(run_loop, 'sh', return_value='scored') as sh:
                self.loop(*flags, '--minibench-pos-dim', '4', '--stages', 'strip,score_full', run_dir=store)
        self.assert_table_args(strip.call_args.args[2], table, duplicates, 4)
        cmd = sh.call_args.args[0]
        self.assertEqual(Path(cmd[1]).name, 'run_lab_ckpt.py')
        self.assertEqual(cmd[cmd.index('--scorer') + 1], 'minibench_lab:team5')
        self.assert_table_args(cmd, table, duplicates, 4)

    def refused(self, *extra):
        """run_loop.main exits with an argparse error (code 2) and runs nothing."""
        d = self.d
        argv = ['--weights', str(d / 'model.safetensors'), '--manifest', str(d / 'manifest.json'), '--tokenizer', str(d / 'tok.json'),
                '--eval', str(d / 'eval.json'), '--out', str(d / 'out'), '--formats', 'bf16,Q8_0', '--drop-head-bias',
                '--mini-python', 'py', '--step', '1221', '--ctx', '2048', *extra]
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ctx:
            run_loop.main(argv)
        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(self.calls, [])
        return err.getvalue()

    def test_plain_table_folder_needs_both_options_and_npz_takes_neither(self):
        table, duplicates, flags = self.plain_table()          # flags: the folder and --minibench-duplicate-rows
        self.assertIn('needs --minibench-duplicate-rows and --minibench-pos-dim', self.refused(*flags))
        no_dup = [f for f in flags if f not in ('--minibench-duplicate-rows', str(duplicates))]
        self.assertIn('needs --minibench-duplicate-rows', self.refused(*no_dup, '--minibench-pos-dim', '4'))
        self.assertIn('at least 1', self.refused(*flags, '--minibench-pos-dim', '0'))
        npz = self.d / 'table.npz'
        npz.write_bytes(b'npz')
        base = ['--minibench-profile', 'quick', '--minibench-cache', str(self.d), '--max-batch-tokens', '64',
                '--tokenizer-sha256', 'frozen', '--minibench-byte-table', str(npz)]
        self.assertIn('not a .npz table', self.refused(*base, '--minibench-pos-dim', '4'))
        self.assertIn('not a .npz table', self.refused(*base, '--minibench-duplicate-rows', str(duplicates)))

    def test_plain_table_hash_needs_no_team5_import(self):
        """The folder's identity is built with hashlib: blocking Team 5's module (and tokenizers) changes nothing, and it
        equals Team 5's format_table_listing text when that module can be imported."""
        import builtins
        table, _, _ = self.plain_table()
        real = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name.split('.')[0] in ('week2', 'tokenizers', 'harness'):
                raise ModuleNotFoundError(name)
            return real(name, *args, **kwargs)

        with mock.patch.object(builtins, '__import__', blocked):
            got = run_loop.table_file_sha256(table)
        rows = (table / 'byte_table_lengths.u8').stat().st_size
        shas = {n: run_loop.sha256(table / n) for n in run_loop.PLAIN_TABLE_FILES}
        listing = f'rows {rows}\n' + ''.join(f'{shas[n]}  {n}\n' for n in run_loop.PLAIN_TABLE_FILES)
        self.assertEqual(got, hashlib.sha256(listing.encode('ascii')).hexdigest())
        try:
            sys.path.insert(0, str(run_loop.TEAMS / '05-architecture' / 'harness'))
            from week2.artifacts import PLAIN_TABLE_FILES, format_table_listing
        except ModuleNotFoundError:
            return                                              # no tokenizers here: the hashlib text is checked above
        self.assertEqual(tuple(PLAIN_TABLE_FILES), run_loop.PLAIN_TABLE_FILES)
        self.assertEqual(listing, format_table_listing(rows, shas))
        (table / 'byte_table_offsets.u32').unlink()
        with self.assertRaises(SystemExit):
            run_loop.table_file_sha256(table)

    def test_quantize_needs_ctx_and_passes_it(self):
        """TSAI's rule: the sequence length has no default; the loop refuses without --ctx and hands it to quantize_eval.py."""
        d = self.d
        argv = ['--weights', str(d / 'model.safetensors'), '--manifest', str(d / 'manifest.json'), '--tokenizer', str(d / 'tok.json'),
                '--eval', str(d / 'eval.json'), '--out', str(d / 'out'), '--formats', 'bf16', '--drop-head-bias']
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ctx:
            run_loop.main(argv)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('needs --ctx', err.getvalue())
        self.assertEqual(self.calls, [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_loop.main(argv + ['--ctx', '3072']), 0)
        self.assertIn('--ctx 3072', run_loop.Loop(d / 'out').marker('q_bf16')['command'])

    def test_minibench_native_and_gguf_on_different_devices_skips_only_the_export_gap(self):
        base = ('--minibench-profile', 'quick', '--max-batch-tokens', '64', '--minibench-cache', str(self.d), '--minibench-byte-table',
                str(self.d / 'tok.json'), '--tokenizer-sha256', 'frozen', '--step', '1221')
        for devices, native, gguf in ((('--score-device', 'cuda'), 'gpu (GPU name)', 'cpu (CPU name)'),
                                      (('--mini-ngl', '99'), 'cpu (CPU name)', 'gpu.')):
            with self.subTest(devices=devices):
                self.loop(*base, *devices)
                report = json.loads((self.d / 'out/gap.json').read_text())
                gap = report['native_to_bf16_gguf']
                self.assertTrue(gap['status'].startswith('not compared'))
                self.assertNotIn('heldout_bpb_delta', gap)
                # GGUF formats share --mini-ngl, so their paired gaps and metrics rows are still written.
                self.assertAlmostEqual(report['minibench_v1']['Q8_0']['paired_gap']['heldout_bpb_delta']['val/bpb'], 0.1)
                self.assertTrue((self.d / 'out/mini/Q4_K_M/metrics.jsonl').is_file())
                self.assertIn(f'native on {native}, GGUF on {gguf}', (self.d / 'out/gap.md').read_text())


if __name__ == '__main__':
    unittest.main(verbosity=1)
