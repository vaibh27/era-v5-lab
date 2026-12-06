import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import readiness_gate as gate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.request = gate.read(gate.ROOT / 'contracts/execution-request.example.json')
        self.request.update(implementation_revision='a' * 40, cleaner_sha256='b' * 64)
        self.request['resources'] = dict.fromkeys(self.request['resources'], 1)
        self.request['outputs'].update(root='/tmp/b2-local', conversion_manifest='manifest.json')
        source = self.request['sources'][0]
        source.update(source_id='synthetic-source', pack_id='b2-synthetic', revision='c' * 40,
                      selection='proposed', assets=[{'path': 'train.parquet', 'sha256': 'd' * 64}])
        source['volume']['limit'] = 10
        self.source = source
        fixture = gate.read(gate.ROOT / 'examples/sources.fixture.json')['sources'][0]
        fixture.update({key: source[key] for key in ('source_id', 'pack_id', 'revision')})
        self.entry = fixture
        self.registry = self.artifact('registry.json', {'schema_version': 1, 'sources': [fixture]})
        self.tokenizer_sha, special = gate.tokenizer_scope()
        self.request.update(tokenizer_sha256=self.tokenizer_sha, source_registry=self.registry)
        self.caps = self.root / 'caps.csv'
        self.caps.write_text('pack_id,lane,lane_cap_b\nb2-synthetic,web,10\n')
        caps_patch = patch.object(gate, 'CAPS_PATH', self.caps)
        caps_patch.start()
        self.addCleanup(caps_patch.stop)
        self.configs = {
            'global_dedup': {'pack_order': [source['pack_id']], 'licence_usable': {source['pack_id']: True}},
            'r2b': {'pack_order': [source['pack_id']], 'licence_usable': {source['pack_id']: True},
                    'lanes_file': gate.CAPS.as_posix()},
        }
        self.request['downstream'] = {key: self.artifact(key + '.json', config)
                                      for key, config in self.configs.items()}
        self.request['downstream']['caps_sha256'] = gate.digest(self.caps)
        self.sample_row = dict(
            pack=source['pack_id'], hub_id=source['source_id'], path='train.parquet',
            revision=source['revision'], status='read', docs=1000, docs_with_special=0,
            docs_with_think_or_tool_call=0, per_tag={}, encoding_checked=0, encoding_confirmed=0,
            fields={field: dict(nonempty=1000, empty=0, null=0, missing=0, docs_with_special=0)
                    for field in ('text', 'other')},
            key=dict(revision=source['revision'], tokenizer_sha256=self.tokenizer_sha,
                     docs=1000, format=gate.sample_special.FORMAT, all_parquet_fields=True))
        self.sample = dict(tokenizer=gate.TOKENIZER, tokenizer_sha256=self.tokenizer_sha,
                           special_added_tokens=len(special), docs_per_file=1000, files_per_pack=4,
                           files=[self.sample_row])
        self.request['decision_references'] = {k: k for k in gate.APPROVALS}
        self.path = self.root / 'request.json'
        self.path.write_text(json.dumps(self.request))
        scope = gate.digest(self.path)
        pack = {'pack_id': 'b2-synthetic', 'implementation_revision': 'a' * 40,
                'gates': {}, 'approvals': {}}
        self.reports = {}
        for name in gate.GATES:
            report = {'result': 'PASS', 'gate': name, 'pack_id': 'b2-synthetic',
                      'implementation_revision': 'a' * 40, 'cleaner_sha256': 'b' * 64,
                      'execution_request_sha256': scope,
                      'reviewers': ['reader1', 'reader2'], 'authors': ['author']}
            self.reports[name] = report
            path = self.root / (name + '.json')
            path.write_text(json.dumps(report))
            pack['gates'][name] = {'status': 'PASS', 'blockers': [],
                'evidence': [{'path': path.name, 'sha256': gate.digest(path)}]}
        self.reports['gold_harm']['tier'] = 'T'
        harm_path = self.root / 'gold_harm.json'
        harm_path.write_text(json.dumps(self.reports['gold_harm']))
        reference_path = self.root / 'gold_harm_reference.json'
        reference = dict(self.reports['gold_harm'], tier='R')
        reference.pop('reviewers')
        reference.pop('authors')
        reference_path.write_text(json.dumps(reference))
        pack['gates']['gold_harm']['evidence'] = [
            {'path': artifact.name, 'sha256': gate.digest(artifact)}
            for artifact in (harm_path, reference_path)
        ]
        self.decisions = {'schema_version': 1, 'decisions': []}
        for name in gate.APPROVALS:
            pack['approvals'][name] = {'status': 'APPROVED', 'decision_reference': name}
            self.decisions['decisions'].append({'id': name, 'kind': name, 'status': 'APPROVED',
                'execution_request_sha256': scope, 'pack_ids': ['b2-synthetic'],
                'authority': 'synthetic-only', 'reference': 'synthetic decision'})
        self.adoption = next(d for d in self.decisions['decisions'] if d['kind'] == 'cleaner_adoption')
        self.adoption['gold_harm_tiers'] = {'b2-synthetic': ['R', 'T']}
        self.pack = pack
        self.assessment = {'schema_version': 1, 'execution_request_sha256': scope, 'packs': [pack]}
        self.update_sample()
        self.replace_report('special_tokens', sampled_fields=['text'],
                            count_reference='https://example.net/synthetic-count')
        self.replace_report('dispatch_downstream', lane='web', lane_cap_b=10)

    def artifact(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return {'path': name, 'sha256': gate.digest(path)}

    def update_sample(self, *, refresh_summary=True):
        if refresh_summary:
            self.sample['packs'] = {'b2-synthetic': gate.sample_special.pack_summary(self.sample['files'], 'text')}
        self.replace_report('special_tokens', sample=self.artifact('sampler.json', self.sample))

    def repin_request(self):
        old = gate.read(self.root / 'gold_harm_reference.json')
        self.path.write_text(json.dumps(self.request))
        scope = gate.digest(self.path)
        self.assessment['execution_request_sha256'] = scope
        for name in self.reports:
            self.replace_report(name, execution_request_sha256=scope)
        old.update(execution_request_sha256=scope)
        self.pack['gates']['gold_harm']['evidence'][1] = self.artifact('gold_harm_reference.json', old)
        for decision in self.decisions['decisions']:
            decision['execution_request_sha256'] = scope

    def validate(self, stage='training'):
        return gate.validate(self.path, self.assessment, self.decisions, self.root, stage)

    def replace_report(self, name, **changes):
        report = self.reports[name]
        report.update(changes)
        path = self.root / (name + '.json')
        path.write_text(json.dumps(report))
        self.pack['gates'][name]['evidence'][0]['sha256'] = gate.digest(path)

    def test_complete_synthetic_preflight(self):
        self.assertEqual(self.validate()['result'], 'PASS')

    def test_pending_and_revoked_approvals(self):
        for status in ('PENDING', 'REVOKED'):
            with self.subTest(status=status):
                self.decisions['decisions'][0]['status'] = status
                with self.assertRaises(ValueError):
                    self.validate()

    def test_missing_gate_or_evidence(self):
        for change in ({'status': 'NOT_APPLICABLE'}, {'evidence': []}, {'blockers': ['open']}):
            original = copy.deepcopy(self.pack['gates']['conversion'])
            self.pack['gates']['conversion'].update(change)
            with self.assertRaises(ValueError):
                self.validate()
            self.pack['gates']['conversion'] = original

    def test_changed_input_scope(self):
        self.request['sources'][0]['volume']['limit'] = 20
        self.path.write_text(json.dumps(self.request))
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.validate()

    def test_stale_reports(self):
        for field in ('implementation_revision', 'cleaner_sha256', 'execution_request_sha256'):
            original = self.reports['conversion'][field]
            self.replace_report('conversion', **{field: 'wrong'})
            with self.assertRaises(ValueError):
                self.validate()
            self.replace_report('conversion', **{field: original})

    def test_tampered_and_missing_reports(self):
        path = self.root / 'conversion.json'
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.validate()
        path.unlink()
        with self.assertRaises(ValueError):
            self.validate()

    def test_path_escape_and_symlink(self):
        reference = self.pack['gates']['conversion']['evidence'][0]
        for path in ('../outside', '/tmp/outside'):
            reference['path'] = path
            with self.assertRaises(ValueError):
                self.validate()
        (self.root / 'escape').symlink_to('/etc/passwd')
        reference['path'] = 'escape'
        with self.assertRaises(ValueError):
            self.validate()

    def test_gold_independence(self):
        for reviewers in (['reader1', 'reader1'], ['author', 'reader2']):
            self.replace_report('gold_harm', reviewers=reviewers)
            with self.assertRaises(ValueError):
                self.validate()

    def test_reference_pass_alone_cannot_clear_gold_harm(self):
        self.pack['gates']['gold_harm']['evidence'].pop(0)
        for stage in ('production', 'training'):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, 'approved tier'):
                self.validate(stage)

    def test_gold_harm_requires_the_approved_pack_tier(self):
        self.adoption['gold_harm_tiers']['b2-synthetic'] = ['R', 'N']
        with self.assertRaisesRegex(ValueError, 'approved tier'):
            self.validate()
        self.replace_report('gold_harm', tier='N')
        self.assertEqual(self.validate()['result'], 'PASS')
        self.adoption['gold_harm_tiers']['b2-synthetic'] = ['R']
        with self.assertRaisesRegex(ValueError, 'approved R'):
            self.validate()

    def test_legacy_gold_harm_pass_blocks(self):
        self.reports['gold_harm'].pop('tier')
        self.replace_report('gold_harm', mode='regression on reference gold')
        with self.assertRaisesRegex(ValueError, 'approved tier'):
            self.validate()

    def test_stage_separation(self):
        self.pack['approvals']['training_admission']['status'] = 'PENDING'
        self.assertEqual(self.validate('production')['result'], 'PASS')
        with self.assertRaises(ValueError):
            self.validate()

    def test_pack_scope_and_duplicate_keys(self):
        self.assessment['packs'].append(copy.deepcopy(self.pack))
        with self.assertRaises(ValueError):
            self.validate()
        self.path.write_text('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            gate.read(self.path)

    def test_wrong_decision_scope(self):
        self.decisions['decisions'][0]['execution_request_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.validate()

    def test_special_tokens_are_required_at_every_stage(self):
        for stage in gate.STAGES:
            with self.subTest(stage=stage):
                self.assertEqual(self.validate(stage)['result'], 'PASS')
                saved = self.pack['gates'].pop('special_tokens')
                with self.assertRaisesRegex(gate.GateError, 'missing required gate: special_tokens'):
                    self.validate(stage)
                self.pack['gates']['special_tokens'] = saved
        saved['evidence'] = []
        with self.assertRaisesRegex(gate.GateError, 'missing gate evidence: special_tokens'):
            self.validate('acquisition')

    def test_special_sample_hash_and_count_publication(self):
        self.replace_report('special_tokens', count_reference='')
        with self.assertRaisesRegex(gate.GateError, 'count reference'):
            self.validate('acquisition')
        self.replace_report('special_tokens', count_reference='https://example.net/synthetic-count')
        (self.root / 'sampler.json').write_text('{}')
        with self.assertRaisesRegex(gate.GateError, 'hash mismatch'):
            self.validate('acquisition')
        (self.root / 'sampler.json').unlink()
        with self.assertRaisesRegex(gate.GateError, 'file missing'):
            self.validate('acquisition')

    def test_request_and_sample_pin_must_match_release_tokenizer(self):
        for stale in (None, 'e' * 64):
            with self.subTest(stale=stale):
                self.request['tokenizer_sha256'] = stale
                self.repin_request()
                with self.assertRaisesRegex(gate.GateError, 'request tokenizer pin'):
                    self.validate('acquisition')
        self.request['tokenizer_sha256'] = self.tokenizer_sha
        self.repin_request()
        for key, value in (('tokenizer_sha256', 'e' * 64), ('special_added_tokens', 355)):
            with self.subTest(key=key):
                old = self.sample[key]
                self.sample[key] = value
                self.update_sample()
                with self.assertRaisesRegex(gate.GateError, 'sampler tokenizer pin'):
                    self.validate('acquisition')
                self.sample[key] = old

    def test_special_sample_identity_and_reader_failures(self):
        for key, value in (('hub_id', 'other-source'), ('revision', 'e' * 40),
                           ('path', 'other.parquet'), ('status', 'no access')):
            with self.subTest(key=key):
                old = self.sample_row[key]
                self.sample_row[key] = value
                self.update_sample()
                with self.assertRaisesRegex(gate.GateError, 'sample asset, status, revision'):
                    self.validate('acquisition')
                self.sample_row[key] = old
        for key, value in (('tokenizer_sha256', 'e' * 64), ('revision', 'e' * 40), ('format', 4)):
            with self.subTest(cache_key=key):
                old = self.sample_row['key'][key]
                self.sample_row['key'][key] = value
                self.update_sample()
                with self.assertRaisesRegex(gate.GateError, 'format or tokenizer mismatch'):
                    self.validate('acquisition')
                self.sample_row['key'][key] = old
        self.sample_row['key']['off_hub_url_sha256'] = 'f' * 64
        self.update_sample()
        with self.assertRaisesRegex(gate.GateError, 'requires a pinned upstream asset'):
            self.validate('acquisition')
        self.sample_row['key'].pop('off_hub_url_sha256')
        self.sample_row['key']['all_parquet_fields'] = False
        self.update_sample()
        with self.assertRaisesRegex(gate.GateError, 'must scan all Parquet fields'):
            self.validate('acquisition')
        self.sample['files'] = []
        self.update_sample()
        with self.assertRaisesRegex(gate.GateError, 'missing or duplicate sampled assets'):
            self.validate('acquisition')

    def test_exact_mapping_and_counted_coverage(self):
        for fields in ([], ['other'], ['text', 'other'], ['text', 'text']):
            with self.subTest(fields=fields):
                self.replace_report('special_tokens', sampled_fields=fields)
                with self.assertRaisesRegex(gate.GateError, 'mapped text fields'):
                    self.validate('acquisition')
        self.entry['text_mapping']['fields'] = ['text', 'other']
        self.request['source_registry'] = self.artifact('registry.json', {'schema_version': 1,
                                                                          'sources': [self.entry]})
        self.repin_request()
        self.replace_report('special_tokens', sampled_fields=['other', 'text'])
        self.assertEqual(self.validate('acquisition')['result'], 'PASS')
        self.sample_row['fields'].pop('other')
        self.update_sample()
        with self.assertRaisesRegex(gate.GateError, 'does not cover every mapped'):
            self.validate('acquisition')

    def test_inconsistent_document_counts_fail_closed(self):
        self.sample_row['docs_with_special'] = 1001
        self.update_sample()
        with self.assertRaisesRegex(gate.GateError, 'invalid special-token document counts'):
            self.validate('acquisition')
        self.sample_row['docs_with_special'] = 0
        self.update_sample()
        self.sample['packs']['b2-synthetic']['docs'] = 1
        self.update_sample(refresh_summary=False)
        with self.assertRaisesRegex(gate.GateError, 'pack summary does not match'):
            self.validate('acquisition')

    def test_reasoning_threshold_and_tsai_scope(self):
        def reasoning(docs):
            self.sample_row.update(docs_with_special=docs, docs_with_think_or_tool_call=docs,
                                   per_tag={'<think>': docs, '</think>': docs})
            self.update_sample()
        reasoning(1)
        self.assertEqual(self.validate('acquisition')['result'], 'PASS')
        reasoning(2)
        with self.assertRaisesRegex(gate.GateError, 'current TSAI disposition'):
            self.validate('acquisition')
        self.replace_report('special_tokens', tsai_disposition='synthetic-tsai')
        decision = dict(id='synthetic-tsai', kind='special_tokens', authority='TSAI', status='APPROVED',
                        reference='Synthetic test only', pack_ids=['b2-synthetic'],
                        sample_sha256=self.reports['special_tokens']['sample']['sha256'],
                        execution_request_sha256=gate.digest(self.path))
        self.decisions['decisions'].append(decision)
        self.assertEqual(self.validate('acquisition')['result'], 'PASS')
        for key, wrong in (('authority', 'other'), ('status', 'PENDING'), ('pack_ids', ['other']),
                           ('sample_sha256', 'e' * 64), ('execution_request_sha256', 'e' * 64)):
            with self.subTest(key=key):
                old = decision[key]
                decision[key] = wrong
                with self.assertRaisesRegex(gate.GateError, 'current TSAI disposition'):
                    self.validate('acquisition')
                decision[key] = old

    def test_downstream_requires_every_registration_in_both_configs(self):
        cases = [('pack_order', [], 'pack_order'),
                 ('pack_order', ['b2-synthetic', 'b2-synthetic'], 'pack_order'),
                 ('licence_usable', {}, 'explicit licence_usable'),
                 ('licence_usable', {'b2-synthetic': 1}, 'explicit licence_usable'),
                 ('licence_usable', {'b2-synthetic': False}, 'licence_usable is false')]
        for config, original in self.configs.items():
            for key, bad, error in cases:
                with self.subTest(config=config, key=key, bad=bad):
                    path = config + '.json'
                    self.request['downstream'][config] = self.artifact(path, dict(original, **{key: bad}))
                    self.repin_request()
                    self.assertEqual(self.validate('acquisition')['result'], 'PASS')
                    with self.assertRaisesRegex(gate.GateError, error):
                        self.validate('production')
            self.request['downstream'][config] = self.artifact(path, original)
        self.repin_request()
        self.assertEqual(self.validate('production')['result'], 'PASS')
        self.caps.write_text('changed')
        with self.assertRaisesRegex(gate.GateError, 'stale R2b caps table pin'):
            self.validate('production')

    def test_downstream_config_pins_and_approved_table_path(self):
        original = self.request['downstream']
        self.request['downstream'] = None
        self.repin_request()
        with self.assertRaisesRegex(gate.GateError, 'missing downstream config pins'):
            self.validate('production')
        self.request['downstream'] = original
        self.repin_request()
        self.assertEqual(self.validate('production')['result'], 'PASS')
        (self.root / 'global_dedup.json').write_text('{}')
        with self.assertRaisesRegex(gate.GateError, 'hash mismatch'):
            self.validate('production')
        original['global_dedup'] = self.artifact('global_dedup.json', self.configs['global_dedup'])
        original['r2b'] = self.artifact('r2b.json', dict(self.configs['r2b'], lanes_file='another.csv'))
        self.repin_request()
        with self.assertRaisesRegex(gate.GateError, 'must use the approved caps table'):
            self.validate('production')

    def test_lane_and_applicable_cap(self):
        for changes, error in (({'lane': 'no-lane'}, 'unregistered R2b lane'),
                               ({'lane_cap_b': None}, 'cap differs'),
                               ({'lane_cap_b': 11}, 'cap differs'),
                               ({'lane_cap_b': float('nan')}, 'cap differs')):
            with self.subTest(changes=changes):
                self.replace_report('dispatch_downstream', lane='web', lane_cap_b=10)
                self.replace_report('dispatch_downstream', **changes)
                with self.assertRaisesRegex(gate.GateError, error):
                    self.validate('production')
        self.reports['dispatch_downstream'].pop('lane_cap_b')
        self.replace_report('dispatch_downstream', lane='web')
        with self.assertRaisesRegex(gate.GateError, 'missing R2b lane cap'):
            self.validate('production')
        self.caps.write_text('pack_id,lane,lane_cap_b\nb2-synthetic,web,\n')
        self.request['downstream']['caps_sha256'] = gate.digest(self.caps)
        self.repin_request()
        self.replace_report('dispatch_downstream', lane_cap_b=None)
        self.assertEqual(self.validate('production')['result'], 'PASS')

    def test_code_registration_uses_real_dedup_lexer(self):
        self.entry['metadata']['domain'] = self.entry['metadata']['lane'] = 'code'
        self.request['source_registry'] = self.artifact('registry.json', {'schema_version': 1,
                                                                          'sources': [self.entry]})
        self.repin_request()
        with self.assertRaisesRegex(gate.GateError, 'no supported downstream code lexer'):
            self.validate('production')
        # A canonical code pack exercises the actual registration at the downstream boundary.
        code_pack = 'code-go'
        self.caps.write_text('pack_id,lane,lane_cap_b\ncode-go,code,10\n')
        self.request['downstream']['caps_sha256'] = gate.digest(self.caps)
        for config, original in self.configs.items():
            self.request['downstream'][config] = self.artifact(
                config + '.json', dict(original, pack_order=[code_pack], licence_usable={code_pack: True}))
        self.entry['pack_id'] = code_pack
        gate.check_downstream({'lane': 'code', 'lane_cap_b': 10}, self.request, self.entry, self.root)

    def test_cli_registry_pin_and_exit_status(self):
        import subprocess
        assessment = self.root / 'assessment.json'
        decisions = self.root / 'decisions.json'
        assessment.write_text(json.dumps(self.assessment))
        decisions.write_text(json.dumps(self.decisions))
        command = [sys.executable, str(gate.ROOT / 'readiness_gate.py'),
                   '--request', str(self.path), '--assessment', str(assessment),
                   '--decisions', str(decisions), '--evidence-root', str(self.root),
                   '--stage', 'acquisition', '--decisions-sha256']
        for pin, code, result in ((gate.digest(decisions), 0, 'PASS'),
                                  ('0' * 64, 1, 'BLOCKED')):
            run = subprocess.run(command + [pin], capture_output=True, text=True)
            self.assertEqual(run.returncode, code, run.stderr)
            self.assertEqual(json.loads(run.stdout)['result'], result)


if __name__ == '__main__':
    unittest.main()
