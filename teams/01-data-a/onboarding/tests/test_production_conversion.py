"""prd4 production conversion: contracts, stable IDs, checkpoint/resume, accounting, guards, plan and acquisition.

Synthetic inputs only. Remote reads use an in-process fake of the Hub; no network, credentials or source documents.
"""
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unicodedata

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import onboarding as b2
import production_conversion as pc

import pyarrow as pa
import pyarrow.parquet as pq

REV = 'a' * 40
ELIGIBLE_HUB = 'HuggingFaceTB/stack-edu'
HELD_HUB = 'nvidia/OpenCodeInstruct'
FIXTURE = b2.read_json(ROOT / 'examples/sources.fixture.json')['sources'][0]
PACK = FIXTURE['pack_id']


def clean_manifest_module():
    spec = importlib.util.spec_from_file_location('b2_prd4_clean_manifest', ROOT.parent / 'pipeline/clean_manifest.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text_for(asset, i):
    # Decomposed accents (NFC changes them), joiners, compatibility forms and indentation (NFC keeps them).
    return (f'Document {asset}-{i}: café a‍b ﬁ Ａ x²\n    indented line {i}\n'
            + 'word ' * (i % 37))


def rows_for(asset, count, bad=()):
    rows = []
    for i in range(count):
        text = text_for(asset, i)
        if i in bad:
            text = None if i % 2 else '   \t'
        rows.append({'text': text, 'url': f'https://example.net/{asset}/{i}', 'license': 'CC0-1.0', 'extra': i})
    return rows


def write_parquet(path, rows, row_group_size):
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([('text', pa.string()), ('url', pa.string()), ('license', pa.string()), ('extra', pa.int64())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, row_group_size=row_group_size)


def make_request(out, sources, *, part_rows=40, batch_rows=16, workers=1, memory_mib=4096, transfer=10 ** 9):
    return {'schema_version': 1, 'status': 'DRAFT_UNAPPROVED', 'run_id': 'prd4-test',
            'implementation_revision': None, 'cleaner_sha256': None, 'sources': sources,
            'resources': {'batch_rows': batch_rows, 'part_rows': part_rows, 'workers': workers,
                          'memory_limit_mib': memory_mib, 'transfer_limit_bytes': transfer},
            'outputs': {'root': str(out), 'conversion_manifest': None,
                        'readiness_tracker': 'results/production-readiness/prd6/readiness-baseline.json'},
            'decision_references': {k: None for k in ('source_selection', 'acquisition', 'cleaner_adoption',
                                                       'production_execution', 'training_admission')}}


class Setup:
    """A staged fixture: Parquet assets, a registry and an execution request."""

    def __init__(self, tmp, *, assets=(('a/train-0.parquet', 230, 50), ('b/train-1.parquet', 170, 64)),
                 bad=None, limit=None, out_name='out', registry_entry=None, **resources):
        self.tmp = Path(tmp)
        self.assets_root = self.tmp / 'assets'
        self.entry = copy.deepcopy(registry_entry or FIXTURE)
        self.pack = self.entry['pack_id']
        self.expected = {}
        pins = []
        for index, (path, count, group) in enumerate(assets):
            rows = rows_for(index, count, (bad or {}).get(index, ()))
            file = self.assets_root / self.pack / path
            write_parquet(file, rows, group)
            pins.append({'path': path, 'sha256': b2.sha256(file)})
            self.expected[path] = rows
        self.registry = self.tmp / 'registry.json'
        self.registry.write_text(json.dumps({'schema_version': 1, 'sources': [self.entry]}))
        total = sum(c for _, c, _ in assets)
        self.source = {'source_id': self.entry['source_id'], 'pack_id': self.pack, 'revision': self.entry['revision'],
                       'assets': pins, 'selection': 'proposed',
                       'volume': {'unit': 'documents', 'limit': limit or total}, 'sampling_seed': 974}
        self.out = self.tmp / out_name
        self.write_request(**resources)

    def write_request(self, out=None, **resources):
        self.request_data = make_request(out or self.out, [self.source], **resources)
        self.request = self.tmp / 'request.json'
        self.request.write_text(json.dumps(self.request_data))
        return self.request

    def run(self, **options):
        options.setdefault('allow_fixture', self.entry['status'] == 'fixture')
        options.setdefault('allow_candidate_test', self.entry['status'] == 'candidate')
        return pc.run(self.request, self.registry, self.assets_root, REV, **options)


def documents(out):
    """{doc_id: record} plus the sidecar records, read through the manifest."""
    manifest = b2.read_json(out / pc.MANIFEST)
    records, sidecars = {}, {}
    for shard in manifest['shards']:
        for row in pq.ParquetFile(out / shard['path']).read().to_pylist():
            assert row['doc_id'] not in records
            records[row['doc_id']] = row
    for part in b2.read_json(out / pc.PROVENANCE_INDEX)['parts']:
        if not part['sidecar']:
            continue
        for line in (out / part['sidecar']['path']).read_text().splitlines():
            record = json.loads(line)
            sidecars[record['doc_id']] = (part['asset_path'], record)
    return records, sidecars


def test_fixture_conversion_meets_contracts(tmp_path):
    setup = Setup(tmp_path)
    protected = [ROOT / 'sources.json', ROOT.parent / 'shards/pack_table.json',
                 ROOT.parent / 'pipeline/clean.json', ROOT.parent / 'spec_v1_1/clean.py']
    pins = {p: b2.sha256(p) for p in protected}
    result = setup.run()
    assert {p: b2.sha256(p) for p in protected} == pins
    assert result['status'] == 'complete' and result['total_docs'] == 400 and result['quarantined'] == 0
    out = setup.out
    assert (out / '.gitignore').read_text() == '*\n'
    manifest = b2.read_json(out / pc.MANIFEST)
    assert manifest['candidate_only'] and manifest['doc_id_scheme'] == pc.DOC_ID_SCHEME
    assert manifest['input_manifest_sha256'] == b2.sha256(setup.request)
    assert manifest['implementation_revision'] == REV
    # The pipeline's own clean-stage manifest check accepts the output as an input set.
    clean_manifest = clean_manifest_module()
    checked = clean_manifest.validate(out / pc.MANIFEST, b2.sha256(out / pc.MANIFEST), {'train': len(manifest['shards'])})
    assert checked['total_docs'] == 400
    # Only data parts are Parquet; part names match the sharder's pattern.
    parquet = sorted(p.relative_to(out).as_posix() for p in out.rglob('*.parquet'))
    assert parquet == sorted(s['path'] for s in manifest['shards'])
    assert all(len(Path(p).parts) == 3 and Path(p).name.startswith('part-') for p in parquet)
    assert pc.verify(out)['status'] == 'PASS'
    records, sidecars = documents(out)
    assert set(records) == set(sidecars) and len(records) == 400
    for doc_id, row in records.items():
        path, sidecar = sidecars[doc_id]
        ordinal = sidecar['upstream_row_ordinal']
        source_row = setup.expected[path][ordinal]
        assert row['text'] == unicodedata.normalize('NFC', source_row['text'])
        assert 'café' in row['text'] and 'a‍b ﬁ Ａ x²' in row['text'] and '\n    indented' in row['text']
        assert row['pack_id'] == PACK and row['lang_label'] == 'en'
        assert row['url'] == source_row['url'] and row['source'] is None  # upstream has no source column: null
        assert sidecar['metadata'] == {'url': source_row['url'], 'license': 'CC0-1.0'}
        id_source = {'source_id': FIXTURE['source_id'], 'revision': FIXTURE['revision'], 'upstream_split': 'train',
                     'pack_id': PACK, 'upstream_asset_path': path}
        assert doc_id == b2.doc_id(id_source, None, ordinal)
    report = b2.read_json(out / pc.REPORT)
    assert report['mode'] == 'fixture' and not report['production_ready'] and not report['cleaned']
    assert report['input_rows'] == report['documents'] == 400
    assert [a['documents'] for a in report['packs'][0]['assets']] == [230, 170]
    assert report['performance']['rows_read'] == 400


CONFIGS = [dict(batch_rows=1, workers=1), dict(batch_rows=7, workers=3), dict(batch_rows=1000, workers=2)]


@pytest.mark.parametrize('config', CONFIGS, ids=['batch1-w1', 'batch7-w3', 'batch1000-w2'])
def test_ids_records_and_bytes_stable_across_batches_and_workers(tmp_path, config):
    reference = Setup(tmp_path / 'ref')
    reference.run()
    other = Setup(tmp_path / 'other', **config)
    other.run()
    assert documents(other.out) == documents(reference.out)
    shards = lambda s: b2.read_json(s.out / pc.MANIFEST)['shards']
    assert shards(other) == shards(reference)
    parts = lambda s: b2.read_json(s.out / pc.PROVENANCE_INDEX)['parts']
    assert parts(other) == parts(reference)


def test_part_size_changes_bytes_not_ids_or_records(tmp_path):
    small = Setup(tmp_path / 'small', part_rows=40)
    small.run()
    large = Setup(tmp_path / 'large', part_rows=97)
    large.run()
    assert documents(small.out) == documents(large.out)
    assert len(b2.read_json(small.out / pc.MANIFEST)['shards']) != len(b2.read_json(large.out / pc.MANIFEST)['shards'])


def test_large_row_group_streamed_read_gives_identical_output(tmp_path):
    default = Setup(tmp_path / 'default', assets=(('one.parquet', 3000, 3000),), part_rows=700, batch_rows=128)
    default.run()
    streamed = Setup(tmp_path / 'streamed', assets=(('one.parquet', 3000, 3000),), part_rows=700, batch_rows=128)
    streamed.run(read_buffer_bytes=pc.MIB)
    assert b2.read_json(default.out / pc.MANIFEST)['shards'] == b2.read_json(streamed.out / pc.MANIFEST)['shards']


def test_interrupted_run_resumes_without_duplicates(tmp_path, monkeypatch):
    reference = Setup(tmp_path / 'ref')
    reference.run()
    setup = Setup(tmp_path / 'run')
    real, calls = pc.commit_part, []

    def crash_after_three(*args):
        if len(calls) == 3:
            raise KeyboardInterrupt('simulated interruption')
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(pc, 'commit_part', crash_after_three)
    with pytest.raises(KeyboardInterrupt):
        setup.run()
    monkeypatch.setattr(pc, 'commit_part', real)
    assert not (setup.out / pc.MANIFEST).exists()
    assert not list(setup.out.rglob('.*.tmp'))  # the part being written was discarded
    with pytest.raises(pc.ConversionError, match='--resume'):
        setup.run()
    result = setup.run(resume=True)
    assert result['resumed'] and result['parts_reused'] == 3
    assert documents(setup.out) == documents(reference.out)
    assert b2.read_json(setup.out / pc.MANIFEST)['shards'] == b2.read_json(reference.out / pc.MANIFEST)['shards']
    assert pc.verify(setup.out)['status'] == 'PASS'
    assert b2.read_json(setup.out / pc.REPORT)['attempts'] == 2


def test_sigkill_then_resume_matches_uninterrupted_run(tmp_path):
    """A real crash: the CLI process is killed with SIGKILL while it writes parts."""
    assets = (('big.parquet', 30_000, 1_000),)
    reference = Setup(tmp_path / 'ref', assets=assets, part_rows=30, batch_rows=64)
    reference.run()
    setup = Setup(tmp_path / 'run', assets=assets, part_rows=30, batch_rows=64)
    command = [sys.executable, str(ROOT / 'production_conversion.py'), 'run', '--request', str(setup.request),
               '--registry', str(setup.registry), '--assets-root', str(setup.assets_root),
               '--implementation-revision', REV, '--allow-fixture']
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    records = setup.out / pc.CHECKPOINT / 'parts' / PACK
    deadline = time.time() + 60
    while time.time() < deadline and process.poll() is None:
        if records.is_dir() and len(list(records.glob('*.json'))) >= 20:
            break
        time.sleep(0.005)
    assert process.poll() is None, 'run finished before it could be killed; enlarge the fixture'
    process.send_signal(signal.SIGKILL)
    process.wait()
    committed = len(list(records.glob('*.json')))
    assert 20 <= committed < 1000 and not (setup.out / pc.MANIFEST).exists()
    resumed = subprocess.run(command + ['--resume'], cwd=ROOT, capture_output=True, text=True)
    assert resumed.returncode == 0, resumed.stderr
    result = json.loads(resumed.stdout)
    assert result['resumed'] and result['parts_reused'] >= committed - 1
    assert result['total_docs'] == 30_000
    assert b2.read_json(setup.out / pc.MANIFEST)['shards'] == b2.read_json(reference.out / pc.MANIFEST)['shards']
    assert pc.verify(setup.out)['status'] == 'PASS'


def test_sigkill_of_pool_parent_stops_orphaned_workers(tmp_path):
    """Killing the parent leaves pool workers orphaned: they must stop instead of writing beside a resumed run."""
    assets = tuple((f'w{i}.parquet', 12_000, 500) for i in range(3))
    reference = Setup(tmp_path / 'ref', assets=assets, part_rows=20, batch_rows=32)
    reference.run()
    setup = Setup(tmp_path / 'run', assets=assets, part_rows=20, batch_rows=32, workers=3)
    command = [sys.executable, str(ROOT / 'production_conversion.py'), 'run', '--request', str(setup.request),
               '--registry', str(setup.registry), '--assets-root', str(setup.assets_root),
               '--implementation-revision', REV, '--allow-fixture']
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    records = setup.out / pc.CHECKPOINT / 'parts' / PACK
    deadline = time.time() + 60
    while time.time() < deadline and process.poll() is None:
        if records.is_dir() and len(list(records.glob('*.json'))) >= 30:
            break
        time.sleep(0.005)
    assert process.poll() is None, 'run finished before it could be killed; enlarge the fixture'
    process.send_signal(signal.SIGKILL)
    process.wait()
    after_kill = len(list(records.glob('*.json')))
    time.sleep(2)
    settled = len(list(records.glob('*.json')))
    assert settled - after_kill <= 3  # at most one in-flight commit per worker, then the orphans stop
    assert settled < 1800
    resumed = subprocess.run(command + ['--resume'], cwd=ROOT, capture_output=True, text=True)
    assert resumed.returncode == 0, resumed.stderr
    assert b2.read_json(setup.out / pc.MANIFEST)['shards'] == b2.read_json(reference.out / pc.MANIFEST)['shards']
    assert pc.verify(setup.out)['status'] == 'PASS'


def test_corrupted_committed_part_is_redone_on_resume(tmp_path, monkeypatch):
    setup = Setup(tmp_path)
    real, calls = pc.commit_part, []

    def crash_after_five(*args):
        if len(calls) == 5:
            raise RuntimeError('simulated failure')
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(pc, 'commit_part', crash_after_five)
    with pytest.raises(RuntimeError):
        setup.run()
    monkeypatch.setattr(pc, 'commit_part', real)
    victim = sorted((setup.out / 'train' / PACK).glob('*.parquet'))[1]
    victim.write_bytes(victim.read_bytes()[:-10])
    result = setup.run(resume=True)
    assert result['parts_reused'] == 4
    assert pc.verify(setup.out)['status'] == 'PASS'


def test_finished_run_is_idempotent_and_refuses_other_configuration(tmp_path):
    setup = Setup(tmp_path)
    first = setup.run()
    stamps = {p: p.stat().st_mtime_ns for p in setup.out.rglob('*') if p.is_file()}
    again = setup.run()
    assert again['status'] == 'already_complete' and again['manifest_sha256'] == first['manifest_sha256']
    assert {p: p.stat().st_mtime_ns for p in setup.out.rglob('*') if p.is_file()} == stamps
    setup.write_request(part_rows=41)
    with pytest.raises(pc.ConversionError, match='another configuration'):
        setup.run()


def test_resume_refuses_changed_configuration_but_allows_new_workers(tmp_path, monkeypatch):
    setup = Setup(tmp_path)
    monkeypatch.setattr(pc, 'commit_part', lambda *a: (_ for _ in ()).throw(RuntimeError('stop')))
    with pytest.raises(RuntimeError):
        setup.run()
    monkeypatch.undo()
    setup.write_request(part_rows=55)
    with pytest.raises(pc.ConversionError, match='another request'):
        setup.run(resume=True)
    setup.write_request(workers=2, batch_rows=3)
    assert setup.run(resume=True)['status'] == 'complete'


def test_quarantine_accounts_for_every_row_and_fails_closed(tmp_path):
    setup = Setup(tmp_path, bad={0: (3, 4, 10), 1: (0,)})
    with pytest.raises(pc.ConversionError, match='quarantined'):
        setup.run()
    assert not (setup.out / pc.MANIFEST).exists()
    result = setup.run(resume=True, max_quarantine_fraction=0.01)
    assert result['total_docs'] == 396 and result['quarantined'] == 4
    report = b2.read_json(setup.out / pc.REPORT)
    reasons = {}
    for asset in report['packs'][0]['assets']:
        assert asset['documents'] + asset['quarantined'] == asset['rows_used']
        for reason, count in asset['reasons'].items():
            reasons[reason] = reasons.get(reason, 0) + count
    assert reasons == {'blank_text': 3, 'missing_or_non_string_field': 1}
    lines = [json.loads(l) for p in (setup.out / 'quarantine').rglob('*.jsonl') for l in p.read_text().splitlines()]
    assert sorted(l['upstream_row_ordinal'] for l in lines) == [0, 3, 4, 10]
    assert all(l['row_position'] == l['upstream_row_ordinal'] for l in lines)
    assert all(set(l) == {'row_position', 'upstream_row_ordinal', 'reason', 'detail'} and 'Document' not in l['detail']
               for l in lines)
    assert pc.verify(setup.out)['status'] == 'PASS'


def test_volume_limit_takes_assets_in_order_and_reports_shortfall(tmp_path):
    setup = Setup(tmp_path / 'limited', limit=250)
    assert setup.run()['total_docs'] == 250
    _, sidecars = documents(setup.out)
    by_asset = {}
    for path, record in sidecars.values():
        by_asset.setdefault(path, []).append(record['upstream_row_ordinal'])
    assert sorted(by_asset['a/train-0.parquet']) == list(range(230))
    assert sorted(by_asset['b/train-1.parquet']) == list(range(20))
    short = Setup(tmp_path / 'short', limit=1000)
    short.run()
    assert b2.read_json(short.out / pc.REPORT)['packs'][0]['volume_shortfall'] == 600


def test_compressed_jsonl_assets_and_bad_lines(tmp_path):
    import pyarrow as pa
    entry = copy.deepcopy(FIXTURE)
    setup_dir = tmp_path / 'jsonl'
    root = setup_dir / 'assets' / PACK
    root.mkdir(parents=True)
    lines = [json.dumps({'text': text_for(9, i), 'url': f'u{i}'}) for i in range(120)]
    lines[5] = '{not json'
    lines[6] = '[1, 2]'
    payload = ('\n'.join(lines) + '\n').encode()
    (root / 'data.jsonl.gz').write_bytes(gzip.compress(payload))
    with pa.output_stream(str(root / 'data.jsonl.zst'), compression='zstd') as sink:
        sink.write(payload)
    pins = [{'path': name, 'sha256': b2.sha256(root / name)} for name in ('data.jsonl.gz', 'data.jsonl.zst')]
    source = {'source_id': entry['source_id'], 'pack_id': PACK, 'revision': entry['revision'], 'assets': pins,
              'selection': 'proposed', 'volume': {'unit': 'documents', 'limit': 240}, 'sampling_seed': 974}
    request = setup_dir / 'request.json'
    request.write_text(json.dumps(make_request(setup_dir / 'out', [source], part_rows=25)))
    registry = setup_dir / 'registry.json'
    registry.write_text(json.dumps({'schema_version': 1, 'sources': [entry]}))
    result = pc.run(request, registry, setup_dir / 'assets', REV, allow_fixture=True, max_quarantine_fraction=0.05)
    assert result['total_docs'] == 236 and result['quarantined'] == 4
    report = b2.read_json(setup_dir / 'out' / pc.REPORT)
    assert all(a['reasons'] == {'invalid_json': 1, 'not_an_object': 1} for a in report['packs'][0]['assets'])
    records, sidecars = documents(setup_dir / 'out')
    gz = sorted(r['upstream_row_ordinal'] for p, r in sidecars.values() if p == 'data.jsonl.gz')
    assert gz == [i for i in range(120) if i not in (5, 6)]
    assert pc.verify(setup_dir / 'out')['status'] == 'PASS'


def test_messages_adapter_reuses_existing_renderer(tmp_path):
    entry = copy.deepcopy(FIXTURE)
    entry['text_mapping'] = {'adapter': 'messages', 'fields': ['problem', 'messages']}
    root = tmp_path / 'assets' / PACK
    root.mkdir(parents=True)
    rows = [{'problem': f'Compute {i} + 1.', 'messages': [{'role': 'user', 'content': f'Compute {i} + 1.'},
                                                          {'role': 'assistant', 'content': f'It is {i + 1}.'}]}
            for i in range(30)]
    rows[4]['messages'] = []
    pq.write_table(pa.Table.from_pylist(rows), root / 'chat.parquet')
    source = {'source_id': entry['source_id'], 'pack_id': PACK, 'revision': entry['revision'],
              'assets': [{'path': 'chat.parquet', 'sha256': b2.sha256(root / 'chat.parquet')}],
              'selection': 'proposed', 'volume': {'unit': 'documents', 'limit': 30}, 'sampling_seed': 974}
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(make_request(tmp_path / 'out', [source])))
    registry = tmp_path / 'registry.json'
    registry.write_text(json.dumps({'schema_version': 1, 'sources': [entry]}))
    result = pc.run(request, registry, tmp_path / 'assets', REV, allow_fixture=True, max_quarantine_fraction=0.1)
    assert result['total_docs'] == 29
    records, _ = documents(tmp_path / 'out')
    assert any(r['text'] == 'Compute 0 + 1.\n\nIt is 1.' for r in records.values())
    reasons = b2.read_json(tmp_path / 'out' / pc.REPORT)['packs'][0]['assets'][0]['reasons']
    assert reasons == {'adapter_rejected': 1}


def test_memory_guard_fails_closed(tmp_path):
    setup = Setup(tmp_path, memory_mib=1)
    with pytest.raises(pc.ConversionError, match='peak RSS'):
        setup.run()
    assert not (setup.out / pc.MANIFEST).exists()


def test_verify_detects_tampering(tmp_path):
    setup = Setup(tmp_path)
    setup.run()
    sidecar = sorted((setup.out / 'provenance').rglob('*.jsonl'))[0]
    original = sidecar.read_bytes()
    lines = original.decode().splitlines()
    first = json.loads(lines[0])
    first['upstream_row_ordinal'] += 1
    tampered = '\n'.join([json.dumps(first, sort_keys=True)] + lines[1:]) + '\n'
    assert tampered.encode() != original
    sidecar.write_text(tampered)
    with pytest.raises(pc.ConversionError, match='sidecar hash'):
        pc.verify(setup.out)
    sidecar.write_bytes(original)
    part = next((setup.out / 'train').rglob('*.parquet'))
    part.write_bytes(part.read_bytes() + b'\0')
    with pytest.raises(pc.ConversionError, match='SHA-256'):
        pc.verify(setup.out)


# ---------------------------------------------------------------- guards


def candidate_entry(hub, revision=REV):
    entry = copy.deepcopy(FIXTURE)
    entry.update(pack_id='b2-prd4-test', source_id=hub, revision=revision, status='candidate',
                 access='public', review_reference='prd4 synthetic test; not a corpus decision')
    return entry


def test_fixture_and_candidate_need_their_explicit_modes(tmp_path):
    setup = Setup(tmp_path)
    with pytest.raises(pc.ConversionError, match='--allow-fixture'):
        setup.run(allow_fixture=False)
    candidate = Setup(tmp_path / 'candidate', registry_entry=candidate_entry(ELIGIBLE_HUB))
    with pytest.raises(pc.ConversionError, match='--allow-candidate-test'):
        candidate.run(allow_candidate_test=False)
    assert candidate.run()['status'] == 'complete'
    assert b2.read_json(candidate.out / pc.REPORT)['mode'] == 'candidate_test'


def test_held_source_refused_before_any_read(tmp_path):
    setup = Setup(tmp_path, registry_entry=candidate_entry(HELD_HUB))
    for path in setup.assets_root.rglob('*.parquet'):
        path.unlink()
    with pytest.raises(pc.ConversionError, match='held from pretraining'):
        setup.run()
    assert not setup.out.exists()


def test_candidate_test_volume_is_bounded(tmp_path):
    setup = Setup(tmp_path, registry_entry=candidate_entry(ELIGIBLE_HUB), limit=pc.CANDIDATE_TEST_MAX_DOCS + 1)
    with pytest.raises(pc.ConversionError, match='exceeds'):
        setup.run()


def test_production_mode_stays_blocked_with_a_draft_request(tmp_path):
    entry = candidate_entry(ELIGIBLE_HUB)
    entry.update(status='accepted', generator_review={
        'status': 'approved', 'approval_reference': 'synthetic', 'generator': 'none', 'license': 'CC0-1.0',
        'license_source': 'synthetic'})
    entry['cleaning'].update(status='approved', approval_reference='synthetic')
    setup = Setup(tmp_path, registry_entry=entry)
    with pytest.raises(pc.ConversionError, match='production runs remain blocked'):
        setup.run(allow_fixture=False, allow_candidate_test=False)


@pytest.mark.parametrize('change, message', [
    (lambda r: r['resources'].update(workers=None), 'resources pending'),
    (lambda r: r['sources'][0]['assets'][0].update(sha256=None), 'unresolved'),
    (lambda r: r['sources'][0]['volume'].update(limit=None), 'volume limit pending'),
    (lambda r: r['sources'][0].update(selection='withheld'), 'only proposed'),
    (lambda r: r['sources'][0]['assets'][0].update(path='../escape.parquet'), 'unsafe path'),
    (lambda r: r['sources'][0].update(revision='b' * 40), 'differ from the registry'),
    (lambda r: r['outputs'].update(root=None), 'outputs.root is pending'),
    (lambda r: r.update(status='APPROVED'), 'schema'),
])
def test_pending_or_inconsistent_request_refused(tmp_path, change, message):
    setup = Setup(tmp_path)
    change(setup.request_data)
    setup.request.write_text(json.dumps(setup.request_data))
    with pytest.raises(pc.ConversionError, match=message):
        setup.run()
    assert not setup.out.exists()


def test_output_safety(tmp_path):
    setup = Setup(tmp_path)
    setup.write_request(out=ROOT / 'results/production-readiness/prd4/raw-should-never-exist')
    with pytest.raises(pc.ConversionError, match='published results'):
        setup.run()
    assert not (ROOT / 'results/production-readiness/prd4/raw-should-never-exist').exists()
    setup.write_request(out=setup.assets_root / 'nested')
    with pytest.raises(pc.ConversionError, match='overlap'):
        setup.run()
    busy = tmp_path / 'busy'
    busy.mkdir()
    (busy / 'something').write_text('x')
    setup.write_request(out=busy)
    with pytest.raises(pc.ConversionError, match='not empty'):
        setup.run()


def test_asset_hash_mismatch_refused(tmp_path):
    setup = Setup(tmp_path)
    target = setup.assets_root / PACK / 'a/train-0.parquet'
    write_parquet(target, rows_for(0, 230)[::-1], 50)
    with pytest.raises(pc.ConversionError, match='differs from its pin'):
        setup.run()


# ---------------------------------------------------------------- plan and acquisition


def test_plan_local_folder(tmp_path):
    setup = Setup(tmp_path)
    plan = pc.plan_assets(local=setup.assets_root / PACK)
    assert plan['assets'] == setup.source['assets']
    assert [d['rows'] for d in plan['asset_details']] == [230, 170]


def test_plan_remote_lists_lfs_hashes_with_pagination():
    pages = {
        'first': ([{'type': 'directory', 'path': 'data'},
                   {'type': 'file', 'path': 'data/b.parquet', 'size': 20, 'lfs': {'oid': 'b' * 64, 'size': 20}},
                   {'type': 'file', 'path': 'data/readme.md', 'size': 5}],
                  '<https://huggingface.co/api/datasets/HuggingFaceTB/stack-edu/tree/next>; rel="next"'),
        'next': ([{'type': 'file', 'path': 'data/a.parquet', 'size': 10, 'lfs': {'oid': 'a' * 64, 'size': 10}},
                  {'type': 'file', 'path': 'data/small.parquet', 'size': 3}], '')}
    seen = []

    def fetch(url, token):
        seen.append(url)
        body, link = pages['next' if url.endswith('/next') else 'first']
        return json.dumps(body).encode(), link

    plan = pc.plan_assets(hub_id=ELIGIBLE_HUB, revision=REV, prefix='data', fetch=fetch)
    assert seen[0] == f'https://huggingface.co/api/datasets/{ELIGIBLE_HUB}/tree/{REV}/data?recursive=true'
    assert plan['assets'] == [{'path': 'data/a.parquet', 'sha256': 'a' * 64},
                              {'path': 'data/b.parquet', 'sha256': 'b' * 64},
                              {'path': 'data/small.parquet', 'sha256': None}]
    assert plan['unresolved'] == ['data/small.parquet'] and plan['total_bytes'] == 33
    with pytest.raises(pc.ConversionError, match='held from pretraining'):
        pc.plan_assets(hub_id=HELD_HUB, revision=REV, fetch=lambda *a: pytest.fail('fetched a held source'))
    with pytest.raises(pc.ConversionError, match='immutable'):
        pc.plan_assets(hub_id=ELIGIBLE_HUB, revision='main', fetch=fetch)


class FakeHub:
    """Serves byte ranges of local files the way adapters.RangeFile expects from the Hub."""

    def __init__(self, files):
        self.files, self.requests = files, 0

    def __call__(self, request, timeout=30):
        import re
        self.requests += 1
        path = request.full_url.split('/resolve/', 1)[1].split('?', 1)[0].split('/', 1)[1]
        data = self.files[path]
        first, last = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
        last = min(last, len(data) - 1)

        class Response:
            status = 206
            headers = {'Content-Range': f'bytes {first}-{last}/{len(data)}'}

            def read(self, n):
                return data[first:last + 1][:n]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return Response()


def test_acquire_verifies_resumes_and_feeds_a_candidate_test_run(tmp_path, monkeypatch):
    staged = Setup(tmp_path / 'source', registry_entry=candidate_entry(ELIGIBLE_HUB))
    files = {pin['path']: (staged.assets_root / staged.pack / pin['path']).read_bytes()
             for pin in staged.source['assets']}
    hub = FakeHub(files)
    monkeypatch.setattr(pc.adapters, 'urlopen', hub)
    assets = tmp_path / 'acquired'
    with pytest.raises(pc.ConversionError, match='bulk acquisition requires'):
        pc.acquire(staged.request, staged.registry, assets, allow_candidate_test=True)
    assert not assets.exists() and not hub.requests

    staged.request_data['source_registry'] = {'path': staged.registry.name, 'sha256': b2.sha256(staged.registry)}
    staged.request.write_text(json.dumps(staged.request_data))
    approval = dict(assessment=tmp_path / 'assessment.json', decisions=tmp_path / 'decisions.json',
                    decisions_sha256='a' * 64, evidence_root=staged.registry.parent)
    with pytest.raises(pc.ConversionError, match='input unavailable or malformed'):
        pc.acquire(staged.request, staged.registry, assets, allow_candidate_test=True, **approval)
    assert not assets.exists() and not hub.requests

    def preflight(request, assessment, decisions, decisions_sha256, evidence_root, stage):
        assert stage == 'acquisition'
        return {'execution_request_sha256': b2.sha256(request)}

    monkeypatch.setattr(pc.readiness_gate, 'validate_files', preflight)
    report = pc.acquire(staged.request, staged.registry, assets, allow_candidate_test=True,
                        chunk_bytes=4096, **approval)
    assert [a['status'] for a in report['assets']] == ['acquired', 'acquired']
    assert report['remote_bytes_reserved'] == sum(len(v) for v in files.values()) + 2  # one probe byte per asset
    assert (assets / '.gitignore').read_text() == '*\n'
    again = pc.acquire(staged.request, staged.registry, assets, allow_candidate_test=True, **approval)
    assert [a['status'] for a in again['assets']] == ['already_staged', 'already_staged']
    result = pc.run(staged.request, staged.registry, assets, REV, allow_candidate_test=True)
    assert result['total_docs'] == 400
    with pytest.raises(pc.ConversionError, match='--allow-candidate-test'):
        pc.acquire(staged.request, staged.registry, tmp_path / 'other')
    # A wrong pin leaves nothing staged; a small transfer budget stops the call.
    bad = copy.deepcopy(staged.request_data)
    bad['sources'][0]['assets'][0]['sha256'] = 'c' * 64
    (tmp_path / 'bad.json').write_text(json.dumps(bad))
    with pytest.raises(pc.ConversionError, match='differs from its pin'):
        pc.acquire(tmp_path / 'bad.json', staged.registry, tmp_path / 'bad-assets', allow_candidate_test=True, **approval)
    assert not list((tmp_path / 'bad-assets').rglob('*.parquet')) and not list((tmp_path / 'bad-assets').rglob('.*part'))
    tight = copy.deepcopy(staged.request_data)
    tight['resources']['transfer_limit_bytes'] = 100
    (tmp_path / 'tight.json').write_text(json.dumps(tight))
    with pytest.raises(pc.adapters.AdapterError, match='budget'):
        pc.acquire(tmp_path / 'tight.json', staged.registry, tmp_path / 'tight-assets', allow_candidate_test=True, **approval)


# ---------------------------------------------------------------- downstream handoff


def test_converted_parts_pass_the_real_clean_job_through_dispatch(tmp_path, monkeypatch):
    """The same path as synthetic_handoff.py, fed by this runner: records reach the real clean job unchanged."""
    import cleaning_decisions
    import integration_proposal as integration
    import production_dispatch_bundle as dispatch
    monkeypatch.chdir(tmp_path)
    entry = copy.deepcopy(FIXTURE)
    entry['pack_id'] = 'b2-fineweb'
    setup = Setup(tmp_path / 'out/convert', registry_entry=entry, assets=(('x.parquet', 6, 6),))
    setup.run()
    rows = [r for s in b2.read_json(setup.out / pc.MANIFEST)['shards']
            for r in pq.ParquetFile(setup.out / s['path']).read().to_pylist()]
    proposal = integration.prepare(tmp_path / 'out/proposal', hypothesis_packs=[entry['pack_id']])
    assert 'b2-fineweb' in proposal['selected_packs']
    decision = next(r for r in cleaning_decisions.decisions() if r['pack_id'] == 'b2-fineweb')
    b2.write_json(tmp_path / 'out/decisions.json', {'cleaner_sha256': dispatch.PIN, 'packs': [decision]})
    dispatch.prepare(tmp_path / 'out/decisions.json', tmp_path / 'out/bundle',
                     candidate_fixtures=lambda pack, language, privacy: copy.deepcopy(rows))
    bundle = b2.read_json(tmp_path / 'out/bundle/manifest.json')
    part = next(p for p in bundle['shards'] if p['pack_id'] == 'b2-fineweb')
    assert pq.ParquetFile(tmp_path / 'out/bundle/input' / part['path']).read().to_pylist() == rows
    result = dispatch.run(tmp_path / 'out/bundle', tmp_path / 'out/reports',
                          candidate_cleaner=tmp_path / 'out/proposal/candidate_clean.py',
                          candidate_sha256=proposal['candidate_sha256'])
    assert result['existing_pack_controls'] == 38
    cleaned = pq.ParquetFile(tmp_path / 'out/bundle/candidate-job' / part['path']).read().to_pylist()
    assert {r['doc_id'] for r in cleaned} == {r['doc_id'] for r in rows}


# ---------------------------------------------------------------- review regressions (PR #99)


def routed_setup(tmp, ordinals, *, assets=1, part_rows=40):
    """A staged routed sample, as batch_onboarding stages one: original ordinals in a column, upstream path in the
    registry."""
    entry = candidate_entry(ELIGIBLE_HUB)
    entry['upstream_asset_path'] = 'data/train-00003-of-00009.parquet'
    entry['text_mapping']['row_ordinal_field'] = 'b2_upstream_row_ordinal'
    root = Path(tmp) / 'assets' / entry['pack_id']
    root.mkdir(parents=True)
    rows = [{'text': text_for(7, o), 'url': f'https://example.net/u/{o}', 'b2_upstream_row_ordinal': o}
            for o in ordinals]
    pins = []
    for i in range(assets):
        name = f'sample-{i}.parquet'
        pq.write_table(pa.Table.from_pylist(rows), root / name)
        pins.append({'path': name, 'sha256': b2.sha256(root / name)})
    entry['pilot_asset'] = {'path': pins[0]['path'], 'sha256': pins[0]['sha256'],
                            'evidence_url': 'https://example.net/evidence'}
    registry = Path(tmp) / 'registry.json'
    registry.write_text(json.dumps({'schema_version': 1, 'sources': [entry]}))
    source = {'source_id': entry['source_id'], 'pack_id': entry['pack_id'], 'revision': entry['revision'],
              'assets': pins, 'selection': 'proposed', 'volume': {'unit': 'documents', 'limit': len(rows) * assets},
              'sampling_seed': 974}
    request = Path(tmp) / 'request.json'
    request.write_text(json.dumps(make_request(Path(tmp) / 'out', [source], part_rows=part_rows)))
    return entry, rows, root, request, registry


def test_routed_input_keeps_original_ordinals_and_upstream_path(tmp_path):
    """Review P1: original ordinals 100 and 200 stay 100 and 200, with IDs from the registry's upstream path."""
    entry, rows, root, request, registry = routed_setup(tmp_path, [100, 200])
    pc.run(request, registry, tmp_path / 'assets', REV, allow_candidate_test=True)
    records, sidecars = documents(tmp_path / 'out')
    id_source = {'source_id': entry['source_id'], 'revision': entry['revision'], 'upstream_split': 'train',
                 'pack_id': entry['pack_id'], 'upstream_asset_path': entry['upstream_asset_path']}
    assert sorted(r['upstream_row_ordinal'] for _, r in sidecars.values()) == [100, 200]
    assert set(records) == {b2.doc_id(id_source, None, 100), b2.doc_id(id_source, None, 200)}
    index = b2.read_json(tmp_path / 'out' / pc.PROVENANCE_INDEX)
    assert {p['upstream_asset_path'] for p in index['parts']} == {entry['upstream_asset_path']}
    assert pc.verify(tmp_path / 'out')['status'] == 'PASS'


def test_routed_conversion_matches_the_existing_converter(tmp_path):
    """Same staged sample through onboarding.convert and the runner: identical IDs, records and sidecars."""
    ordinals = list(range(5, 5 + 3 * 50, 3))
    entry, rows, root, request, registry = routed_setup(tmp_path, ordinals, part_rows=7)
    pc.run(request, registry, tmp_path / 'assets', REV, allow_candidate_test=True)
    sample = root / 'sample-0.parquet'
    b2.convert(entry, sample, b2.sha256(sample), tmp_path / 'existing', fmt='parquet', split='train',
               limit=len(rows), part_rows=10, pipeline_schema=True, allow_candidate_sample=True,
               provenance_records=[{'url': r['url']} for r in rows])
    existing = b2.read_json(tmp_path / 'existing/manifest.json')
    old_rows = [r for s in existing['shards'] for r in pq.ParquetFile(tmp_path / 'existing' / s['path']).read().to_pylist()]
    old_sidecar = [json.loads(l) for l in (tmp_path / 'existing/document_provenance.local.jsonl').read_text().splitlines()]
    records, sidecars = documents(tmp_path / 'out')
    assert {r['doc_id']: r for r in old_rows} == {k: {c: v[c] for c in pc.COLUMNS} for k, v in records.items()}
    assert sorted(old_sidecar, key=lambda r: r['doc_id']) == sorted((r for _, r in sidecars.values()),
                                                                    key=lambda r: r['doc_id'])


@pytest.mark.parametrize('ordinals', [[3, 2, 9], [1, 1, 2], [0, None, 4], [-1, 0, 1]],
                         ids=['decreasing', 'duplicate', 'missing', 'negative'])
def test_routed_input_with_invalid_ordinals_is_refused(tmp_path, ordinals):
    entry, rows, root, request, registry = routed_setup(tmp_path, [0, 1, 2])
    bad = [dict(r, b2_upstream_row_ordinal=o) for r, o in zip(rows, ordinals)]
    pq.write_table(pa.Table.from_pylist(bad, schema=pa.schema([('text', pa.string()), ('url', pa.string()),
                                                                 ('b2_upstream_row_ordinal', pa.int64())])),
                   root / 'sample-0.parquet')
    data = json.loads(request.read_text())
    data['sources'][0]['assets'][0]['sha256'] = b2.sha256(root / 'sample-0.parquet')
    request.write_text(json.dumps(data))
    with pytest.raises(pc.ConversionError, match='no valid upstream ordinal'):
        pc.run(request, registry, tmp_path / 'assets', REV, allow_candidate_test=True)
    assert not (tmp_path / 'out' / pc.MANIFEST).exists()


def test_routed_input_with_several_assets_is_refused_before_reading(tmp_path):
    entry, rows, root, request, registry = routed_setup(tmp_path, [1, 2], assets=2)
    with pytest.raises(pc.ConversionError, match='exactly one staged asset'):
        pc.run(request, registry, tmp_path / 'assets', REV, allow_candidate_test=True)
    assert not (tmp_path / 'out' / pc.CHECKPOINT / 'parts').exists()


@pytest.mark.parametrize('damage', ['truncate_part', 'delete_report', 'delete_sidecar'])
def test_completed_output_is_reverified_before_a_rerun_succeeds(tmp_path, damage):
    """Review P1: a rerun of a finished output re-verifies it; --resume repairs it to the same output."""
    setup = Setup(tmp_path)
    setup.run()
    shards = b2.read_json(setup.out / pc.MANIFEST)['shards']
    if damage == 'truncate_part':
        part = sorted((setup.out / 'train').rglob('*.parquet'))[2]
        part.write_bytes(part.read_bytes()[:-5])
    elif damage == 'delete_report':
        (setup.out / pc.REPORT).unlink()
    else:
        sorted((setup.out / 'provenance').rglob('*.jsonl'))[1].unlink()
    with pytest.raises(pc.ConversionError, match='no longer verifies'):
        setup.run()
    result = setup.run(resume=True)
    assert result['status'] == 'complete' and result['resumed']
    assert b2.read_json(setup.out / pc.MANIFEST)['shards'] == shards
    assert pc.verify(setup.out)['status'] == 'PASS'
    assert setup.run()['status'] == 'already_complete'


def test_wholly_quarantined_part_is_listed_and_accounted_for(tmp_path):
    setup = Setup(tmp_path, bad={0: tuple(range(40))}, part_rows=40)
    result = setup.run(max_quarantine_fraction=0.2)
    assert result['total_docs'] == 360 and result['quarantined'] == 40
    index = b2.read_json(setup.out / pc.PROVENANCE_INDEX)
    first = index['parts'][0]
    assert (first['rows'], first['quarantined'], first['data'], first['sidecar']) == (0, 40, None, None)
    assert first['row_positions'] == [0, 40] and first['quarantine']['rows'] == 40
    assert len(index['parts']) == len(b2.read_json(setup.out / pc.MANIFEST)['shards']) + 1
    assert pc.verify(setup.out) == {**pc.verify(setup.out), 'status': 'PASS', 'quarantined': 40}


@pytest.mark.parametrize('damage, message', [
    ('delete_quarantine', 'quarantine list missing'),
    ('edit_quarantine', 'quarantine list missing'),
    ('delete_report', 'report missing'),
    ('edit_report', 'report missing'),
])
def test_verify_binds_rejection_evidence_and_report(tmp_path, damage, message):
    """Review P2: deleting or editing quarantine lists or the report fails verify."""
    setup = Setup(tmp_path, bad={0: (3, 4, 10), 1: (0,)})
    setup.run(max_quarantine_fraction=0.05)
    assert pc.verify(setup.out)['status'] == 'PASS'
    lists = sorted((setup.out / 'quarantine').rglob('*.jsonl'))
    if damage == 'delete_quarantine':
        lists[0].unlink()
    elif damage == 'edit_quarantine':
        lists[0].write_text(lists[0].read_text().replace('"row_position": 3', '"row_position": 5'))
    elif damage == 'delete_report':
        (setup.out / pc.REPORT).unlink()
    else:
        report = b2.read_json(setup.out / pc.REPORT)
        report['quarantined'] = 0
        (setup.out / pc.REPORT).write_text(json.dumps(report))
    with pytest.raises(pc.ConversionError, match=message):
        pc.verify(setup.out)


def test_compressed_jsonl_is_decoded_once_whatever_the_part_count(tmp_path, monkeypatch):
    """Review P2: 1,600 rows in 160 parts decode 1,600 rows to plan and 1,600 to convert, not once per unit."""
    import pyarrow as pa
    entry = copy.deepcopy(FIXTURE)
    root = tmp_path / 'assets' / PACK
    root.mkdir(parents=True)
    with pa.output_stream(str(root / 'rows.jsonl.zst'), compression='zstd') as sink:
        for i in range(1600):
            sink.write((json.dumps({'text': text_for(4, i)}) + '\n').encode())
    source = {'source_id': entry['source_id'], 'pack_id': PACK, 'revision': entry['revision'],
              'assets': [{'path': 'rows.jsonl.zst', 'sha256': b2.sha256(root / 'rows.jsonl.zst')}],
              'selection': 'proposed', 'volume': {'unit': 'documents', 'limit': 1600}, 'sampling_seed': 974}
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(make_request(tmp_path / 'out', [source], part_rows=10)))
    registry = tmp_path / 'registry.json'
    registry.write_text(json.dumps({'schema_version': 1, 'sources': [entry]}))
    real, decoded = pc.jsonl_records, []

    def counting(*args, **kwargs):
        for row in real(*args, **kwargs):
            decoded.append(1)
            yield row

    monkeypatch.setattr(pc, 'jsonl_records', counting)
    result = pc.run(request, registry, tmp_path / 'assets', REV, allow_fixture=True)
    assert result['parts'] == 160 and result['total_docs'] == 1600
    assert len(decoded) == 2 * 1600


def test_url_and_source_columns_satisfy_the_corpus_v2_clean_job(tmp_path):
    """Sync with #1242: the real clean job, run with required_columns ["url", "source"], accepts the output and carries
    both columns through."""
    setup = Setup(tmp_path / 'convert')
    setup.run()
    out = setup.out
    manifest = b2.read_json(out / pc.MANIFEST)
    clean = ROOT.parent / 'spec_v1_1/clean.py'
    config = {'clean': str(clean), 'clean_sha256': b2.sha256(clean), 'manifest': str(out / pc.MANIFEST),
              'manifest_sha256': b2.sha256(out / pc.MANIFEST), 'expected_parts': {'train': len(manifest['shards'])},
              'batch_size': 64, 'audit_samples': 5, 'unsupported_policy': 'passthrough_with_explicit_status',
              'input_root': str(out), 'output_root': 'out/job', 'required_columns': ['url', 'source']}
    (tmp_path / 'clean.json').write_text(json.dumps(config))
    done = subprocess.run([sys.executable, '-I', str(ROOT.parent / 'pipeline/clean_job.py'), '--config',
                           str(tmp_path / 'clean.json')], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    summary = json.loads((tmp_path / 'out/job/job_summary.json').read_text())
    assert summary['required_columns'] == ['url', 'source']
    for shard in manifest['shards']:
        before = pq.read_table(out / shard['path']).to_pylist()
        after = pq.read_table(tmp_path / 'out/job' / shard['path']).to_pylist()
        assert {r['doc_id']: (r['url'], r['source']) for r in after} == \
               {r['doc_id']: (r['url'], r['source']) for r in before}


# ---------------------------------------------------------------- interface follow-ups (Kunal, Vijay on PR #99)


def code_candidate(language='ada', reference='code-python', lang_label=None):
    entry = candidate_entry(ELIGIBLE_HUB)
    entry['metadata'].update(language=language, lane='code', domain='code')
    entry['cleaning']['reference_pack'] = reference
    if lang_label is not None:
        entry['lang_label'] = lang_label
    return entry


def test_parts_carry_the_production_lang_label_and_keep_the_selector_separate(tmp_path):
    """A StarCoder-style 'ada' pack: parts say 'code' (as code-python's staged parts do); 'ada' stays in provenance."""
    setup = Setup(tmp_path, registry_entry=code_candidate())
    setup.run()
    records, _ = documents(setup.out)
    assert {r['lang_label'] for r in records.values()} == {'code'}
    index = b2.read_json(setup.out / pc.PROVENANCE_INDEX)
    assert {(p['lang_label'], p['lang_label_source'], p['language']) for p in index['parts']} == \
           {('code', 'reference_pack:code-python', 'ada')}
    asset = b2.read_json(setup.out / pc.REPORT)['packs'][0]['assets'][0]
    assert (asset['lang_label'], asset['language']) == ('code', 'ada')
    assert pc.verify(setup.out)['status'] == 'PASS'


def test_explicit_registry_lang_label_wins_and_must_be_a_production_label(tmp_path):
    prose = Setup(tmp_path / 'prose', registry_entry=code_candidate(lang_label='en'))
    prose.run()
    assert {r['lang_label'] for r in documents(prose.out)[0].values()} == {'en'}
    assert {p['lang_label_source'] for p in b2.read_json(prose.out / pc.PROVENANCE_INDEX)['parts']} == {'registry'}
    bad = Setup(tmp_path / 'bad', registry_entry=code_candidate(lang_label='ada'))
    with pytest.raises(pc.ConversionError, match='not a production label'):
        bad.run()
    unknown = Setup(tmp_path / 'unknown', registry_entry=code_candidate(reference='not-a-production-pack'))
    with pytest.raises(pc.ConversionError, match='not an approved production pack'):
        unknown.run()
    assert not bad.out.exists() and not unknown.out.exists()


def drop_list_keys(out):
    """(pack_id, split, part, row_in_part, doc_id): the key of the global dedup drop list (#1298)."""
    keys = []
    for shard in b2.read_json(out / pc.MANIFEST)['shards']:
        doc_ids = pq.read_table(out / shard['path'], columns=['doc_id']).column(0).to_pylist()
        keys.extend((shard['pack_id'], shard['split'], shard['path'], row, doc_id) for row, doc_id in enumerate(doc_ids))
    return keys


def test_drop_list_keys_are_stable_across_reruns_workers_batches_and_resume(tmp_path, monkeypatch):
    """Dispatch and the dedup drop list key documents by pack, split, part, row in part and doc_id: for a fixed
    part_rows and row-group setting those keys must not depend on workers, batch size or an interruption."""
    reference = Setup(tmp_path / 'ref')
    reference.run()
    keys = drop_list_keys(reference.out)
    assert len(keys) == 400 and len({k[4] for k in keys}) == 400
    rerun = Setup(tmp_path / 'rerun')
    rerun.run()
    pooled = Setup(tmp_path / 'pooled', workers=3, batch_rows=7)
    pooled.run()
    interrupted = Setup(tmp_path / 'interrupted', batch_rows=5)
    real, calls = pc.commit_part, []

    def crash_after_four(*args):
        if len(calls) == 4:
            raise KeyboardInterrupt('simulated interruption')
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(pc, 'commit_part', crash_after_four)
    with pytest.raises(KeyboardInterrupt):
        interrupted.run()
    monkeypatch.setattr(pc, 'commit_part', real)
    interrupted.write_request(workers=2, batch_rows=11)
    interrupted.run(resume=True)
    for other in (rerun, pooled, interrupted):
        assert drop_list_keys(other.out) == keys
