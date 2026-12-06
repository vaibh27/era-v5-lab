"""Contract tests for inventory coverage, bounded adapters and real output evidence."""
import gzip
import io
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import adapters
import batch_onboarding as batch
import onboarding as b2
import reconcile_inventory as inventory
from source_catalog import build_catalog
from source_profiles import Profile


def test_current_inventory_pin_policy_and_coverage():
    raw = inventory.CURRENT_FILE.read_bytes()
    rows = inventory.current_inventory(raw)
    assert len(rows) == 35
    assert len({(r['hub_id'], r['subset'], r['dataset']) for r in rows}) == 35
    assert all(r['inventory_git_blob'] == inventory.CURRENT_BLOB for r in rows)
    assert all('TSAI allows NC, ND and unstated' in r['policy_note'] for r in rows)
    assert inventory.current_inventory(raw.replace(b'\n', b'\r\n')) == rows
    with pytest.raises(ValueError, match='pinned'):
        inventory.current_inventory(raw.replace(b'finemath-3plus', b'finemath-9plus'))


def test_catalog_never_guesses_missing_metadata_or_acceptance(tmp_path):
    catalog = build_catalog(tmp_path)
    assert len(catalog['sources']) == 35
    assert not catalog['production_ready']
    assert all(not source['accepted'] for source in catalog['sources'])
    assert all(pack['blockers'] for source in catalog['sources'] for pack in source['packs'])
    starcoder = next(s for s in catalog['sources'] if s['dataset'] == 'starcoderdata other languages')
    assert len(starcoder['packs']) == 81
    assert len({p['metadata']['language'] for p in starcoder['packs']}) == 81
    stack = next(s for s in catalog['sources'] if s['dataset'] == 'stack-edu')
    assert stack['packs'][0]['metadata']['language'] is None
    ids = [p['pack_id'] for s in catalog['sources'] for p in s['packs']]
    assert len(ids) == len(set(ids))


def fake_response(data, request, *, wrong_range=False):
    start, end = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
    end = min(end, len(data) - 1)
    response = io.BytesIO(data[start:end + 1])
    response.status = 206
    response.headers = {'Content-Range': f'bytes {start + int(wrong_range)}-{end}/{len(data)}'}
    return response


def test_range_reader_seeks_and_enforces_both_budgets(monkeypatch):
    data = b'0123456789'
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(data, request))
    shared = adapters.TransferBudget(7)
    with adapters.RangeFile('https://unit.invalid/data', budget=20, shared_budget=shared) as reader:
        assert reader.read(3) == b'012'
        reader.seek(-3, 2)
        assert reader.read(3) == b'789'
        reader.seek(0)
        with pytest.raises(adapters.AdapterError, match='batch remote byte budget'):
            reader.read(1)
    assert shared.reserved == 7
    with adapters.RangeFile('https://unit.invalid/data', budget=2) as reader:
        with pytest.raises(adapters.AdapterError, match='remote byte budget'):
            reader.read(3)


def test_range_reader_rejects_ignored_or_incorrect_ranges(monkeypatch):
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(b'abc', request, wrong_range=True))
    with pytest.raises(adapters.AdapterError, match='incorrect remote range'):
        adapters.RangeFile('https://unit.invalid/data')
    def ignores(request, timeout):
        response = io.BytesIO(b'abc')
        response.status, response.headers = 200, {}
        return response
    monkeypatch.setattr(adapters, 'urlopen', ignores)
    with pytest.raises(adapters.AdapterError, match='did not honor'):
        adapters.RangeFile('https://unit.invalid/data')


def test_gzip_prefix_adapter_and_text_suppression(monkeypatch):
    data = gzip.compress(b'{"text":"first"}\n{"text":"second"}\n')
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(data, request))
    rows, report = adapters.remote_rows('owner/data', 'a' * 40, 'train.jsonl.gz', ['text'], 1, budget=1024)
    assert rows == [{'text': 'first'}]
    assert report['remote_bytes_read'] <= 1024
    with pytest.raises(adapters.AdapterError, match='invalid JSONL') as error:
        list(adapters.jsonl_rows(io.BytesIO(b'PRIVATE-TEXT\n')))
    assert 'PRIVATE-TEXT' not in str(error.value)
    with pytest.raises(adapters.AdapterError, match='byte bound'):
        list(adapters.jsonl_rows(io.BytesIO(b'12345\n'), max_line_bytes=4))


def test_zstd_prefix_adapter_uses_existing_pyarrow(monkeypatch):
    import pyarrow as pa
    data = pa.compress(b'{"text":"first"}\n{"text":"second"}\n', codec='zstd').to_pybytes()
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(data, request))
    rows, _ = adapters.remote_rows('owner/data', 'a' * 40, 'train.jsonl.zst', ['text'], 1, budget=1024)
    assert rows == [{'text': 'first'}]


def test_explicit_structured_adapter_preserves_empty_additions():
    mapping = {'adapter': 'commit', 'fields': ['message', 'old_contents', 'new_contents']}
    text = adapters.render_record({'message': 'Add', 'old_contents': '', 'new_contents': '  x\n'}, mapping)
    assert text == 'Commit message:\nAdd\n\nBefore:\n\n\nAfter:\n  x\n'
    with pytest.raises(adapters.AdapterError, match='missing or non-string'):
        adapters.render_record({'message': 'Add'}, mapping)
    with pytest.raises(adapters.AdapterError, match='immutable'):
        adapters.hub_url('owner/data', 'main', 'train.parquet')
    with pytest.raises(adapters.AdapterError, match='unsafe'):
        adapters.hub_url('owner/data', 'a' * 40, '../train.parquet')


def test_parquet_adapter_retains_author_attribution(monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    buffer = io.BytesIO()
    pq.write_table(pa.table({'text': ['Sample problem and answer.'],
                            'username': ['attribution-author'],
                            'user_url': ['https://example.net/users/1'],
                            'license': ['cc-by-sa-4.0']}), buffer)
    data = buffer.getvalue()
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(data, request))
    rows, _ = adapters.remote_rows('owner/data', 'a' * 40, 'train.parquet', ['text'], 1,
                                  budget=1024 * 1024)
    assert rows[0]['username'] == 'attribution-author'
    assert rows[0]['user_url'] == 'https://example.net/users/1'
    assert rows[0]['license'] == 'cc-by-sa-4.0'


def test_preservation_profile_is_executable_and_reports_first_pass():
    raw = '  cafe\u0301 x² \\alpha ﬁ Ａ a\u200db\u200cc\n'
    profile = Profile('preserve-v1', None)
    docs = [{'doc_id': 'a', 'pack_id': 'b2-unit', 'text': raw},
            {'doc_id': 'b', 'pack_id': 'b2-unit', 'text': '  '}]
    retained, report = profile.run(docs)
    assert retained[0]['text'] == raw.replace('cafe\u0301', 'café')
    assert report['actions'] == {'keep': 0, 'fix': 1, 'drop': 1}
    assert report['second_pass_changes'] == 0
    assert report['gold_harm_status'] == 'NOT_TESTABLE'
    assert not report['approved'] and docs[0]['text'] == raw


def test_pinned_shared_profiles_and_f1_positive_negative_controls():
    cleaner = batch.load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    for name in ('math-shared-v1', 'english-shared-v1'):
        profile = Profile(name, cleaner)
        f1_id = cleaner._ID[cleaner._shared_f1_rule] if name == 'math-shared-v1' else 'DA-F1-005'
        assert profile.rules and f1_id in profile.rule_ids
        rid, rule, reference = next(x for x in profile.rules if x[0] == f1_id)
        # Synthetic positive from the pinned F1 fixtures, plus exempt example-domain control.
        positive = 'Contact: ' + '@'.join(('jane.doe', 'gmail.com'))
        negative = 'Contact: ' + '@'.join(('b2.audit.person', 'example.net'))
        doc = {'doc_id': 'synthetic', 'pack_id': reference, 'lang_label': 'en'}
        action, text = rule(dict(doc, text=positive))
        assert action == 'fix' and '<EMAIL>' in text
        assert rule(dict(doc, text=negative)) == ('keep', negative)


def test_prepare_routes_incomplete_rows_out_of_consumable_table(tmp_path):
    output = tmp_path / 'prepared'
    summary = batch.prepare(tmp_path / 'empty-discovery', output)
    assert summary['source_rows'] == 35
    table = b2.read_json(output / 'pack_table.candidates.json')['candidate_packs']
    assert table and all(all(isinstance(v, str) and v.strip() for v in r.values()) for r in table.values())
    assert (output / 'metadata_blockers.csv').read_text().count('\n') > 1
    with pytest.raises(ValueError, match='exists'):
        batch.prepare(tmp_path, output)


def unit_catalog():
    return {'inventory_revision': 'b' * 40, 'sources': [{
        'source_key': 'unit', 'dataset': 'unit', 'hub_id': 'HuggingFaceTB/finemath', 'revision': 'a' * 40,
        'access': 'open', 'inventory_record_url': 'https://unit.invalid/inventory',
        'packs': [{'pack_id': 'b2-unit', 'subset': 'data', 'upstream_split': 'train',
                   'metadata': {'language': 'en', 'script': 'Latn', 'domain': 'math', 'lane': 'math',
                                'license': 'unstated', 'license_source': 'https://unit.invalid/card'},
                   'metadata_status': 'proposed', 'profile': 'preserve-v1',
                   'cleaning_notes': 'Preserve markup', 'asset_path': 'data/train.parquet',
                   'text_mapping': {'fields': ['text']}, 'blockers': []}]}]}


def test_end_to_end_parts_evidence_reproducibility_and_refusal(tmp_path, monkeypatch):
    def sample(*args, **kwargs):
        return [{'text': '  cafe\u0301 x² \\alpha ﬁ Ａ a\u200db\u200cc\n\u2028',
                 'metadata': {'license': 'unit'}, 'username': 'attribution-author',
                 'user_url': 'https://example.net/users/1'}, {'text': 'Second'}], {
                     'asset_path': 'data/train.parquet', 'remote_bytes_read': 100,
                     'remote_asset_bytes': 1000, 'selection': 'prefix; not representative'}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps(unit_catalog()))
    for name in ('a', 'b'):
        summary = batch.run(catalog, tmp_path / name, tmp_path / (name + '-evidence'), limit=2)
        assert summary['pack_statuses'] == {'executed_candidate': 1}
        assert summary['input_rows'] == 2 and not summary['production_ready']
        report = b2.read_json(tmp_path / (name + '-evidence') / 'b2-unit.json')
        assert report['part_hash_schema_id_validation'] == 'PASS'
        assert report['acquisition']['full_upstream_asset_sha256'] is None
        assert report['cleaning']['gold_harm_status'] == 'NOT_TESTABLE'
        assert 'café' not in json.dumps(report)
    for stage in ('converted', 'cleaned'):
        assert (tmp_path / 'a/b2-unit' / stage / 'manifest.json').read_bytes() == (
            tmp_path / 'b/b2-unit' / stage / 'manifest.json').read_bytes()
    def forbid_network(*args, **kwargs):
        raise AssertionError('cache reuse must not read the network')
    monkeypatch.setattr(batch, 'remote_rows', forbid_network)
    reused = batch.run(catalog, tmp_path / 'reused', tmp_path / 'reused-evidence', limit=2,
                       reuse_data=tmp_path / 'a')
    assert reused['pack_statuses'] == {'executed_candidate': 1}
    report = b2.read_json(tmp_path / 'reused-evidence/b2-unit.json')
    assert report['acquisition']['cache_reused'] and report['acquisition']['remote_bytes_read'] == 0
    mismatch = batch.run(catalog, tmp_path / 'mismatch', tmp_path / 'mismatch-evidence', limit=1,
                         reuse_data=tmp_path / 'a')
    assert mismatch['pack_statuses'] == {'blocked': 1}
    manifest = b2.read_json(tmp_path / 'a/b2-unit/converted/manifest.json')
    folder = tmp_path / 'a/b2-unit/converted'
    provenance = [json.loads(line) for line in
                  (folder / manifest['document_provenance']['path']).read_text().splitlines()]
    assert provenance[0]['metadata']['username'] == 'attribution-author'
    assert provenance[0]['metadata']['user_url'] == 'https://example.net/users/1'
    assert provenance[0]['metadata']['metadata']['license'] == 'unit'
    docs = batch.verify_parts(folder, manifest)
    assert provenance[0]['doc_id'] == docs[0]['doc_id']
    assert all('attribution-author' not in doc['text'] and 'example.net/users' not in doc['text']
               and set(doc) == {'doc_id', 'pack_id', 'text', 'lang_label'} for doc in docs)
    part = tmp_path / 'a/b2-unit/converted' / manifest['shards'][0]['path']
    part.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash/size'):
        batch.verify_parts(tmp_path / 'a/b2-unit/converted', manifest)


def test_batch_reports_adapter_failure_and_never_calls_it_for_blocked_pack(tmp_path, monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise adapters.AdapterError('mapped fields absent from Parquet schema')
    monkeypatch.setattr(batch, 'remote_rows', fail)
    data = unit_catalog()
    blocked = dict(data['sources'][0]['packs'][0], pack_id='b2-blocked', blockers=['requires access'])
    data['sources'][0]['packs'].append(blocked)
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps(data))
    summary = batch.run(catalog, tmp_path / 'data', tmp_path / 'evidence')
    assert calls == [1]
    assert summary['pack_statuses'] == {'blocked': 2}
    assert summary['fully_executed_source_rows'] == 0
    with pytest.raises(ValueError, match='absent'):
        batch.run(catalog, tmp_path / 'fresh', tmp_path / 'fresh-evidence', packs=['b2-unknown'])
