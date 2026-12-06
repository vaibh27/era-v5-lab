"""OPC schema-specific routing, row conservation and stable source-ordinal identities."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import batch_onboarding as batch
import onboarding as b2
from adapters import AdapterError
from record_routing import (HUB, POLICY, normalize_language, opc_templates, partition_records,
                            record_language, validate_group, validate_template)


@pytest.mark.parametrize('label,expected', [('JS', 'javascript'), ('TS', 'typescript'),
    ('c#', 'csharp'), ('C++', 'cpp'), ('Bash', 'shell'), (' PHP ', 'php'),
    ('Python', 'python'), ('mixed', None), (None, None), (['python', 'java'], None)])
def test_explicit_language_aliases(label, expected):
    assert normalize_language(label) == expected


def test_qa_natural_language_is_separate_from_programming_language():
    row = {'text': 'example', 'lang': 'zh', 'program_lang': 'java', 'file_ext': 'java'}
    route, reason = record_language(row, 'synthetic_qa')
    assert reason is None and route == {'language': 'java', 'natural_language': 'zh', 'script': 'Hani'}
    row.update(lang='ko', program_lang='python', file_ext='py')
    assert record_language(row, 'synthetic_qa')[0]['script'] == 'Hang'
    assert record_language({'text': 'x', 'lang': 'en'}, 'algorithmic_corpus')[0] is None
    assert record_language({'text': 'x', 'lang': 'python'}, 'synthetic_qa')[0] is None


@pytest.mark.parametrize('row,reason', [
    ({'text': 'x', 'lang': 'mixed'}, 'missing_mixed_or_unknown_programming_language'),
    ({'text': 'x', 'lang': 'java', 'programming_language': 'python'}, 'conflicting_programming_language_labels'),
    ({'text': None, 'lang': 'java'}, 'missing_or_nonstring_text'),
    ({'text': 'x', 'lang': 'java', 'file_ext': 'py'}, 'unknown_or_conflicting_file_extension')])
def test_ambiguous_or_conflicting_rows_are_unresolved(row, reason):
    assert record_language(row, 'synthetic_code_snippet') == (None, reason)


def source_templates():
    def base(ident, subset):
        return {'pack_id': ident, 'subset': subset, 'upstream_split': 'train',
                'metadata': {'language': None, 'script': 'Latn', 'domain': 'code', 'lane': 'code',
                             'license': 'odc-by', 'license_source': 'https://unit.invalid/card'},
                'metadata_status': 'proposed', 'profile': 'preserve-v1', 'cleaning_notes': 'Preserve code.',
                'text_mapping': {'fields': ['text']}, 'asset_path': subset + '/1.jsonl',
                'blockers': ['mixed programming languages require per-language routing']}
    files = [s + '/1.jsonl' for s in ('algorithmic_corpus', 'synthetic_code_snippet', 'synthetic_qa')]
    packs = opc_templates([base('b2-algorithmic', 'algorithmic_corpus'),
                           base('b2-snippet', 'synthetic_code_snippet'), base('b2-qa', 'synthetic_qa')], files)
    common = {'hub_id': HUB, 'revision': 'a' * 40, 'access': 'open',
              'inventory_record_url': 'https://unit.invalid/inventory'}
    return [dict(common, source_key='algorithmic', dataset='algorithmic', packs=packs[:1]),
            dict(common, source_key='synthetic', dataset='synthetic', packs=packs[1:])]


def test_templates_gate_access_and_never_invent_a_language():
    source = source_templates()[0]
    template = source['packs'][0]
    assert not template['blockers'] and template['metadata']['language'] is None
    validate_template(source, template)
    wrong = copy.deepcopy(template)
    wrong['asset_path'] = 'algorithmic_corpus/../test/1.jsonl'
    with pytest.raises(AdapterError, match='exact declared training'):
        validate_template(source, wrong)
    wrong = copy.deepcopy(template)
    wrong['profile'] = 'math-shared-v1'
    with pytest.raises(AdapterError, match='code-preservation'):
        validate_template(source, wrong)
    gated = copy.deepcopy(template)
    gated['blockers'] = ['gated data access', 'mixed programming languages require per-language routing']
    assert opc_templates([gated], ['algorithmic_corpus/1.jsonl'])[0]['blockers'] == ['gated data access']


def test_partition_preserves_sparse_ordinals_duplicate_text_and_unknown_rows():
    template = source_templates()[0]['packs'][0]
    rows = [{'text': 'same', 'lang': 'python'}, {'text': 'same', 'lang': 'java'},
            {'text': 'same', 'lang': 'python'}, {'text': 'unknown', 'lang': 'mixed'}]
    groups, report = partition_records(template, rows)
    assert report['input_rows'] == 4 and report['routed_rows'] == 3 and report['unresolved_rows'] == 1
    assert report['unresolved_ordinals'] == [{'upstream_row_ordinal': 3,
                  'reason': 'missing_mixed_or_unknown_programming_language'}]
    python, records = next((p, r) for p, r in groups if p['metadata']['language'] == 'python')
    assert [i for i, _ in records] == [0, 2]
    assert validate_group(python, [r for _, r in records])['routed_rows'] == 2
    with pytest.raises(AdapterError, match='conflicts'):
        validate_group(python, [{'text': 'x', 'lang': 'java'}])


def test_end_to_end_acquires_once_routes_every_row_and_replays_from_cache(tmp_path, monkeypatch):
    original = '  x² \\alpha ﬁ Ａ a\u200db\u200cc\n\u2028'
    rows = {
        'algorithmic_corpus': [{'text': original, 'lang': 'python'}, {'text': 'java', 'lang': 'java'},
                               {'text': original, 'lang': 'python'}, {'text': 'mixed', 'lang': 'mixed'}],
        'synthetic_code_snippet': [{'text': original, 'lang': 'JS'}, {'text': 'ts', 'lang': 'TS'},
                                    {'text': '  ', 'lang': 'JS'}, {'text': 'no label'}],
        'synthetic_qa': [{'text': original, 'program_lang': 'cpp', 'lang': 'en', 'file_ext': 'cc'},
                         {'text': original, 'program_lang': 'java', 'lang': 'zh', 'file_ext': 'java'},
                         {'text': original, 'program_lang': 'python', 'lang': 'ko', 'file_ext': 'py'},
                         {'text': 'conflict', 'program_lang': 'java', 'lang': 'en', 'file_ext': 'py'}]}
    calls = []
    def acquire(hub, revision, asset, fields, limit, **kwargs):
        calls.append(asset)
        return rows[asset.split('/')[0]], {'asset_path': asset, 'remote_bytes_read': 100, 'remote_asset_bytes': 1000}
    monkeypatch.setattr(batch, 'remote_rows', acquire)
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'inventory_revision': 'b' * 40, 'sources': source_templates()}))
    first = batch.run(catalog, tmp_path / 'first', tmp_path / 'first-evidence', limit=4)
    assert len(calls) == 3 and first['pack_statuses'] == {'executed_candidate': 7, 'blocked': 3}
    assert first['input_rows'] == first['record_routing_input_rows'] == 12
    assert first['record_routing_routed_rows'] == first['converted_input_rows'] == 9
    assert first['record_routing_unresolved_rows'] == 3
    assert len(b2.read_json(tmp_path / 'first-evidence/pack_table.candidates.json')['candidate_packs']) == 7
    python = b2.read_json(tmp_path / 'first/b2-algorithmic-python/acquisition.json')
    assert python['upstream_row_ordinals'] == [0, 2]
    for manifest in (tmp_path / 'first').glob('*/converted/manifest.json'):
        result = batch.verify_parts(manifest.parent, b2.read_json(manifest))
        if manifest.parent.parent.name == 'b2-algorithmic-python':
            assert len({r['doc_id'] for r in result}) == 2 and result[0]['text'] == original
    def forbidden(*args, **kwargs):
        raise AssertionError('verified prefix reuse must not access the network')
    monkeypatch.setattr(batch, 'remote_rows', forbidden)
    second = batch.run(catalog, tmp_path / 'second', tmp_path / 'second-evidence', limit=4,
                       reuse_data=tmp_path / 'first')
    assert second['pack_statuses'] == first['pack_statuses']
    for manifest in (tmp_path / 'first').glob('*/cleaned/manifest.json'):
        assert manifest.read_bytes() == (tmp_path / 'second' / manifest.relative_to(tmp_path / 'first')).read_bytes()
    cached = tmp_path / 'first/source_samples/b2-algorithmic/upstream_rows.jsonl'
    cached.write_text('corrupt')
    failed = batch.run(catalog, tmp_path / 'corrupt', tmp_path / 'corrupt-evidence', limit=4,
                       reuse_data=tmp_path / 'first')
    report = b2.read_json(tmp_path / 'corrupt-evidence/b2-algorithmic.json')
    assert report['blockers'] == ['OPC cached prefix hash mismatch']


def routed_source():
    source = b2.read_json(ROOT / 'pilot_sources.json')['sources'][0]
    source.update(pack_id='b2-routed', upstream_asset_path='algorithmic_corpus/1.jsonl')
    source['text_mapping'] = {'fields': ['text'], 'row_ordinal_field': 'ordinal'}
    return source


def test_routed_ids_stay_stable_when_prefix_or_local_sample_hash_changes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = routed_source()
    seen = []
    for n, ordinals in enumerate(([0, 2], [0, 2, 5])):
        path = tmp_path / f'input-{n}.parquet'
        pq.write_table(pa.table({'text': ['same'] * len(ordinals), 'ordinal': ordinals}), path)
        source['pilot_asset']['sha256'] = b2.sha256(path)
        out = tmp_path / f'out-{n}'
        b2.convert(source, path, b2.sha256(path), out, fmt='parquet', split='train', limit=3,
                   part_rows=3, allow_candidate_sample=True)
        manifest = b2.read_json(out / 'manifest.json')
        records = pq.ParquetFile(out / manifest['shards'][0]['path']).read().to_pylist()
        seen.append([r['doc_id'] for r in records])
        assert b2.read_json(out / 'onboarding_evidence.json')['doc_id_scheme'].endswith('path-row-v2-provisional')
    assert seen[0] == seen[1][:2] and seen[0][0] != seen[0][1]


@pytest.mark.parametrize('ordinals', [[0, 0], [2, 1], [-1, 2], [True, False]])
def test_invalid_source_ordinals_refuse_conversion_without_partial_output(tmp_path, ordinals):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = routed_source()
    path = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'text': ['a', 'b'], 'ordinal': ordinals}), path)
    source['pilot_asset']['sha256'] = b2.sha256(path)
    with pytest.raises(b2.OnboardingError, match='ordinals'):
        b2.convert(source, path, b2.sha256(path), tmp_path / 'out', fmt='parquet', split='train',
                   limit=2, part_rows=1, allow_candidate_sample=True)
    assert not (tmp_path / 'out').exists()


def test_routed_identity_requires_safe_candidate_configuration():
    source = routed_source()
    for change in ({'upstream_asset_path': '../escape'}, {'status': 'accepted'}):
        invalid = copy.deepcopy(source);invalid.update(change)
        with pytest.raises(b2.OnboardingError, match='routed identity'):
            b2.validate_registry({'schema_version': 1, 'sources': [invalid]})
