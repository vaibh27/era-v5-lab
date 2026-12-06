"""Selected Parquet groups, absolute row identities and scoped math configuration."""
from copy import deepcopy
import io
import json
from pathlib import Path
import sys

import pytest
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import adapters
import authorized_sources as authorized
import batch_onboarding as batch
from cleaning_trial import load_cleaner
from source_profiles import Profile
from test_batch_onboarding import fake_response, unit_catalog


def test_reasoning_profile_preserves_arithmetic_and_retains_shared_privacy():
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    scopes = dict(cleaner.SCOPE)
    baseline = Profile('math-shared-v1', cleaner)
    candidate = Profile('nemotron-sft-math-v4-v1', cleaner)
    assert candidate.rule_ids == [rid for rid in baseline.rule_ids if rid != 'DA-C8-002']
    text = ('The following arithmetic evaluates the expression step by step. ' * 8
            + '\n' + ' + '.join(str(i) for i in range(1, 14)) + '\n'
            + 'The sum gives the final result after substitution. ' * 8)
    doc = {'doc_id': 'synthetic', 'pack_id': 'b2-nemotron-sft-math-v4', 'lang_label': 'en', 'text': text}
    assert baseline.clean(doc)[0] == 'drop'
    assert candidate.clean(doc) == ('keep', text)
    assert candidate.clean(doc) == ('keep', text)
    assert candidate.clean(dict(doc, text=' \t\n'))[0] == 'drop'
    contact = 'Contact: ' + '@'.join(('jane.doe', 'gmail.com'))
    action, output = candidate.clean(dict(doc, text=text + '\n' + contact))
    assert action == 'fix' and '<EMAIL>' in output
    assert candidate.clean(dict(doc, text=output)) == ('keep', output)
    with pytest.raises(ValueError, match='exact candidate pack'):
        candidate.clean(dict(doc, pack_id='math-finemath'))
    assert cleaner.SCOPE == scopes
    assert Profile('math-shared-v1', cleaner).rule_ids == baseline.rule_ids
    assert baseline.clean(doc)[0] == 'drop'


@pytest.mark.parametrize('change', ['hub', 'revision', 'pack', 'mapping'])
def test_reasoning_profile_rejects_other_sources_before_acquisition(tmp_path, monkeypatch, change):
    source = unit_catalog()['sources'][0]
    source.update(hub_id='nvidia/Nemotron-SFT-Math-v4',
                  revision='84d42ad0cb960f07f951b9baa9ed2b46a5a18c66')
    pack = source['packs'][0]
    pack.update(pack_id='b2-nemotron-sft-math-v4', profile='nemotron-sft-math-v4-v1',
                text_mapping={'adapter': 'messages', 'fields': ['problem', 'messages']})
    if change == 'hub': source['hub_id'] = 'unit/math'
    if change == 'revision': source['revision'] = 'a' * 40
    if change == 'pack': pack['pack_id'] = 'b2-other-math'
    if change == 'mapping': pack['text_mapping'] = {'fields': ['text']}
    def no_network(*args, **kwargs):
        raise AssertionError('invalid reasoning profile must fail before network reads')
    monkeypatch.setattr(batch, 'remote_rows', no_network)
    with pytest.raises(adapters.AdapterError, match='pinned source|not eligible'):
        batch.execute_pack(source, pack, tmp_path / 'out', None, 1, 1024, None)


def parquet_bytes():
    sink = io.BytesIO()
    pq.write_table(pa.table({'text': pa.array(['earlier 0', 'earlier 1', 'selected 2', 'selected 3'],
                                             type=pa.large_string()),
                            'id': ['0', '1', '2', '3']}), sink, row_group_size=2)
    return sink.getvalue()


def test_selected_group_reads_correct_rows_and_records_absolute_offset(monkeypatch):
    payload = parquet_bytes()
    monkeypatch.setattr(adapters, 'urlopen', lambda request, timeout: fake_response(payload, request))
    rows, report = adapters.remote_rows('unit/math', 'a' * 40, 'train.parquet', ['text'],
                                       1, row_group=1, budget=128 * 1024)
    assert rows == [{'id': '2', 'text': 'selected 2'}]
    assert report['row_group'] == 1 and report['upstream_row_offset'] == 2
    assert report['selection'] == 'prefix of selected row group; not representative'
    assert report['remote_bytes_read'] <= 128 * 1024
    with pytest.raises(adapters.AdapterError, match='absent'):
        adapters.remote_rows('unit/math', 'a' * 40, 'train.parquet', ['text'], 1, row_group=2)


@pytest.mark.parametrize('group,path', [(-1, 'train.parquet'), (True, 'train.parquet'),
                                       ('1', 'train.parquet'), (0, 'train.jsonl')])
def test_bad_row_group_selection_is_rejected_before_network(monkeypatch, group, path):
    def no_network(*args, **kwargs):
        raise AssertionError('invalid selection must not access network')
    monkeypatch.setattr(adapters, 'urlopen', no_network)
    with pytest.raises(adapters.AdapterError, match='row-group selection'):
        adapters.remote_rows('unit/math', 'a' * 40, path, ['text'], 1, row_group=group)


def nemotron_source():
    source = unit_catalog()['sources'][0]
    source.update(hub_id=authorized.NEMOTRON_HUB, revision=authorized.NEMOTRON_REVISION,
                  authenticated_read=True, generator='unconfirmed inventory generator')
    pack = source['packs'][0]
    pack.update(subset='3', profile='math-shared-v1', row_group=1,
                asset_path='3/part_000056.parquet', blockers=[authorized.GATE, 'unrelated review'])
    return source


def test_nemotron_large_text_and_licence_mapping_preserves_independent_blockers():
    source = nemotron_source()
    pack = source['packs'][0]
    configured = authorized.configure_pack(source, pack, {'text': 'large_string'})
    assert configured['text_mapping'] == {'adapter': 'text', 'fields': ['text'], 'allow_blank': True}
    assert configured['blockers'] == ['unrelated review']
    assert 'NVIDIA Data Agreement for Model Training' in configured['metadata']['license']
    assert 'Phi-4' in configured['metadata']['license']
    assert configured['metadata']['license_source'].endswith(authorized.NEMOTRON_REVISION + '/LICENSE.md')
    assert authorized.GATE in pack['blockers']


@pytest.mark.parametrize('change', ['revision', 'subset', 'profile', 'field', 'asset', 'row_group'])
def test_nemotron_configuration_refuses_unreviewed_variants(change):
    source = nemotron_source()
    fields = {'text': 'large_string'}
    if change == 'revision':
        source['revision'] = 'b' * 40
    elif change == 'subset':
        source['packs'][0]['subset'] = '4plus_MIND'
    elif change == 'profile':
        source['packs'][0]['profile'] = 'preserve-v1'
    elif change == 'field':
        fields = {'text': 'list<large_string>'}
    elif change == 'asset':
        source['packs'][0]['asset_path'] = '3/test_000056.parquet'
    else:
        source['packs'][0]['row_group'] = 0
    with pytest.raises(adapters.AdapterError, match='reviewed Nemotron'):
        authorized.configure_pack(source, source['packs'][0], fields)


def test_selected_group_ids_use_absolute_ordinals_and_survive_prefix_size_changes(tmp_path, monkeypatch):
    catalog = unit_catalog()
    source = nemotron_source()
    source['packs'][0] = authorized.configure_pack(source, source['packs'][0], {'text': 'large_string'})
    source['packs'][0]['blockers'] = []
    catalog['sources'] = [source]
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    def sample(*args, **kwargs):
        assert kwargs['authenticated'] and kwargs['row_group'] == 1
        return [{'text': 'A mathematical example with x = 2.'}, {'text': ' '}][:args[4]], {
            'row_group': 1, 'upstream_row_offset': 2, 'remote_bytes_read': 100,
            'remote_asset_bytes': 1000, 'asset_path': args[2],
            'selection': 'prefix of selected row group; not representative'}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    for limit in (1, 2):
        result = batch.run(path, tmp_path / f'raw-{limit}', tmp_path / f'evidence-{limit}', limit=limit)
        assert result['pack_statuses'] == {'executed_candidate': 1}
        records = [json.loads(line) for line in (tmp_path / f'raw-{limit}/b2-unit/upstream_rows.jsonl').read_text().splitlines()]
        assert [r['upstream_row_ordinal'] for r in records] == list(range(2, 2 + limit))
    def docs(limit):
        return pq.read_table(tmp_path / f'raw-{limit}/b2-unit/converted/train/b2-unit/part-000000.parquet').to_pylist()
    assert docs(1)[0]['doc_id'] == docs(2)[0]['doc_id']
    def no_network(*args, **kwargs):
        raise AssertionError('cached sample should not access network')
    monkeypatch.setattr(batch, 'remote_rows', no_network)
    replay = batch.run(path, tmp_path / 'replay', tmp_path / 'replay-evidence', limit=2,
                       reuse_data=tmp_path / 'raw-2')
    assert replay['pack_statuses'] == {'executed_candidate': 1}
    wrong = deepcopy(catalog)
    wrong['sources'][0]['packs'][0]['row_group'] = 0
    path.write_text(json.dumps(wrong))
    refused = batch.run(path, tmp_path / 'wrong', tmp_path / 'wrong-evidence', limit=2,
                        reuse_data=tmp_path / 'raw-2')
    assert refused['pack_statuses'] == {'blocked': 1}


def test_large_transfer_caps_are_explicit_and_bounded(tmp_path):
    with pytest.raises(ValueError, match='outside supported bounds'):
        batch.run(tmp_path / 'absent.json', tmp_path / 'raw', tmp_path / 'evidence', asset_mib=257)


def test_nemotron_preparation_checks_only_selected_group_and_rejects_wrong_cached_group(tmp_path, monkeypatch):
    import huggingface_hub
    catalog = unit_catalog()
    catalog['sources'].append(nemotron_source())
    calls, reads = [], []
    class Api:
        def __init__(self, token):
            assert token == 'synthetic-test-token'
        def auth_check(self, *, repo_id, repo_type):
            calls.append(repo_id)
            assert repo_id == authorized.NEMOTRON_HUB and repo_type == 'dataset'
    def reader(url, **kwargs):
        assert '/3/part_000056.parquet' in url and kwargs['token'] == 'synthetic-test-token'
        reads.append(url)
        stream = io.BytesIO(parquet_bytes())
        stream.transferred = stream.size = len(stream.getbuffer())
        return stream
    monkeypatch.setattr(huggingface_hub, 'HfApi', Api)
    monkeypatch.setattr(authorized, 'hub_token', lambda: 'synthetic-test-token')
    monkeypatch.setattr(authorized, 'build_catalog', lambda _: deepcopy(catalog))
    monkeypatch.setattr(authorized, 'RangeFile', reader)
    output = tmp_path / 'prepared'
    result = authorized.prepare_authorized(tmp_path, output, source_group='nemotron-math')
    assert result['source_rows'] == 1 and calls == [authorized.NEMOTRON_HUB]
    saved = json.loads((output / 'source_catalog.json').read_text())
    assert 'Phi-4' in saved['sources'][0]['generator']
    assert saved['sources'][0]['inventory_generator'] == 'unconfirmed inventory generator'
    assert saved['sources'][0]['packs'][0]['row_group'] == 1
    schema = json.loads((output / 'observed_schema.json').read_text())
    assert schema['assets'][0]['upstream_row_offset'] == 2
    schema['assets'][0]['row_group'] = 0
    cache = tmp_path / 'cache.json'
    cache.write_text(json.dumps(schema))
    authorized.prepare_authorized(tmp_path, tmp_path / 'reprepared', source_group='nemotron-math', schema_cache=cache)
    assert len(reads) == 2 and calls == [authorized.NEMOTRON_HUB] * 2
