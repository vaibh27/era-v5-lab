"""Authentication boundaries and verified prepared-content contracts."""
import json
import io
from pathlib import Path
import sys
from urllib.request import Request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapters
import authorized_sources as authorized
import batch_onboarding as batch
from test_batch_onboarding import fake_response, unit_catalog


@pytest.mark.parametrize('target,retained', [
    ('https://huggingface.co/next', True),
    ('https://cdn.example/asset?signature=local', False),
    ('https://huggingface.co.evil.example/asset', False),
    ('https://huggingface.co:444/asset', False)])
def test_redirects_keep_auth_only_on_same_https_origin(target, retained):
    request = Request('https://huggingface.co/asset', headers={
        'Authorization': 'Bearer synthetic-test-secret', 'Range': 'bytes=0-1'})
    result = adapters.HubRedirectHandler().redirect_request(request, None, 302, 'Found', {}, target)
    assert bool(result.get_header('Authorization')) == retained
    assert result.get_header('Range') == 'bytes=0-1'


def test_auth_redirect_rejects_http_downgrade():
    with pytest.raises(adapters.AdapterError, match='non-HTTPS'):
        adapters.HubRedirectHandler().redirect_request(
            Request('https://huggingface.co/asset'), None, 302, 'Found', {}, 'http://cdn.example/a')


@pytest.mark.parametrize('url', ['http://huggingface.co/a', 'https://evil.example/a'])
def test_tokens_cannot_be_sent_to_arbitrary_initial_urls(url):
    with pytest.raises(adapters.AdapterError, match='HTTPS Hub origin'):
        adapters.RangeFile(url, token='synthetic-test-secret')


def test_authenticated_ranges_and_missing_login(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            assert request.get_header('Authorization') == 'Bearer synthetic-test-secret'
            return fake_response(b'{"content":"hello"}\n', request)
    monkeypatch.setattr(adapters, 'build_opener', lambda *args: Opener())
    monkeypatch.setattr(adapters, 'hub_token', lambda: 'synthetic-test-secret')
    rows, report = adapters.remote_rows('owner/data', 'a' * 40, 'train.jsonl', ['content'],
                                        1, budget=1024, authenticated=True)
    assert rows == [{'content': 'hello'}]
    assert 'synthetic-test-secret' not in json.dumps(report)
    import huggingface_hub
    monkeypatch.undo()
    monkeypatch.setattr(huggingface_hub, 'get_token', lambda: None)
    with pytest.raises(adapters.AdapterError, match='saved login'):
        adapters.hub_token()


def candidate(hub):
    source = unit_catalog()['sources'][0]
    source['hub_id'] = hub
    pack = source['packs'][0]
    pack['blockers'] = [authorized.GATE, authorized.STRUCTURED, 'actual licence terms require verification']
    return source, pack


def test_prepared_content_mapping_keeps_other_blockers_and_does_not_mutate_input():
    source, pack = candidate('bigcode/starcoderdata')
    result = authorized.configure_pack(source, pack, {'content': 'string'})
    assert result['text_mapping'] == {'adapter': 'text', 'fields': ['content']}
    assert result['blockers'] == ['actual licence terms require verification']
    assert authorized.GATE in pack['blockers']
    content = '<issue_start><issue_comment>username_0:  x\n  y\n'
    assert adapters.render_record({'content': content}, result['text_mapping']) == content


@pytest.mark.parametrize('hub,fields', [
    ('unreviewed/data', {'content': 'string'}),
    ('bigcode/starcoderdata', {'content': 'list<string>'}),
    ('bigcode/starcoderdata', {'events': 'string'})])
def test_unreviewed_sources_and_nontext_schemas_are_refused(hub, fields):
    source, pack = candidate(hub)
    with pytest.raises(adapters.AdapterError, match='string content'):
        authorized.configure_pack(source, pack, fields)


def test_stack_issue_terms_are_proposed_and_raw_events_are_not_mapped():
    source, pack = candidate('bigcode/the-stack-github-issues')
    result = authorized.configure_pack(source, pack, {'content': 'string', 'events': 'list<struct>'})
    assert result['blockers'] == []
    assert result['metadata']['language'] == 'en'
    assert 'original repository' in result['metadata']['license']
    assert 'proposed' in result['metadata_status']
    assert result['text_mapping']['fields'] == ['content']


def test_authenticated_batch_passes_credentials_policy_not_token(tmp_path, monkeypatch):
    catalog = unit_catalog()
    catalog['sources'][0]['authenticated_read'] = True
    def sample(*args, **kwargs):
        assert kwargs['authenticated'] is True
        assert 'token' not in kwargs
        return [{'text': 'example'}], {'remote_bytes_read': 20, 'remote_asset_bytes': 20}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    result = batch.run(path, tmp_path / 'raw', tmp_path / 'evidence', limit=1)
    assert result['pack_statuses'] == {'executed_candidate': 1}
    snapshot = json.loads((tmp_path / 'evidence/source_evidence.json').read_text())
    assert snapshot['sample_only'] and not snapshot['production_ready']
    assert snapshot['sources'][0]['packs'][0]['part_hash_schema_id_validation'] == 'PASS'


def test_authorized_preparation_checks_both_repositories_and_actual_schema(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import huggingface_hub
    catalog = unit_catalog()
    catalog['sources'] = []
    for index, hub in enumerate(sorted(authorized.HUBS)):
        source, pack = candidate(hub)
        source['source_key'] = str(index)
        source['dataset'] = hub
        pack['pack_id'] = f'b2-unit-{index}'
        pack['blockers'] = [authorized.GATE, authorized.STRUCTURED]
        catalog['sources'].append(source)
    sink = io.BytesIO()
    pq.write_table(pa.table({'content': ['synthetic example']}), sink)
    payload = sink.getvalue()
    checked = []
    reads = []
    class Api:
        def __init__(self, token):
            assert token == 'synthetic-test-secret'
        def auth_check(self, *, repo_id, repo_type):
            assert repo_type == 'dataset'
            checked.append(repo_id)
    def reader(*args, **kwargs):
        reads.append(args[0])
        assert kwargs['token'] == 'synthetic-test-secret'
        stream = io.BytesIO(payload)
        stream.transferred = stream.size = len(payload)
        return stream
    monkeypatch.setattr(huggingface_hub, 'HfApi', Api)
    monkeypatch.setattr(authorized, 'hub_token', lambda: 'synthetic-test-secret')
    monkeypatch.setattr(authorized, 'build_catalog', lambda _: catalog)
    monkeypatch.setattr(authorized, 'RangeFile', reader)
    out = tmp_path / 'prepared'
    authorized.prepare_authorized(tmp_path, out)
    assert checked == sorted(authorized.HUBS)
    saved = json.loads((out / 'source_catalog.json').read_text())
    assert all(s['authenticated_read'] for s in saved['sources'])
    assert all(not p['blockers'] for s in saved['sources'] for p in s['packs'])
    assert 'synthetic-test-secret' not in ''.join(p.read_text() for p in out.iterdir())
    schemas = json.loads((out / 'observed_schema.json').read_text())
    assert not schemas['terms_accepted_by_tool']
    assert all(a['fields']['content'] == 'string' for a in schemas['assets'])
    # A cached schema for another immutable revision cannot authorize this asset.
    schemas['assets'][0]['revision'] = 'b' * 40
    cache = tmp_path / 'schemas.json'
    cache.write_text(json.dumps(schemas))
    authorized.prepare_authorized(tmp_path, tmp_path / 'cached', schema_cache=cache)
    assert len(reads) == 3  # two initial reads, then one identity mismatch refetched
    assert checked == sorted(authorized.HUBS) * 2
    cached = json.loads((tmp_path / 'cached/observed_schema.json').read_text())
    assert sum(a.get('cache_reused', False) for a in cached['assets']) == 1


def test_preparation_cli_suppresses_authentication_error_details(tmp_path, monkeypatch, capsys):
    def denied(*args, **kwargs):
        raise RuntimeError('synthetic-test-secret')
    monkeypatch.setattr(authorized, 'prepare_authorized', denied)
    monkeypatch.setattr(sys, 'argv', ['authorized_sources.py', '--discovery', str(tmp_path),
                                     '--out', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as error:
        authorized.main()
    assert error.value.code == 2
    output = capsys.readouterr().err
    assert 'RuntimeError' in output and 'synthetic-test-secret' not in output


def notebook_source():
    from record_routing import NOTEBOOK_SUBSET
    source, pack = candidate('bigcode/starcoderdata')
    pack.update(subset=NOTEBOOK_SUBSET, asset_path=NOTEBOOK_SUBSET + '/train-00000-of-00008.parquet',
                blockers=[authorized.GATE, authorized.STRUCTURED])
    source['packs'] = [authorized.configure_pack(source, pack, {'content': 'string', 'lang': 'string'})]
    source['authenticated_read'] = True
    return source


def test_notebook_routing_conserves_rows_and_rejects_unknown_kernel_and_conflicts():
    from record_routing import partition_records, validate_group, validate_template
    source = notebook_source()
    template = source['packs'][0]
    assert template['metadata']['language'] is None
    validate_template(source, template)
    rows = [{'content': 'same', 'lang': 'python', 'ext': 'py'},
            {'content': 'same', 'lang': 'R', 'ext': 'r'},
            {'content': 'same', 'lang': 'Jupyter Notebook', 'ext': 'ipynb'},
            {'content': 'same', 'lang': 'python', 'ext': 'jl'}]
    groups, report = partition_records(template, rows)
    assert report['routed_rows'] == 2 and report['unresolved_rows'] == 2
    assert report['row_conservation'] == 'PASS'
    assert {p['metadata']['language'] for p, _ in groups} == {'python', 'r'}
    for pack, records in groups:
        validate_group(pack, [r for _, r in records])
    template['asset_path'] = template['asset_path'].replace('/train-', '/test-')
    with pytest.raises(adapters.AdapterError, match='exact declared training'):
        validate_template(source, template)


def test_notebook_routing_roundtrip_and_cache_replay(tmp_path, monkeypatch):
    catalog = unit_catalog()
    catalog['sources'] = [notebook_source()]
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    rows = [{'content': '  x\n y', 'lang': 'python', 'ext': 'py'},
            {'content': 'example', 'lang': 'julia', 'ext': 'jl'},
            {'content': 'other', 'lang': 'python', 'ext': 'py'}]
    def sample(*args, **kwargs):
        assert kwargs['authenticated'] is True
        return rows, {'remote_bytes_read': 20, 'remote_asset_bytes': 200}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    first = batch.run(path, tmp_path / 'first', tmp_path / 'first-evidence', limit=3)
    assert first['input_rows'] == 3 and first['pack_statuses'] == {'executed_candidate': 2}
    def no_network(*args, **kwargs):
        raise AssertionError('cache replay must not use network')
    monkeypatch.setattr(batch, 'remote_rows', no_network)
    second = batch.run(path, tmp_path / 'second', tmp_path / 'second-evidence', limit=3,
                       reuse_data=tmp_path / 'first')
    assert second['remote_byte_reservations'] == 0
    first_packs = json.loads((tmp_path / 'first-evidence/source_evidence.json').read_text())['sources'][0]['packs']
    second_packs = json.loads((tmp_path / 'second-evidence/source_evidence.json').read_text())['sources'][0]['packs']
    for a, b in zip(first_packs, second_packs):
        assert a['converted_manifest_sha256'] == b['converted_manifest_sha256']
        assert a['cleaned_manifest_sha256'] == b['cleaned_manifest_sha256']
    batch.run(path, tmp_path / 'third', tmp_path / 'third-evidence', limit=3,
              reuse_data=tmp_path / 'second')
    route = json.loads((tmp_path / 'third-evidence/record_routing.json').read_text())['templates'][0]
    assert route['acquisition']['original_remote_bytes_read'] == 20
    assert route['acquisition']['remote_bytes_read'] == 0
