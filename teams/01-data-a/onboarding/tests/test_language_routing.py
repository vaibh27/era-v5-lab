"""Asset conservation, metadata conflicts and real conversion for language-routed packs."""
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
from language_routing import algebraic_language, algebraic_packs, validate_algebraic_records
from source_catalog import build_catalog


@pytest.fixture
def file_list():
    return b2.read_json(ROOT / 'examples/algebraic_stack_files.fixture.json')


@pytest.fixture
def catalog(tmp_path, file_list):
    path = tmp_path / 'discovery'
    path.mkdir()
    stem = 'EleutherAI--proof-pile-2--' + file_list['revision'][:8]
    (path / (stem + '.json')).write_text(json.dumps({
        'id': file_list['hub_id'], 'sha': file_list['revision'], 'gated': False,
        'siblings': [{'rfilename': p} for p in file_list['files']]}))
    (path / (stem + '.md')).write_text('Synthetic card stand-in; file-list fixture is pinned.')
    return build_catalog(path)


def algebraic_source(catalog):
    return next(s for s in catalog['sources'] if s['inventory_subset'] == 'algebraic-stack')


@pytest.mark.parametrize('filename,language', [
    ('agda0000', 'agda'), ('c0000', 'c'), ('cpp0004', 'cpp'), ('fortran0003', 'fortran'),
    ('gap0000', 'gap'), ('haskell0000', 'haskell'), ('idris0000', 'idris'), ('julia0005', 'julia'),
    ('maple0000', 'maple'), ('python0041', 'python'), ('r0000', 'r'), ('tex0002', 'tex'),
    ('github-MATLAB-train-0003', 'matlab'), ('github-coq-train-0002', 'coq'),
    ('github-isabelle-train-0000', 'isabelle'), ('github-lean-train-0000', 'lean'),
    ('isa_proofsteps', 'isabelle'), ('lean_proofsteps', 'lean')])
def test_explicit_asset_language_mapping(filename, language):
    assert algebraic_language('algebraic-stack/train/' + filename + '.jsonl.zst') == (language, None)


@pytest.mark.parametrize('path', ['algebraic-stack/test/python-test.jsonl.zst',
                                  'algebraic-stack/validation/python0000.jsonl.zst',
                                  'algebraic-stack/train/../test/python0000.jsonl.zst',
                                  'algebraic-stack/train/nested/python0000.jsonl.zst'])
def test_heldout_and_unsafe_paths_cannot_be_routed(path):
    with pytest.raises(ValueError, match='exact training-asset'):
        algebraic_language(path)


def test_every_pinned_asset_accounted_for_and_notebooks_unresolved(catalog, file_list):
    source = algebraic_source(catalog)
    route = source['routing']
    assert route['train_asset_count'] == 79
    assert route['routed_asset_count'] == 78 and route['unresolved_asset_count'] == 1
    assert len(route['heldout_assets_excluded']) == 38
    assert route['heldout_asset_counts'] == {'test': 19, 'validation': 19}
    assignments = route['assignments']
    assert len({a['asset_path'] for a in assignments}) == 79
    assert set(a['asset_path'] for a in assignments).isdisjoint(route['heldout_assets_excluded'])
    assert set(a['asset_path'] for a in assignments) | set(route['heldout_assets_excluded']) == set(file_list['files'])
    assert len(source['packs']) == 17
    runnable = [p for p in source['packs'] if not p['blockers']]
    assert len(runnable) == 16
    for pack in runnable:
        assert pack['metadata']['language'] == pack['routing']['language']
        assert pack['metadata']['lane'] == pack['metadata']['domain'] == 'math'
        assert pack['profile'] == 'preserve-v1'
        assert pack['subset'] == 'algebraic-stack'
        assert pack['pack_id'].endswith('-' + pack['metadata']['language'])
    unresolved = next(p for p in source['packs'] if p['metadata']['language'] is None)
    assert unresolved['blockers'] == ['notebook kernel/language unresolved; do not assume Python']
    assert unresolved['asset_paths'] == ['algebraic-stack/train/jupyter-notebook0000.jsonl.zst']
    assert next(p for p in runnable if p['metadata']['language'] == 'lean')['asset_path'].endswith('lean_proofsteps.jsonl.zst')


def test_unknown_and_duplicate_assets_are_never_silently_accepted(catalog):
    source = algebraic_source(catalog)
    base = copy.deepcopy(source['packs'][0])
    base['pack_id'] = 'b2-algebraic'
    files = ['algebraic-stack/train/python0000.jsonl.zst', 'algebraic-stack/train/new-language0000.jsonl.zst']
    packs, report = algebraic_packs(base, files)
    assert report['routed_asset_count'] == report['unresolved_asset_count'] == 1
    assert any('explicit routing review' in b for p in packs for b in p['blockers'])
    with pytest.raises(ValueError, match='duplicate'):
        algebraic_packs(base, files + [files[0]])


def test_metadata_language_claims_checked_without_guessing(catalog):
    pack = next(p for p in algebraic_source(catalog)['packs'] if p['metadata']['language'] == 'cpp')
    result = validate_algebraic_records(pack, [{'meta': json.dumps({'lang': 'C++'})},
                                               {'meta': {'language': 'cpp'}}, {'meta': {}}])
    assert result['routed_rows'] == 3 and result['metadata_label_checked_rows'] == 2
    assert result['path_only_rows'] == 1
    for meta in ({'lang': 'Python'}, {'lang': 'Jupyter Notebook'}, {'lang': None}, 'invalid-json'):
        with pytest.raises(AdapterError):
            validate_algebraic_records(pack, [{'meta': meta}])
    incorrect = copy.deepcopy(pack)
    incorrect['metadata']['language'] = 'python'
    with pytest.raises(AdapterError, match='mismatch'):
        validate_algebraic_records(incorrect, [])
    incorrect = copy.deepcopy(pack)
    incorrect['profile'] = 'math-shared-v1'
    with pytest.raises(AdapterError, match='code-preservation'):
        validate_algebraic_records(incorrect, [])


def test_routed_conversion_preserves_text_ids_and_row_conservation(tmp_path, catalog, monkeypatch):
    source = algebraic_source(catalog)
    source['packs'] = [p for p in source['packs'] if p['metadata']['language'] in ('python', 'lean', None)]
    scoped = dict(catalog, sources=[source])
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(scoped))
    original = '  x² \\alpha ﬁ Ａ a\u200db\u200cc\n\u2028'
    calls = []
    def sample(hub, revision, asset_path, fields, limit, **kwargs):
        calls.append(asset_path)
        language, _ = algebraic_language(asset_path)
        return [{'text': original, 'meta': json.dumps({'lang': language})}, {'text': '  ', 'meta': {}},
                {'text': '  theorem example : True := by trivial\n', 'meta': {}}], {
                    'asset_path': asset_path, 'remote_bytes_read': 100, 'remote_asset_bytes': 1000,
                    'selection': 'prefix; not representative'}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    all_ids = set()
    for run in ('first', 'second'):
        data, evidence = tmp_path / run, tmp_path / (run + '-evidence')
        summary = batch.run(path, data, evidence, limit=3)
        assert summary['pack_statuses'] == {'executed_candidate': 2, 'blocked': 1}
        assert summary['input_rows'] == 6 and summary['fully_executed_source_rows'] == 0
        for pack in source['packs']:
            if pack['blockers']:
                assert not (data / pack['pack_id']).exists()
                continue
            report = b2.read_json(evidence / (pack['pack_id'] + '.json'))
            assert report['acquisition']['language_routing_validation']['routed_rows'] == 3
            assert report['cleaning']['actions'] == {'keep': 2, 'fix': 0, 'drop': 1}
            converted = data / pack['pack_id'] / 'converted'
            original_rows = batch.verify_parts(converted, b2.read_json(converted / 'manifest.json'))
            assert len(original_rows) == 3 and original_rows[1]['text'] == '  '
            output = data / pack['pack_id'] / 'cleaned'
            rows = batch.verify_parts(output, b2.read_json(output / 'manifest.json'))
            assert len(rows) == 2 and rows[0]['text'] == original
            assert rows[1]['doc_id'] == original_rows[2]['doc_id']
            assert all(r['lang_label'] == pack['metadata']['language'] for r in rows)
            if run == 'first':
                assert not all_ids & {r['doc_id'] for r in rows}
                all_ids.update(r['doc_id'] for r in rows)
            else:
                previous = tmp_path / 'first' / pack['pack_id'] / 'cleaned/manifest.json'
                assert previous.read_bytes() == (output / 'manifest.json').read_bytes()
    assert len(all_ids) == 4 and len(calls) == 4


def test_blank_staging_is_explicit_candidate_only_and_never_allows_null():
    from adapters import render_record
    mapping = {'fields': ['text'], 'allow_blank': True}
    assert render_record({'text': '  '}, mapping) == '  '
    assert b2.extract_text({'text': ''}, mapping) == ''
    for renderer in (render_record, b2.extract_text):
        with pytest.raises(ValueError):
            renderer({'text': None}, mapping)
        with pytest.raises(ValueError):
            renderer({'text': ''}, {'fields': ['text']})
    source = b2.read_json(ROOT / 'pilot_sources.json')['sources'][0]
    source['text_mapping'] = mapping
    assert b2.validate_registry({'schema_version': 1, 'sources': [source]})
    source['status'] = 'accepted'
    with pytest.raises(b2.OnboardingError, match='single-field candidate'):
        b2.validate_registry({'schema_version': 1, 'sources': [source]})
    source['status'] = 'candidate'
    source['text_mapping']['allow_blank'] = 'yes'
    with pytest.raises(b2.OnboardingError, match='boolean'):
        b2.validate_registry({'schema_version': 1, 'sources': [source]})


def test_conflicting_sample_blocks_entire_pack_before_output(tmp_path, catalog, monkeypatch):
    source = algebraic_source(catalog)
    source['packs'] = [p for p in source['packs'] if p['metadata']['language'] == 'python']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(dict(catalog, sources=[source])))
    monkeypatch.setattr(batch, 'remote_rows', lambda *a, **k: ([{'text': 'source text', 'meta': {'lang': 'C++'}}], {}))
    summary = batch.run(path, tmp_path / 'data', tmp_path / 'evidence', limit=1)
    assert summary['pack_statuses'] == {'blocked': 1}
    assert not (tmp_path / 'data' / source['packs'][0]['pack_id']).exists()


def test_heldout_catalog_edit_is_refused_before_network_read(tmp_path, catalog, monkeypatch):
    source = algebraic_source(catalog)
    pack = next(p for p in source['packs'] if p['metadata']['language'] == 'python')
    pack['asset_path'] = 'algebraic-stack/test/python-test.jsonl.zst'
    source['packs'] = [pack]
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(dict(catalog, sources=[source])))
    def forbidden(*args, **kwargs):
        raise AssertionError('held-out assets must not be fetched')
    monkeypatch.setattr(batch, 'remote_rows', forbidden)
    summary = batch.run(path, tmp_path / 'data', tmp_path / 'evidence')
    assert summary['pack_statuses'] == {'blocked': 1}
    report = b2.read_json(tmp_path / 'evidence' / (pack['pack_id'] + '.json'))
    assert report['blockers'] == ['unsafe or held-out AlgebraicStack asset; training path required']
