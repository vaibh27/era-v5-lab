"""Regression cases from the full-PR review at 57b09123."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import batch_onboarding as batch
import cleaning_decisions as decisions
import inventory_intake as intake
import onboarding as b2
import output_safety
import production_dispatch_bundle as dispatch
from source_catalog import assets_for, build_catalog


@pytest.mark.parametrize('identity', [
    ' nvidia/OpenMathReasoning', 'nvidia/OpenMathReasoning/',
    'datasets/nvidia/OpenMathReasoning', 'https://huggingface.co/datasets/nvidia/OpenMathReasoning/',
    'NVIDIA/OPENMATHREASONING'])
def test_held_identity_aliases_block_before_conversion(identity, tmp_path):
    source = {'hub_id': None, 'source_id': identity, 'pretraining_use': 'eligible'}
    assert 'held' in intake.pretraining_blocker(source)
    with pytest.raises(b2.OnboardingError, match='held'):
        b2.convert(source, tmp_path / 'absent', 'a' * 64, tmp_path / 'output',
                   fmt='parquet', split='train', limit=1, part_rows=1)
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('source', [
    {'hub_id': 'unknown/new'}, {'hub_id': None},
    {'hub_id': 'https://other.invalid/datasets/HuggingFaceTB/finemath'},
    {'hub_id': 'HuggingFaceTB/finemath', 'source_id': 'unknown/new'},
    {'hub_id': 'HuggingFaceTB/finemath', 'source_id': 'nvidia/OpenMathReasoning'},
    {'hub_id': 'unknown/new', 'status': 'fixture'}])
def test_unknown_and_conflicting_identities_fail_closed(source):
    assert intake.pretraining_blocker(source, allow_fixture=True)


def test_eligible_alias_and_explicit_local_fixture():
    assert intake.pretraining_blocker({'hub_id': 'https://huggingface.co/datasets/HuggingFaceTB/finemath/'}) is None
    fixture = {'source_id': 'local:b2-synthetic-fixture', 'status': 'fixture'}
    assert intake.pretraining_blocker(fixture)
    assert intake.pretraining_blocker(fixture, allow_fixture=True) is None


@pytest.mark.parametrize('path', ['val/a.parquet', 'valid/a.parquet', 'eval/a.parquet',
                                 'data/val-000.parquet', 'data/valid_00.parquet',
                                 'data/eval.parquet', 'test/a.parquet', 'validation/a.parquet'])
def test_heldout_aliases_are_not_training_assets(path):
    assert assets_for([path, 'train/a.parquet', 'train/value.parquet'], '') == [
        'train/a.parquet', 'train/value.parquet']


def test_stratified_holdout_refused_before_reads(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    import stratified_sampling as sampling
    catalog = unit_catalog()
    pack = catalog['sources'][0]['packs'][0]
    pack['asset_paths'] = ['train/a.parquet', 'valid/b.parquet']
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(catalog))
    def forbid(*args, **kwargs):
        raise AssertionError('held-out source attempted remote read')
    monkeypatch.setattr(sampling, 'RangeFile', forbid)
    with pytest.raises(ValueError, match='reviewed train assets'):
        sampling.run(path, pack['pack_id'], tmp_path / 'raw', tmp_path / 'evidence', seed=974)


def test_accepted_sources_require_generator_review():
    source = b2.read_json(ROOT / 'pilot_sources.json')['sources'][0]
    source['status'] = 'accepted'
    with pytest.raises(b2.OnboardingError, match='generator/licence review'):
        b2.validate_registry({'schema_version': 1, 'sources': [source]})
    source['generator_review'] = {'status': 'approved', 'generator': 'none (human text)',
        'license': 'not applicable', 'license_source': 'reviewed source provenance',
        'approval_reference': 'https://example.net/source-review'}
    assert b2.validate_registry({'schema_version': 1, 'sources': [source]})
    for key in source['generator_review']:
        invalid = copy.deepcopy(source)
        invalid['generator_review'].pop(key)
        with pytest.raises(b2.OnboardingError, match='generator/licence review'):
            b2.validate_registry({'schema_version': 1, 'sources': [invalid]})


def test_candidate_pack_ids_refused_by_production_table_and_new_exports(tmp_path):
    sys.path.insert(0, str(ROOT.parent / 'shards'))
    import pack_table
    before = b2.sha256(pack_table.TABLE)
    production = pack_table.load()
    for decision in decisions.decisions():
        with pytest.raises(pack_table.PackTableError):
            pack_table.row(decision['pack_id'], production)
    batch.prepare(tmp_path / 'discovery', tmp_path / 'prepared')
    exported = tmp_path / 'prepared/pack_table.candidates.json'
    assert 'packs' not in b2.read_json(exported)
    with pytest.raises(KeyError):
        pack_table.load(exported)
    assert b2.sha256(pack_table.TABLE) == before


def test_output_writers_refuse_production_table_alias(tmp_path, monkeypatch):
    table = tmp_path / 'pack_table.json'
    table.write_text('original')
    alias = tmp_path / 'alias.json'
    alias.symlink_to(table)
    monkeypatch.setattr(output_safety, 'PRODUCTION_TABLE', table)
    for writer in (b2.write_json, batch.save_json):
        for path in (table, alias):
            with pytest.raises(ValueError, match='production pack table'):
                writer(path, {})
    assert table.read_text() == 'original'


def test_raw_outputs_ignored_without_root_ignore(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    raw = tmp_path / 'raw'
    output_safety.protect_raw_directory(raw)
    (raw / 'upstream_rows.jsonl').write_text('{}\n')
    result = subprocess.run(['git', '-C', str(tmp_path), 'check-ignore', 'raw/upstream_rows.jsonl'],
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == 'raw/upstream_rows.jsonl'
    with pytest.raises(ValueError, match='published results'):
        output_safety.protect_raw_directory(ROOT / 'results/must-not-exist')
    assert not (ROOT / 'results/must-not-exist').exists()


def test_batch_conversion_preserves_and_verifies_attribution(tmp_path, monkeypatch):
    from test_batch_onboarding import unit_catalog
    records = [{'text': '  cafe\u0301', 'repo_name': 'example/repo', 'path': 'src/a.py',
                'license': 'MIT', 'url': 'https://example.net/a', 'source': 'fixture'}]
    def sample(*args, **kwargs):
        return records, {'asset_path': 'data/train.parquet', 'remote_bytes_read': 1,
                         'remote_asset_bytes': 1, 'selection': 'synthetic'}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    source = unit_catalog()['sources'][0]
    output = tmp_path / 'raw'
    batch.execute_pack(source, source['packs'][0], output,
        dispatch.load_cleaner(dispatch.CLEAN), 1, 1024, None)
    converted = output / 'converted'
    manifest = b2.read_json(converted / 'manifest.json')
    docs = batch.verify_parts(converted, manifest)
    sidecar = converted / manifest['document_provenance']['path']
    metadata = json.loads(sidecar.read_text())
    assert docs[0]['text'] == '  café'
    assert metadata['doc_id'] == docs[0]['doc_id']
    assert metadata['metadata'] == {k: v for k, v in records[0].items() if k != 'text'}
    # Adding attribution must not change text-sample identity or document IDs.
    source_config = b2.read_json(converted / 'onboarding_evidence.json')['source']
    without = tmp_path / 'without-attribution'
    b2.convert(source_config, output / 'sample.parquet', b2.sha256(output / 'sample.parquet'), without,
               fmt='parquet', split='train', limit=1, part_rows=1,
               pipeline_schema=True, allow_candidate_sample=True)
    assert batch.verify_parts(without, b2.read_json(without / 'manifest.json')) == docs
    sidecar.write_text('{}\n')
    with pytest.raises(ValueError, match='provenance hash'):
        batch.verify_parts(converted, manifest)


def test_actual_id_probe_exposes_internal_f1_routes():
    rows = {r['pack_id']: r for r in decisions.decisions()}
    cleaner = dispatch.load_cleaner(dispatch.CLEAN)
    for pack in ('b2-finemath-3plus', 'b2-pes2o', 'b2-commitpack-full'):
        probe = dispatch.actual_id_f1_probe(rows[pack], cleaner)
        assert probe['status'] == 'MISMATCH' and probe['differences'] > 0
    code = next(r for r in rows.values() if r['privacy_reference']
                and r['privacy_reference']['reference_pack'] == 'code-python')
    assert dispatch.actual_id_f1_probe(code, cleaner)['status'] == 'MATCH'


def test_translated_qa_and_missing_revision_remain_unresolved(tmp_path):
    row = next(r for r in decisions.decisions() if 'translated-diverse-qa' in r['pack_id'])
    assert row['historical_metadata']['language'] == 'en'
    assert row['language'] is row['script'] is None
    assert not row['metadata_complete'] and not row['proposed_rule_ids']
    missing = [r for r in decisions.decisions() if r['source_revision_status'] == 'missing_intake_revision']
    assert len(missing) == 3
    assert all('missing_intake_revision' in r['admission_blockers'] for r in missing)
    pack = next(p for s in build_catalog(tmp_path)['sources'] for p in s['packs']
                if s['hub_id'] == 'nvidia/Nemotron-CC-v2' and 'translated' in p['subset'].casefold())
    assert pack['metadata']['language'] is None and pack['metadata']['script'] is None


def test_new_catalog_retains_current_and_historical_licence_claims(tmp_path):
    sources = build_catalog(tmp_path)['sources']
    code = next(s for s in sources if s['hub_id'] == 'nvidia/Nemotron-Pretraining-Code-v1')
    assert 'NVIDIA Open Data' in code['packs'][0]['metadata']['license']
    assert code['inventory_licence'] != code['current_licence_claim']
    assert 'new_sources_preliminary.csv' in code['packs'][0]['metadata']['license_source']
    assert not code['accepted']
