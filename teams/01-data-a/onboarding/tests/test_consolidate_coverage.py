"""Consolidation must replace obsolete source snapshots without losing blockers."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import consolidate_coverage as coverage
from source_catalog import source_key


def inventory():
    return [{'hub_id': 'owner/' + name, 'dataset': name, 'subset': subset, 'revision': 'a' * 40}
            for name, subset in [('A', 'data'), ('B', 'alpha;beta'), ('C', 'core')]]


def pack(row, ident, *, subset=None, status='blocked', rows=0, language='en'):
    result = {'source_key': source_key(row), 'dataset': row['dataset'], 'hub_id': row['hub_id'],
              'revision': row['revision'], 'pack_id': ident, 'subset': subset or row['subset'],
              'status': status, 'profile': 'preserve-v1', 'production_ready': False,
              'metadata': {'language': language, 'script': 'Latn', 'domain': 'english', 'lane': 'english',
                           'license': 'unstated', 'license_source': 'https://unit.invalid/card'}}
    if status == 'executed_candidate':
        result.update(input_rows=rows, retained_rows=rows, part_hash_schema_id_validation='PASS',
                      cleaning={'actions': {'keep': rows, 'fix': 0, 'drop': 0},
                                'gold_harm_status': 'NOT_TESTABLE', 'retained_alerts': {}, 'second_pass_changes': 0})
    else:
        result['blockers'] = ['needs review']
    return result


def snapshot_sources():
    a, b, c = inventory()
    def source(row, packs, path):
        return {'source_key': source_key(row), 'packs': packs, 'evidence_path': path}
    return [
        [source(a, [pack(a, 'a', status='executed_candidate', rows=4)], 'base'),
         source(b, [pack(b, 'b-obsolete')], 'base'), source(c, [pack(c, 'c-obsolete')], 'base')],
        [source(c, [pack(c, 'c-route', status='executed_candidate', rows=2),
                    pack(c, 'c-unresolved', language=None)], 'routing')],
        [source(b, [pack(b, 'b-alpha', subset='alpha', status='executed_candidate', rows=1),
                    pack(b, 'b-beta', subset='beta', status='executed_candidate', rows=1)], 'records')]]


def test_supersession_uses_latest_snapshot_instead_of_appending_obsolete_packs():
    effective, superseded = coverage.merge_snapshots(inventory(), snapshot_sources())
    sources, packs = coverage.compile_rows(inventory(), effective)
    assert len(sources) == 3 and len(packs) == 5 and len(superseded) == 2
    assert not {'b-obsolete', 'c-obsolete'} & {p['pack_id'] for p in packs}
    assert sum(p['input_rows'] for p in packs) == 8
    assert sum(p['metadata_complete'] for p in packs) == 4
    assert sources[2]['status'] == 'partial_candidate_pilots'
    assert sources[2]['blockers'] == 'needs review'
    assert all(not p['accepted'] and not p['production_ready'] for p in packs)


@pytest.mark.parametrize('failure', ['unknown-source', 'partial', 'missing-subset', 'revision', 'duplicate-id', 'duplicate-source'])
def test_unsafe_or_incomplete_replacements_are_refused(failure):
    snapshots = snapshot_sources()
    if failure == 'unknown-source':
        snapshots[1][0]['source_key'] = 'unknown'
    elif failure == 'partial':
        snapshots[1][0]['packs'][0]['status'] = 'not_run'
    elif failure == 'missing-subset':
        snapshots[2][0]['packs'].pop()
    elif failure == 'revision':
        snapshots[1][0]['packs'][0]['revision'] = 'b' * 40
    elif failure == 'duplicate-id':
        snapshots[2][0]['packs'][0]['pack_id'] = 'a'
    elif failure == 'duplicate-source':
        snapshots[2].append(copy.deepcopy(snapshots[2][0]))
    with pytest.raises(ValueError):
        coverage.merge_snapshots(inventory(), snapshots)


def test_baseline_must_cover_every_inventory_source():
    snapshots = snapshot_sources()
    snapshots[0].pop()
    with pytest.raises(ValueError, match='entire pinned inventory'):
        coverage.merge_snapshots(inventory(), snapshots)


def test_snapshot_counts_are_checked_against_evidence():
    source = snapshot_sources()[0][0]
    document = {'sources': [source]}
    summary = {'source_rows': 1, 'candidate_packs': 1, 'pack_statuses': {'executed_candidate': 1}, 'input_rows': 4}
    assert coverage.normalize_snapshot(document, summary, 'source.json')[0]['source_key'] == source['source_key']
    for key, value in [('input_rows', 5), ('candidate_packs', 2), ('pack_statuses', {'blocked': 1})]:
        bad = dict(summary, **{key: value})
        with pytest.raises(ValueError, match='summary'):
            coverage.normalize_snapshot(document, bad, 'source.json')
    document['sources'][0]['packs'][0]['retained_rows'] = 3
    with pytest.raises(ValueError, match='retained'):
        coverage.normalize_snapshot(document, summary, 'source.json')


def test_actual_committed_evidence_consolidates_without_double_counting():
    files = coverage.generate()
    assert files == coverage.generate()
    summary = json.loads(files['summary.json'])
    assert summary['source_rows'] == 35 and summary['candidate_packs'] == 167
    assert summary['pack_statuses'] == {'blocked': 11, 'executed_candidate': 156}
    assert summary['converted_input_rows'] == 8832 and summary['retained_rows'] == 8811
    assert summary['complete_candidate_metadata_rows'] == 163 and summary['incomplete_metadata_rows'] == 4
    assert summary['source_statuses'] == {'blocked': 6, 'candidate_pilots_executed': 28, 'partial_candidate_pilots': 1}
    assert summary['gold_harm_statuses'] == {'NOT_TESTABLE': 156} and not summary['production_ready']
    manifest = json.loads(files['evidence_inputs.json'])
    assert len(manifest['superseded_sources']) == 9 and len(manifest['inputs']) == 10
    assert len(files['source_coverage.csv'].splitlines()) == 36


def test_check_refuses_stale_report_without_rewriting_it(tmp_path, monkeypatch):
    for name, content in coverage.generate().items():
        (tmp_path / name).write_text(content, encoding='utf-8', newline='')
    monkeypatch.setattr(sys, 'argv', ['consolidate_coverage.py', '--out', str(tmp_path), '--check'])
    coverage.main()
    path = tmp_path / 'source_coverage.csv'
    path.write_text('obsolete source coverage\n')
    with pytest.raises(SystemExit) as error:
        coverage.main()
    assert error.value.code == 2 and path.read_text() == 'obsolete source coverage\n'
