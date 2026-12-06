"""Consolidation must preserve measured records and all regeneration inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evidence_files import asset_report, pack_reports
import consolidate_coverage
import inventory_handoff
import onboarding as b2


def original_report_hash(row):
    return hashlib.sha256((json.dumps(row, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode()).hexdigest()


def test_privacy_collection_preserves_all_original_report_hashes_and_counts():
    folder = ROOT / 'results/privacy-v2-final'
    rows = pack_reports(folder)
    removed = b2.read_json(ROOT / 'results/cleanup_manifest.json')['removed']
    summary = b2.read_json(folder / 'summary.json')
    assert len(rows) == summary['packs'] == 138
    counts = Counter()
    for row in rows:
        old = removed[f"privacy-v2-final/{row['pack_id']}.json"]
        assert original_report_hash(row) == old['sha256']
        counts.update(row['cleaning']['actions'])
    assert dict(counts) == summary['actions']
    assert sum(r['input_rows'] for r in rows) == summary['input_rows'] == 7680
    assert not list(folder.glob('b2-*.json'))


@pytest.mark.parametrize('pilot', ['kaggle', 'finemath'])
def test_broader_asset_records_preserve_original_hashes(pilot):
    removed = b2.read_json(ROOT / 'results/cleanup_manifest.json')['removed']
    folder = ROOT / f'results/broader-{pilot}-v1'
    for index in range(3):
        row = asset_report(folder, index)
        assert original_report_hash(row) == removed[f'broader-{pilot}-v1/asset-{index:02d}.json']['sha256']
    assert not list(folder.glob('asset-??.json'))


def test_collection_readers_accept_legacy_local_outputs_and_reject_duplicate_packs(tmp_path):
    row = {'pack_id': 'b2-unit', 'source_key': 'unit'}
    (tmp_path / 'b2-unit.json').write_text(json.dumps(row))
    assert pack_reports(tmp_path) == [row]
    (tmp_path / 'pack_reports.json').write_text(json.dumps({'packs': [row, row]}))
    with pytest.raises(ValueError, match='duplicate'):
        pack_reports(tmp_path)
    (tmp_path / 'asset-00.json').write_text(json.dumps(row))
    assert asset_report(tmp_path, 0) == row
    (tmp_path / 'asset_reports.json').write_text(json.dumps({'assets': [dict(row, source_key='new')]}))
    assert asset_report(tmp_path, 0)['source_key'] == 'new'


def test_consolidated_privacy_regenerates_the_same_ownership_queue(tmp_path):
    inventory_handoff.handoff(tmp_path / 'intake', ROOT / 'results/privacy-v2-final')
    assert (tmp_path / 'intake/ownership_queue.csv').read_bytes() == (ROOT / 'results/inventory-v3/ownership_queue.csv').read_bytes()


def test_all_coverage_inputs_and_outputs_remain_byte_identical():
    folder = ROOT / 'results/current'
    manifest = b2.read_json(folder / 'evidence_inputs.json')
    for entry in manifest['inputs']:
        assert b2.sha256(ROOT / entry['path']) == entry['sha256']
    for name, text in consolidate_coverage.generate().items():
        assert (folder / name).read_bytes() == text.encode('utf-8')
