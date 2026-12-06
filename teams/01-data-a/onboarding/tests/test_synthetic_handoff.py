"""Synthetic converter -> real isolated clean job -> offline preflight contract."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import onboarding as b2
import readiness_gate as gate
import synthetic_handoff as handoff


@pytest.fixture(scope='module')
def delivery(tmp_path_factory):
    work = tmp_path_factory.mktemp('synthetic-handoff')
    protected = [ROOT / 'sources.json', ROOT.parent / 'shards/pack_table.json',
                 ROOT.parent / 'pipeline/clean.json', ROOT.parent / 'spec_v1_1/clean.py']
    pins = {p: b2.sha256(p) for p in protected}
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(work)
        output = work / 'out/handoff'
        summary = handoff.run(output, 'a' * 40)
    assert {p: b2.sha256(p) for p in protected} == pins
    return output, summary


def test_handoff_and_unchanged_controls(delivery):
    output, result = delivery
    assert result['result'] == result['dispatch_gate'] == 'PASS'
    assert result['parts_checked'] == 39 and result['existing_pack_controls'] == 38
    assert result['converted_rows'] == 4 and result['identical_records_across_part_sizes']
    assert result['provenance_verified'] and result['fixture_only']
    assert result['synthetic_acquisition_preflight'] == 'PASS'
    assert set(result['negative_cases']) == {'pending_approval', 'missing_evidence',
                                             'tampered_report', 'production_not_ready'}
    assert not result['production_ready'] and result['training_admission'] == 'BLOCKED'
    assert (output / '.gitignore').read_text() == '*\n'
    report = gate.read(output / 'dispatch-reports/summary.json')
    assert report['existing_control_part_statuses'] == {'cleaned': 32, 'unsupported_passthrough': 6}


def test_converter_records_reach_dispatch_with_original_ids(delivery):
    import pyarrow.parquet as pq
    output, _ = delivery
    manifest = gate.read(output / 'converted-2/manifest.json')
    converted = [r for p in manifest['shards']
                 for r in pq.ParquetFile(output / 'converted-2' / p['path']).read().to_pylist()]
    bundle = gate.read(output / 'bundle/manifest.json')
    part = next(p for p in bundle['shards'] if p['pack_id'] == handoff.PACK)
    assert pq.ParquetFile(output / 'bundle/input' / part['path']).read().to_pylist() == converted
    cleaned = pq.ParquetFile(output / 'bundle/candidate-job' / part['path']).read().to_pylist()
    assert {r['doc_id'] for r in cleaned} == {r['doc_id'] for r in converted}
    # An independently stated expectation beyond the dispatch expectation generator.
    assert all(handoff.dispatch.PRIVATE_EMAIL not in r['text'] for r in cleaned)
    assert any('ﬁ Ａ x² a\u200db\u200cc' in r['text'] for r in cleaned)


def test_reused_output_and_nonlocal_output_refused(delivery, tmp_path, monkeypatch):
    output, _ = delivery
    monkeypatch.chdir(output.parents[1])
    with pytest.raises(b2.OnboardingError, match='fresh'):
        handoff.run(output, 'a' * 40)
    with pytest.raises(b2.OnboardingError, match='local out'):
        handoff.run(tmp_path / 'outside', 'a' * 40)


def test_conversion_tamper_detected(delivery, tmp_path):
    import shutil
    output, _ = delivery
    copy = tmp_path / 'converted'
    shutil.copytree(output / 'converted-2', copy)
    manifest = gate.read(copy / 'manifest.json')
    part = copy / manifest['shards'][0]['path']
    part.write_bytes(part.read_bytes() + b'changed')
    with pytest.raises(gate.GateError, match='hash mismatch'):
        handoff.verify_conversion(copy, ['unused'] * 4, [{}] * 4)
