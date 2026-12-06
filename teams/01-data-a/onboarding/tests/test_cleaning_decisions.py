"""Cleaning decisions and production probes cannot silently grant admission."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cleaning_decisions as decisions
import production_dispatch_bundle as bundle
import batch_onboarding as batch
from cleaning_trial import PIN


def test_decision_coverage_and_approval_boundaries(tmp_path):
    summary = decisions.prepare(tmp_path / 'decisions')
    assert summary['pack_rows'] == 167 and summary['metadata_complete'] == 162
    assert summary['production_dispatch'] == {'unsupported_passthrough': 167}
    assert summary['proposal_coverage']['email only; no phone/address masking or document drops'] == 118
    assert summary['additional_non_indic_source_rows'] == 14
    assert summary['held_additional_source_rows'] == 7
    rows = batch.b2.read_json(tmp_path / 'decisions/pack_cleaning_decisions.json')['packs']
    assert all(r['training_admission'] == 'BLOCKED' and r['approval_status'] == 'PENDING' for r in rows)
    assert all(not r['proposed_rule_ids'] for r in rows if not r['metadata_complete'])
    with pytest.raises(ValueError, match='fresh'):
        decisions.prepare(tmp_path / 'decisions')


def test_real_job_baseline_and_candidate_fail_closed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = decisions.decisions()
    selected = [next(r for r in rows if r['proposed_profile'] == name and r['metadata_complete'])
                for name in ('preserve-f1-v2', 'math-shared-v1')]
    file = tmp_path / 'decisions.json'
    file.write_text(json.dumps({'cleaner_sha256': PIN, 'packs': selected}))
    path = tmp_path / 'out/bundle'
    spec = bundle.prepare(file, path)
    assert spec['synthetic_candidate_parts'] == 2 and spec['existing_pack_controls'] == 38
    expected = batch.b2.read_json(path / 'expected.local.json')['parts']
    assert all(not {'B2-NFC-001', 'B2-BLANK-001'} & set(p['expected_rule_ids']) for p in expected)
    import unicodedata
    import pyarrow.parquet as pq
    for part in expected:
        if part['kind'] == 'candidate_synthetic':
            docs = pq.ParquetFile(path / 'input' / part['part']).read().to_pylist()
            assert all(unicodedata.is_normalized('NFC', d['text']) for d in docs)
            assert any(not d['text'].strip() for d in docs)  # The real blank-policy gap stays exercised.
    result = bundle.run(path, tmp_path / 'baseline-evidence')
    assert result['fixture_verification'] == 'PASS' and result['dispatch_gate'] == 'FAIL'
    assert result['training_admission'] == 'BLOCKED'
    checks = batch.b2.read_json(tmp_path / 'baseline-evidence/part_checks.json')['parts']
    assert sum(p['status'] == 'unsupported_passthrough' for p in checks if p['kind'] == 'candidate_synthetic') == 2
    # Reusing today's cleaner as a purported integration candidate must fail.
    result = bundle.run(path, tmp_path / 'candidate-evidence', candidate_cleaner=bundle.CLEAN,
                        candidate_sha256=PIN)
    assert result['fixture_verification'] == result['dispatch_gate'] == 'FAIL'
    assert len(result['admission_failure_parts']) == 2
    assert result['training_admission'] == 'BLOCKED'
    with pytest.raises(ValueError, match='SHA-256'):
        bundle.run(path, tmp_path / 'wrong-pin', candidate_cleaner=bundle.CLEAN,
                   candidate_sha256='0' * 64)
    assert not (tmp_path / 'wrong-pin').exists()


def test_review_assignments_preserve_pending_adoption():
    rows = decisions.decisions(reviews=None)
    assert all(r['per_pack_reviewers'] == ['TEJASKUMAR-REDDY-J', 'aneeshads'] for r in rows)
    assert all(r['full_pr_reviewer'] == 'sourav-dhar' and r['review_status'] == 'REQUESTED' for r in rows)
    assert all(r['review_disposition'] == 'PENDING' and r['adoption_approver'] is None for r in rows)
    assert all(r['approved_cleaner_sha256'] is None and r['training_admission'] == 'BLOCKED' for r in rows)
    code = next(r for r in rows if r['hub_id'] == 'nvidia/Nemotron-Pretraining-Code-v1')
    assert 'NVIDIA Open Data' in code['intake_licence_claim']
    assert 'Mixtral' in code['intake_generator_claim'] and not code['intake_p1536_tokens_B_claim']
