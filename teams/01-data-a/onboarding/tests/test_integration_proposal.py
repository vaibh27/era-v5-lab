"""Proposed actual-ID routes work in the real clean job without adopting them."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cleaning_decisions
from cleaning_trial import load_cleaner, PIN
import integration_proposal as integration
import onboarding as b2
import production_dispatch_bundle as dispatch
from source_profiles import Profile


def test_unanimous_subset_real_job_and_original_controls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base_hash = b2.sha256(integration.CLEAN)
    proposal = integration.prepare(tmp_path / 'out/proposal', hypothesis_packs=[
        r['pack_id'] for r in cleaning_decisions.decisions()
        if r['review_agreement'] == 'AGREEMENT' and r['metadata_complete']
        and all(v['disposition'] == 'PROCEED_TO_INTEGRATION_CANDIDATE' for v in r['review_votes'])])
    assert proposal['selected_rows'] == 26 and proposal['withheld_rows'] == 141
    assert proposal['f1_paths'] == {'code_parser': 7, 'prose': 8, 'english': 11}
    rows = [r for r in cleaning_decisions.decisions() if r['pack_id'] in proposal['selected_packs']]
    path = tmp_path / 'decisions.json'
    path.write_text(json.dumps({'cleaner_sha256': PIN, 'packs': rows}))
    bundle = tmp_path / 'out/bundle'
    dispatch.prepare(path, bundle)
    result = dispatch.run(bundle, tmp_path / 'evidence',
        candidate_cleaner=tmp_path / 'out/proposal/candidate_clean.py',
        candidate_sha256=proposal['candidate_sha256'])
    assert result['fixture_verification'] == result['dispatch_gate'] == 'PASS'
    assert result['parts_checked'] == 64  # 26 selected candidates + all 38 controls.
    assert result['existing_control_part_statuses'] == {'cleaned': 32, 'unsupported_passthrough': 6}
    assert result['training_admission'] == 'BLOCKED' and result['approval_status'] == 'PENDING'
    assert b2.sha256(integration.CLEAN) == base_hash == PIN


def test_explicit_email_hypothesis_is_exact_and_not_an_approval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pack = 'b2-commitpack-full'
    proposal = integration.prepare(tmp_path / 'out/proposal', hypothesis_packs=[pack])
    entry = next(p for p in proposal['packs'] if p['pack_id'] == pack)
    assert entry['selection'] == 'EXPLICIT_HYPOTHESIS' and entry['review_agreement'] == 'DISAGREEMENT'
    candidate = load_cleaner(tmp_path / 'out/proposal/candidate_clean.py', proposal['candidate_sha256'])
    pinned = load_cleaner(integration.CLEAN)
    row = next(r for r in cleaning_decisions.decisions() if r['pack_id'] == pack)
    profile = Profile(row['proposed_profile'], pinned, privacy=row['privacy_reference'])
    for doc in dispatch.fixtures(pack, row['language'], row['privacy_reference']):
        doc['text'] = b2.extract_text(doc, {'fields': ['text'], 'allow_blank': True})
        assert candidate.clean(doc) == profile.clean(doc, count=False)
        assert doc['pack_id'] == pack
    unknown = dict(doc, pack_id=pack + '-unreviewed', text='Contact: ' + dispatch.PRIVATE_EMAIL)
    assert candidate.clean(unknown) == pinned.clean(unknown)
    assert unknown['pack_id'] not in candidate._FAMILY
    assert proposal['approval_status'] == 'PENDING' and proposal['training_admission'] == 'BLOCKED'


@pytest.mark.parametrize('pack', ['unknown-pack', 'b2-nemotron-cc-v2-synthetic-translated-diverse-qa'])
def test_hypothesis_cannot_override_identity_or_metadata(tmp_path, monkeypatch, pack):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        integration.prepare(tmp_path / 'out/proposal', hypothesis_packs=[pack])
    assert not (tmp_path / 'out/proposal').exists()


def test_internal_f1_probe_matches_selected_actual_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    proposal = integration.prepare(tmp_path / 'out/proposal', hypothesis_packs=[
        r['pack_id'] for r in cleaning_decisions.decisions()
        if r['review_agreement'] == 'AGREEMENT' and r['metadata_complete']
        and all(v['disposition'] == 'PROCEED_TO_INTEGRATION_CANDIDATE' for v in r['review_votes'])])
    candidate = load_cleaner(tmp_path / 'out/proposal/candidate_clean.py', proposal['candidate_sha256'])
    for row in cleaning_decisions.decisions():
        if row['pack_id'] in proposal['selected_packs']:
            result = dispatch.actual_id_f1_probe(row, candidate)
            assert result['status'] in ('MATCH', 'NOT_APPLICABLE')


def test_v12_baseline_does_not_inherit_v11_consensus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert b2.sha256(integration.CLEAN) == PIN  # Historical v1.2 candidate baseline.
    rows = cleaning_decisions.decisions()
    assert all(not row['review_subject_matches'] for row in rows)
    assert all(not vote['applicable'] for row in rows for vote in row['review_votes'])
    with pytest.raises(ValueError, match='no explicitly scoped'):
        integration.prepare(tmp_path / 'out/proposal')
    assert not (tmp_path / 'out/proposal').exists()
