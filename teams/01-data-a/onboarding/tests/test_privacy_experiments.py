"""Experimental semantic checks must pass the real job, not just profile replay."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import integration_proposal
import privacy_experiments
import onboarding as b2
from cleaning_trial import PIN


def test_login_markup_experiments_real_job_and_changed_review_subjects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    baseline = b2.sha256(ROOT / 'results/review-import-v1/review_ledger.json')
    result = privacy_experiments.run(tmp_path / 'out/experiment')
    assert result['experimental_verification'] == 'PASS'
    assert not result['semantic_failures'] and not result['diagnostic_second_pass_changes']
    assert result['selected_packs'] == result['selected_parts_checked'] == 26
    assert result['total_parts_checked'] == 205
    assert result['existing_controls'] == {'cleaned': 32, 'unsupported_passthrough': 6}
    assert (result['notebook_packs'], result['issue_packs'], result['web_code_packs']) == (5, 4, 1)
    assert result['semantic_cases_checked']['private_phone_address'] == 9
    assert result['semantic_cases_checked']['unfenced_code'] == 9
    assert result['semantic_cases_checked']['ssh'] == 26
    for case in ('ssh_jump', 'ssh_proxyjump', 'scp_multiple_sources',
                 'mixed_jump_contact', 'mixed_scp_contact', 'ipython_escape', 'shell_prompt',
                 'bracket_prompt', 'argv_list', 'mixed_argv_contact', 'driver_url',
                 'upstream_placeholders'):
        assert result['semantic_cases_checked'][case] == 26
    rows = b2.read_json(tmp_path / 'out/experiment/proposal/experimental_decisions.json')['packs']
    modified = [r for r in rows if r.get('privacy_experiment')]
    assert len(modified) == 26
    by_id = {r['pack_id']: r for r in modified}
    assert by_id['b2-opc-fineweb-code-corpus']['privacy_experiment']['mode'] == 'markup_prose'
    assert all(by_id[p]['privacy_experiment']['mode'] == 'email_login_safe'
               for p in integration_proposal.NOTEBOOK_ISSUE_PACKS)
    assert all(r['review_status'] == 'REVIEW_SUBJECT_CHANGED' and not r['review_subject_matches'] for r in modified)
    assert all(not v['applicable'] for r in modified for v in r['review_votes'])
    assert all(r['review_disposition'] == r['approval_status'] == 'PENDING' for r in rows)
    assert b2.sha256(ROOT / 'results/review-import-v1/review_ledger.json') == baseline
    assert b2.sha256(integration_proposal.CLEAN) == PIN


def test_sampling_plan_uses_pinned_metadata_without_source_reads(tmp_path):
    catalog = b2.read_json(ROOT / 'results/bigcode-authorized-9fc30b57/source_catalog.json')
    source = next(s for s in catalog['sources'] if s['hub_id'] == 'bigcode/starcoderdata')
    files = []
    for syntax in integration_proposal.MARKUP_SYNTAXES:
        count = 1 if syntax.startswith('literate-') or syntax == 'rmarkdown' else 3
        files.extend({'rfilename': f'{syntax}/train-{i:03d}.parquet'} for i in range(count))
    path = tmp_path / 'metadata.json'
    metadata = {'id': source['hub_id'], 'sha': source['revision'], 'siblings': files}
    path.write_text(json.dumps(metadata))
    result, plan = privacy_experiments.sampling_plan(path)
    assert len(result['sources'][0]['packs']) == len(plan['packs']) == 8
    assert plan['raw_source_reads'] == 0
    assert sum(p['assets'] == 1 for p in plan['packs']) == 4
    assert all(p['groups_per_asset'] == 2 and p['seed'] == 974 for p in plan['packs'])
    assert privacy_experiments.sampling_plan(path) == (result, plan)
    metadata['sha'] = '0' * 40
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='pinned source'):
        privacy_experiments.sampling_plan(path)


def test_cached_markup_sample_evaluation_counts_and_hashes(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    monkeypatch.chdir(tmp_path)
    proposal = integration_proposal.prepare(tmp_path / 'out/proposal', login_markup_experiments=True)
    for syntax in integration_proposal.MARKUP_SYNTAXES:
        pack = 'b2-starcoderdata-other-languages-' + syntax
        part = tmp_path / 'samples' / pack / 'asset-00/converted/train' / pack / 'part-000000.parquet'
        part.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(privacy_experiments.fixture_rows(pack, syntax)[:1]), part)
        summary = tmp_path / 'evidence' / pack / 'summary.json'
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({'input_rows': 1, 'remote_bytes_read': 0}))
    result = privacy_experiments.evaluate_samples(tmp_path / 'samples', tmp_path / 'evidence',
        tmp_path / 'out/proposal/candidate_clean.py', proposal['candidate_sha256'])
    assert result['input_rows'] == 8 and result['remote_bytes_read'] == 0
    assert result['diagnostic_second_pass_changes'] == 0
    assert result['training_admission'] == 'BLOCKED'
    assert all(len(p['converted_part_sha256s']) == 1 for p in result['packs'])
