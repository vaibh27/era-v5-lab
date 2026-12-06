"""The combined handoff after #1340: the generated B2 candidate cleaner through the real pipeline/clean_job.py.

#1340's own tests use a stub cleaner. These run the cleaner integration_proposal.prepare builds (with the login and markup
experiments) through clean_job with one worker, so every part runs in the same process and shares the cleaner's
DROP_REASONS ledger: only clean_job's reset at the start of each part keeps one part's quarantines out of the next
part's breaker. A document is made to fail by a patch appended to the generated cleaner (privacy_job_check.build pins
the patched file's sha256, as clean_job requires). Synthetic text only; nothing leaves tmp_path.
"""
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import privacy_job_check as job_check  # noqa: E402
import privacy_stress_corpus as corpus  # noqa: E402

POISON = '''
_b2_handoff_prose = _f1_prose


def _f1_prose(text):
    if 'POISON' in text:
        raise RuntimeError('synthetic handoff failure')
    return _b2_handoff_prose(text)
'''
SHELL = job_check.PACKS['shell']
# #101's credential regressions (literal passwords ending in ":" and the prompt control), as shell lines
CREDENTIALS = [('mysql -pSynth3tic9: app\n', 'mysql -p<SECRET> app\n'),
               ('sshpass -p Synth3tic9: ssh host\n', 'sshpass -p <SECRET> ssh host\n'),
               ('DB_PASSWORD=Synth3tic9:\n', 'DB_PASSWORD=<SECRET>\n')]


def prose_docs(kind, count, poisoned):
    return [dict(doc_id=f'{kind}-{i}', kind=kind, text=('POISON ' if i < poisoned else '') + corpus.PADDING + f'Note {i}.\n')
            for i in range(count)]


def shell_docs():
    return [dict(doc_id=f'shell-{i}', kind='shell', text=text) for i, (text, _) in enumerate(CREDENTIALS)]


def output_texts(work, pack):
    table = pq.read_table(work / f'job-output/train/{pack}/part-000000.parquet', columns=['doc_id', 'text'])
    return dict(zip(table.column('doc_id').to_pylist(), table.column('text').to_pylist()))


def test_the_breaker_counts_per_part_and_the_reasons_reach_the_reports(tmp_path, monkeypatch):
    """19 quarantines in each of two parts: 38 in one process, but 19 per part, so neither part trips the breaker
    (20 and 5%). Without clean_job's reset the second part would see 38 and stop."""
    monkeypatch.chdir(tmp_path)
    work = tmp_path / 'out/handoff'
    docs = prose_docs('markdown', 40, 19) + prose_docs('html', 40, 19) + shell_docs()
    result = job_check.run(work, docs, workers=1, patch=POISON)
    assert result['exit_code'] == 0, result['last_console_line']
    parts = {p['part'].split('/')[1]: p for p in result['parts']}
    assert {p['status'] for p in parts.values()} == {'cleaned'}
    for kind in ('markdown', 'html'):
        part = parts[job_check.PACKS[kind]]
        assert part['quarantined'] == 19 and part['drop_reasons'] == {'unexpected-RuntimeError': 19}
        samples = part['quarantine_samples']
        assert len(samples) == 19 and all(set(s) == {'doc_id', 'reason', 'chars'} for s in samples)
        assert {s['reason'] for s in samples} == {'unexpected-RuntimeError'}
        assert 'POISON' not in json.dumps(samples) and 'calculation' not in json.dumps(samples)  # ids and sizes, never text
        assert part['output_rows'] == 40 - 19
    assert result['drop_reasons'] == {'unexpected-RuntimeError': 38}
    summary = json.loads((work / 'job-output/job_summary.json').read_text())
    assert summary['quarantined'] == 38


def test_twenty_quarantines_in_one_part_stop_it_with_the_reasons_in_its_failure_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / 'out/handoff'
    docs = prose_docs('markdown', 40, 20) + prose_docs('html', 10, 0) + shell_docs()
    result = job_check.run(work, docs, workers=1, patch=POISON)
    assert result['exit_code'] != 0
    failure = json.loads((work / 'job-output/failure.json').read_text())
    assert failure['quarantined'] == 20 and failure['drop_reasons'] == {'unexpected-RuntimeError': 20}
    assert 'B2SystematicFailure' in json.dumps(failure) and 'POISON' not in json.dumps(failure)


def test_101_credential_regressions_hold_on_the_jobs_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / 'out/handoff'
    result = job_check.run(work, prose_docs('markdown', 5, 0) + prose_docs('html', 5, 0) + shell_docs(), workers=1)
    assert result['exit_code'] == 0, result['last_console_line']
    texts = output_texts(work, SHELL)
    for i, (_, expected) in enumerate(CREDENTIALS):
        assert texts[f'shell-{i}'] == expected
    assert not any('Synth3tic9' in t for t in texts.values())


def test_r6_candidate_runs_shared_cards_on_every_explicit_route_and_refuses_unknown(tmp_path, monkeypatch):
    import pytest
    import integration_proposal as integration
    from cleaning_trial import load_cleaner

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'out/r6-proposal'
    proposal = integration.prepare(folder, login_markup_experiments=True, hypothesis_packs=['b2-fineweb'], r6=True)
    pipeline = json.loads((job_check.ROOT.parent / 'pipeline/clean.json').read_text())
    assert proposal['production_base_sha256'] == pipeline['clean_sha256']
    candidate = load_cleaner(folder / 'candidate_clean.py', proposal['candidate_sha256'])
    assert set(candidate._B2_ROUTES) == set(integration.EXPERIMENT_PACKS) | {'b2-fineweb'}
    # Synthetic credentials are assembled at runtime.
    keys = ('AK' + 'IA' + 'A1B2C3D4E5F6G7H8', 'gh' + 'p_' + 'a1B2' * 8,
            's' + 'k-' + 'a1B2c3D4e5' * 3, 'xo' + 'xb-' + '1234567890-abcdef',
            '-----BEGIN PRIVATE ' + 'KEY-----\n' + 'SyntheticPEMLine' * 4 + '\n-----END PRIVATE ' + 'KEY-----')
    for pack in candidate._B2_ROUTES:
        doc = dict(doc_id='r6-fixture', pack_id=pack, lang_label='en', text=corpus.PADDING)
        assert candidate.clean(doc)[0] != 'drop', pack
        for key in keys:
            action, text = candidate.clean(dict(doc, text=corpus.PADDING + '\n' + key + '\n'))
            assert action == 'drop' or '<SECRET>' in text, pack
            assert action == 'drop' or all(line not in text for line in key.splitlines()), pack
    with pytest.raises(candidate.UnknownPackError):
        candidate.clean(dict(doc, pack_id='unregistered-r6-fixture'))

    work = tmp_path / 'out/r6-job'
    docs = prose_docs('markdown', 2, 0) + prose_docs('html', 2, 0) + shell_docs()
    docs += [dict(doc_id=f'key-{i}', kind='shell', text=corpus.PADDING + '\n' + key + '\n')
             for i, key in enumerate(keys)]
    result = job_check.run(work, docs, r6=True)
    assert result['exit_code'] == 0, result['last_console_line']
    outputs = output_texts(work, SHELL)
    assert all(outputs[f'shell-{i}'] == expected for i, (_, expected) in enumerate(CREDENTIALS))
    for i, key in enumerate(keys):
        assert '<SECRET>' in outputs[f'key-{i}']
        assert all(line not in outputs[f'key-{i}'] for line in key.splitlines())
