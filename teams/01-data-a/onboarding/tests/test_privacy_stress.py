"""Large-document, mixed-batch, quarantine and scaling tests for the B2 privacy cleaner.

Inputs are synthetic (privacy_stress_corpus). Before the fix, documents with more than
65,534 protected spans aborted the job; those cases are now ordinary passing tests.
"""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleaning_trial import load_cleaner
import candidate_privacy as privacy
import integration_proposal as integration
import privacy_control_digests as digests
import privacy_job_check as job_check
import privacy_stress_corpus as corpus

EQUIVALENCE = ROOT / 'results/privacy-cleaner-performance/stress-equivalence-baseline.json'


@pytest.fixture(scope='module')
def cleaner():
    return load_cleaner(integration.CLEAN)


@pytest.fixture(autouse=True)
def fresh_ledger(monkeypatch):
    monkeypatch.delenv('B2_DROP_LEDGER', raising=False)
    privacy.B2_DROPS.reset()
    yield


def profile_for(kind, cleaner):
    return privacy.ExperimentalProfile(corpus.KIND_PROFILE[kind], cleaner)


def assert_cleaned(kind, source, action, output):
    """The privacy contract at any size: contacts masked, logins and code kept, no marker left."""
    assert action == 'fix', f'{kind}: expected a cleaned document, got {action}'
    assert corpus.MAIL not in output and corpus.PHONE not in output
    assert corpus.count_markers(output) == corpus.count_markers(source) == 0
    assert '<EMAIL>' in output
    if kind != 'shell':
        assert corpus.PHONE not in output and corpus.ADDRESS not in output
        assert '<PHONE>' in output and '<ADDRESS>' in output
    if corpus.SSH_LINE in source:
        assert corpus.SSH_LINE in output, 'recognised login target must survive'
    if corpus.CODE_LINE in source:
        assert corpus.CODE_LINE in output, 'code must survive byte for byte'
    assert output.count('\n') == source.count('\n'), 'line structure must not change'


# One case per kind: 'size' is comfortably inside the original capacity, 'large' beyond it.
SIZES = {'medium': 100_000, 'large': {'html': 1_600_000, 'markdown': 1_600_000, 'shell': 4_200_000}}


@pytest.mark.parametrize('kind', ['html', 'markdown', 'shell', 'html_astral', 'prose'])
def test_medium_documents_are_cleaned_correctly(kind, cleaner):
    doc = corpus.make_doc(kind, SIZES['medium'])
    action, output = profile_for(kind, cleaner).clean(dict(doc))
    assert_cleaned(kind, doc['text'], action, output)


@pytest.mark.parametrize('kind', ['html', 'markdown', 'shell'])
def test_large_documents_do_not_abort_and_are_fully_cleaned(kind, cleaner):
    doc = corpus.make_doc(kind, SIZES['large'][kind])
    action, output = profile_for(kind, cleaner).clean(dict(doc))
    assert_cleaned(kind, doc['text'], action, output)


def test_mixed_batch_finishes_and_accounts_for_every_document(cleaner):
    """One oversized document must not stop the batch or leak a neighbour's text."""
    batch = corpus.mixed_batch(count=40, oversized=3)
    profiles, results, failures = {}, {}, {}
    for doc in batch:
        profile = profiles.setdefault(doc['kind'], profile_for(doc['kind'], cleaner))
        try:
            results[doc['doc_id']] = profile.clean(dict(doc))
        except Exception as exc:  # in clean_job this aborts the whole part
            failures[doc['doc_id']] = type(exc).__name__
    assert not failures, f'{len(failures)} documents abort the job: {sorted(failures.values())}'
    assert len(results) == len(batch)
    assert privacy.B2_DROPS.counts == {}, 'a clean batch must quarantine nothing'
    for doc in batch:
        action, output = results[doc['doc_id']]
        assert action in ('keep', 'fix', 'drop')
        if action != 'drop':
            assert corpus.MAIL not in output, doc['doc_id']
            assert corpus.count_markers(output) == 0, doc['doc_id']
            if corpus.SSH_LINE in doc['text']:
                assert corpus.SSH_LINE in output, doc['doc_id']


def test_oversized_document_does_not_poison_later_documents(cleaner):
    profile = profile_for('html', cleaner)
    small = corpus.make_doc('html', 20_000)
    before = profile.clean(dict(small))
    assert profile.clean(dict(corpus.make_doc('html', 1_600_000)))[0] == 'fix'
    assert profile.clean(dict(small)) == before


def test_equivalence_documents_match_the_baseline_byte_for_byte(cleaner):
    """Every document the original cleaner handled must produce an identical result."""
    expected = json.loads(EQUIVALENCE.read_text())['documents']
    assert digests.stress_digests(privacy, cleaner) == expected


def test_private_use_characters_in_input_survive(cleaner):
    doc = next(d for d in corpus.edge_docs() if d['doc_id'] == 'edge-private-use-input')
    action, output = profile_for('markdown', cleaner).clean(dict(doc))
    assert action == 'fix' and corpus.MAIL not in output
    assert output.count('\U000F0000') == 1 and output.count('\U000F0001') == 1
    assert '`code \U000F0002`' in output


def test_clean_is_idempotent_on_stress_documents(cleaner):
    for doc in corpus.equivalence_docs():
        profile = profile_for(doc['kind'], cleaner)
        _, once = profile.clean(dict(doc))
        assert profile.clean(dict(doc, text=once))[1] == once, doc['doc_id']


# --- span capacity and linear cost ------------------------------------------------------

def test_span_count_is_not_capped_by_the_marker_range(cleaner):
    spans = 150_000  # the original cleaner could mask at most 65,534
    text = corpus.PADDING + corpus.CONTACT + '`a` ' * spans + '\n'
    action, output = profile_for('markdown', cleaner).clean({'doc_id': 'many', 'pack_id': 'p', 'text': text})
    assert action == 'fix' and output.count('`a`') == spans
    assert corpus.MAIL not in output and corpus.count_markers(output) == 0


def test_cost_is_roughly_linear_in_document_size(cleaner):
    """Quadratic growth would multiply 4x the size by about 16; linear by about 4."""
    def seconds(size):
        doc = corpus.make_doc('html_astral', size)
        started = time.perf_counter()
        profile_for('html_astral', cleaner).clean(dict(doc))
        return time.perf_counter() - started
    small, large = min(seconds(262_144) for _ in range(3)), min(seconds(1_048_576) for _ in range(3))
    assert large / small < 8, f'{small:.3f}s -> {large:.3f}s for 4x the text'


def test_many_unclosed_fences_and_login_lines_stay_fast(cleaner):
    fences = 'text\n' + '```py\nx = 1\n' * 20_000
    logins = '```bash\n' + (corpus.SSH_LINE + '\n') * 20_000 + '```\n' + (corpus.SSH_LINE + '\n') * 20_000
    profile = profile_for('markdown', cleaner)
    for text in (corpus.CONTACT + fences, corpus.CONTACT + logins):
        started = time.perf_counter()
        action, output = profile.clean({'doc_id': 'x', 'pack_id': 'p', 'text': text})
        assert time.perf_counter() - started < 15
        assert action == 'fix' and corpus.MAIL not in output
        assert output.count(corpus.SSH_LINE) == text.count(corpus.SSH_LINE)


def test_url_credentials_are_masked_in_linear_time():
    text = ''.join(f'https://user{i}:pa55word{i}@example.com/x\n' for i in range(20_000))
    started = time.perf_counter()
    out = privacy._b2_url_credentials(text)
    assert time.perf_counter() - started < 5
    assert 'pa55word' not in out and out.count('<SECRET>') == 20_000


# --- explicit quarantine: reasons, no abort, no passthrough ---------------------------------

def test_protect_quarantines_when_the_transform_loses_or_repeats_a_mask():
    text = 'prefix SECRET-ONE middle SECRET-TWO suffix'
    spans = [(7, 17, 'SECRET-ONE'), (25, 35, 'SECRET-TWO')]
    for damage in (lambda masked: masked[:7] + masked[17:], lambda masked: masked + masked[7:17]):
        with pytest.raises(privacy.B2Quarantine) as caught:
            privacy._b2_protect(text, spans, damage)
        assert caught.value.reason == 'protection-marker-mismatch'
    assert privacy._b2_protect(text, spans, lambda masked: masked.upper().replace('PREFIX', 'prefix'))[1] \
        == 'prefix SECRET-ONE MIDDLE SECRET-TWO SUFFIX'


def test_protect_rejects_overlapping_spans_with_a_reason():
    with pytest.raises(privacy.B2Quarantine) as caught:
        privacy._b2_protect('abcdef', [(0, 4, 'abcd'), (2, 5, 'cde')], lambda masked: masked)
    assert caught.value.reason == 'invalid-protection-spans'


def test_protect_survives_every_private_use_character_but_two_being_taken():
    free = ('\U000FFFFC', '\U000FFFFD')
    taken = ''.join(chr(c) for c in range(0xF0000, 0xFFFFE) if chr(c) not in free)
    action, output = privacy._b2_protect(taken + 'x y', [(len(taken), len(taken) + 1, 'x')], lambda masked: masked)
    assert output == taken + 'x y'
    with pytest.raises(privacy.B2Quarantine) as caught:
        privacy._b2_protect(taken + free[0] + 'x y', [(len(taken) + 1, len(taken) + 2, 'x')], lambda masked: masked)
    assert caught.value.reason == 'no-unused-marker-characters'


def broken_cleaner(cleaner, prose):
    return SimpleNamespace(_f1_prose=prose, _f1_emails_only=cleaner._f1_emails_only, _shared_f1=cleaner._shared_f1)


@pytest.mark.parametrize('failure,reason', [
    ('raise', 'unexpected-RuntimeError'),
    ('erase', 'protection-marker-mismatch'),
])
def test_a_failing_document_is_dropped_with_a_reason_and_the_job_continues(failure, reason, cleaner):
    def prose(text):
        if 'POISON' in text:
            if failure == 'raise':
                raise RuntimeError('cannot process: ' + text[:20])
            return ''.join(c for c in text if not 0xF0000 <= ord(c) <= 0xFFFFD)  # strips every mask
        return cleaner._f1_prose(text)
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, broken_cleaner(cleaner, prose))
    bad = {'doc_id': 'bad-1', 'pack_id': 'p', 'text': 'POISON ' + corpus.CONTACT + '`code` more'}
    good = {'doc_id': 'good-1', 'pack_id': 'p', 'text': corpus.PADDING + corpus.CONTACT + '`code`\n'}
    results = [profile.clean(dict(doc)) for doc in (good, bad, good)]
    assert results[0] == results[2] and results[0][0] == 'fix' and corpus.MAIL not in results[0][1]
    assert results[1] == ('drop', ''), 'withheld, never the uncleaned text'
    assert privacy.B2_DROPS.counts == {reason: 1}
    entry = privacy.B2_DROPS.entries[0]
    assert entry == {'doc_id': 'bad-1', 'pack_id': 'p', 'reason': reason, 'chars': len(bad['text']), 'quarantined': True}
    assert 'POISON' not in json.dumps(privacy.B2_DROPS.entries) and corpus.MAIL not in json.dumps(privacy.B2_DROPS.entries)


def test_policy_drops_have_reasons_too(cleaner):
    profile = profile_for('markdown', cleaner)
    # The pinned prose rule drops a page that is mostly "SURNAME, Forename, age, address, job" notices.
    listing = '\n'.join(f'SMITH, John, {30 + i % 40}, 12 High Street, plumber' for i in range(60))
    assert cleaner._f1_prose(listing)[0] == 'drop', 'premise: the pinned rule drops this listing'
    assert profile.clean({'doc_id': 'blank', 'pack_id': 'p', 'text': ' \n\t'})[0] == 'drop'
    assert profile.clean({'doc_id': 'list', 'pack_id': 'p', 'text': listing})[0] == 'drop'
    assert privacy.B2_DROPS.counts == {'blank-text': 1, 'prose-rule-drop': 1}
    assert not any(e['quarantined'] for e in privacy.B2_DROPS.entries)


def test_a_drop_by_the_embedded_code_rule_is_named_as_such(cleaner):
    dropping = SimpleNamespace(_f1_prose=cleaner._f1_prose, _f1_emails_only=cleaner._f1_emails_only,
                               _shared_f1=lambda doc: ('drop', ''))
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, dropping)
    text = corpus.PADDING + '```python\nx = 1\n```\n'
    assert profile.clean({'doc_id': 'c', 'pack_id': 'p', 'text': text})[0] == 'drop'
    assert privacy.B2_DROPS.counts == {'code-rule-drop': 1}


def test_a_systematic_failure_stops_the_part_instead_of_dropping_the_pack(cleaner):
    """A defect that raises on every document is not a bad document."""
    broken = broken_cleaner(cleaner, lambda text: 1 / 0)
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, broken)
    with pytest.raises(privacy.B2SystematicFailure) as caught:
        for i in range(500):
            profile.clean({'doc_id': str(i), 'pack_id': 'p', 'text': f'hello world {i}'})
    assert privacy.B2_DROPS.quarantined == privacy.B2_BREAKER_MIN
    assert 'hello world' not in str(caught.value) and 'ZeroDivisionError' in str(caught.value)


def test_occasional_quarantines_and_policy_drops_do_not_trip_the_breaker(cleaner):
    def prose(text):
        if 'POISON' in text:
            raise RuntimeError('bad document')
        return cleaner._f1_prose(text)
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': 'markdown'}, broken_cleaner(cleaner, prose))
    for i in range(400):
        text = 'POISON ' + str(i) if i % 100 == 0 else '   ' if i % 7 == 0 else 'hello world ' + str(i)
        profile.clean({'doc_id': str(i), 'pack_id': 'p', 'text': text})
    assert privacy.B2_DROPS.quarantined == 4 and privacy.B2_DROPS.counts['blank-text'] > 40


def test_an_unwritable_ledger_file_does_not_abort_the_part(cleaner, tmp_path, monkeypatch):
    monkeypatch.setenv('B2_DROP_LEDGER', str(tmp_path / 'missing-folder/drops.jsonl'))
    assert profile_for('markdown', cleaner).clean({'doc_id': 'b', 'pack_id': 'p', 'text': ' '})[0] == 'drop'
    assert privacy.B2_DROPS.counts == {'blank-text': 1, 'ledger-write-failed': 1}


def test_unknown_mode_is_a_configuration_error_not_a_dropped_document(cleaner):
    with pytest.raises(ValueError):
        privacy.ExperimentalProfile({'mode': 'nope', 'syntax': 'x'}, cleaner).clean(
            {'doc_id': 'd', 'pack_id': 'p', 'text': 'hello'})


def test_drop_ledger_file_survives_worker_processes(cleaner, tmp_path, monkeypatch):
    sink = tmp_path / 'drops.jsonl'
    monkeypatch.setenv('B2_DROP_LEDGER', str(sink))
    profile_for('markdown', cleaner).clean({'doc_id': 'blank', 'pack_id': 'p', 'text': '  '})
    lines = [json.loads(line) for line in sink.read_text().splitlines()]
    assert lines == [{'chars': 2, 'doc_id': 'blank', 'pack_id': 'p', 'quarantined': False, 'reason': 'blank-text'}]


def test_email_rule_does_nothing_without_an_at_sign(cleaner):
    """The fast path in _b2_safe_emails relies on this property of the pinned rule."""
    for text in ('<li class="a">item 1</li>', 'ssh host', '```python\nx = 1\n```', 'plain text'):
        assert cleaner._f1_emails_only(text) == text


def test_real_clean_job_finishes_with_oversized_documents_and_leaks_nothing(tmp_path, monkeypatch):
    """The job-level criterion: pipeline/clean_job.py with the generated candidate cleaner completes."""
    import pyarrow.parquet as pq
    monkeypatch.chdir(tmp_path)
    docs = [d for d in corpus.mixed_batch(30, oversized=3) if d['kind'] in job_check.PACKS]
    assert any('oversized' in d['doc_id'] for d in docs)
    listing = '\n'.join(f'SMITH, John, {30 + i % 40}, 12 High Street, plumber' for i in range(60))
    docs += [dict(doc_id='stress-blank', kind='markdown', text=' \n\t'),
             dict(doc_id='stress-listing', kind='markdown', text=listing)]  # the pinned prose rule drops these
    result = job_check.run(tmp_path / 'out/job-check', docs)
    assert result['exit_code'] == 0, result['last_console_line']
    assert [p['status'] for p in result['parts']] == ['cleaned'] * 3
    assert result['output_rows'] == len(docs) - 2 and result['actions']['drop'] == 2
    for pack in job_check.PACKS.values():
        table = pq.read_table(tmp_path / f'out/job-check/job-output/train/{pack}/part-000000.parquet')
        for text in table.column('text').to_pylist():
            assert corpus.MAIL not in text and corpus.count_markers(text) == 0


@pytest.mark.parametrize('syntax,opener,trailer', [
    ('tex', '\\( x ', ''), ('tex', '\\[ x ', ''), ('markdown', '$$ x ', ''), ('html', '<code> x ', ''),
    ('tex', '\\begin{math} x ', ''), ('tex', '\\begin{verbatim} x ', ''),
    # A closer of a different kind at the end must not make every opener scan the whole page.
    ('html', '<code> x ', '</pre>'), ('tex', '\\begin{verbatim} x ', '\\end{document}'),
    ('tex', '\\begin{math} x ', '\\end{verbatim}')])
def test_thousands_of_unmatched_openers_do_not_scan_to_the_end_each_time(syntax, opener, trailer, cleaner):
    """Each unmatched opener used to scan the rest of the page: 100 KB took seconds, 300 KB about a minute."""
    openers = 60_000
    text = corpus.CONTACT + opener * openers + trailer
    profile = privacy.ExperimentalProfile({'mode': 'markup_prose', 'syntax': syntax}, cleaner)
    started = time.perf_counter()
    action, output = profile.clean({'doc_id': 'x', 'pack_id': 'p', 'text': text})
    assert time.perf_counter() - started < 5
    assert action == 'fix' and corpus.MAIL not in output and output.count(opener) == openers


def test_a_match_still_consumes_the_markup_inside_it():
    """Found by differential testing: the second <pre> must still be recognised after the first
    <code> element swallows an earlier <pre> opener, as one pass over all tags always did."""
    spans = privacy._b2_markup_spans('<code><pre></code><pre></pre>', 'html')
    assert [(a, b, kind) for a, b, kind, _, _ in spans] == [(0, 18, 'code'), (18, 29, 'code')]
