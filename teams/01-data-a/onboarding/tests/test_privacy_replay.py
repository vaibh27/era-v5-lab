"""Pinned F1 transfer controls and cache-integrity refusals."""
import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleaning_trial import load_cleaner
from source_profiles import Profile, privacy_reference

PRIVATE_EMAIL = '@'.join(('jane.doe', 'gmail.com'))
EXEMPT_EMAIL = '@'.join(('person', 'example.net'))
PUBLIC_EMAIL = '@'.join(('support', 'company.com'))


@pytest.fixture(scope='module')
def cleaner():
    return load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')


@pytest.mark.parametrize('language,reference', [('cpp', 'code-cpp'), ('go', 'code-go'),
    ('java', 'code-java'), ('javascript', 'code-js-ts'), ('typescript', 'code-js-ts'),
    ('python', 'code-python'), ('rust', 'code-rust')])
def test_code_dispatch_and_privacy_controls(cleaner, language, reference):
    privacy = privacy_reference({'lane': 'code', 'language': language})
    assert privacy['reference_pack'] == reference
    profile = Profile('preserve-f1-v2', cleaner, privacy=privacy)
    positive = ('#' if language == 'python' else '//') + ' Contact: ' + PRIVATE_EMAIL + '\n'
    doc = {'doc_id': 'synthetic', 'pack_id': 'b2-synthetic', 'lang_label': language, 'text': positive}
    original = copy.deepcopy(doc)
    action, text = profile.clean(doc)
    assert action == 'fix' and '<EMAIL>' in text
    assert profile.clean(dict(doc, text=text), count=False) == ('keep', text)
    assert doc == original
    negative = positive.replace('gmail.com', 'example.net')
    assert profile.clean(dict(doc, text=negative)) == ('keep', negative)


@pytest.mark.parametrize('lane,language', [('code-adjacent', 'mixed'), ('code', 'lean'), ('science', 'en')])
def test_prose_and_proposed_email_transfer(cleaner, lane, language):
    privacy = privacy_reference({'lane': lane, 'language': language})
    profile = Profile('preserve-f1-v2', cleaner, privacy=privacy)
    positive = 'Contact: ' + PRIVATE_EMAIL
    doc = {'doc_id': 'synthetic', 'pack_id': 'b2-synthetic', 'lang_label': language, 'text': positive}
    assert profile.clean(doc) == ('fix', 'Contact: <EMAIL>')
    for safe in ['Contact: ' + EXEMPT_EMAIL, 'Contact: ' + PUBLIC_EMAIL]:
        assert profile.clean(dict(doc, text=safe)) == ('keep', safe)
    if lane != 'science':
        assert 'proposed' in privacy['transfer_status']
        phone = 'Phone: +1 212-555-0199'
        assert profile.clean(dict(doc, text=phone)) == ('keep', phone)


def test_code_unicode_and_expression_preservation(cleaner):
    profile = Profile('preserve-f1-v2', cleaner, privacy=privacy_reference({'lane': 'code', 'language': 'python'}))
    raw = 'def f():\n    x = 555-010-0199\n    return "cafe\u0301 ﬁ Ａ x² \\alpha a\u200db\u200cc"\n'
    doc = {'doc_id': 'synthetic', 'pack_id': 'b2-synthetic', 'lang_label': 'python', 'text': raw}
    retained, report = profile.run([doc, dict(doc, doc_id='blank', text='  ')])
    assert retained[0]['text'] == raw.replace('cafe\u0301', 'café')
    assert retained[0]['pack_id'] == doc['pack_id'] and retained[0]['lang_label'] == 'python'
    assert report['actions'] == {'keep': 0, 'fix': 1, 'drop': 1}
    assert report['second_pass_changes'] == 0 and report['gold_harm_status'] == 'NOT_TESTABLE'


def test_reference_scope_refused(cleaner):
    with pytest.raises(ValueError, match='explicit reference'):
        Profile('preserve-f1-v2', cleaner)
    with pytest.raises(ValueError, match='explicit reference'):
        Profile('preserve-f1-v2', cleaner, privacy={'reference_pack': 'cadj-notebooks'})
    with pytest.raises(ValueError, match='parser mismatch'):
        Profile('preserve-f1-v2', cleaner, privacy={'reference_pack': 'code-python', 'lang_label': 'en'})


def test_cached_replay_reproducibility_and_tamper_refusal(tmp_path, monkeypatch):
    import csv
    import json
    import batch_onboarding as batch
    import onboarding as b2
    import privacy_replay as replay
    from test_batch_onboarding import unit_catalog

    def sample(*args, **kwargs):
        return [{'text': 'Contact: ' + PRIVATE_EMAIL}, {'text': 'x² ﬁ Ａ a\u200db\u200cc'}], {
            'asset_path': 'data/train.parquet', 'remote_bytes_read': 100, 'remote_asset_bytes': 1000}
    monkeypatch.setattr(batch, 'remote_rows', sample)
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps(unit_catalog()))
    batch.run(catalog, tmp_path / 'cache', tmp_path / 'prior', limit=2)
    old = b2.read_json(tmp_path / 'prior/b2-unit.json')
    coverage = tmp_path / 'coverage.csv'
    row = {'profile': 'preserve-v1', 'status': 'executed_candidate', 'pack_id': 'b2-unit',
           'evidence_path': str(tmp_path / 'prior/source_evidence.json'),
           'source_revision': old['revision'], **old['metadata']}
    with coverage.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    def no_remote(*args, **kwargs):
        raise AssertionError('replay attempted remote read')
    monkeypatch.setattr(batch, 'remote_rows', no_remote)
    refreshed = batch.run(catalog, tmp_path / 'batch-v2', tmp_path / 'batch-v2-evidence',
                          limit=2, reuse_data=tmp_path / 'cache', privacy_v2=True)
    assert refreshed['pack_statuses'] == {'executed_candidate': 1}
    assert b2.read_json(tmp_path / 'batch-v2-evidence/b2-unit.json')['cleaning']['profile'] == 'preserve-f1-v2'
    caches = {row['evidence_path']: tmp_path / 'cache'}
    for name in ('one', 'two'):
        summary = replay.replay(coverage, caches, tmp_path / name, tmp_path / (name + '-evidence'))
        assert summary['actions'] == {'keep': 1, 'fix': 1, 'drop': 0}
        assert summary['remote_bytes_read'] == 0
    assert (tmp_path / 'one/b2-unit/manifest.json').read_bytes() == (tmp_path / 'two/b2-unit/manifest.json').read_bytes()
    assert (tmp_path / 'one-evidence/summary.json').read_bytes() == (tmp_path / 'two-evidence/summary.json').read_bytes()
    assert not list((tmp_path / 'one-evidence').glob('b2-*.json'))
    assert len(b2.read_json(tmp_path / 'one-evidence/pack_reports.json')['packs']) == 1
    with pytest.raises(ValueError, match='fresh'):
        replay.replay(coverage, caches, tmp_path / 'one', tmp_path / 'new-evidence')
    manifest = tmp_path / 'cache/b2-unit/converted/manifest.json'
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(ValueError, match='manifest hash'):
        replay.replay(coverage, caches, tmp_path / 'bad', tmp_path / 'bad-evidence')
    assert not (tmp_path / 'bad').exists()
