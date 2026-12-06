"""Independent reviewer votes survive regeneration without granting approval."""
import copy
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cleaning_decisions
import review_import as reviews
from cleaning_trial import PIN


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def manifest(tmp_path):
    with (ROOT / 'results/cleaning-decisions-v2/pack_cleaning_decisions.csv').open() as stream:
        base = list(csv.DictReader(stream))[:2]
    write_csv(tmp_path / 'base.csv', base)
    entries = []
    for name in ['TEJASKUMAR-REDDY-J', 'aneeshads']:
        rows = copy.deepcopy(base)
        rows[0].update(review_notes='Proposed: CHANGES_NEEDED. Check the masking spans.',
                       review_status='IN_REVIEW')
        path = tmp_path / (name + '.csv')
        write_csv(path, rows)
        entries.append({'reviewer': name, 'path': path.name, 'sha256': reviews.sha(path),
            'reviewed_commit': 'b' * 40, 'head_commit': 'a' * 40,
            'pull_request': 'https://example.net/review'})
    doc = {'baseline': {'path': 'base.csv', 'sha256': reviews.sha(tmp_path / 'base.csv'),
                        'commit': 'b' * 40, 'cleaner_sha256': PIN},
           'expected_reviewers': ['TEJASKUMAR-REDDY-J', 'aneeshads'], 'sources': entries}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(doc))
    return path, doc, base


def test_pinned_reviews_cover_both_independent_votes(tmp_path):
    result = reviews.import_reviews(ROOT / 'reviews/import_manifest.json', tmp_path / 'imported')
    assert result['agreement'] == {'AGREEMENT': 56, 'DISAGREEMENT': 111}
    assert sum(result['reviewer_votes']['aneeshads'].values()) == 167
    assert sum(result['reviewer_votes']['TEJASKUMAR-REDDY-J'].values()) == 167
    assert result['final_decisions'] == {'PENDING': 167}
    assert result['training_admission'] == 'BLOCKED'
    rows = cleaning_decisions.decisions(reviews=tmp_path / 'imported/review_ledger.json')
    assert all(r['review_disposition'] == 'PENDING' and r['approval_status'] == 'PENDING'
               and r['gold_harm_status'] == 'NOT_TESTABLE' for r in rows)
    assert all(not r['review_subject_matches'] for r in rows)
    assert all(not v['applicable'] for r in rows for v in r['review_votes'])
    translated = next(r for r in rows if 'translated-diverse-qa' in r['pack_id'])
    assert len(translated['review_votes']) == 2
    assert all(not v['applicable'] for v in translated['review_votes'])


@pytest.mark.parametrize('change', ['approval', 'identity', 'order', 'duplicate', 'hash', 'blob', 'commit', 'reviewer', 'ambiguous'])
def test_invalid_review_imports_fail_before_output(manifest, tmp_path, change):
    path, doc, base = manifest
    entry = doc['sources'][0]
    file = tmp_path / entry['path']
    rows = list(csv.DictReader(file.open()))
    if change == 'approval': rows[0]['approval_status'] = 'APPROVED'
    elif change == 'identity': rows[0]['hub_id'] = 'different/source'
    elif change == 'order': rows.reverse()
    elif change == 'duplicate': rows[1]['pack_id'] = rows[0]['pack_id']
    elif change == 'commit': entry['reviewed_commit'] = 'c' * 40
    elif change == 'reviewer': doc['sources'][1]['reviewer'] = entry['reviewer']
    elif change == 'blob': entry['source_blob'] = '0' * 40
    elif change == 'ambiguous': rows[0]['review_notes'] += ' Proposed: BLOCKED.'
    elif change == 'hash': file.write_text(file.read_text() + '\n')
    if change not in ('hash', 'commit', 'reviewer'):
        write_csv(file, rows)
        entry['sha256'] = reviews.sha(file)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        reviews.import_reviews(path, tmp_path / 'invalid')
    assert not (tmp_path / 'invalid').exists()


def test_cleaner_and_subject_changes_retain_but_invalidate_votes(manifest, tmp_path):
    path, doc, base = manifest
    reviews.import_reviews(path, tmp_path / 'import')
    ledger = tmp_path / 'import/review_ledger.json'
    rows = reviews.apply_reviews(copy.deepcopy(base), ledger, cleaner_sha256='d' * 64)
    assert all(not r['review_subject_matches'] for r in rows)
    assert rows[0]['review_votes'] and all(not v['applicable'] for v in rows[0]['review_votes'])
    base[0]['language'] = 'changed'
    rows = reviews.apply_reviews(base, ledger)
    assert not rows[0]['review_subject_matches'] and rows[1]['review_subject_matches']
    assert rows[0]['review_disposition'] == 'PENDING'


def test_regeneration_keeps_review_notes_and_csv_json_agree(tmp_path):
    cleaning_decisions.prepare(tmp_path / 'one')
    cleaning_decisions.prepare(tmp_path / 'two')
    for file in (tmp_path / 'one').iterdir():
        assert file.read_bytes() == (tmp_path / 'two' / file.name).read_bytes()
    document = json.loads((tmp_path / 'one/pack_cleaning_decisions.json').read_text())
    with (tmp_path / 'one/pack_cleaning_decisions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for typed, flat in zip(document['packs'], rows):
        assert json.loads(flat['review_votes']) == typed['review_votes']
        assert flat['aneeshads_notes'] == typed['aneeshads_notes']
        assert flat['TEJASKUMAR-REDDY-J_vote'] == typed['TEJASKUMAR-REDDY-J_vote']
        assert flat['review_disposition'] == 'PENDING'


def test_ledger_cannot_promote_votes_to_final_decisions(manifest, tmp_path):
    path, doc, base = manifest
    reviews.import_reviews(path, tmp_path / 'import')
    ledger = tmp_path / 'import/review_ledger.json'
    data = json.loads(ledger.read_text())
    data['packs'][0]['final_decision'] = 'PROCEED_TO_INTEGRATION_CANDIDATE'
    ledger.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='automatic final decision'):
        reviews.load_ledger(ledger)


def test_synthetic_login_display_verifies_exact_original_bytes(tmp_path):
    raw = ('pack_id,review_notes\nb2-unit,psql ' + '@'.join(('postgres', 'db.internal.io')) + '\n').encode()
    safe = raw.replace(b'@', b' [at] ')
    path = tmp_path / 'display.csv'
    path.write_bytes(safe)
    import hashlib
    source_sha = hashlib.sha256(raw).hexdigest()
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    _, rows = reviews.read_csv(path, reviews.sha(path), blob,
        display_transform='synthetic-login-display-v1', source_sha256=source_sha)
    assert ' [at] ' in rows[0]['review_notes']
    with pytest.raises(ValueError, match='source SHA-256'):
        reviews.read_csv(path, reviews.sha(path), blob,
            display_transform='synthetic-login-display-v1', source_sha256='0' * 64)
    with pytest.raises(ValueError, match='Git blob'):
        reviews.read_csv(path, reviews.sha(path), '0' * 40,
            display_transform='synthetic-login-display-v1', source_sha256=source_sha)
    path.write_bytes(safe.replace(b'postgres', b'person'))
    with pytest.raises(ValueError, match='synthetic system logins'):
        reviews.read_csv(path, reviews.sha(path), blob,
            display_transform='synthetic-login-display-v1', source_sha256=source_sha)


def test_completed_review_keeps_prior_snapshot_and_tracks_revised_bottom_votes():
    old_path = ROOT / 'reviews/snapshots/pr93_2a9a4725.csv'
    _, old = reviews.read_csv(old_path, '445c9bfdf1582b8e259070bcdcbcfa8811b8883632e8742348e4acd07523202f',
        '71f634dbec11ad32e38c4722957b44e6f8838977')
    spec = json.loads((ROOT / 'reviews/import_manifest.json').read_text())['sources'][0]
    _, new = reviews.read_csv(ROOT / 'reviews' / spec['path'], spec['sha256'], spec['source_blob'],
        display_transform=spec['display_transform'], source_sha256=spec['source_sha256'])
    assert sum(bool(r['review_notes']) for r in old) == 84
    assert sum(bool(r['review_notes']) for r in new) == 167
    changed = [(a, b) for a, b in zip(old[83:], new[83:]) if a['review_disposition'] != b['review_disposition']]
    assert len(changed) == 9
    assert all(a['review_disposition'] == 'PROCEED_TO_INTEGRATION_CANDIDATE'
               and b['review_disposition'] == 'CHANGES_NEEDED' for a, b in changed)
