"""Import pinned independent proposal votes; never infer adoption or human gold."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from cleaning_trial import PIN

ROOT = Path(__file__).resolve().parent
DEFAULT_LEDGER = ROOT / 'results/review-import-v1/review_ledger.json'
REVIEW_FIELDS = {'reviewer', 'review_status', 'review_disposition', 'review_notes'}
VOTES = {'PROCEED_TO_INTEGRATION_CANDIDATE', 'CHANGES_NEEDED', 'BLOCKED'}
SUBJECT_FIELDS = ('pack_id', 'source_key', 'hub_id', 'revision', 'language', 'script',
    'domain', 'lane', 'license', 'license_source', 'proposed_profile', 'proposed_rule_ids',
    'reference_packs', 'privacy_reference', 'coverage_limit', 'intake_revision',
    'intake_licence_claim', 'intake_licence_source_claim', 'intake_generator_claim')
JSON_FIELDS = {'proposed_rule_ids', 'reference_packs', 'privacy_reference'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def subject(row, cleaner_sha256=PIN):
    values = {}
    for key in SUBJECT_FIELDS:
        value = row[key]
        if key in JSON_FIELDS and isinstance(value, str):
            value = json.loads(value) if value else None
        values[key] = None if value == '' else value
    return digest({'cleaner_sha256': cleaner_sha256, 'proposal': values})


def read_csv(path, expected_sha, expected_blob=None, *, display_transform=None, source_sha256=None):
    if sha(path) != expected_sha:
        raise ValueError('review CSV hash mismatch')
    raw = Path(path).read_bytes()
    if display_transform is not None:
        if display_transform != 'synthetic-login-display-v1' or not expected_blob or not source_sha256:
            raise ValueError('unsupported or unpinned review display transform')
        markers = re.findall(rb'(?<![A-Za-z0-9._%+-])(?:postgres|token|git) \[at\] ', raw)
        if len(markers) != raw.count(b' [at] '):
            raise ValueError('display transform is limited to declared synthetic system logins')
        # Only synthetic system-login examples use this reserved display marker.
        # Reversing it verifies the exact upstream bytes, not just parsed values.
        raw = raw.replace(b' [at] ', b'@')
    if source_sha256 and hashlib.sha256(raw).hexdigest() != source_sha256:
        raise ValueError('review source SHA-256 mismatch')
    if expected_blob:
        if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != expected_blob:
            raise ValueError('review CSV Git blob mismatch')
    reader = csv.DictReader(io.StringIO(Path(path).read_text(encoding='utf-8')))
    rows = list(reader)
    if (not rows or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or any(None in row or any(v is None for v in row.values()) for row in rows)
            or len({r['pack_id'] for r in rows}) != len(rows)):
        raise ValueError('malformed review CSV or duplicate pack IDs')
    return reader.fieldnames, rows


def import_reviews(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    if output.exists():
        raise ValueError('use a fresh review import directory')
    manifest = json.loads(manifest_path.read_text())
    baseline_spec = manifest['baseline']
    baseline_file = manifest_path.parent / baseline_spec['path']
    fields, baseline = read_csv(baseline_file, baseline_spec['sha256'])
    if not re.fullmatch('[0-9a-f]{40}', baseline_spec['commit']):
        raise ValueError('review baseline requires a full commit pin')
    cleaner_pin = baseline_spec['cleaner_sha256']
    if not re.fullmatch('[0-9a-f]{64}', cleaner_pin):
        raise ValueError('review baseline requires a cleaner pin')
    expected = manifest['expected_reviewers']
    if len(expected) != len(set(expected)) or not expected:
        raise ValueError('duplicate or missing expected reviewers')
    packs = {r['pack_id']: {'pack_id': r['pack_id'], 'subject_sha256': subject(r, cleaner_pin),
                           'votes': [], 'final_decision': 'PENDING'} for r in baseline}
    sources, reviewers = [], set()
    for spec in manifest['sources']:
        reviewer = spec['reviewer']
        if reviewer not in expected or reviewer in reviewers:
            raise ValueError('unexpected or duplicate reviewer submission')
        reviewers.add(reviewer)
        if (spec['reviewed_commit'] != baseline_spec['commit']
                or not re.fullmatch('[0-9a-f]{40}', spec['head_commit'])):
            raise ValueError('review baseline/head commit mismatch')
        snapshot = manifest_path.parent / spec['path']
        columns, rows = read_csv(snapshot, spec['sha256'], spec.get('source_blob'),
            display_transform=spec.get('display_transform'), source_sha256=spec.get('source_sha256'))
        if columns != fields or [r['pack_id'] for r in rows] != list(packs):
            raise ValueError('review changed columns, pack identities or row order')
        for original, reviewed in zip(baseline, rows):
            if any(original[k] != reviewed[k] for k in fields if k not in REVIEW_FIELDS):
                raise ValueError('review altered evidence or approval fields')
            if all(original[k] == reviewed[k] for k in REVIEW_FIELDS):
                continue
            note = reviewed['review_notes'].strip()
            explicit = reviewed['review_disposition']
            proposed = re.findall(r'\bProposed:\s*([A-Z_]+)', note)
            if len(proposed) > 1 or (proposed and proposed[0] not in VOTES):
                raise ValueError('ambiguous or invalid proposed vote')
            vote = proposed[0] if proposed else explicit
            if (vote not in VOTES or not note
                    or (proposed and explicit not in ('PENDING', vote))
                    or reviewed['reviewer'] not in (original['reviewer'], reviewer)):
                raise ValueError('missing/conflicting review vote, attribution or notes')
            packs[original['pack_id']]['votes'].append({
                'reviewer': reviewer, 'disposition': vote, 'notes': note,
                'submission_status': reviewed['review_status'],
                'reviewed_commit': spec['reviewed_commit'], 'head_commit': spec['head_commit'],
                'pull_request': spec['pull_request'], 'snapshot_sha256': spec['sha256']})
        sources.append(dict(spec, path=Path(spec['path']).name))
    document = {'schema_version': 1, 'baseline_commit': baseline_spec['commit'],
        'cleaner_sha256': cleaner_pin,
        'baseline_sha256': baseline_spec['sha256'], 'expected_reviewers': expected,
        'sources': sources, 'packs': list(packs.values()), 'approval_status': 'PENDING',
        'training_admission': 'BLOCKED'}
    comparison, summary = compare(document)
    output.mkdir(parents=True)
    save_json(output / 'review_ledger.json', document)
    save_json(output / 'summary.json', summary)
    with (output / 'review_comparison.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(comparison)
    return summary


def save_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write('\n')


def load_ledger(path):
    ledger = json.loads(Path(path).read_text())
    expected = ledger['expected_reviewers']
    if ledger.get('schema_version') != 1 or len(expected) != len(set(expected)):
        raise ValueError('invalid review ledger schema/reviewers')
    packs = ledger['packs']
    if len({r['pack_id'] for r in packs}) != len(packs):
        raise ValueError('duplicate ledger pack')
    for row in packs:
        votes = row['votes']
        if (row['final_decision'] != 'PENDING'
                or len({v['reviewer'] for v in votes}) != len(votes)
                or any(v['reviewer'] not in expected or v['disposition'] not in VOTES
                       or v['reviewed_commit'] != ledger['baseline_commit'] for v in votes)):
            raise ValueError('invalid ledger vote or automatic final decision')
    return ledger


def agreement(votes, expected):
    if {v['reviewer'] for v in votes} != set(expected):
        return 'AWAITING_REVIEW'
    return 'AGREEMENT' if len({v['disposition'] for v in votes}) == 1 else 'DISAGREEMENT'


def compare(ledger):
    rows = []
    expected = ledger['expected_reviewers']
    for pack in ledger['packs']:
        votes = {v['reviewer']: v for v in pack['votes']}
        row = {'pack_id': pack['pack_id']}
        for reviewer in expected:
            row[reviewer + '_vote'] = votes.get(reviewer, {}).get('disposition', 'NOT_REVIEWED')
            row[reviewer + '_notes'] = votes.get(reviewer, {}).get('notes', '')
        row.update(agreement=agreement(pack['votes'], expected), final_decision='PENDING')
        rows.append(row)
    summary = {'pack_rows': len(rows), 'agreement': dict(Counter(r['agreement'] for r in rows)),
        'reviewer_votes': {name: dict(Counter(v['disposition'] for p in ledger['packs']
            for v in p['votes'] if v['reviewer'] == name)) for name in expected},
        'baseline_commit': ledger['baseline_commit'], 'final_decisions': {'PENDING': len(rows)},
        'gold_harm_status': 'NOT_ESTABLISHED_BY_PROPOSAL_REVIEW', 'training_admission': 'BLOCKED'}
    return rows, summary


def apply_reviews(rows, path, *, cleaner_sha256=PIN):
    ledger = load_ledger(path)
    by_pack = {p['pack_id']: p for p in ledger['packs']}
    if set(by_pack) != {r['pack_id'] for r in rows}:
        raise ValueError('review ledger does not cover the decision identities')
    for row in rows:
        reviewed = by_pack[row['pack_id']]
        matches = (cleaner_sha256 == ledger['cleaner_sha256']
                   and subject(row, cleaner_sha256) == reviewed['subject_sha256'])
        row['review_subject_matches'] = matches
        row['review_votes'] = [dict(v, applicable=matches) for v in reviewed['votes']]
        row['review_agreement'] = agreement(reviewed['votes'], ledger['expected_reviewers'])
        row['review_status'] = ('RECONCILIATION_REQUIRED' if matches else 'REVIEW_SUBJECT_CHANGED')
        if not reviewed['votes'] or row['review_agreement'] == 'AWAITING_REVIEW':
            row['review_status'] = 'AWAITING_REVIEW' if matches else 'REVIEW_SUBJECT_CHANGED'
        for reviewer in ledger['expected_reviewers']:
            vote = next((v for v in reviewed['votes'] if v['reviewer'] == reviewer), {})
            row[reviewer + '_vote'] = vote.get('disposition', 'NOT_REVIEWED')
            row[reviewer + '_notes'] = vote.get('notes', '')
        # Individual votes remain historical evidence, never final dispositions.
        row['review_disposition'] = 'PENDING'
        row['review_ledger_sha256'] = sha(path)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(import_reviews(args.manifest, args.out), sort_keys=True))
