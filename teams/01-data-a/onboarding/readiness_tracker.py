"""Generate an unapproved readiness baseline from pinned historical proposals.

Offline only. Never authorizes acquisition, execution or training admission.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROPOSAL = ROOT / 'results/integration-proposal-v1/proposal.json'
GATES = ('metadata_terms', 'special_tokens', 'representative_sampling', 'cleaner_reliability',
         'gold_harm', 'conversion', 'dispatch_downstream')
APPROVALS = ('source_selection', 'acquisition', 'cleaner_adoption',
             'production_execution', 'training_admission')


def build(proposal_path=PROPOSAL):
    raw = proposal_path.read_bytes()
    proposal = json.loads(raw)
    packs = proposal['packs']
    ids = [p['pack_id'] for p in packs]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('empty or duplicate candidate pack IDs')
    return {
        'schema_version': 1, 'status': 'DRAFT_UNAPPROVED',
        'scope': 'historical 167-pack B2 baseline; additional inventory mappings pending prd3',
        'baseline_commit': '04ab00563e7a3f577fc2711904723bb1af89700d',
        'historical_input': {
            'path': proposal_path.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(raw).hexdigest(),
        },
        'packs': [{
            'pack_id': p['pack_id'],
            'historical': {key: p[key] for key in (
                'historical_execution_status', 'selection', 'review_agreement',
                'review_disposition', 'review_subject_matches')},
            'implementation_revision': None,
            'gates': {gate: {'status': 'PENDING', 'evidence': [], 'blockers': [
                'Current implementation evidence and owner review required.']}
                for gate in GATES},
            'approvals': {gate: {'status': 'PENDING', 'decision_reference': None}
                          for gate in APPROVALS},
        } for p in sorted(packs, key=lambda p: p['pack_id'])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    expected = json.dumps(build(), indent=2, sort_keys=True) + '\n'
    if args.check:
        if args.out.read_text() != expected:
            raise SystemExit('readiness baseline differs; inspect changes before regeneration')
    else:
        # Avoid overwriting future owner assessments or decision references.
        with args.out.open('x') as stream:
            stream.write(expected)


if __name__ == '__main__':
    main()
