"""Prepare per-pack cleaning proposals; inventory inclusion never grants admission."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import batch_onboarding as batch
import onboarding as b2
from cleaning_trial import PIN, load_cleaner
from source_profiles import Profile, privacy_reference
from inventory_intake import REVISION as INTAKE_REVISION, identity, inventory, ranking
from review_import import DEFAULT_LEDGER, apply_reviews

ROOT = Path(__file__).resolve().parent
COVERAGE = ROOT / 'results/current/pack_coverage.csv'
OWNERSHIP = ROOT / 'results/inventory-v3/ownership_queue.csv'
PER_PACK_REVIEWERS = ['TEJASKUMAR-REDDY-J', 'aneeshads']
FULL_PR_REVIEWER = 'sourav-dhar'


def decisions(coverage=COVERAGE, *, reviews=DEFAULT_LEDGER):
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    with coverage.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r['pack_id'] for r in rows}) != len(rows):
        raise ValueError('empty coverage or duplicate pack identity')
    intake = {identity(r): r for r in inventory()}
    ranks = {identity(r): r['rank'] for r in ranking()}
    result = []
    for row in rows:
        metadata = {k: row[k] for k in b2.FIELDS}
        source_identity = row['hub_id'], row['inventory_subset'], row['dataset']
        stage = intake.get(source_identity)
        historical_metadata = dict(metadata)
        metadata_corrections = []
        if stage and metadata['license'] != stage['licence']:
            metadata_corrections.append('reconcile historical licence against current intake claim before acceptance')
        if row['pack_id'] == 'b2-nemotron-cc-v2-synthetic-translated-diverse-qa':
            metadata.update(language=None, script=None)
            metadata_corrections.append('15-language translated QA; per-language routing and ownership unresolved')
        revision_status = ('missing_intake_revision' if stage and not stage['revision'] else
                           'missing_intake_identity' if not stage else
                           'match' if stage['revision'] == row['source_revision'] else 'mismatch')
        complete = all(b2.nonblank(v) for v in metadata.values())
        profile = 'preserve-f1-v2' if row['profile'] == 'preserve-v1' else row['profile']
        privacy = privacy_reference(metadata) if complete and profile == 'preserve-f1-v2' else None
        proposal = Profile(profile, cleaner, privacy=privacy) if complete else None
        scoped = sorted(rid for rid, scope in cleaner.SCOPE.items() if row['pack_id'] in scope)
        family = cleaner._FAMILY.get(row['pack_id'])
        references = ([privacy['reference_pack']] if privacy else
                      ['math-megamath', 'math-finemath'] if profile == 'math-shared-v1' else
                      ['en-dclm', 'en-fineweb-edu', 'en-nemotroncc'] if profile == 'english-shared-v1' else [])
        result.append({
            'pack_id': row['pack_id'], 'source_key': row['source_key'], 'dataset': row['dataset'],
            'hub_id': row['hub_id'], 'revision': row['source_revision'], **metadata,
            'historical_metadata': historical_metadata, 'metadata_corrections_required': metadata_corrections,
            'historical_profile': row['profile'], 'proposed_profile': profile,
            'intake_revision': INTAKE_REVISION,
            'pretraining_use': stage['pretraining_use'] if stage else 'unresolved; not in pinned intake',
            'b2_rank': ranks.get(source_identity),
            'source_revision_matches_intake': bool(stage and stage['revision'] == row['source_revision']),
            'source_revision_status': revision_status,
            'intake_licence_claim': stage['licence'] if stage else None,
            'intake_licence_source_claim': stage['licence_source'] if stage else None,
            'intake_generator_claim': stage['generator'] if stage else None,
            'intake_provider_tokens_claim': stage['tokens_card'] if stage else None,
            'intake_p1536_tokens_B_claim': stage['tokens_p1536_B'] if stage else None,
            'terms_review_status': 'PENDING; retain source-specific generator/model and redistribution terms',
            'proposed_rule_ids': proposal.rule_ids if proposal else [],
            'reference_packs': references, 'privacy_reference': privacy,
            'coverage_limit': privacy['coverage'] if privacy else
                'shared reference-scope intersection; source-specific rules excluded' if proposal else
                'unresolved metadata/language; no executable transfer proposed',
            'transfer_status': privacy['transfer_status'] if privacy else 'candidate transfer; approval pending' if proposal else 'blocked on metadata',
            'historical_execution_status': row['status'], 'historical_blockers': row['blockers'],
            'metadata_complete': complete, 'production_family': family,
            'production_scoped_rule_ids': scoped,
            'production_dispatch': 'supported' if family and scoped else 'unsupported_passthrough',
            'gold_harm_status': 'NOT_TESTABLE', 'reviewer': '; '.join(PER_PACK_REVIEWERS),
            'per_pack_reviewers': list(PER_PACK_REVIEWERS), 'review_status': 'REQUESTED',
            'full_pr_reviewer': FULL_PR_REVIEWER, 'review_disposition': 'PENDING',
            'review_notes': '', 'adoption_approver': None,
            'approval_status': 'PENDING', 'approved_cleaner_sha256': None,
            'integration_action': 'agree actual-ID internal F1 routing and per-rule scope with cleaner owner; '
                'use explicit candidate email-only IDs (never a blanket cadj prefix); converter owns NFC; '
                'agree blank-drop implementation; verify actual-ID text/actions/rules before adoption',
            'admission_blockers': ['cleaning transfer approval', 'two-reader gold/harm',
                'production dispatch verification', 'source/stage/licence/model-term acceptance',
                'downstream dedup/F2/leak/shard acceptance'] + ([] if complete else ['resolve metadata/language'])
                + ([] if revision_status == 'match' else [revision_status]) + metadata_corrections,
            'training_admission': 'BLOCKED', 'production_ready': False,
        })
    return apply_reviews(result, reviews) if reviews is not None else result


def prepare(output, *, reviews=DEFAULT_LEDGER):
    if output.exists():
        raise ValueError('use a fresh decision output directory')
    rows = decisions(reviews=reviews)
    with OWNERSHIP.open(encoding='utf-8') as stream:
        additions = [r for r in csv.DictReader(stream) if r['new_non_indic'] == 'True']
    output.mkdir(parents=True)
    batch.save_json(output / 'pack_cleaning_decisions.json', {'cleaner_sha256': PIN, 'candidate_only': True, 'packs': rows})
    csv_rows = [{k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                 for k, v in r.items()} for r in rows]
    batch.save_csv(output / 'pack_cleaning_decisions.csv', csv_rows, list(csv_rows[0]))
    batch.save_csv(output / 'unclassified_source_queue.csv', additions, list(additions[0]))
    summary = {'pack_rows': len(rows), 'metadata_complete': sum(r['metadata_complete'] for r in rows),
        'production_dispatch': dict(Counter(r['production_dispatch'] for r in rows)),
        'proposal_coverage': dict(Counter(r['coverage_limit'] for r in rows)),
        'approved_packs': 0, 'training_admission': 'BLOCKED', 'additional_non_indic_source_rows': len(additions),
        'per_pack_reviewers': PER_PACK_REVIEWERS, 'full_pr_reviewer': FULL_PR_REVIEWER,
        'review_status': 'IMPORTED_VOTES; FINAL_DECISIONS_PENDING' if reviews is not None else 'REQUESTED',
        'review_status_counts': dict(Counter(r['review_status'] for r in rows)),
        'review_agreement_counts': dict(Counter(r.get('review_agreement', 'NOT_IMPORTED') for r in rows)),
        'additional_source_note': '14 source/domain rows outside the original 35, including seven held rows; no pack IDs or execution invented.',
        'held_additional_source_rows': sum(r['pretraining_use'].startswith('held') for r in additions),
        'intake_revision': INTAKE_REVISION,
        'coverage_sha256': b2.sha256(COVERAGE), 'ownership_sha256': b2.sha256(OWNERSHIP), 'cleaner_sha256': PIN,
        'production_ready': False}
    batch.save_json(output / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reviews', type=Path, default=DEFAULT_LEDGER,
                   help='Pinned review ledger; votes remain separate from final decisions')
    p.add_argument('--without-reviews', action='store_true', help='Generate a diagnostic baseline without importing votes')
    a = p.parse_args()
    print(json.dumps(prepare(a.out, reviews=None if a.without_reviews else a.reviews)))
