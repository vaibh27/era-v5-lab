"""Route pinned #959 ownership, stage eligibility and priorities; preserve pilot history."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import batch_onboarding as batch
import onboarding as b2
from evidence_files import pack_reports
from reconcile_inventory import CURRENT_FILE, current_inventory
from inventory_intake import (BASE_URL, F2_STATUS, INVENTORY_BLOB as BLOB,
    INVENTORY_FILE as SNAPSHOT, RANKING_BLOB, RANKING_FILE, REVISION, identity, inventory, ranking)

ROOT = Path(__file__).resolve().parent
CARD_ONLY_HUBS = {'nvidia/Nemotron-Pretraining-Code-v1', 'nvidia/Nemotron-CC-v2',
                 'nvidia/Nemotron-Pretraining-SFT-v1'}


def handoff(output, privacy_evidence=None):
    if output.exists():
        raise ValueError('use a fresh handoff directory')
    rows = inventory()
    priorities = ranking(rows=rows)
    ranks = {identity(r): (i + 1, r) for i, r in enumerate(priorities)}
    historical = {identity(r) for r in current_inventory(CURRENT_FILE.read_bytes())}
    with (ROOT / 'results/current/source_coverage.csv').open() as stream:
        coverage = list(csv.DictReader(stream))
    privacy = {}
    if privacy_evidence:
        for report in pack_reports(privacy_evidence):
            privacy.setdefault(report['source_key'], []).append(report)
    queue, non_indic, eligible, held = [], [], [], []
    for row in rows:
        indic = row['part'] == 'Indic'
        old = identity(row) in historical
        stage_eligible = row['pretraining_use'].startswith('eligible')
        rank_position, rank = ranks.get(identity(row), (None, {}))
        stage = ('Data B task 4 classification' if indic else
                 'held for post-training; excluded from pretraining execution' if not stage_eligible else
                 'pretraining candidate; acceptance pending')
        observed = [r for r in coverage if (r['hub_id'], r['inventory_subset'], r['dataset']) == identity(row)]
        observed = observed[0] if len(observed) == 1 else None
        evidence = privacy.get(observed['source_key'], []) if observed else []
        card_only = row['hub_id'] in CARD_ONLY_HUBS and bool(row['tokens_card']) and not row['tokens_p1536_B']
        action = ('route to Data B/Team 10; no Data A acquisition' if indic else
            'exclude from pretraining; retain post-training routing' if not stage_eligible else
            'wait for existing authorized access and schema/content retrieval review' if rank.get('rank') == 'after access' else
            'reuse matching cached pilots; prioritize cleaning review and dispatch integration' if observed else
            'inspect pinned Parquet schema and define code/reasoning text mapping' if row['dataset'] == 'OpenCodeReasoning-2' else
            'inspect nested messages schema and define explicit math text mapping' if row['dataset'] == 'Nemotron-SFT-Math-v4' else
            'verify existing access; prepare JSON-array and tool-call mapping' if row['dataset'] == 'xlam-function-calling-60k' else
            'classify acquisition/schema and source-specific cleaning; no new execution yet')
        record = {'dataset': row['dataset'], 'hub_id': row['hub_id'], 'subset': row['subset'],
            'part': row['part'], 'revision': row['revision'],
            'inventory_revision': REVISION, 'inventory_blob': BLOB,
            'inventory_url': BASE_URL + 'new_sources_preliminary.csv',
            'owner': 'Data B task 4 (#1037)' if indic else 'Data A B2 (#974)',
            'historical_35': old, 'new_non_indic': not indic and not old,
            'pretraining_use': row['pretraining_use'], 'stage_eligibility': stage,
            'pretraining_execution_candidate': not indic and stage_eligible,
            'b2_rank': rank.get('rank', ''), 'rank_position': rank_position,
            'rank_net_new_tokens_B': rank.get('net_new_tokens_B', ''),
            'rank_url': BASE_URL + 'b2_candidates.csv' if rank else '',
            'next_local_action': action,
            'classification_priority': 'Data B queue' if indic else
                'held; no pretraining execution' if not stage_eligible else
                'ranked B2 queue' if rank else 'eligible candidate outside short-lane priority queue',
            'licence_claim': row['licence'], 'licence_source_claim': row['licence_source'],
            'lab_rule_1_claim': row['lab_rule_1'], 'g10_rule_check_claim': row['g10_rule_check'],
            'licence_verification': 'inventory claim; pinned terms, attribution and licence-table review pending',
            'generator': row['generator'], 'model_terms': 'generator/model terms require source-specific review',
            'terms_review_status': 'PENDING; NVIDIA card flags Qwen/DeepSeek redistribution/use terms; Team 10/TSAI decision required' if card_only else 'source-specific terms review pending',
            'access': row['access'], 'format': row['format'],
            'revision_date_claim': row['revision_date'],
            'p1536_tokens_B_claim': row['tokens_p1536_B'], 'provider_card_tokens_claim': row['tokens_card'],
            'provider_card_only': card_only,
            'token_count_basis': 'unmeasured p1536; NVIDIA tokenizer card placeholder, not measured supply' if card_only else
                'inventory p1536 estimate; not acceptance or verified unique supply' if row['tokens_p1536_B'] else 'no measured p1536 count',
            'provider_card_data_note': 'card/Hub-tag metadata only; data files remain gated (403); schema not inspected by B2' if card_only else '',
            'adds_new_supply': row['adds_new_supply'], 'overlaps_with': row['overlaps_with'],
            'execution_status': observed['status'] if observed else 'not executed by Data A B2',
            'historical_evidence_revision': observed['source_revision'] if observed else '',
            'evidence_revision_matches_inventory': bool(observed and observed['source_revision'] == row['revision']),
            'evidence_path': observed['evidence_path'] if observed else '',
            'privacy_replayed_packs': len(evidence),
            'cleaning_status': 'preserve-f1-v2 cached candidate replay; transfer approval pending' if evidence else
                'historical candidate evidence; see coverage' if old else 'not evaluated',
            'provenance_gate': 'immutable asset identity, original ordinals, stable IDs, attribution, url/source and manifest/part hashes',
            'downstream_gates': 'stage/source acceptance; licence/model terms; cleaning transfer and two-reader gold/harm; canonical IDs; text_hash=true; exact/MinHash dedup; adopted F2 and leak checks; pack-table/shards; consumer acceptance',
            'f2_status': F2_STATUS, 'accepted': False, 'production_ready': False}
        queue.append(record)
        if not indic:
            non_indic.append(record)
            (eligible if stage_eligible else held).append(record)
    ranked = [next(r for r in queue if identity(r) == identity(p)) for p in priorities]
    if (len(non_indic) != 49 or len(eligible) != 42 or len(held) != 7
            or sum(r['new_non_indic'] for r in queue) != 14 or len(ranked) != 21):
        raise ValueError('ownership/eligibility/ranking reconciliation failed')
    output.mkdir(parents=True)
    card_rows = [r for r in queue if r['provider_card_only']]
    if len(card_rows) != 6 or any(r['p1536_tokens_B_claim'] or r['rank_net_new_tokens_B'] for r in card_rows):
        raise ValueError('provider card placeholders must remain outside measured supply/rank tokens')
    for name, records in [('ownership_queue.csv', queue), ('data_a_source_candidates.csv', non_indic),
                          ('eligible_source_v2_candidates.csv', eligible), ('held_post_training.csv', held),
                          ('ranked_execution_queue.csv', ranked),
                          ('new_source_preparation.csv', [r for r in eligible if r['new_non_indic']]),
                          ('gated_card_metadata.csv', card_rows)]:
        batch.save_csv(output / name, records, list(queue[0]))
    batch.save_json(output / 'summary.json', {
        'inventory_revision': REVISION, 'inventory_blob': BLOB, 'inventory_sha256': b2.sha256(SNAPSHOT),
        'upstream_inventory_sha256': hashlib.sha256(SNAPSHOT.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest(),
        'ranking_blob': RANKING_BLOB, 'ranking_sha256': b2.sha256(RANKING_FILE),
        'upstream_ranking_sha256': hashlib.sha256(RANKING_FILE.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest(),
        'tracked_rows': len(queue), 'data_b_indic_rows': 32, 'data_a_non_indic_rows': len(non_indic),
        'pretraining_candidate_rows': len(eligible), 'held_non_indic_rows': len(held),
        'historical_rows': 35, 'new_non_indic_rows': 14, 'ranked_source_rows': len(ranked),
        'ranked_new_to_b2_rows': sum(r['new_non_indic'] for r in ranked),
        'ranked_new_to_b2_datasets': len({r['hub_id'] for r in ranked if r['new_non_indic']}),
        'provider_card_only_rows': len(card_rows),
        'provider_card_only_repositories': len({r['hub_id'] for r in card_rows}),
        'provider_counts_added_to_measured_supply': False,
        'next_new_ranked_source': 'OpenCodeReasoning-2; schema/mapping and terms preparation only',
        'count_note': '79 to 81 splits one held OpenThoughts3 row into three domains; not two new eligible sources.',
        'north_east_inventory': {'rows': 83, 'owner': 'Data B / Team 10 stage routing',
            'eligible_labels': 57, 'sft_only_labels': 25, 'reference_only_labels': 1,
            'url': BASE_URL + 'new_sources_ne_india.csv',
            'note': 'Separate inventory; outside current Indic allocation and G3 rates. No Data A acquisition or supply totals added.'},
        'stage_eligibility': dict(Counter(r['stage_eligibility'] for r in queue)),
        'indic_per_language_gaps_B': {'four_reads': 196.3, 'three_reads': 297.5},
        'gap_reference': 'https://github.com/theschoolofai/era-v5-lab/pull/959#issuecomment-7299752800',
        'privacy_evidence': str(privacy_evidence) if privacy_evidence else None,
        'historical_coverage_sha256': b2.sha256(ROOT / 'results/current/source_coverage.csv'),
        'f2_status': F2_STATUS, 'accepted_sources': 0, 'production_ready': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--privacy-evidence', type=Path)
    a = p.parse_args()
    handoff(a.out, a.privacy_evidence)
