"""Consolidate committed candidate evidence; never interpret pilots as source acceptance."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from reconcile_inventory import CURRENT_FILE, CURRENT_REV, current_inventory
from source_catalog import source_key

ROOT = Path(__file__).resolve().parent
RUNS = ('batch-43854e40', 'algebraicstack-901a9273', 'opc-078e4bc1',
        'bigcode-authorized-9fc30b57', 'nemotron-math-397a2502')
FIELDS = ('language', 'script', 'domain', 'lane', 'license', 'license_source')
STATUSES = {'executed_candidate', 'blocked', 'error', 'not_run'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def csv_text(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def normalize_snapshot(document, summary, evidence_path):
    sources = document.get('sources', [document])
    need(isinstance(sources, list) and sources, 'empty evidence snapshot')
    output, seen = [], set()
    for source in sources:
        packs = source.get('packs')
        need(isinstance(packs, list) and packs, 'empty source evidence')
        key = source.get('source_key')
        need(key and key not in seen, 'duplicate/missing source in snapshot')
        seen.add(key)
        for pack in packs:
            need(pack.get('source_key') == key, 'pack/source identity mismatch')
            need(pack.get('status') in STATUSES, 'unknown pack status')
            need(pack.get('production_ready') is False, 'snapshot is outside candidate-only scope')
            need(isinstance(pack.get('pack_id'), str) and pack['pack_id'], 'missing pack ID')
            need(isinstance(pack.get('metadata'), dict) and set(pack['metadata']) == set(FIELDS),
                 'pack metadata must have the six expected fields')
            need(type(pack.get('input_rows', 0)) is int and pack.get('input_rows', 0) >= 0,
                 'invalid input row count')
            if pack['status'] == 'executed_candidate':
                actions = pack.get('cleaning', {}).get('actions', {})
                need(set(actions) == {'keep', 'fix', 'drop'} and all(type(n) is int and n >= 0 for n in actions.values())
                     and sum(actions.values()) == pack['input_rows'], 'cleaning/input counts disagree')
                need(pack.get('retained_rows') == actions['keep'] + actions['fix'], 'retained counts disagree')
                need(pack.get('part_hash_schema_id_validation') == 'PASS', 'executed evidence lacks physical validation')
        output.append({'source_key': key, 'packs': packs, 'evidence_path': evidence_path})
    all_packs = [p for s in output for p in s['packs']]
    need(summary['source_rows'] == len(sources) and summary['candidate_packs'] == len(all_packs),
         'summary source/pack counts disagree with snapshot')
    need(summary['pack_statuses'] == dict(Counter(p['status'] for p in all_packs)),
         'summary status counts disagree with snapshot')
    need(summary['input_rows'] == sum(p.get('input_rows', 0) for p in all_packs),
         'summary input counts disagree with snapshot')
    return output


def merge_snapshots(inventory, snapshots):
    indexed = {source_key(row): row for row in inventory}
    need(len(indexed) == len(inventory), 'duplicate inventory identity')
    effective, superseded = {}, []
    for index, sources in enumerate(snapshots):
        need(len({s['source_key'] for s in sources}) == len(sources), 'duplicate source replacement')
        incoming = {s['source_key'] for s in sources}
        if index == 0:
            need(incoming == set(indexed), 'baseline must cover the entire pinned inventory')
        for source in sources:
            key, packs = source['source_key'], source['packs']
            need(key in indexed, 'snapshot source absent from pinned inventory')
            row = indexed[key]
            need(all(p['dataset'] == row['dataset'] and p['hub_id'] == row['hub_id'] for p in packs),
                 'evidence does not match inventory identity')
            revisions = {p['revision'] for p in packs}
            need(len(revisions) == 1, 'source mixes revisions in one snapshot')
            need(all(isinstance(revision, str) and len(revision) == 40
                     and set(revision) <= set('0123456789abcdef') for revision in revisions),
                 'evidence source revision is not immutable')
            need(not row['revision'] or revisions == {row['revision']}, 'source revision differs from pinned inventory')
            if index:
                need(all(p['status'] != 'not_run' for p in packs), 'selective snapshot cannot replace whole-source evidence')
                for subset in row['subset'].split(';'):
                    need(any(p['subset'] == subset or p['subset'].startswith(subset + '/') for p in packs),
                         'replacement omits an inventory subset')
                previous = effective[key]
                superseded.append({'source_key': key, 'dataset': row['dataset'],
                    'previous_evidence': previous['evidence_path'], 'replacement_evidence': source['evidence_path'],
                    'previous_pack_ids': [p['pack_id'] for p in previous['packs']],
                    'replacement_pack_ids': [p['pack_id'] for p in packs]})
            effective[key] = source
    ordered = [effective[source_key(row)] for row in inventory]
    identifiers = [p['pack_id'] for s in ordered for p in s['packs']]
    need(len(identifiers) == len(set(identifiers)), 'duplicate effective pack ID')
    return ordered, superseded


def compile_rows(inventory, effective):
    source_rows, pack_rows = [], []
    for row, source in zip(inventory, effective):
        source_packs = []
        for pack in source['packs']:
            missing = [key for key in FIELDS if not isinstance(pack['metadata'][key], str) or not pack['metadata'][key].strip()]
            actions = pack.get('cleaning', {}).get('actions', {})
            report = {'source_key': source['source_key'], 'dataset': row['dataset'], 'hub_id': row['hub_id'],
                'inventory_subset': row['subset'], 'source_revision': pack['revision'], 'pack_id': pack['pack_id'],
                'subset': pack['subset'], **pack['metadata'], 'metadata_complete': not missing,
                'missing_fields': '; '.join(missing), 'profile': pack['profile'], 'status': pack['status'],
                'input_rows': pack.get('input_rows', 0), 'retained_rows': pack.get('retained_rows', 0),
                'fixed_rows': actions.get('fix', 0), 'dropped_rows': actions.get('drop', 0),
                'gold_harm_status': pack.get('cleaning', {}).get('gold_harm_status', 'NOT_RUN'),
                'retained_alerts': json.dumps(pack.get('cleaning', {}).get('retained_alerts', {}), sort_keys=True),
                'second_pass_changes': pack.get('cleaning', {}).get('second_pass_changes', 0),
                'blockers': '; '.join(pack.get('blockers', [])), 'evidence_path': source['evidence_path'],
                'accepted': False, 'production_ready': False}
            source_packs.append(report)
        counts = Counter(p['status'] for p in source_packs)
        executed = counts['executed_candidate']
        status = ('candidate_pilots_executed' if executed == len(source_packs) else
                  'partial_candidate_pilots' if executed else 'blocked')
        source_rows.append({'source_key': source['source_key'], 'dataset': row['dataset'], 'hub_id': row['hub_id'],
            'inventory_subset': row['subset'], 'source_revision': source_packs[0]['source_revision'],
            'candidate_packs': len(source_packs), 'executed_packs': executed, 'blocked_packs': counts['blocked'],
            'error_packs': counts['error'], 'not_run_packs': counts['not_run'],
            'complete_metadata_rows': sum(p['metadata_complete'] for p in source_packs),
            'incomplete_metadata_rows': sum(not p['metadata_complete'] for p in source_packs),
            'converted_input_rows': sum(p['input_rows'] for p in source_packs if p['status'] == 'executed_candidate'),
            'retained_rows': sum(p['retained_rows'] for p in source_packs),
            'status': status, 'blockers': '; '.join(sorted({b for p in source['packs'] for b in p.get('blockers', [])})),
            'evidence_path': source['evidence_path'], 'accepted': False, 'production_ready': False})
        pack_rows.extend(source_packs)
    return source_rows, pack_rows


def generate(results=ROOT / 'results'):
    inventory = current_inventory(CURRENT_FILE.read_bytes())
    inputs, snapshots = [], []
    for run in RUNS:
        path = results / run / 'source_evidence.json'
        summary_path = path.with_name('summary.json')
        relative = f'results/{run}/source_evidence.json'
        snapshots.append(normalize_snapshot(json.loads(path.read_text()), json.loads(summary_path.read_text()), relative))
        inputs.extend({'path': f'results/{run}/{p.name}', 'sha256': digest(p)} for p in (path, summary_path))
    effective, superseded = merge_snapshots(inventory, snapshots)
    sources, packs = compile_rows(inventory, effective)
    registry = json.loads((ROOT / 'sources.json').read_text())
    accepted = sum(s.get('status') == 'accepted' for s in registry['sources'])
    need(accepted == 0, 'accepted registry changed; update the candidate-only aggregation policy')
    executed = [p for p in packs if p['status'] == 'executed_candidate']
    summary = {'schema_version': 1, 'inventory_revision': CURRENT_REV, 'aggregation_policy': 'whole-source-snapshot-replacement-v1',
        'source_rows': len(sources), 'candidate_packs': len(packs), 'pack_statuses': dict(Counter(p['status'] for p in packs)),
        'source_statuses': dict(Counter(s['status'] for s in sources)),
        'sources_with_executed_pilots': sum(s['executed_packs'] > 0 for s in sources),
        'complete_candidate_metadata_rows': sum(p['metadata_complete'] for p in packs),
        'incomplete_metadata_rows': sum(not p['metadata_complete'] for p in packs),
        'converted_input_rows': sum(p['input_rows'] for p in executed),
        'retained_rows': sum(p['retained_rows'] for p in executed),
        'fixed_rows': sum(p['fixed_rows'] for p in executed), 'dropped_rows': sum(p['dropped_rows'] for p in executed),
        'executed_packs_with_retained_alerts': sum(p['retained_alerts'] != '{}' for p in executed),
        'executed_packs_with_second_pass_changes': sum(p['second_pass_changes'] > 0 for p in executed),
        'gold_harm_statuses': dict(Counter(p['gold_harm_status'] for p in executed)),
        'superseded_source_snapshots': len(superseded), 'accepted_sources': accepted,
        'complete_source_onboarding': False, 'production_ready': False,
        'coverage_note': ('Candidate counts combine committed bounded pilots; OPC and notebook-script packs are observed label groups, '
                          'not exhaustive inventories. Nemotron math samples are prefixes of selected train row groups.'),
        'historical_diagnostic_note': 'The separate 1,000-row OpenWebMath pilot is not added to these counts; its idempotence findings remain open.'}
    manifest = {'inventory_revision': CURRENT_REV, 'inventory_sha256': digest(CURRENT_FILE),
                'registry_sha256': digest(ROOT / 'sources.json'), 'implementation_sha256': digest(Path(__file__)),
                'inputs': inputs, 'superseded_sources': superseded,
                'note': 'Source snapshots replace earlier packs for the same source key; underlying evidence files are unchanged.'}
    return {'summary.json': json_text(summary), 'evidence_inputs.json': json_text(manifest),
            'source_coverage.csv': csv_text(sources, list(sources[0])),
            'pack_coverage.csv': csv_text(packs, list(packs[0]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/current')
    parser.add_argument('--check', action='store_true', help='Verify existing generated files without writing')
    args = parser.parse_args()
    try:
        files = generate()
        if args.check:
            need(all((args.out / name).is_file() and (args.out / name).read_bytes() == content.encode('utf-8')
                     for name, content in files.items()), 'consolidated coverage is missing or stale')
        else:
            need(not args.out.exists(), 'output exists; use --check or a fresh output directory')
            args.out.mkdir(parents=True)
            for name, content in files.items():
                (args.out / name).write_text(content, encoding='utf-8', newline='')
        print(json.dumps(json.loads(files['summary.json']), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'B2 coverage: {exc}\n')


if __name__ == '__main__':
    main()
