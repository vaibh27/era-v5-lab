"""Replay versioned F1 candidates from hash-verified converted caches, without networking."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from output_safety import protect_raw_directory

import batch_onboarding as batch
import onboarding as b2
from cleaning_trial import PIN, HISTORICAL_PIN, load_cleaner
from source_profiles import Profile, privacy_reference

ROOT = Path(__file__).resolve().parent


def replay(coverage, caches, output, evidence):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if output.exists() or evidence.exists():
        raise ValueError('use fresh output/evidence directories')
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    rows = list(csv.DictReader(coverage.open(encoding='utf-8')))
    reports, totals = [], Counter()
    # Preflight every selected cache before writing any candidate outputs.
    selected = []
    for row in rows:
        if row['profile'] != 'preserve-v1' or row['status'] != 'executed_candidate':
            continue
        relative = row['evidence_path']
        if relative not in caches:
            raise ValueError(f'missing cache mapping for {relative}')
        source_file = ROOT / relative
        source = b2.read_json(source_file)
        packs = [p for s in source.get('sources', [source]) for p in s['packs']]
        matches = [p for p in packs if p['pack_id'] == row['pack_id']]
        if len(matches) != 1:
            raise ValueError('coverage/evidence pack mismatch')
        old = matches[0]
        if (old['status'] != 'executed_candidate' or old['profile'] != 'preserve-v1'
                or old['cleaner_sha256'] not in {HISTORICAL_PIN, PIN} or old['revision'] != row['source_revision']
                or old['metadata'] != {k: row[k] for k in b2.FIELDS}):
            raise ValueError('coverage/evidence identity mismatch')
        converted = caches[relative] / row['pack_id'] / 'converted'
        if b2.sha256(converted / 'manifest.json') != old['converted_manifest_sha256']:
            raise ValueError('cached converted manifest hash mismatch')
        docs = batch.verify_parts(converted, b2.read_json(converted / 'manifest.json'))
        if len(docs) != old['input_rows']:
            raise ValueError('cached row count mismatch')
        selected.append((old, docs, relative, b2.sha256(source_file)))
    if not selected:
        raise ValueError('no executed preservation candidates')
    protect_raw_directory(output)
    evidence.mkdir(parents=True)
    for old, docs, relative, source_hash in selected:
        privacy = privacy_reference(old['metadata'])
        retained, diagnostic = Profile('preserve-f1-v2', cleaner, privacy=privacy).run(docs)
        folder = output / old['pack_id']
        folder.mkdir()
        shards = []
        if retained:
            relative_part = f"train/{old['pack_id']}/part-000000.parquet"
            path = folder / relative_part
            path.parent.mkdir(parents=True)
            schema = pa.schema([(k, pa.string()) for k in ('doc_id', 'pack_id', 'text', 'lang_label')])
            pq.write_table(pa.Table.from_pylist(retained, schema=schema), path, compression='zstd')
            shards.append({'path': relative_part, 'pack_id': old['pack_id'], 'split': 'train',
                           'rows': len(retained), 'bytes': path.stat().st_size, 'sha256': b2.sha256(path)})
        batch.save_json(folder / 'manifest.json', {'shards': shards, 'total_docs': len(retained)})
        if retained:
            batch.verify_parts(folder, b2.read_json(folder / 'manifest.json'))
        report = {'pack_id': old['pack_id'], 'metadata': old['metadata'],
                  'source_key': old['source_key'], 'revision': old['revision'],
                  'input_rows': len(docs), 'retained_rows': len(retained), 'cleaning': diagnostic,
                  'cleaner_sha256': PIN, 'source_cleaner_sha256': old['cleaner_sha256'],
                  'source_evidence': relative, 'source_evidence_sha256': source_hash,
                  'converted_manifest_sha256': old['converted_manifest_sha256'],
                  'cleaned_manifest_sha256': b2.sha256(folder / 'manifest.json'),
                  'physical_validation': 'PASS', 'remote_bytes_read': 0,
                  'candidate_only': True, 'production_ready': False}
        reports.append(report)
        totals.update(diagnostic['actions'])
    summary = {'profile': 'preserve-f1-v2', 'packs': len(reports),
               'input_rows': sum(r['input_rows'] for r in reports), 'actions': dict(totals),
               'privacy_coverage': dict(Counter(r['cleaning']['privacy_reference']['coverage'] for r in reports)),
               'retained_alerts': dict(sum((Counter(r['cleaning']['retained_alerts']) for r in reports), Counter())),
               'second_pass_changes': sum(r['cleaning']['second_pass_changes'] for r in reports),
               'coverage_sha256': b2.sha256(coverage), 'cleaner_sha256': PIN,
               'implementation_sha256': {name: b2.sha256(ROOT / name) for name in
                                         ('source_profiles.py', 'privacy_replay.py', 'batch_onboarding.py')},
               'remote_bytes_read': 0, 'gold_harm_status': 'NOT_TESTABLE', 'production_ready': False,
               'sampling_note': 'Historical cached pilots; this replay does not broaden sampling.'}
    batch.save_json(evidence / 'pack_reports.json', {'packs': reports})
    batch.save_json(evidence / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage', type=Path, default=ROOT / 'results/current/pack_coverage.csv')
    parser.add_argument('--cache', action='append', required=True, help='Evidence path relative to onboarding=local cache root')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    caches = dict(item.split('=', 1) for item in args.cache)
    print(json.dumps(replay(args.coverage, {k: Path(v) for k, v in caches.items()}, args.out, args.evidence)))


if __name__ == '__main__':
    main()
