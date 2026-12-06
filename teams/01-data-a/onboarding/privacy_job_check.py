"""Run the real clean_job over oversized and mixed shards with the generated candidate cleaner.

This is the job-level counterpart of the in-process benchmark. It builds the isolated
candidate cleaner (integration_proposal.prepare), writes synthetic shards for three
experimental packs, runs pipeline/clean_job.py on them and reports what the job did.
Nothing is read from a source and nothing leaves the local `out/` folder.

    python privacy_job_check.py --work out/b2-job-check --out job-check-optimized.json

Run it from a checkout of the revision under test to compare revisions.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

import integration_proposal
import onboarding as b2
import privacy_stress_corpus as corpus

ROOT = Path(__file__).resolve().parent
JOB = ROOT.parent / 'pipeline/clean_job.py'
PACKS = {'html': 'b2-starcoderdata-other-languages-html',
         'markdown': 'b2-starcoderdata-other-languages-markdown',
         'shell': 'b2-starcoderdata-other-languages-shell'}


def build(work, docs, *, workers=1, patch='', r6=False):
    """Write one shard per pack, a manifest, a config and the candidate cleaner under work/.

    `patch` is source appended to the generated cleaner, for tests that need a document to fail (a rebound `_f1_prose` that
    raises on a marker word); the config pins the patched file's hash, as clean_job requires."""
    work = Path(work)
    proposal = integration_proposal.prepare(work / 'proposal', login_markup_experiments=True, r6=r6)
    cleaner = work / 'proposal/candidate_clean.py'
    if patch:
        cleaner.write_text(cleaner.read_text(encoding='utf-8') + '\n' + patch, encoding='utf-8')
        proposal['candidate_sha256'] = b2.sha256(cleaner)
    shards = []
    for kind, pack in PACKS.items():
        rows = [dict(doc_id=d['doc_id'], pack_id=pack, lang_label='en', text=d['text'],
                     url='https://example.net/stress', source='synthetic-stress')
                for d in docs if d['kind'] == kind]
        relative = f'train/{pack}/part-000000.parquet'
        path = work / 'input' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')
        shards.append(dict(path=relative, pack_id=pack, split='train', rows=len(rows),
                           bytes=path.stat().st_size, sha256=b2.sha256(path)))
    manifest = work / 'manifest.json'
    manifest.write_text(json.dumps({'total_docs': sum(s['rows'] for s in shards), 'shards': shards}))
    config = {'clean': str(cleaner.resolve()), 'clean_sha256': proposal['candidate_sha256'],
              'manifest': str(manifest.resolve()), 'manifest_sha256': b2.sha256(manifest),
              'expected_parts': {'train': len(shards)}, 'batch_size': 64, 'workers': workers, 'audit_samples': 0,
              'text_hash': True,
              'unsupported_policy': 'refuse' if r6 else 'passthrough_with_explicit_status',
              'input_root': str((work / 'input').resolve()), 'output_root': str((work / 'job-output').resolve())}
    path = work / 'config.json'
    path.write_text(json.dumps(config))
    return path, Path(config['output_root'])


def run(work, docs, *, workers=1, patch='', env=None, r6=False):
    """Return what the job did: exit code, per-part status and row counts, console tail. `env` adds variables to the job's."""
    config, output = build(work, docs, workers=workers, patch=patch, r6=r6)
    started = time.perf_counter()
    done = subprocess.run([sys.executable, '-I', str(JOB), '--config', str(config)],
                          capture_output=True, text=True, env=dict(os.environ, **env) if env else None)
    lines = (done.stdout + done.stderr).strip().splitlines()
    result = {'exit_code': done.returncode, 'input_docs': len(docs), 'seconds': time.perf_counter() - started,
              'last_console_line': lines[-1] if lines else ''}
    summary = output / 'job_summary.json'
    if done.returncode == 0 and summary.exists():
        parts = json.loads(summary.read_text())['parts']
        keys = ('part', 'status', 'input_rows', 'output_rows', 'actions', 'drop_reasons', 'quarantined', 'quarantine_samples')
        result['parts'] = [{k: p[k] for k in keys if k in p} for p in parts]
        result['output_rows'] = sum(p['output_rows'] for p in parts)
        result['actions'] = json.loads(summary.read_text())['actions']
        result['drop_reasons'] = json.loads(summary.read_text()).get('drop_reasons')  # None: the cleaner has no ledger
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, required=True, help='fresh folder under ./out/')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--docs', type=int, default=60)
    args = parser.parse_args()
    docs = [d for d in corpus.mixed_batch(args.docs) if d['kind'] in PACKS]
    result = run(args.work, docs)
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    sys.exit(0 if result['exit_code'] == 0 else 1)


if __name__ == '__main__':
    main()
