"""Per-pack output digests that prove a cleaner change leaves real documents alone.

The 38 packs are the keys of shards/pack_table.json. Each pack's rows are passed
through every experimental privacy mode and hashed as (doc_id, action, output).
`capture` records the digests; `verify` re-computes them and fails on any
difference. The raw packs stay outside the repository; only hashes are stored.

    python privacy_control_digests.py capture --packs-dir ~/week1-packs \
        --impl-rev d425d76f --out results/privacy-cleaner-performance/controls-baseline.json
    python privacy_control_digests.py capture-stress --impl-rev d425d76f \
        --out results/privacy-cleaner-performance/stress-equivalence-baseline.json
    python privacy_control_digests.py verify  --packs-dir ~/week1-packs \
        --expected results/privacy-cleaner-performance/controls-baseline.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from bench_candidate_privacy import ROOT, load_impl

PACK_TABLE = ROOT.parent / 'shards/pack_table.json'
MARKUP = ('html', 'literate-agda', 'literate-coffeescript', 'literate-haskell',
          'markdown', 'restructuredtext', 'rmarkdown', 'tex')
MODES = [{'mode': 'email_login_safe', 'syntax': 'shell'}] + [
    {'mode': 'markup_prose', 'syntax': s} for s in MARKUP]


def mode_name(mode):
    return mode['mode'] + ':' + mode['syntax']


def sha(text):
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def digest_pack(job):
    """Digest one pack under every mode. Runs in a worker process."""
    import pyarrow.parquet as pq
    pack, path, impl_rev = job
    privacy, cleaner = load_impl(impl_rev)
    rows = pq.read_table(path, columns=['doc_id', 'pack_id', 'text', 'lang_label']).to_pylist()
    result = {'rows': len(rows), 'input_sha256': sha(''.join(r['doc_id'] + r['text'] for r in rows)), 'modes': {}}
    for mode in MODES:
        profile = privacy.ExperimentalProfile(mode, cleaner)
        digest, counts = hashlib.sha256(), {}
        for row in rows:
            try:
                action, output = profile.clean(dict(row))[:2]
            except Exception as exc:  # a real document the cleaner cannot handle must show up here
                action, output = 'exception:' + type(exc).__name__, ''
            counts[action] = counts.get(action, 0) + 1
            digest.update(f'{row["doc_id"]}\0{action}\0{sha(output)}\n'.encode())
        result['modes'][mode_name(mode)] = {'sha256': digest.hexdigest(), 'actions': dict(sorted(counts.items()))}
    return pack, result


def stress_digests(privacy, cleaner):
    """sha256 of (action, output) for every synthetic equivalence document."""
    import privacy_stress_corpus as corpus
    profiles, digests = {}, {}
    for doc in corpus.equivalence_docs():
        key = json.dumps(corpus.KIND_PROFILE[doc['kind']], sort_keys=True)
        if key not in profiles:
            profiles[key] = privacy.ExperimentalProfile(json.loads(key), cleaner)
        action, output = profiles[key].clean(dict(doc))[:2]
        digests[doc['doc_id']] = {'action': action, 'sha256': sha(output)}
    return digests


def compute(packs_dir, impl_rev, workers):
    packs = sorted(json.loads(PACK_TABLE.read_text())['packs'])
    missing = [p for p in packs if not (packs_dir / f'{p}.parquet').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} packs of the 38 are missing from {packs_dir}: {missing[:5]}')
    jobs = [(p, str(packs_dir / f'{p}.parquet'), impl_rev) for p in packs]
    with ProcessPoolExecutor(workers) as pool:
        return dict(pool.map(digest_pack, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('capture', 'verify', 'capture-stress'))
    parser.add_argument('--packs-dir', type=Path,
                        help='folder of <pack>.parquet files (week1-packs: 500 rows x 38 packs)')
    parser.add_argument('--impl-rev', help='git revision supplying candidate_privacy.py (default: working tree)')
    parser.add_argument('--out', type=Path, help='capture: where to write the digests')
    parser.add_argument('--expected', type=Path, help='verify: digests written by capture')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.command == 'capture-stress':
        privacy, cleaner = load_impl(args.impl_rev)
        digests = stress_digests(privacy, cleaner)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'impl_rev': args.impl_rev or 'working-tree', 'documents': digests},
                                       indent=1, sort_keys=True) + '\n')
        print(json.dumps({'documents': len(digests), 'impl_rev': args.impl_rev or 'working-tree'}))
        return
    if not args.packs_dir:
        parser.error('--packs-dir is required for capture and verify')
    packs = compute(args.packs_dir, args.impl_rev, args.workers)
    summary = {'impl_rev': args.impl_rev or 'working-tree', 'packs': len(packs),
               'rows': sum(p['rows'] for p in packs.values()), 'modes': [mode_name(m) for m in MODES]}
    if args.command == 'capture':
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary, results=packs), indent=1, sort_keys=True) + '\n')
        print(json.dumps(summary))
        return
    expected = json.loads(args.expected.read_text())['results']
    changed = [(p, m) for p in sorted(expected) for m in expected[p]['modes']
               if packs.get(p, {}).get('modes', {}).get(m) != expected[p]['modes'][m]]
    print(json.dumps(dict(summary, changed=len(changed), compared=len(expected) * len(MODES))))
    for pack, mode in changed[:20]:
        print('CHANGED', pack, mode, file=sys.stderr)
    sys.exit(1 if changed or set(packs) != set(expected) else 0)


if __name__ == '__main__':
    main()
