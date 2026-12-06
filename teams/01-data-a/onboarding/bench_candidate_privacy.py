"""Benchmark the B2 privacy cleaner: speed, latency, peak memory and scaling.

Compare any two implementations of candidate_privacy.py by git revision:

    python bench_candidate_privacy.py --impl-rev d425d76f --label baseline --out baseline.json
    python bench_candidate_privacy.py --label optimized --out optimized.json
    python bench_candidate_privacy.py --compare baseline.json optimized.json

--impl-rev extracts candidate_privacy.py from that revision into a temporary
folder, so the baseline needs no committed copy of the old code. Without it the
working-tree file is used. Every case runs in a fresh subprocess, which gives a
clean peak-RSS reading and lets a hard per-case timeout record "did not finish".
Inputs are synthetic (privacy_stress_corpus); no source data is read.
"""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
MODULE = 'teams/01-data-a/onboarding/candidate_privacy.py'
SIZES = (16_384, 65_536, 262_144, 1_048_576, 4_194_304)
KINDS = ('html', 'markdown', 'shell', 'prose', 'html_astral')
MIB = 1024 * 1024
_KEEP = []


def load_impl(impl_rev):
    """Import candidate_privacy from a git revision (or the working tree) and the pinned cleaner."""
    if impl_rev:
        holder = tempfile.TemporaryDirectory(prefix='b2-impl-')
        _KEEP.append(holder)  # removed when the process exits
        folder = Path(holder.name)
        source = subprocess.run(['git', '-C', str(REPO), 'show', f'{impl_rev}:{MODULE}'],
                                check=True, capture_output=True).stdout
        (folder / 'candidate_privacy.py').write_bytes(source)
        sys.path.insert(0, str(folder))
    sys.path.insert(1 if impl_rev else 0, str(ROOT))
    privacy = importlib.import_module('candidate_privacy')
    from cleaning_trial import load_cleaner
    import integration_proposal
    return privacy, load_cleaner(integration_proposal.CLEAN)


def failures(outcomes):
    """Documents that did not come back cleaned: a raised exception, or a drop.

    Every stress document holds contact details, so the right outcome is always 'fix'.
    A quick quarantine must not read as a fast, successful run.
    """
    return sum(n for label, n in outcomes.items() if label.startswith('exception') or label == 'drop')


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux reports KiB


def outcome(profile, doc):
    """(label, seconds): the cleaner's result, or the exception that would abort a job."""
    started = time.perf_counter()
    try:
        action, _ = profile.clean(doc)[:2]
        label = action
    except Exception as exc:  # recorded, not hidden: in clean_job this aborts the whole part
        label = 'exception:' + type(exc).__name__
    return label, time.perf_counter() - started


def run_worker(spec):
    """Execute one case inside this (fresh) process and return its measurements."""
    import privacy_stress_corpus as corpus
    privacy, cleaner = load_impl(spec.get('impl_rev'))
    base_rss = rss_mib()
    if spec['case'] == 'single':
        docs = [corpus.make_doc(spec['kind'], spec['size'])]
    else:
        docs = corpus.mixed_batch(spec['count'], spec['seed'], spec.get('oversized', 3))
    profiles = {}
    latencies, outcomes, nbytes, nchars = [], {}, 0, 0
    wall = time.perf_counter()
    for doc in docs:
        key = json.dumps(corpus.KIND_PROFILE[doc['kind']], sort_keys=True)
        if key not in profiles:
            profiles[key] = privacy.ExperimentalProfile(json.loads(key), cleaner)
        label, seconds = outcome(profiles[key], doc)
        latencies.append(seconds)
        outcomes[label] = outcomes.get(label, 0) + 1
        nbytes += len(doc['text'].encode('utf-8'))
        nchars += len(doc['text'])
    wall = time.perf_counter() - wall
    latencies.sort()
    pick = lambda q: latencies[min(len(latencies) - 1, math.ceil(q * len(latencies)) - 1)]
    return {'docs': len(docs), 'bytes': nbytes, 'chars': nchars, 'seconds': wall,
            'docs_per_sec': len(docs) / wall, 'mib_per_sec': nbytes / MIB / wall,
            'latency_ms': {'p50': pick(0.5) * 1e3, 'p95': pick(0.95) * 1e3,
                           'p99': pick(0.99) * 1e3, 'max': latencies[-1] * 1e3},
            'outcomes': outcomes, 'peak_rss_mib': rss_mib(), 'rss_before_mib': base_rss,
            'drop_reasons': dict(getattr(getattr(privacy, 'B2_DROPS', None), 'counts', {}))}


def run_case(spec, timeout):
    command = [sys.executable, str(Path(__file__).resolve()), '--worker', json.dumps(spec)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'timeout_seconds': timeout}
    if done.returncode:
        return {'status': 'crashed', 'stderr_tail': done.stderr[-400:]}
    return dict(json.loads(done.stdout.splitlines()[-1]), status='ok')


def slope(points):
    """Least-squares exponent of seconds ~ bytes^k over completed cases (2.0 = quadratic)."""
    points = [(math.log(b), math.log(s)) for b, s in points if s > 0]
    if len(points) < 2:
        return None
    mx, my = statistics.fmean(p[0] for p in points), statistics.fmean(p[1] for p in points)
    var = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / var if var else None


def benchmark(args):
    rows = []
    for kind in args.kinds:
        for size in args.sizes:
            spec = {'case': 'single', 'kind': kind, 'size': size, 'impl_rev': args.impl_rev}
            runs = [run_case(spec, args.timeout) for _ in range(args.repeats if size <= 262_144 else 1)]
            good = [r for r in runs if r['status'] == 'ok']
            result = min(good, key=lambda r: r['seconds']) if good else runs[0]
            result.update(kind=kind, target_bytes=size, repeats=len(runs))
            rows.append(result)
            print(f"{kind:12s} {size:>9,d} B  {describe(result)}", flush=True)
    mixed, typical = benchmark_batches(args)
    scaling = {}
    for kind in args.kinds:
        done = [(r['bytes'], r['seconds']) for r in rows
                if r['kind'] == kind and r['status'] == 'ok' and not failures(r['outcomes'])]
        scaling[kind] = slope(done)
    return {'label': args.label, 'impl_rev': args.impl_rev or 'working-tree',
            'environment': environment(), 'cases': rows, 'mixed_batch': mixed, 'mixed_batch_typical': typical,
            'scaling_exponent': scaling, 'timeout_seconds': args.timeout}


def benchmark_batches(args):
    """The skewed batch with 3 oversized documents, and the same batch without them.

    Only the second is a like-for-like speed comparison when an implementation aborts on the first.
    """
    results = []
    for label, oversized in (('mixed batch', 3), ('mixed, typical', 0)):
        spec = {'case': 'mixed', 'count': args.batch_docs, 'seed': args.seed, 'impl_rev': args.impl_rev,
                'oversized': oversized}
        results.append(run_case(spec, args.timeout * 4))
        print(f"{label:14s} {args.batch_docs:>7,d} docs  {describe(results[-1])}", flush=True)
    return results


def describe(r):
    if r['status'] != 'ok':
        return r['status']
    failed = failures(r['outcomes'])
    return (f"{r['seconds']:8.2f}s {r['docs_per_sec']:9.2f} docs/s {r['mib_per_sec']:8.3f} MiB/s "
            f"p95 {r['latency_ms']['p95']:9.1f} ms  rss {r['peak_rss_mib']:7.0f} MiB"
            + (f"  FAILED={failed}" if failed else ''))


def environment():
    git = lambda *a: subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'cpu_count': os.cpu_count(), 'git_head': git('rev-parse', 'HEAD'),
            'git_dirty': bool(git('status', '--porcelain', '--', MODULE))}


def compare(before_path, after_path):
    before, after = (json.loads(Path(p).read_text()) for p in (before_path, after_path))
    print(f"{'case':26s} {'before s':>10s} {'after s':>10s} {'speed-up':>9s}  before->after outcome")
    index = {(r['kind'], r['target_bytes']): r for r in after['cases']}
    for r in before['cases']:
        a = index.get((r['kind'], r['target_bytes']))
        if not a:
            continue
        def secs(x):
            return x['seconds'] if x['status'] == 'ok' else None
        def fate(x):
            if x['status'] != 'ok':
                return x['status']
            return 'aborts' if failures(x['outcomes']) else 'ok'
        b, f = secs(r), secs(a)
        gain = f'{b / f:8.1f}x' if b and f and fate(r) == 'ok' else '       -'
        print(f"{r['kind'] + ' ' + format(r['target_bytes'], ','):26s} "
              f"{(format(b, '10.2f') if b else '         -')} {(format(f, '10.2f') if f else '         -')} "
              f"{gain}  {fate(r)} -> {fate(a)}")
    for key, name in (('mixed_batch', 'mixed batch (3 oversized)'), ('mixed_batch_typical', 'mixed batch (typical)')):
        if key in before and key in after:
            x, y = before[key], after[key]
            print(f"{name:26s} {x['seconds']:10.2f} {y['seconds']:10.2f} {x['seconds'] / y['seconds']:8.1f}x  "
                  f"{x['outcomes']} -> {y['outcomes']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--impl-rev', help='git revision supplying candidate_privacy.py (default: working tree)')
    parser.add_argument('--label', default='run')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--kinds', nargs='+', default=KINDS, choices=KINDS)
    parser.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    parser.add_argument('--repeats', type=int, default=3, help='repeats for sizes up to 256 KiB (best kept)')
    parser.add_argument('--timeout', type=int, default=180, help='seconds allowed per single-document case')
    parser.add_argument('--batch-docs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=974)
    parser.add_argument('--compare', nargs=2, metavar=('BEFORE', 'AFTER'))
    parser.add_argument('--typical-batch-only', action='store_true',
                        help='add mixed_batch_typical to the existing --out file without rerunning the single-document cases')
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_worker(json.loads(args.worker))))
        return
    if args.compare:
        compare(*args.compare)
        return
    if args.typical_batch_only:
        result = json.loads(args.out.read_text())
        result['mixed_batch_typical'] = benchmark_batches(args)[1]
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        return
    result = benchmark(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
