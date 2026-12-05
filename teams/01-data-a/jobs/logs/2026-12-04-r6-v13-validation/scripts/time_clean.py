"""Time clean() of two cleaners on every document of the sample packs, in one process, rounds alternating.

    python3 -I -B time_clean.py --packs DIR --cleaner v1.2=PATH --cleaner v1.3=PATH [--rounds 5] --out timing.json

The documents are read once. Each round runs every cleaner once over all of them, the order flipping each round, so drift
in the machine's speed falls on both. Reported: the best and the median round per cleaner, and their ratio to the first.
"""
import argparse, hashlib, importlib.util, json, platform, statistics, sys, time
from pathlib import Path
import pyarrow.parquet as pq


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--packs', type=Path, required=True)
    ap.add_argument('--cleaner', action='append', required=True, metavar='NAME=PATH')
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cleaners = []
    for item in args.cleaner:
        name, path = item.split('=', 1)
        cleaners.append((name, hashlib.sha256(Path(path).read_bytes()).hexdigest(), load('clean_' + name.replace('.', '_'), path)))
    docs = []
    for part in sorted(args.packs.glob('*.parquet')):
        docs.extend(pq.read_table(part).to_pylist())
    for _, _, module in cleaners:  # warm-up: first calls compile patterns and load tree-sitter grammars
        for doc in docs[::50]:
            module.clean(doc)
    times = {name: [] for name, _, _ in cleaners}
    for r in range(args.rounds):
        order = cleaners if r % 2 == 0 else cleaners[::-1]
        for name, _, module in order:
            started = time.perf_counter()
            for doc in docs:
                module.clean(doc)
            times[name].append(round(time.perf_counter() - started, 3))
        print(json.dumps({'round': r + 1, **{n: t[-1] for n, t in times.items()}}), flush=True)
    first = cleaners[0][0]
    report = dict(documents=len(docs), packs=len(list(args.packs.glob('*.parquet'))), rounds=args.rounds,
                  python=platform.python_version(),
                  cleaners={name: dict(sha256=sha, seconds=times[name], best=min(times[name]),
                                       median=statistics.median(times[name]),
                                       best_over_first=round(min(times[name]) / min(times[first]), 3),
                                       median_over_first=round(statistics.median(times[name]) / statistics.median(times[first]), 3))
                            for name, sha, _ in cleaners})
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({n: {k: v for k, v in c.items() if k != 'seconds'} for n, c in report['cleaners'].items()}, indent=1))


if __name__ == '__main__':
    main()
