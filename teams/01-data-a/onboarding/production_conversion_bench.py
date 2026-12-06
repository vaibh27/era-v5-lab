"""B2 prd4 benchmark: throughput, peak memory, storage and determinism of production_conversion.py.

Synthetic inputs only (the local fixture source); no network, credentials or upstream documents. Each conversion
runs as its own process so its peak RSS is its own. Scenarios:

  multi-asset   four multi-row-group Parquet assets; workers x batch_rows grid; all outputs must be byte-identical
  large-group   one Parquet asset stored as a single large row group; pyarrow pre-buffered vs streamed reads
  jsonl-zst     one zstd-compressed JSONL asset
  recovery      SIGKILL during a 4-worker run, then --resume; the result must equal the uninterrupted run

  python production_conversion_bench.py --work <fresh scratch folder, outside the repository> \
      --results results/production-readiness/prd4/benchmark

The work folder receives raw synthetic data and converted parts (an ignore boundary is created); only metadata
(counts, bytes, hashes, timings) is written to --results.
"""
import argparse
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import onboarding as b2
import production_conversion as pc
from output_safety import protect_raw_directory

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / 'production_conversion.py'
REVISION = '0' * 40  # uncommitted working tree; code hashes are recorded in every report
FIXTURE = b2.read_json(ROOT / 'examples/sources.fixture.json')['sources'][0]
PACK = FIXTURE['pack_id']
MIB = pc.MIB


def corpus(seed, rows, mean_chars, start=0):
    """Deterministic varied text: slices of a word blob at seeded offsets and lengths, each with a unique prefix."""
    rng = random.Random(seed)
    words = ['data', 'model', 'proof', 'theorem', 'function', 'return', 'value', 'kernel', 'matrix', 'vector',
             'café', 'naïve', 'ﬁle', 'x²', 'a‍b', 'स्वागत', 'తెలుగు', 'def', 'class', 'import']
    blob = ' '.join(rng.choices(words, k=400_000))
    for i in range(start, start + rows):
        length = min(int(rng.lognormvariate(0, 0.9) * mean_chars), 64 * mean_chars)
        offset = rng.randrange(0, len(blob) - length - 1)
        yield f'doc {seed}-{i}\n    ' + blob[offset:offset + length]


def write_parquet_asset(path, seed, rows, mean_chars, row_group_rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([('text', pa.string()), ('url', pa.string()), ('license', pa.string())])
    with pq.ParquetWriter(path, schema, compression='zstd') as writer:
        done = 0
        while done < rows:
            count = min(row_group_rows, rows - done)
            texts = list(corpus(seed, count, mean_chars, start=done))
            writer.write_table(pa.table({'text': texts,
                                         'url': [f'https://example.net/{seed}/{i}' for i in range(done, done + count)],
                                         'license': ['CC0-1.0'] * count}, schema=schema),
                               row_group_size=count)
            done += count


def write_jsonl_zst_asset(path, seed, rows, mean_chars):
    import pyarrow as pa
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.output_stream(str(path), compression='zstd') as sink:
        for i, text in enumerate(corpus(seed, rows, mean_chars)):
            sink.write((json.dumps({'text': text, 'url': f'https://example.net/{seed}/{i}'}) + '\n').encode())


def request(out, assets, limit, *, workers, batch_rows, part_rows, memory_mib):
    return {'schema_version': 1, 'status': 'DRAFT_UNAPPROVED', 'run_id': f'prd4-bench-{out.name}',
            'implementation_revision': None, 'cleaner_sha256': None,
            'sources': [{'source_id': FIXTURE['source_id'], 'pack_id': PACK, 'revision': FIXTURE['revision'],
                         'assets': assets, 'selection': 'proposed',
                         'volume': {'unit': 'documents', 'limit': limit}, 'sampling_seed': 974}],
            'resources': {'batch_rows': batch_rows, 'part_rows': part_rows, 'workers': workers,
                          'memory_limit_mib': memory_mib, 'transfer_limit_bytes': 1},
            'outputs': {'root': str(out), 'conversion_manifest': None,
                        'readiness_tracker': 'results/production-readiness/prd6/readiness-baseline.json'},
            'decision_references': {k: None for k in ('source_selection', 'acquisition', 'cleaner_adoption',
                                                       'production_execution', 'training_admission')}}


class Bench:
    def __init__(self, work):
        self.work = work
        self.assets_root = work / 'assets'
        self.registry = work / 'registry.json'
        self.registry.write_text(json.dumps({'schema_version': 1, 'sources': [FIXTURE]}))

    def stage(self, name, writer):
        path = self.assets_root / PACK / name
        started = time.perf_counter()
        writer(path)
        return {'path': name, 'sha256': b2.sha256(path)}, time.perf_counter() - started

    def command(self, name, assets, limit, *, workers, batch_rows, part_rows, read_buffer_mib=0, memory_mib=16384,
                resume=False):
        out = self.work / 'runs' / name
        req = self.work / 'requests' / f'{name}.json'
        req.parent.mkdir(parents=True, exist_ok=True)
        if not req.exists():
            req.write_text(json.dumps(request(out, assets, limit, workers=workers, batch_rows=batch_rows,
                                              part_rows=part_rows, memory_mib=memory_mib)))
        command = [sys.executable, str(SCRIPT), 'run', '--request', str(req), '--registry', str(self.registry),
                   '--assets-root', str(self.assets_root), '--implementation-revision', REVISION, '--allow-fixture',
                   '--read-buffer-mib', str(read_buffer_mib)]
        return out, command + (['--resume'] if resume else [])

    def convert(self, name, assets, limit, **settings):
        out, command = self.command(name, assets, limit, **settings)
        started = time.perf_counter()
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        wall = time.perf_counter() - started
        if done.returncode:
            raise RuntimeError(f'{name}: {done.stderr.strip()}')
        return self.measure(name, out, wall, settings)

    def measure(self, name, out, wall, settings):
        report = b2.read_json(out / pc.REPORT)
        verified = pc.verify(out)
        manifest = b2.read_json(out / pc.MANIFEST)
        sidecars = sum(p.stat().st_size for p in (out / 'provenance').rglob('*.jsonl'))
        perf = report['performance']
        peaks = [perf['peak_rss_main_bytes'], perf['peak_rss_children_bytes'] or 0]
        return {'name': name, 'settings': settings, 'documents': report['documents'], 'parts': report['parts'],
                'verify': verified['status'], 'process_wall_seconds': round(wall, 3),
                'conversion_seconds': round(perf['elapsed_seconds'], 3),
                'docs_per_second': round(perf['rows_per_second']),
                'text_mib_per_second': round(perf['text_mib_per_second'], 2),
                'peak_rss_main_mib': round(peaks[0] / MIB, 1) if peaks[0] else None,
                'peak_rss_largest_worker_mib': round(peaks[1] / MIB, 1) if peaks[1] else None,
                'text_mib': round(report['text_utf8_bytes'] / MIB, 1),
                'output_parquet_mib': round(report['output_parquet_bytes'] / MIB, 1),
                'sidecar_mib': round(sidecars / MIB, 1),
                'shards_sha256': pc.canonical_sha256(manifest['shards']),
                # The index file also binds this run's report (timings), so compare its part entries.
                'provenance_index_sha256': pc.canonical_sha256(b2.read_json(out / pc.PROVENANCE_INDEX)['parts'])}


def recovery(bench, assets, limit, reference, *, kill_after_parts=40, **settings):
    out, command = bench.command('recovery', assets, limit, **settings)
    records = out / pc.CHECKPOINT / 'parts' / PACK
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    while process.poll() is None:
        if records.is_dir() and len(list(records.glob('*.json'))) >= kill_after_parts:
            break
        time.sleep(0.01)
    killed = process.poll() is None
    if killed:
        process.send_signal(signal.SIGKILL)
        process.wait()
    committed = len(list(records.glob('*.json'))) if records.is_dir() else 0
    first = time.perf_counter() - started
    manifest_before_resume = (out / pc.MANIFEST).exists()
    _, resume = bench.command('recovery', assets, limit, resume=True, **settings)
    started = time.perf_counter()
    done = subprocess.run(resume, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'recovery resume: {done.stderr.strip()}')
    result = json.loads(done.stdout)
    measured = bench.measure('recovery', out, time.perf_counter() - started, settings)
    return {'killed_with_sigkill': killed, 'seconds_before_kill': round(first, 3),
            'parts_committed_before_kill': committed, 'manifest_existed_after_kill': manifest_before_resume,
            'resume_status': result['status'], 'parts_reused': result.get('parts_reused'),
            'resume_documents': result['total_docs'], 'verify': measured['verify'],
            'identical_to_uninterrupted_run': (measured['shards_sha256'] == reference['shards_sha256']
                                               and measured['provenance_index_sha256']
                                               == reference['provenance_index_sha256'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=150_000, help='rows per multi-asset Parquet asset')
    args = parser.parse_args()
    work = args.work.resolve()
    if work.exists() or work.is_relative_to(ROOT.parents[2].resolve()):
        parser.exit(2, 'use a fresh work folder outside the repository\n')
    protect_raw_directory(work)
    bench = Bench(work)
    staging, runs = {}, {}

    rows = args.rows
    multi = []
    for i in range(4):
        pin, seconds = bench.stage(f'multi/train-{i:05d}.parquet',
                                   lambda p, i=i: write_parquet_asset(p, 100 + i, rows, 600, 20_000))
        multi.append(pin)
        staging[pin['path']] = seconds
    multi_total = 4 * rows
    grid = []
    for workers in (1, 2, 4):
        for batch in (1024, 8192):
            name = f'multi-w{workers}-b{batch}'
            grid.append(bench.convert(name, multi, multi_total, workers=workers, batch_rows=batch, part_rows=50_000))
            print(json.dumps({k: grid[-1][k] for k in ('name', 'docs_per_second', 'peak_rss_main_mib',
                                                       'peak_rss_largest_worker_mib')}), flush=True)
    runs['multi_asset'] = grid
    identical = len({(r['shards_sha256'], r['provenance_index_sha256']) for r in grid}) == 1

    big_rows = max(rows // 2, 1000)
    big, seconds = bench.stage('large/one-row-group.parquet',
                               lambda p: write_parquet_asset(p, 200, big_rows, 2400, big_rows))
    staging[big['path']] = seconds
    large = [bench.convert(f'large-buffer{mib}', [big], big_rows, workers=1, batch_rows=2048, part_rows=25_000,
                           read_buffer_mib=mib) for mib in (0, 8)]
    for r in large:
        print(json.dumps({k: r[k] for k in ('name', 'docs_per_second', 'peak_rss_main_mib')}), flush=True)
    runs['large_row_group'] = large

    jsonl, seconds = bench.stage('jsonl/train.jsonl.zst', lambda p: write_jsonl_zst_asset(p, 300, rows, 600))
    staging[jsonl['path']] = seconds
    runs['jsonl_zst'] = [bench.convert('jsonl-zst-w1', [jsonl], rows, workers=1, batch_rows=4096, part_rows=50_000)]

    settings = dict(workers=4, batch_rows=8192, part_rows=5_000)
    reference = bench.convert('recovery-reference', multi, multi_total, **settings)
    runs['recovery_reference'] = reference
    parts_total = -(-multi_total // settings['part_rows'])
    runs['recovery'] = recovery(bench, multi, multi_total, reference, kill_after_parts=max(1, parts_total // 4),
                                **settings)

    inputs = {p.relative_to(bench.assets_root / PACK).as_posix(): p.stat().st_size
              for p in (bench.assets_root / PACK).rglob('*') if p.is_file()}
    import pyarrow as pa
    result = {
        'workstream': 'prd4', 'kind': 'synthetic benchmark; local fixture source; no upstream documents',
        'machine': {'platform': platform.platform(), 'machine': platform.machine(), 'cpu_count': os.cpu_count(),
                    'python': platform.python_version(), 'pyarrow': pa.__version__},
        'code_sha256': pc.code_hashes(), 'implementation_revision': 'uncommitted working tree; see code_sha256',
        'input_asset_bytes': inputs, 'staging_seconds': {k: round(v, 2) for k, v in staging.items()},
        'multi_asset_outputs_identical_across_workers_and_batches': identical, 'runs': runs}
    args.results.mkdir(parents=True, exist_ok=True)
    b2.write_json(args.results / 'benchmark.json', result)
    (args.results / 'benchmark.md').write_text(render(result), encoding='utf-8')
    print(json.dumps({'identical': identical, 'recovery': runs['recovery']}, indent=2))


def render(result):
    m = result['machine']
    lines = ['# prd4 conversion benchmark (synthetic)', '',
             f"Machine: {m['platform']} ({m['machine']}, {m['cpu_count']} CPUs), Python {m['python']}, "
             f"PyArrow {m['pyarrow']}. Generated by `production_conversion_bench.py`; raw data stayed in the "
             'work folder.', '',
             '| Run | Workers | batch_rows | Read buffer | Docs | Parts | Docs/s | Text MiB/s | Peak RSS main (MiB) '
             '| Peak RSS largest worker (MiB) | Text MiB | Parquet MiB | Sidecar MiB | Verify |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for group in ('multi_asset', 'large_row_group', 'jsonl_zst'):
        for r in result['runs'][group]:
            s = r['settings']
            lines.append(f"| {r['name']} | {s['workers']} | {s['batch_rows']} | {s.get('read_buffer_mib', 0)} MiB | "
                         f"{r['documents']:,} | {r['parts']} | {r['docs_per_second']:,} | {r['text_mib_per_second']} | "
                         f"{r['peak_rss_main_mib']} | {r['peak_rss_largest_worker_mib'] or '-'} | {r['text_mib']} | "
                         f"{r['output_parquet_mib']} | {r['sidecar_mib']} | {r['verify']} |")
    rec = result['runs']['recovery']
    lines += ['', f"Multi-asset outputs byte-identical across all worker/batch settings: "
                  f"**{result['multi_asset_outputs_identical_across_workers_and_batches']}**.", '',
              '## Recovery (SIGKILL, then --resume)', '',
              '| Killed | Parts committed before kill | Manifest after kill | Parts reused | Documents | Verify '
              '| Identical to uninterrupted run |', '|---|---:|---|---:|---:|---|---|',
              f"| {rec['killed_with_sigkill']} | {rec['parts_committed_before_kill']} | "
              f"{rec['manifest_existed_after_kill']} | {rec['parts_reused']} | {rec['resume_documents']:,} | "
              f"{rec['verify']} | {rec['identical_to_uninterrupted_run']} |", '']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
