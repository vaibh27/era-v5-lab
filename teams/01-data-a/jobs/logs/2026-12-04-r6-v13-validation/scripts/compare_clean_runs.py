"""Compare two clean_job outputs of one manifest, document by document. R6 v1.3 validation; not repo code.

    python3 -I -B compare_clean_runs.py --manifest M --a OUT_A --b OUT_B --out compare.json \
        [--clean-b CLEAN_B --sha256-b SHA --input-root ROOT] [--workers 4] [--label-a L] [--label-b L]

Per part, the kept documents of both runs are joined on doc_id and their texts compared with pyarrow. Only the documents
whose text differs are walked in Python, to classify each changed span (b's placeholders stand for spans of a's text):
  email        a span holding '@' and no whitespace, written by b as <EMAIL>
  secret_name  EXAMPLE_SECRET, written by b as <SECRET>
  key          a span that starts with a known key prefix, written by b as <SECRET>
  same         a's own placeholder, unchanged
  other        anything else: the documents to read by hand
A document whose texts cannot be aligned that way is 'unaligned'. Documents kept by one run and dropped by the other
are listed by doc_id.
Over each run's kept text: documents still holding EXAMPLE_SECRET, an ASCII address, or an address with a Latin ligature
(U+FB00 to U+FB06), and the number of <EMAIL> and <SECRET> tags.
With --clean-b: clean(clean(x)) == clean(x) for every document b changed (b's text differs from the input's).
The output holds counts and doc_ids only, never text, and no local paths.
"""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PLACEHOLDER = re.compile(r'(<EMAIL>|<SECRET>)')
KEY_START = re.compile(r'(?:AKIA|ASIA)[0-9A-Z]{12}|gh[pousr]_|github_pat_|AIza|sk-|xox[abposr]-|-----BEGIN')
WHITESPACE = re.compile(r'\s')
# RE2 patterns for pyarrow. An address-like token with a ligature in the local part, the domain or the top-level domain.
TOKEN = r'[^\s@<>()\[\]{}"\'`,;]'
LIG = r'[\x{FB00}-\x{FB06}]'
ASCII_ADDR = r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}'
LIG_ADDR = '|'.join([f'{TOKEN}*{LIG}{TOKEN}*@{TOKEN}+\\.{TOKEN}+',
                     f'{TOKEN}+@{TOKEN}*{LIG}{TOKEN}*\\.{TOKEN}+',
                     f'{TOKEN}+@{TOKEN}*\\.{TOKEN}*{LIG}{TOKEN}*'])
COUNT_TAGS = ('<EMAIL>', '<SECRET>', 'EXAMPLE_SECRET')
LIST_LIMIT = 200

CLEAN = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_clean(path):
    spec = importlib.util.spec_from_file_location('clean_b', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['clean_b'] = module
    spec.loader.exec_module(module)
    return module


def init(path):
    global CLEAN
    CLEAN = load_clean(path) if path else None


def _walk(old, lits, phs, forward):
    """Spans of `old` that b's placeholders stand for, matching each literal at its first (forward) or last (backward)
    possible place. None when `old` does not fit."""
    if not old.startswith(lits[0]) or not old.endswith(lits[-1]) or len(lits[0]) + len(lits[-1]) > len(old):
        return None
    lo, hi = len(lits[0]), len(old) - len(lits[-1])
    middle = [(phs[i], lits[i + 1]) for i in range(len(phs))]
    cut = []  # (start, end) of each middle literal inside old[lo:hi]
    if forward:
        pos = lo
        for _, lit in middle[:-1]:
            if not lit:
                cut.append((pos, pos))
                continue
            at = old.find(lit, pos + 1, hi)
            if at < 0:
                return None
            cut.append((at, at + len(lit)))
            pos = at + len(lit)
    else:
        pos = hi
        for _, lit in reversed(middle[:-1]):
            if not lit:
                cut.append((pos, pos))
                continue
            at = old.rfind(lit, lo, pos - 1)
            if at < 0:
                return None
            cut.append((at, at + len(lit)))
            pos = at
        cut.reverse()
    bounds = [lo] + [x for c in cut for x in c] + [hi]
    spans, group, group_start = [], [], lo
    for i, (ph, lit) in enumerate(middle):
        if not group:
            group_start = bounds[2 * i]
        group.append(ph)
        if i < len(middle) - 1 and not lit:
            continue  # adjacent placeholders share one span
        spans.append((tuple(group), old[group_start:bounds[2 * i + 1]]))
        group = []
    return spans


def spans_of(old, new):
    parts = PLACEHOLDER.split(new)
    lits, phs = parts[0::2], parts[1::2]
    if not phs:
        return None
    for forward in (True, False):
        found = _walk(old, lits, phs, forward)
        if found is not None and all(span for _, span in found):
            return found
    return None


def kind(group, span):
    if len(group) == 1 and span == group[0]:
        return 'same'
    if all(g == '<EMAIL>' for g in group) and '@' in span and not WHITESPACE.search(span):
        return 'email'
    if all(g == '<SECRET>' for g in group):
        if span == 'EXAMPLE_SECRET':
            return 'secret_name'
        if KEY_START.match(span):
            return 'key'
    return 'other'


def counts(texts):
    out = {tag: int(pc.sum(pc.count_substring(texts, tag)).as_py() or 0) for tag in ('<EMAIL>', '<SECRET>')}
    out['docs_with_EXAMPLE_SECRET'] = int(pc.sum(pc.match_substring(texts, 'EXAMPLE_SECRET')).as_py() or 0)
    out['docs_with_ascii_address'] = int(pc.sum(pc.match_substring_regex(texts, ASCII_ADDR)).as_py() or 0)
    out['docs_with_ligature_address'] = int(pc.sum(pc.match_substring_regex(texts, LIG_ADDR)).as_py() or 0)
    return out


def ids_where(table, texts, pattern, literal=False):
    mask = pc.match_substring(texts, pattern) if literal else pc.match_substring_regex(texts, pattern)
    return table['doc_id'].filter(mask).to_pylist()[:LIST_LIMIT]


def compare_part(job):
    shard, a_root, b_root, input_root = job
    rel, started = shard['path'], time.monotonic()
    a = pq.read_table(Path(a_root) / rel, columns=['doc_id', 'text'])
    b_full = pq.read_table(Path(b_root) / rel)
    b = b_full.select(['doc_id', 'text'])
    a_text = a['text'].cast(pa.large_string())
    b_text = b['text'].cast(pa.large_string())
    item = dict(part=rel, pack_id=shard['pack_id'], input_rows=shard['rows'], a_kept=a.num_rows, b_kept=b.num_rows,
                a_counts=counts(a_text), b_counts=counts(b_text),
                b_ids_ligature_address=ids_where(b, b_text, LIG_ADDR),
                b_ids_EXAMPLE_SECRET=ids_where(b, b_text, 'EXAMPLE_SECRET', literal=True))
    joined = (pa.table({'doc_id': a['doc_id'], 'text_a': a_text})
              .join(pa.table({'doc_id': b['doc_id'], 'text_b': b_text}), 'doc_id', join_type='full outer'))
    only_a = pc.is_null(joined['text_b'])
    only_b = pc.is_null(joined['text_a'])
    item['dropped_by_b_only'] = joined['doc_id'].filter(only_a).to_pylist()
    item['dropped_by_a_only'] = joined['doc_id'].filter(only_b).to_pylist()
    both = joined.filter(pc.and_(pc.invert(only_a), pc.invert(only_b)))
    differ = both.filter(pc.not_equal(both['text_a'], both['text_b']))
    docs, spans, other, unaligned = Counter(), Counter(), [], []
    for doc_id, old, new in zip(differ['doc_id'].to_pylist(), differ['text_a'].to_pylist(),
                                differ['text_b'].to_pylist()):
        found = spans_of(old, new)
        if found is None:
            unaligned.append(doc_id)
            docs['unaligned'] += 1
            continue
        kinds = Counter(kind(g, s) for g, s in found)
        spans.update(kinds)
        if kinds.get('other'):
            other.append(doc_id)
        docs['+'.join(sorted(k for k in kinds if k != 'same')) or 'same'] += 1
    item.update(docs_differ=differ.num_rows, docs_by_class=dict(docs), spans_by_class=dict(spans),
                other_doc_ids=other, unaligned_doc_ids=unaligned)
    if CLEAN is not None:
        source = pq.read_table(Path(input_root) / rel, columns=['doc_id', 'text'])
        fixed_ids = (pa.table({'doc_id': source['doc_id'], 'text_in': source['text'].cast(pa.large_string())})
                     .join(pa.table({'doc_id': b['doc_id'], 'text_b': b_text}), 'doc_id', join_type='inner'))
        fixed_ids = fixed_ids.filter(pc.not_equal(fixed_ids['text_in'], fixed_ids['text_b']))['doc_id']
        rows = b_full.filter(pc.is_in(b_full['doc_id'], value_set=fixed_ids.combine_chunks())).to_pylist()
        bad = []
        for row in rows:
            action, text = CLEAN.clean(row)
            if action == 'drop' or text != row['text']:
                bad.append(dict(doc_id=row['doc_id'], action=action))
        item.update(b_fixed=len(rows), idempotence_failures=len(bad), idempotence_failed=bad[:LIST_LIMIT])
    item['seconds'] = round(time.monotonic() - started, 3)
    return item


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--a', type=Path, required=True, help="clean_job output folder of the baseline")
    ap.add_argument('--b', type=Path, required=True, help="clean_job output folder of the candidate")
    ap.add_argument('--label-a', default='a')
    ap.add_argument('--label-b', default='b')
    ap.add_argument('--clean-b', type=Path, help="the candidate's clean.py, for clean(clean(x)) == clean(x)")
    ap.add_argument('--sha256-b', help="its pin; required with --clean-b")
    ap.add_argument('--input-root', type=Path, help="raw parts at the manifest's paths; required with --clean-b")
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.clean_b and (not args.sha256_b or not args.input_root):
        ap.error('--clean-b needs --sha256-b and --input-root')
    if args.clean_b and sha256(args.clean_b) != args.sha256_b:
        sys.exit('the candidate clean.py is not its pin')
    manifest = json.loads(args.manifest.read_text())
    shards = sorted(manifest['shards'], key=lambda s: -s['text_bytes'])  # biggest first
    jobs = [(s, str(args.a), str(args.b), str(args.input_root) if args.input_root else None) for s in shards]
    started = time.monotonic()
    method = 'fork' if sys.platform.startswith('linux') else 'spawn'
    with mp.get_context(method).Pool(args.workers, initializer=init,
                                     initargs=(str(args.clean_b) if args.clean_b else None,)) as pool:
        parts = []
        for item in pool.imap_unordered(compare_part, jobs):
            parts.append(item)
            print(json.dumps({k: item[k] for k in ('part', 'docs_differ', 'docs_by_class', 'seconds')}), flush=True)
    order = {s['path']: i for i, s in enumerate(manifest['shards'])}
    parts.sort(key=lambda p: order[p['part']])
    packs = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    for p in parts:
        for key in ('input_rows', 'a_kept', 'b_kept', 'docs_differ', 'b_fixed', 'idempotence_failures'):
            if key in p:
                packs[p['pack_id']]['rows'][key] += p[key]
                totals['rows'][key] += p[key]
        for key in ('a_counts', 'b_counts', 'docs_by_class', 'spans_by_class'):
            packs[p['pack_id']][key].update(p[key])
            totals[key].update(p[key])
        for key in ('dropped_by_b_only', 'dropped_by_a_only', 'other_doc_ids', 'unaligned_doc_ids'):
            packs[p['pack_id']]['lists'][key] += len(p[key])
            totals['lists'][key] += len(p[key])
    report = dict(a=args.label_a, b=args.label_b, manifest=args.manifest.name, manifest_sha256=sha256(args.manifest),
                  parts=len(parts), clean_b_sha256=args.sha256_b, seconds=round(time.monotonic() - started, 1),
                  totals={k: dict(v) for k, v in totals.items()},
                  packs={pack: {k: dict(v) for k, v in d.items()} for pack, d in sorted(packs.items())},
                  per_part=parts)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('a', 'b', 'parts', 'seconds', 'totals')}, indent=1))


if __name__ == '__main__':
    main()
