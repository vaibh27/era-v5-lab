"""A suggested fix for DA-F1-007 (e-mail addresses stuck to the next character are not masked), measured in scratch.

Not repo code. Main's spec_v1_3/clean.py is loaded unchanged (its sha256 is checked) and only the e-mail card is swapped in
memory, in a fresh module per variant:
  v13      the card as it is (no swap)
  replica  this script's copy of the card with v1.3's own pattern: must give exactly v13's output (checks the harness)
  A        the boundaries read Latin characters only: a digit, a hyphen or a letter of another script next to an address no
           longer blocks the match; a Latin letter or "_" after the top-level domain still does
  B        as A, but the relaxed end applies only to common top-level domains (com, org, net, ...); other domains keep v1.3's end

  python3 -I -B f1_007_candidate.py cases --packs DIR --out cases.json
  python3 -I -B f1_007_candidate.py full --input-root ROOT --v13-out OUT --manifest M --workers 6 --out full.json --listing new.tsv
  python3 -I -B f1_007_candidate.py sample --packs DIR --gold DIR [DIR ...] --rounds 5 --out sample.json

Outputs hold counts, doc_ids and redacted addresses (first character, length, domain) only.
"""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import multiprocessing as mp
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_clean_runs import ASCII_ADDR, kind, spans_of  # noqa: E402

# Main's cleaner v1.3, found from this file's place in the repo (teams/01-data-a/jobs/logs/<folder>/scripts/), or F1_007_CLEAN.
CLEAN = Path(os.environ.get('F1_007_CLEAN', Path(__file__).resolve().parents[4] / 'spec_v1_3' / 'clean.py'))
PIN = '5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a'

LOCAL = r"([A-Za-z0-9._%+ﬀ-ﬆ-]+)"
DOMAIN = r"@([A-Za-z0-9ﬀ-ﬆ-]+(?:\.[A-Za-z0-9ﬀ-ﬆ-]+)*"
CURRENT = (r"(?<![\w.+%-])" + LOCAL + DOMAIN +
           r"\.(?:[A-Za-zﬀ-ﬆ]{2,}|[ﬀ-ﬆ]))(?![\w-]|\.[\w-])")
BEFORE = r"(?<![A-Za-z0-9_.+%ﬀ-ﬆ-])"            # was (?<![\w.+%-]): \w is every script's letters and digits
AFTER = r"(?![A-Za-z_ﬀ-ﬆ]|\.[A-Za-z0-9_ﬀ-ﬆ-])"   # was (?![\w-]|\.[\w-])
COMMON = ("com|org|net|edu|gov|mil|int|info|biz|name|pro|io|co|ai|me|tv|in|uk|us|ca|au|nz|de|fr|es|it|nl|be|ch|at|se|no|dk|"
          "fi|pl|ru|ua|cn|jp|kr|tw|hk|sg|my|id|ph|th|vn|br|mx|ar|cl|za|ng|ke|eu|ac")
PATTERNS = {
    'replica': CURRENT,
    'A': BEFORE + LOCAL + DOMAIN + r"\.(?:[A-Za-zﬀ-ﬆ]{2,}|[ﬀ-ﬆ]))" + AFTER,
    'B': BEFORE + LOCAL + DOMAIN + r"\.(?:(?i:" + COMMON + r")" + AFTER +
         r"|(?:[A-Za-zﬀ-ﬆ]{2,}|[ﬀ-ﬆ])(?![\w-]|\.[\w-])))",
}
VARIANTS = ('v13', 'replica', 'A', 'B')
RED = re.compile(r'[^\s@<>]+@[^\s@<>]+')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def card_parts(module):
    """The real card's pattern, file-end test and pack scope, read from its closures."""
    outer = inspect.getclosurevars(module._shared_f1_007()).nonlocals  # the factory is cached; it returns the card
    inner = inspect.getclosurevars(outer['medicine_f1']).nonlocals
    return inner['EMAIL'], inspect.getclosurevars(inner['_mask']).nonlocals['FILE_END'], outer['SPEC_PACKS']


def make_card(pattern, file_end, scope):
    email = re.compile(pattern)

    def _mask(match):
        return match.group() if file_end.search(match.group(2)) else "<EMAIL>"

    def medicine(doc):
        if doc.get("pack_id") not in scope:
            return ("keep", doc["text"])
        t = doc["text"]
        if "@" in t:
            t = email.sub(_mask, t)
        return ("fix" if t != doc["text"] else "keep", t)
    return medicine


def load(variant):
    if sha256(CLEAN) != PIN:
        sys.exit('clean.py is not the v1.3 pin')
    spec = importlib.util.spec_from_file_location('clean_' + variant, CLEAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    email, file_end, scope = card_parts(module)
    real = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), email.pattern)  # clean.py writes ﬀ as an escape
    assert real == CURRENT and email.flags == re.compile(CURRENT).flags, 'the card pattern is not the one this script copied'
    if variant != 'v13':
        card = make_card(PATTERNS[variant], file_end, scope)

        def factory():
            return card
        module._ID[factory] = module._ID[module._shared_f1_007]  # _run checks each factory's scope by its rule ID
        module._SHARED = (module._shared_e3_005, factory)
    return module


def red(s):
    return RED.sub(lambda m: f"{m.group(0)[:1]}*({len(m.group(0).partition('@')[0])})@{m.group(0).partition('@')[2]}", s).replace('\n', '⏎')


# ------------------------------------------------------------------ small cases
AT = '@'
FORMS = {  # TSAI's six forms on #1342, each between spaces
    'personal': 'jane.roe' + AT + 'gmail.com', 'personal, ligature': 'raﬁq.khan' + AT + 'gmail.com',
    'role': 'info' + AT + 'acme.in', 'role, ligature': 'oﬃce' + AT + 'acme.in',
    'example domain': 'someone' + AT + 'example.com', '.gov': 'help' + AT + 'uidai.gov.in'}
STUCK = [  # (name, pack, text, the address that must go)
    ('digit after (forum dump)', 'math-megamath', 'Oct 28, 2013 1:31:54 PM jane.roe' + AT + 'gmail.com0Re: The thread', 'jane.roe' + AT + 'gmail.com'),
    ('hyphen after (bzr revid)', 'cadj-commits', 'bzr revid: mrx' + AT + 'tinyerp.com-20110204091248-wnzm7ft6cx3v34', 'mrx' + AT + 'tinyerp.com'),
    ('Gujarati suffix after', 'ind-gu-fw2', 'તમે અમારો someone' + AT + 'example.orgને ઈમેઈલ કરીને', 'someone' + AT + 'example.org'),
    ('Tamil suffix after', 'ind-ta-fw2', 'இருந்தால், someone' + AT + 'example.org-க்கு மின்னஞ்சல்', 'someone' + AT + 'example.org'),
    ('Bengali word before', 'ind-bn-fw2', 'প্রকাশিত। ইমেইলfeedback' + AT + 'example.org. Bangla', 'feedback' + AT + 'example.org'),
    ('Korean word before', 'en-fineweb-edu', 'please contact 가입머니editor' + AT + 'actionbioscience.org for reprint', 'editor' + AT + 'actionbioscience.org'),
    ('feed dump, digits both sides', 'ind-hi-hplt', 'profile/12345678901234567890noreply' + AT + 'blogger.com0tag:blogger.com', 'noreply' + AT + 'blogger.com'),
]
KEEP = [  # (name, pack, text, the string that must stay)
    ('matmul with digit', 'code-python', 'out = h' + AT + 'self.fc1(x)\n', 'h' + AT + 'self.fc1'),
    ('matmul, attribute with _', 'code-python', 'predicted = X' + AT + 'self.coef_\n', 'X' + AT + 'self.coef_'),
    ('matmul, short name', 'code-python', 'y = x' + AT + 'self.W2\n', 'x' + AT + 'self.W2'),
    ('doc comment id', 'code-rust', '/// [timestamp] <- id' + AT + 'id.msg_name(args)\n', 'id' + AT + 'id.msg_name'),
    ('retina image', 'cadj-stackexchange', '![logo](img/logo' + AT + '2x.png)', 'logo' + AT + '2x.png'),
    ('npm version', 'cadj-commits', 'bump jquery' + AT + '3.6.0.min.js', 'jquery' + AT + '3.6.0.min.js'),
    ('systemd unit', 'cadj-stackexchange', 'sudo mv /etc/systemd/system/getty' + AT + 'tty1.service.d/a.conf', 'getty' + AT + 'tty1.service.d'),
    ('decorator', 'code-python', '@property\ndef name(self):\n    return 1\n', '@property'),
    ('npm scope', 'code-js-ts', 'import x from "@babel/core";\n', '@babel/core'),
    ('localhost', 'en-dclm', 'Connect to postgres' + AT + 'localhost on port 5432.', 'postgres' + AT + 'localhost'),
]


def run_case(modules, pack, text, meta):
    doc = dict(meta.get(pack, {}), doc_id='case', pack_id=pack, text=text)
    return {v: modules[v].clean(dict(doc)) for v in modules}


def cases(args):
    modules = {v: load(v) for v in ('v13', 'A', 'B')}
    meta = {}
    for part in sorted(args.packs.glob('*.parquet')):
        row = pq.read_table(part).slice(0, 1).to_pylist()[0]
        meta[part.stem] = {k: v for k, v in row.items() if k not in ('text', 'doc_id')}
    report = {'forms': {}, 'stuck': [], 'keep': []}
    for form, address in FORMS.items():
        tally = {v: Counter() for v in modules}
        for pack in sorted(meta):
            out = run_case(modules, pack, 'For questions write to ' + address + ' and we reply.\n', meta)
            for v, (action, text) in out.items():
                tally[v]['dropped' if action == 'drop' else 'masked' if address not in text and '<EMAIL>' in text else 'kept'] += 1
        report['forms'][form] = {v: dict(t) for v, t in tally.items()}
    for group, items, want in (('stuck', STUCK, 'masked'), ('keep', KEEP, 'kept')):
        for name, pack, text, target in items:
            out = run_case(modules, pack, text, meta)
            got = {v: ('dropped' if a == 'drop' else 'masked' if target not in t else 'kept') for v, (a, t) in out.items()}
            report[group].append(dict(case=name, pack=pack, want=want, **got))
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print('six forms x', len(meta), 'packs:')
    for form, t in report['forms'].items():
        print(f'  {form:20s}', '  '.join(f'{v}: {dict(c)}' for v, c in t.items()))
    for group in ('stuck', 'keep'):
        print(f'{group} cases (want {"masked" if group == "stuck" else "kept"}):')
        for r in report[group]:
            print(f"  {r['case']:30s} {r['pack']:20s} v13 {r['v13']:8s} A {r['A']:8s} B {r['B']}")


# ------------------------------------------------------------------ full sample
MODS = {}


def init():
    for v in ('replica', 'A', 'B'):
        MODS[v] = load(v)


def full_part(job):
    shard, input_root, v13_root = job
    rel, started = shard['path'], time.monotonic()
    raw = pq.read_table(Path(input_root) / rel)
    raw = raw.filter(pc.match_substring(raw['text'], '@'))
    v13 = pq.read_table(Path(v13_root) / rel, columns=['doc_id', 'text'])
    v13 = v13.filter(pc.is_in(v13['doc_id'], value_set=raw['doc_id']))
    kept = dict(zip(v13['doc_id'].to_pylist(), v13['text'].to_pylist()))
    item = dict(part=rel, pack=shard['pack_id'], docs_with_at=raw.num_rows, replica_mismatch=0)
    out = {v: dict(differ=0, action_changes=[], by_class=Counter(), spans=Counter(), other=[], unaligned=[],
                   idempotence_failures=[], new=[], left_docs=0) for v in ('A', 'B')}
    addr = re.compile(ASCII_ADDR)
    for row in raw.to_pylist():
        doc_id, base = row['doc_id'], kept.get(row['doc_id'])
        action, text = MODS['replica'].clean(dict(row))
        if (action == 'drop') != (base is None) or (base is not None and text != base):
            item['replica_mismatch'] += 1
        for v in ('A', 'B'):
            o = out[v]
            action, text = MODS[v].clean(dict(row))
            if action == 'drop' or base is None:
                if (action == 'drop') != (base is None):
                    o['action_changes'].append(doc_id)
                continue
            if addr.search(text):
                o['left_docs'] += 1
            if text == base:
                continue
            o['differ'] += 1
            found = spans_of(base, text)
            if found is None:
                o['unaligned'].append(doc_id)
                o['by_class']['unaligned'] += 1
                continue
            kinds = [kind(g, s) for g, s in found]
            o['spans'].update(kinds)
            o['by_class']['+'.join(sorted(set(k for k in kinds if k != 'same'))) or 'same'] += 1
            if 'other' in kinds:
                o['other'].append(doc_id)
            for (g, s), k in zip(found, kinds):
                if k != 'same':
                    at = base.find(s)
                    o['new'].append((doc_id, k, red(s), red(base[max(0, at - 25):at]), red(base[at + len(s):at + len(s) + 25])))
            again_action, again = MODS[v].clean(dict(row, text=text))
            if again_action == 'drop' or again != text:
                o['idempotence_failures'].append(doc_id)
    for v in out:
        out[v]['by_class'], out[v]['spans'] = dict(out[v]['by_class']), dict(out[v]['spans'])
    item.update(out)
    item['seconds'] = round(time.monotonic() - started, 2)
    return item


def full(args):
    manifest = json.loads(args.manifest.read_text())
    shards = sorted(manifest['shards'], key=lambda s: -s['text_bytes'])
    jobs = [(s, str(args.input_root), str(args.v13_out)) for s in shards]
    method = 'fork' if sys.platform.startswith('linux') else 'spawn'
    started, parts = time.monotonic(), []
    with mp.get_context(method).Pool(args.workers, initializer=init) as pool:
        for item in pool.imap_unordered(full_part, jobs):
            parts.append(item)
            print(json.dumps({'part': item['part'], 'at': item['docs_with_at'], 'replica_mismatch': item['replica_mismatch'],
                              'A': item['A']['differ'], 'B': item['B']['differ'], 's': item['seconds']}), flush=True)
    totals = {'docs_with_at': sum(p['docs_with_at'] for p in parts), 'replica_mismatch': sum(p['replica_mismatch'] for p in parts)}
    packs = defaultdict(lambda: defaultdict(Counter))
    with args.listing.open('w') as listing:
        listing.write('variant\tpack\tdoc_id\tclass\tspan\tbefore\tafter\n')
        for v in ('A', 'B'):
            t = Counter()
            for p in parts:
                o = p[v]
                for key in ('differ', 'left_docs'):
                    t[key] += o[key]
                    packs[p['pack']][v][key] += o[key]
                for key in ('action_changes', 'other', 'unaligned', 'idempotence_failures'):
                    t[key] += len(o[key])
                    packs[p['pack']][v][key] += len(o[key])
                for k, n in o['spans'].items():
                    t['spans_' + k] += n
                for row in o['new']:
                    listing.write('\t'.join((v, p['pack']) + tuple(row)) + '\n')
            totals[v] = dict(t)
    report = dict(cleaner_sha256=PIN, patterns=PATTERNS, seconds=round(time.monotonic() - started, 1), totals=totals,
                  packs={k: {v: dict(c) for v, c in d.items()} for k, d in sorted(packs.items())},
                  lists={p['part']: {v: {k: p[v][k] for k in ('action_changes', 'other', 'unaligned', 'idempotence_failures')}
                                     for v in ('A', 'B')} for p in parts})
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({'seconds': report['seconds'], 'totals': totals}, indent=1))


# ------------------------------------------------------------------ sample: gold and timing
def sample(args):
    modules = {v: load(v) for v in ('v13', 'A', 'B')}
    docs = []
    for part in sorted(args.packs.glob('*.parquet')):
        docs.extend(pq.read_table(part).to_pylist())
    gold = set()
    for folder in args.gold:
        for path in sorted(folder.glob('*_gold.csv')):
            with path.open(newline='', encoding='utf-8-sig') as f:
                gold.update(r['doc_id'] for r in csv.DictReader(f))
    results = {v: [modules[v].clean(dict(d)) for d in docs] for v in modules}
    changed = {v: Counter() for v in ('A', 'B')}
    gold_changed = {v: Counter() for v in ('A', 'B')}
    gold_ids = {v: [] for v in ('A', 'B')}
    for i, d in enumerate(docs):
        for v in ('A', 'B'):
            if results[v][i] != results['v13'][i]:
                changed[v][d['pack_id']] += 1
                if d['doc_id'] in gold:
                    gold_changed[v][d['pack_id']] += 1
                    gold_ids[v].append(d['doc_id'])
    for _, module in modules.items():
        for d in docs[::50]:
            module.clean(dict(d))
    order = list(modules)
    times = {v: [] for v in order}
    for r in range(args.rounds):
        for v in order[r % len(order):] + order[:r % len(order)]:
            started = time.perf_counter()
            for d in docs:
                modules[v].clean(d)
            times[v].append(round(time.perf_counter() - started, 3))
        print(json.dumps({'round': r + 1, **{v: t[-1] for v, t in times.items()}}), flush=True)
    timing = {v: dict(seconds=t, best=min(t), median=statistics.median(t), best_over_v13=round(min(t) / min(times['v13']), 3),
                      median_over_v13=round(statistics.median(t) / statistics.median(times['v13']), 3)) for v, t in times.items()}
    report = dict(cleaner_sha256=PIN, documents=len(docs), gold_ids_known=len(gold),
                  changed={v: dict(c) for v, c in changed.items()}, gold_changed={v: dict(c) for v, c in gold_changed.items()},
                  gold_changed_ids=gold_ids, timing=timing)
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('documents', 'gold_ids_known', 'changed', 'gold_changed')}, indent=1))
    print(json.dumps({v: {k: x for k, x in t.items() if k != 'seconds'} for v, t in timing.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cases')
    c.add_argument('--packs', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('full')
    f.add_argument('--input-root', type=Path, required=True)
    f.add_argument('--v13-out', type=Path, required=True)
    f.add_argument('--manifest', type=Path, required=True)
    f.add_argument('--workers', type=int, default=6)
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--listing', type=Path, required=True)
    s = sub.add_parser('sample')
    s.add_argument('--packs', type=Path, required=True)
    s.add_argument('--gold', type=Path, nargs='+', required=True)
    s.add_argument('--rounds', type=int, default=5)
    s.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    {'cases': cases, 'full': full, 'sample': sample}[args.cmd](args)


if __name__ == '__main__':
    main()
