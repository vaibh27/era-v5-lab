"""Why cleaner v1.3 changes some documents again on a second pass that v1.2 does not: the rules that act on the second pass.

    python3 -I -B second_pass_rules.py --compare-v13 L/logs/compare_v12_v13_9a273554_full_sample.json \
        --compare-v12 L/logs/idempotence_v12_full_sample.json --input-root inputs/tokenizer_sample_v0 \
        --clean teams/01-data-a/spec_v1_3/clean.py --sha256 SHA --out L/logs/second_pass_new.json

The documents are those v1.3's second pass changes (compare_clean_runs.py --clean-b) and v1.2's does not. Each is cleaned
once with clean() (the first pass). Its first-pass text then goes through the same rules one at a time, in clean()'s order
(the pack's family, the shared F1, the shared cards; a rule runs only on the packs its scope names), and every rule that
changes or drops it is recorded with what changed: placeholders added (<ADDRESS>, <PHONE>, <EMAIL>, ...), lines removed,
or other text. The step-by-step result is checked against clean() on the first-pass text. Rule IDs and counts only.
"""
import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

TAG = re.compile(r'<[A-Z_]+>')


def failed(path):
    """{part: {doc_id: action}} of a compare_clean_runs.py report's second-pass failures."""
    report = json.loads(Path(path).read_text())
    return {p['part']: {d['doc_id']: d['action'] for d in p.get('idempotence_failed', [])} for p in report['per_part']}


def what_changed(before, after):
    added = Counter(TAG.findall(after)) - Counter(TAG.findall(before))
    if added:
        return 'added ' + '+'.join(f'{t}x{n}' if n > 1 else t for t, n in sorted(added.items()))
    lost = len(before.splitlines()) - len(after.splitlines())
    if lost > 0:
        return f'removed {lost} line' + ('s' if lost > 1 else '')
    return 'other text'


def trace(module, row):
    """The rules that act when clean() runs on this row, in order: [(rule_id, 'drop' | what changed)]."""
    d, acted = dict(row), []
    for make in (*module._PIPELINES[module._FAMILY[row['pack_id']]], module._shared_f1_rule, *module._SHARED):
        rule = module._ID[make]
        if row['pack_id'] not in module.SCOPE[rule]:
            continue
        action, text = make()(d)
        if action == 'drop':
            acted.append((rule, 'drop'))
            return acted, ('drop', row['text'])
        if text != d['text']:
            acted.append((rule, what_changed(d['text'], text)))
        d['text'] = text
    return acted, ('fix' if d['text'] != row['text'] else 'keep', d['text'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--compare-v13', type=Path, required=True)
    ap.add_argument('--compare-v12', type=Path, required=True)
    ap.add_argument('--input-root', type=Path, required=True)
    ap.add_argument('--clean', type=Path, required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if hashlib.sha256(args.clean.read_bytes()).hexdigest() != args.sha256:
        raise SystemExit('clean.py is not its pin')
    spec = importlib.util.spec_from_file_location('clean_v13', args.clean)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    v13, v12 = failed(args.compare_v13), failed(args.compare_v12)
    new = {part: {i: a for i, a in ids.items() if i not in v12.get(part, {})} for part, ids in v13.items()}
    new = {part: ids for part, ids in new.items() if ids}
    docs, by_pattern, by_rule, by_pack = [], Counter(), Counter(), defaultdict(Counter)
    mismatch = 0
    for part, ids in sorted(new.items()):
        table = pq.read_table(args.input_root / part)
        rows = table.filter(pc.is_in(table['doc_id'], value_set=pa.array(sorted(ids)))).to_pylist()
        for row in rows:
            first_action, first = module.clean(dict(row))
            acted, result = trace(module, dict(row, text=first))
            if result != module.clean(dict(row, text=first)):
                mismatch += 1
            pattern = '; '.join(f'{r} {w}' for r, w in acted) or 'nothing'
            by_pattern[pattern] += 1
            for r, w in acted:
                by_rule[f'{r} {w.split(" ")[0]}'] += 1
            by_pack[row['pack_id']][pattern] += 1
            docs.append(dict(part=part, doc_id=row['doc_id'], first_pass=first_action, second_pass=result[0], rules=acted))
    report = dict(cleaner_sha256=args.sha256, documents=len(docs), trace_mismatch=mismatch,
                  by_pattern=dict(by_pattern.most_common()), by_rule=dict(by_rule.most_common()),
                  by_pack={k: dict(v.most_common()) for k, v in sorted(by_pack.items())}, documents_list=docs)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('documents', 'trace_mismatch', 'by_pattern', 'by_rule')}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
