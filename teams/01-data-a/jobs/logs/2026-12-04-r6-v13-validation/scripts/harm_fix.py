"""Main's v1.3 harm test (spec_v1_3/scripts/run_current_harm.py) with the e-mail card swapped in memory. Validation, not pipeline code.

    python3 -I -B harm_fix.py --variant v13|B --packs DIR --out DIR [--repo REPO]

The loop below is run_current_harm.py's, copied line for line: every rule alone on each pack's gold documents and clean() on
them (harm_test.py), and on Data B packs the Indic engine (harm_test_indic.py). Both engines and clean.py are the repo's files,
loaded unchanged. The only difference is how the cleaner is loaded: f1_007_candidate.load(variant) checks clean.py's pin and,
for variant B, replaces the DA-F1-007 card with the fix suggested on #1342 in memory. Variant v13 swaps nothing, so it must
reproduce run_current_harm.py's result exactly. IDs and counts only. --repo defaults to the checkout this file is in.
"""
import argparse, csv, hashlib, importlib.util, json, sys
from fractions import Fraction
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[6])  # <repo>/teams/01-data-a/jobs/logs/<folder>/scripts/
parser.add_argument('--variant', choices=('v13', 'B'), required=True)
parser.add_argument('--packs', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
ROOT = args.repo.resolve()
OUT = args.out.resolve(); OUT.mkdir(parents=True, exist_ok=True)
PACKS = args.packs.resolve()
A = ROOT / 'teams/01-data-a'; B = ROOT / 'teams/02-data-b'
sys.path.insert(0, str(A / 'harmtest'))
import harm_test as ht  # noqa: E402
sys.path.insert(0, str(A / 'jobs/logs/2026-12-04-r6-v13-validation/scripts'))
import f1_007_candidate as cand  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


c = cand.load(args.variant)
assert Path(c.__file__).resolve() == (A / 'spec_v1_3/clean.py').resolve()
db = load('indic_harm', B / 'tools/harm_test_indic.py')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
scope = json.loads((A / 'jobs/2026-11-19-first-training/approved_inputs.json').read_text())
meta = {'variant': args.variant, 'cleaner_sha256': sha(Path(c.__file__)), 'data_a_harm_sha256': sha(Path(ht.__file__)),
        'data_b_harm_sha256': sha(Path(db.__file__)), 'limit_percent': 1, 'timeout_seconds': 5, 'packs': []}


def indic_result(name, fn, docs):
    result = {k: [] for k in ('changed', 'dropped', 'errors', 'joiners', 'form')}
    for id_, doc in docs.items():
        def step(text): return fn(dict(doc, text=text))
        row = db.run_rule(name, [step], [(doc['pack_id'], id_, doc['text'])], 5)
        for key in result: result[key].extend(row[key])
    return {'rule': name, 'result': db.verdict_of(result, len(docs), Fraction(1)), **result}


for pack in scope['allowed_train_packs']:
    team = B if pack.startswith(('ind-', 'cadj-')) else A
    gold = team / 'gold' / f'{pack}_gold.csv'; parquet = PACKS / f'{pack}.parquet'
    record = {'pack': pack, 'team': team.name, 'supported': pack in c._FAMILY, 'gold': str(gold.relative_to(ROOT)), 'pack_sha256': sha(parquet), 'status': 'NOT_TESTABLE'}
    if not gold.exists():
        record['reason'] = 'gold file missing'
    else:
        record['gold_sha256'] = sha(gold)
        try:
            ids = ht.read_gold(gold); docs = ht.read_pack_docs(parquet, ids)
            for doc in docs.values(): doc['pack_id'] = pack
            family = c._FAMILY.get(pack)
            factories = (*c._PIPELINES[family], c._shared_f1_rule, *c._SHARED) if family else ()
            rules = [(c._ID[f], f()) for f in factories if pack in c.SCOPE[c._ID[f]]]
            results = [ht._result(rid, ht.run_rule(fn, docs, 5), len(docs), Fraction(1)) for rid, fn in rules]
            pipeline = ht._result('clean()', ht.run_rule(c.clean, docs, 5), len(docs), Fraction(1))
            record.update(gold_count=len(docs), rules_alone=results, pipeline=pipeline)
            record['status'] = 'ERROR' if any(r['result'] == 'ERROR' for r in results + [pipeline]) else 'FAIL' if any(r['result'] != 'PASS' for r in results + [pipeline]) else 'PASS'
            if team == B:
                record['indic_rules'] = [indic_result(rid, fn, docs) for rid, fn in rules]
                record['indic_pipeline'] = indic_result('clean()', c.clean, docs)
                if any(r['result'] != 'PASS' for r in record['indic_rules'] + [record['indic_pipeline']]): record['status'] = 'FAIL'
        except ht.NotTestable:
            record['reason'] = 'gold set empty'
        except Exception as exc:
            record['status'] = 'ERROR'; record['reason'] = type(exc).__name__
    (OUT / f'{pack}.json').write_text(json.dumps(record, indent=2) + '\n')
    meta['packs'].append({k: v for k, v in record.items() if k not in ('rules_alone', 'indic_rules', 'pipeline', 'indic_pipeline')})
    print(pack, record['status'], 'gold', record.get('gold_count', '-'), 'supported', record['supported'], flush=True)
    (OUT / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
print('COMPLETE', flush=True)
