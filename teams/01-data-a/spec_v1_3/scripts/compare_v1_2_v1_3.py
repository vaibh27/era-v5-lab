"""Run cleaner v1.2 and v1.3 on every document of the sample packs and list where they differ. IDs and counts only, no text.

python -I teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs <folder with the 38 pack Parquets>
v1.3 writes <SECRET> where v1.2 wrote EXAMPLE_SECRET (TSAI, #1342) and masks every e-mail address as <EMAIL> (DA-F1-007, TSAI). The script also
runs v1.3 with the e-mail card taken out, to tell the two apart. A difference is "e-mail" when v1.3 differs from that run, otherwise "placeholder only"
when v1.2's output with that one string mapped equals v1.3's, "key rule" when v1.3 has more <SECRET> than that (DA-E3-005), and "other" otherwise.
"other" should be 0, and so should "e-mail other" (a document the e-mail card changes in a way that is not only <EMAIL> in place of an address).
"""
import argparse, importlib.util, sys
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--packs', type=Path, required=True)
args = parser.parse_args()
A = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A / 'harmtest'))
import harm_test as ht
import pyarrow.parquet as pq

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
old = load('clean_v12', A / 'spec_v1_1/clean.py')
new = load('clean_v13', A / 'spec_v1_3/clean.py')
no_email = load('clean_v13_no_email', A / 'spec_v1_3/clean.py')
no_email._SHARED = (no_email._shared_e3_005,)   # the same cleaner without the e-mail card DA-F1-007
total = same = 0
only_key = other = ph_total = em_total = em_other = 0
print(f"{'pack':22} {'docs':>5} {'identical':>9} {'placeholder only':>16} {'key rule':>8} {'e-mail':>6} {'other':>5} {'e-mail other':>12} {'differ in gold':>14}  doc_ids that differ other than by e-mail")
for path in sorted(args.packs.glob('*.parquet')):
    pack = path.stem
    names = pq.read_schema(path).names
    cols = [c for c in ('doc_id', 'text', 'url', 'lang_label') if c in names]
    rows = pq.read_table(path, columns=cols).to_pylist()
    gold_file = A / 'gold' / f'{pack}_gold.csv'
    if not gold_file.exists():
        gold_file = A.parent / '02-data-b' / 'gold' / f'{pack}_gold.csv'
    gold = set(ht.read_gold(gold_file)) if gold_file.exists() else set()
    n = d = k = o = p = g = e = eo = 0
    ids = []; email_gold = []
    for row in rows:
        doc = dict(row, pack_id=pack)
        a, b, b0 = old.clean(doc), new.clean(doc), no_email.clean(doc)
        n += 1
        if a == b:
            continue
        d += 1
        g += row['doc_id'] in gold
        am = (a[0], a[1].replace('EXAMPLE_' + 'SECRET', '<SECRET>')) if a[0] != 'drop' else a
        base_ok = am == b0 or (b0[0] != 'drop' and am[0] != 'drop' and b0[1].count('<SECRET>') > am[1].count('<SECRET>'))  # v1.2 against the run without the e-mail card
        if b != b0:
            e += 1
            email_gold += [row['doc_id']] if row['doc_id'] in gold else []
            o += not base_ok
            # the e-mail card only puts <EMAIL> in place of text, and drops nothing
            if b0[0] == 'drop' or b[0] == 'drop' or '<EMAIL>' not in b[1] or b[1].count('<EMAIL>') <= b0[1].count('<EMAIL>'): eo += 1
            continue
        ids.append(row['doc_id'])
        if am == b: p += 1
        elif b[0] != 'drop' and am[0] != 'drop' and b[1].count('<SECRET>') > am[1].count('<SECRET>'): k += 1
        else: o += 1
    total += n; same += n - d; only_key += k; other += o; ph_total += p; em_total += e; em_other += eo
    print(f"{pack:22} {n:5} {n - d:9} {p:16} {k:8} {e:6} {o:5} {eo:12} {g:14}  {', '.join(ids)}{'  | e-mail in gold: ' + ', '.join(email_gold) if email_gold else ''}")
print(f"{'all':22} {total:5} {same:9} {ph_total:16} {only_key:8} {em_total:6} {other:5} {em_other:12}")
