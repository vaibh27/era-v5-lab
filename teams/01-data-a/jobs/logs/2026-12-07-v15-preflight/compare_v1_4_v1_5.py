"""Run cleaner v1.4 and cleaner v1.5 on every document of the sample packs and say which disabled rule makes each difference. IDs and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/compare_v1_4_v1_5.py --packs <folder with the 38 pack Parquets>

v1.5 is v1.4 with five rules switched off (DISABLED_RULES, #1590). Besides v1.4 and v1.5 the script runs, made in memory from v1.5's file:
  all_on:  v1.5 with DISABLED_RULES empty. It must give v1.4's answer on every document ("other" counts where it does not): then the
           disabled rules are the only change between the two cleaners on these packs.
  one_on:  for each disabled rule r, v1.5 with only r switched back on. A difference is put on r when that run differs from v1.5.
A difference with no such rule, or with more than one, is listed as such. "to keep" counts documents v1.4 drops that v1.5 keeps,
"from fix" documents v1.4 changes that v1.5 leaves as they came in.
"""
import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

A = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--packs", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(A / "harmtest"))
import harm_test as ht  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def load(name, path, disabled=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if disabled is not None:
        mod.DISABLED_RULES = frozenset(disabled)
    return mod


v14 = load("clean_v14", A / "spec_v1_4/clean.py")
v15 = load("clean_v15", A / "spec_v1_5/clean.py")
DIS = sorted(v15.DISABLED_RULES)
all_on = load("clean_v15_all_on", A / "spec_v1_5/clean.py", ())
one_on = {r: load(f"clean_v15_on_{r}", A / "spec_v1_5/clean.py", set(DIS) - {r}) for r in DIS}

tot = Counter()
by_rule_total = Counter()
print(f"{'pack':22} {'docs':>5} {'identical':>9} {'differ':>6} {'other':>5} {'to keep':>7} {'from fix':>8} {'differ in gold':>14}  "
      "by disabled rule | doc_ids that differ in gold")
for path in sorted(args.packs.glob("*.parquet")):
    pack = path.stem
    names = pq.read_schema(path).names
    rows = pq.read_table(path, columns=[c for c in ("doc_id", "text", "url", "lang_label") if c in names]).to_pylist()
    gold_file = A / "gold" / f"{pack}_gold.csv"
    if not gold_file.exists():
        gold_file = A.parent / "02-data-b" / "gold" / f"{pack}_gold.csv"
    gold = set(ht.read_gold(gold_file)) if gold_file.exists() else set()
    c, by_rule, gold_ids = Counter(), Counter(), []
    for row in rows:
        doc = dict(row, pack_id=pack)
        a, b = v14.clean(doc), v15.clean(doc)
        c["docs"] += 1
        if all_on.clean(doc) != a:
            c["other"] += 1
        if a == b:
            c["same"] += 1
            continue
        c["differ"] += 1
        c["to_keep"] += a[0] == "drop" and b[0] != "drop"
        c["from_fix"] += a[0] == "fix" and b[0] == "keep"
        if row["doc_id"] in gold:
            c["gold"] += 1
            gold_ids.append(row["doc_id"])
        rules = [r for r in DIS if one_on[r].clean(doc) != b]
        by_rule[rules[0] if len(rules) == 1 else ("none" if not rules else "+".join(rules))] += 1
    tot.update(c)
    by_rule_total.update(by_rule)
    shown = ", ".join(f"{r} {n}" for r, n in sorted(by_rule.items()))
    print(f"{pack:22} {c['docs']:5} {c['same']:9} {c['differ']:6} {c['other']:5} {c['to_keep']:7} {c['from_fix']:8} {c['gold']:14}  "
          f"{shown}{' | ' + ', '.join(gold_ids) if gold_ids else ''}")
print(f"{'all':22} {tot['docs']:5} {tot['same']:9} {tot['differ']:6} {tot['other']:5} {tot['to_keep']:7} {tot['from_fix']:8} {tot['gold']:14}  "
      + ", ".join(f"{r} {n}" for r, n in sorted(by_rule_total.items())))
ok = tot["other"] == 0 and not any(k == "none" for k in by_rule_total)
print(f"compare v1.4 v1.5: {tot['docs']} docs, {tot['same']} identical, {tot['differ']} differ ("
      + ", ".join(f"{r} {n}" for r, n in sorted(by_rule_total.items())) + f"), {tot['other']} other: " + ("OK" if ok else "DIFFERS"))
sys.exit(0 if ok else 1)
