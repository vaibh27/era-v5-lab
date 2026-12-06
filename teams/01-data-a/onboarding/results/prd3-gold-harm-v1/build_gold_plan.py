"""PRD-3 item 4, part A: which B2 source groups need gold first, and how much reading gold would take. Writes one CSV.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_plan.py

A source group is a hub ID, the cleaning route item 3 records for its packs and that route's reference packs
(../prd3-transfers-v1/rule_transfers.csv).
For each group:
  sample evidence   how many sampled documents the group's route changed (fix or drop): the 138-pack privacy replay
                    (privacy-v2-final, profile preserve-f1-v2) for that route, the historical execution
                    (current/pack_coverage.csv) where the historical profile is the proposed one, or none
  reference gold    the gold sets of the route's reference packs (Data A's gold/gold_coverage.csv; Data B's gold file for
                    cadj-commits) and their yield: gold documents per document read twice in full
  reads for 200     how many documents two readers would read to reach 200 gold documents, at the reference yields
  access            B1's access for the matching rows (open, gated-auto, gated-manual), so whether a sample can be
                    rebuilt from the Hub today
  tier              1: a route, a sample that can be rebuilt, and changes seen on the sample (read first)
                    2: a route and a rebuildable sample, but no change seen or no sample for this route
                    3: blocked: no route, incomplete metadata, or manual-gated access
Nothing is decided: the tiers order the reading, and pooling gold across a group's packs is a question for the owners.
"""
import sys
sys.dont_write_bytecode = True  # importing the item-1 builder must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import Counter, OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "prd3-metadata-v1"))
import build_reconciliation as rec  # noqa: E402  (its CSV reader and B1 matching)

OUT = HERE / "gold_plan.csv"
TRANSFERS = RESULTS / "prd3-transfers-v1/rule_transfers.csv"
COVERAGE = RESULTS / "current/pack_coverage.csv"
REPLAY = RESULTS / "privacy-v2-final/pack_reports.json"
DECISIONS = RESULTS / "cleaning-decisions-v2/pack_cleaning_decisions.csv"
GOLD_A = rec.DATA_A / "gold/gold_coverage.csv"
GOLD_B_COMMITS = rec.DATA_A.parent / "02-data-b/gold/cadj-commits_gold.csv"
TARGET = 200
COLUMNS = ("tier", "hub_id", "route", "reference_packs", "packs", "pack_ids", "b1_rank", "b1_net_new_tokens_B", "access",
           "metadata_complete", "sample_rows", "sample_changed", "sample_basis", "reference_gold",
           "reads_per_pack_for_200", "reads_all_packs_own_gold", "reads_one_pooled_set", "blockers", "decides")
DECIDES = ("gold: two readers who did not write the route's rules; pooling across packs: patilvijay23 and TSAI; "
           "harm PASS: the gate's reviewers on the final candidate hash")


def reference_gold():
    """{pack: (gold documents, yield or None)}."""
    gold = {}
    for r in rec.read_csv(GOLD_A):
        read_twice = int(r["docs_with_2_full_reads"])
        gold[r["pack_id"]] = (int(r["gold_docs"]), int(r["gold_docs"]) / read_twice if read_twice else None)
    with open(GOLD_B_COMMITS, encoding="utf-8") as stream:
        gold["cadj-commits"] = (sum(1 for _ in stream) - 1, None)  # Data B's coverage file has no cadj-commits row
    return gold


def reads(yields):
    """'a to b' documents for TARGET gold at the given yields, or 'unknown'."""
    known = [y for y in yields if y]
    if not known:
        return "unknown (no yield recorded)"
    lo, hi = math.ceil(TARGET / max(known)), math.ceil(TARGET / min(known))
    return str(lo) if lo == hi else f"{lo} to {hi}"


def scale(text, n):
    if text.startswith("unknown"):
        return text
    return " to ".join(str(int(x) * n) for x in text.split(" to "))


def main():
    transfers = rec.read_csv(TRANSFERS)
    coverage = {r["pack_id"]: r for r in rec.read_csv(COVERAGE)}
    decisions = {r["pack_id"]: r for r in rec.read_csv(DECISIONS)}
    replay = {p["pack_id"]: p["cleaning"]["actions"] for p in json.loads(REPLAY.read_text(encoding="utf-8"))["packs"]}
    ns = rec.read_csv(rec.DATA_A / "supply/new_sources_preliminary.csv")
    ranked = rec.read_csv(rec.DATA_A / "supply/b2_candidates.csv")
    gold = reference_gold()

    groups = OrderedDict()  # packs of one hub on one route can differ in reference pack (a code parser per language)
    for t in transfers:
        groups.setdefault((t["hub_id"], t["route"], t["reference_packs"]), []).append(t)

    out = []
    for (hub, route, _), packs in groups.items():
        rows, changed, bases, access, ranks, complete, blockers = 0, 0, Counter(), set(), [], 0, []
        for t in packs:
            pack = t["pack_id"]
            cov = coverage.get(pack)
            if route == "preserve-f1-v2" and pack in replay:
                a = replay[pack]
                rows, changed = rows + sum(a.values()), changed + a["fix"] + a["drop"]
                bases["privacy replay (preserve-f1-v2)"] += 1
            elif (cov and pack in decisions and decisions[pack]["historical_profile"] == route
                  and int(cov["input_rows"] or 0) > 0):
                rows += int(cov["input_rows"])
                changed += int(cov["fixed_rows"] or 0) + int(cov["dropped_rows"] or 0)
                bases["historical execution (same profile)"] += 1
            elif route in ("markup-prose-login-v1", "email-login-safe-v1") and pack in replay:
                bases["no sample for this route (replay was on preserve-f1-v2)"] += 1
            else:
                bases["no sample for this route"] += 1
            complete += 1 if (cov and cov["metadata_complete"] == "True") or (not cov and t["profile_v2"] == "not in v2") \
                else 0
            for b in rec.for_pack(rec.b1_rows(ns, hub), pack):
                access.add(b["access"])
            for b in rec.for_pack(rec.b1_rows(ranked, hub), pack):
                # B1 ranks some rows "after access" instead of a number: those sort after every numbered rank
                key = (0, int(b["rank"])) if b["rank"].isdigit() else (1, b["rank"])
                ranks.append((key, b["net_new_tokens_B"]))
        refs = t["reference_packs"].split()
        ref_text = "; ".join(f"{r}: {gold[r][0]} gold" + (f" (yield {gold[r][1]:.0%})" if gold[r][1] else "")
                             if r in gold else f"{r}: no gold" for r in refs) or "no reference pack"
        per_pack = reads([gold[r][1] for r in refs if r in gold]) if refs else "no route"
        if route == "none proposed":
            blockers.append("no cleaning route proposed")
        if complete < len(packs):
            blockers.append(f"metadata incomplete for {len(packs) - complete} pack(s)")
        if "gated-manual" in access:
            blockers.append("manual-gated access: a sample cannot be rebuilt until access is granted")
        if not access:
            blockers.append("no B1 access recorded")
        rank = min(ranks) if ranks else None
        tier = 3 if blockers else (1 if changed else 2)
        out.append(dict(
            tier=tier, hub_id=hub, route=route, reference_packs=" ".join(refs) or "none", packs=len(packs), pack_ids=" ".join(t["pack_id"] for t in packs),
            b1_rank=rank[0][1] if rank else "not ranked", b1_net_new_tokens_B=rank[1] if rank else "",
            _rank_key=rank[0] if rank else (2, ""),
            access="; ".join(sorted(access)) or "not recorded", metadata_complete=f"{complete} of {len(packs)}",
            sample_rows=rows, sample_changed=changed, sample_basis="; ".join(f"{k}: {v}" for k, v in bases.items()),
            reference_gold=ref_text, reads_per_pack_for_200=per_pack,
            reads_all_packs_own_gold=scale(per_pack, len(packs)) if per_pack != "no route" else "no route",
            reads_one_pooled_set=per_pack, blockers="; ".join(blockers), decides=DECIDES))

    out.sort(key=lambda o: (o["tier"], o["_rank_key"], -o["packs"]))
    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out)
    def low(text):  # the lower end of an "a to b" range, or None
        return int(text.split(" to ")[0]) if text[:1].isdigit() else None

    tiers = {}
    for t in (1, 2, 3):
        rows = [o for o in out if o["tier"] == t]
        tiers[t] = {"groups": len(rows), "packs": sum(o["packs"] for o in rows),
                    "reads_own_gold_at_least": sum(low(o["reads_all_packs_own_gold"]) or 0 for o in rows),
                    "reads_pooled_at_least": sum(low(o["reads_one_pooled_set"]) or 0 for o in rows),
                    "packs_with_no_reference_yield": sum(o["packs"] for o in rows
                                                         if o["reads_one_pooled_set"].startswith("unknown"))}
    print(json.dumps({"groups": len(out), "packs": sum(o["packs"] for o in out), "tiers": tiers}))


if __name__ == "__main__":
    main()
