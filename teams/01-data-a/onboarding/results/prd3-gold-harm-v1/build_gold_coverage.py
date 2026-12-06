"""PRD-3 item 4: which existing gold covers each B2 pack, and what new reading is left. Writes one CSV.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_coverage.py

Existing gold first, new gold last. For each pack (item 3's rule_transfers.csv, 175 rows):
  existing gold     the gold sets of the route's reference packs, with main's per-rule harm results on them
                    (spec_v1_1/results/cleaner/harm_2026_11_23/reports.json: each rule alone on each in-mix pack,
                    for cleaner d275556e; the current pin b9e78f73 changed DA-A5-002 and a B4 rule, so the R rerun
                    on the current pin is the check)
  class             unchanged transfer: pinned rules the reference packs already run, applied unchanged;
                    modified rules: a rule of that set left out by exception (none since the rule owner kept
                    DA-C8-002 on for Nemotron-SFT-Math-v4, 3 Dec);
                    new profile: B2 code the pinned cleaner does not have (the markup and email experiments);
                    no route
  tier              R+T: rerun the route on the reference gold (no reading), then read only what the route
                    changes in a fresh sample of the B2 pack, plus a few unchanged controls per group;
                    R+N: rerun on the reference gold, and build new gold, pooled per route, because the cleaning
                    behaviour is new or modified;
                    blocked: no route, incomplete metadata or manual-gated access (item 4 part A, tier 3)
  reading           for T, the documents the route is expected to change in a 500-document sample (from the
                    pilot's change rate; 50 at most per pack) plus CONTROLS unchanged documents per group; for N,
                    the documents two readers read to reach the gold target at the reference yield (Data A's
                    median yield when the reference records none). Reviews are two per document, and a reviewer
                    does at most MAX_REVIEWS, so reviewers = ceil(2 x documents / MAX_REVIEWS).
The B2 guards (B2-NFC-001, B2-BLANK-001, B2-PROPOSAL-URL-CREDENTIAL-001) are not in the pinned cleaner and have no
harm result on any gold; the reference rerun is their first test. Nothing is decided: the tiers and sizes are a
proposal for patilvijay23 and TSAI.
"""
import sys
sys.dont_write_bytecode = True

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
from collections import Counter, OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
DATA_A = RESULTS.parents[1]
OUT = HERE / "gold_coverage.csv"
TRANSFERS = RESULTS / "prd3-transfers-v1/rule_transfers.csv"
TERMS = RESULTS / "prd3-terms-v1/terms_attribution.csv"
PLAN = HERE / "gold_plan.csv"
REPLAY = RESULTS / "privacy-v2-final/pack_reports.json"
COVERAGE = RESULTS / "current/pack_coverage.csv"
DECISIONS = RESULTS / "cleaning-decisions-v2/pack_cleaning_decisions.csv"
HARM = DATA_A / "spec_v1_1/results/cleaner/harm_2026_11_23/reports.json"
GOLD_A = DATA_A / "gold/gold_coverage.csv"
SAMPLE, CAP, CONTROLS, TARGET, MAX_REVIEWS = 500, 50, 20, 200, 100
EXPERIMENTS = ("markup-prose-login-v1", "email-login-safe-v1")
COLUMNS = ("pack_id", "hub_id", "route", "class", "tier", "reference_gold", "rules_on_reference_gold",
           "rules_pass", "rules_fail", "rules_not_tested", "b2_guards", "pilot_change_rate", "t_documents",
           "n_set", "distribution_note", "why")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    transfers = read(TRANSFERS)
    plan = {p: row for row in read(PLAN) for p in row["pack_ids"].split()}
    terms = {p: row for row in read(TERMS) for p in row["pack_ids"].split()}
    decisions = {r["pack_id"]: r for r in read(DECISIONS)}
    coverage = {r["pack_id"]: r for r in read(COVERAGE)}
    replay = {p["pack_id"]: p["cleaning"]["actions"] for p in json.loads(REPLAY.read_text(encoding="utf-8"))["packs"]}
    harm = json.loads(HARM.read_text(encoding="utf-8"))
    yields = {r["pack_id"]: int(r["gold_docs"]) / int(r["docs_with_2_full_reads"]) for r in read(GOLD_A)
              if int(r["docs_with_2_full_reads"])}
    median_yield = statistics.median(yields.values())

    def rule_results(ref):
        report = harm.get(ref, {})
        return {r["rule"]: r["result"] for r in report.get("rules_alone", [])}, report

    out = []
    for t in transfers:
        pack, route, refs = t["pack_id"], t["route"], t["reference_packs"].split()
        rules = [r for r in t["rule_ids"].split() if not r.startswith("B2-")]
        guards = [r for r in t["rule_ids"].split() if r.startswith("B2-")]
        gold_text, results = [], Counter()
        for ref in refs:
            by_rule, report = rule_results(ref)
            pipeline = (report.get("pipeline") or {}).get("result", report.get("status", "no report"))
            gold_text.append(f"{ref}: {report.get('gold_count', 0)} gold, main's clean() {pipeline}")
            for rid in rules:
                results[(rid, by_rule.get(rid, "not tested"))] += 1
        passed = sorted({rid for (rid, res) in results if res == "PASS"})
        failed = sorted({rid for (rid, res) in results if res == "FAIL"})
        untested = sorted({rid for (rid, res) in results if res not in ("PASS", "FAIL")})

        if route == "none proposed":
            cls = "no route"
        elif route in EXPERIMENTS:
            cls = "new profile"
        elif t["exception"]:
            cls = "modified rules"
        else:
            cls = "unchanged transfer"
        blocked = plan[pack]["tier"] == "3"
        tier = "blocked" if blocked or cls == "no route" else "R+T" if cls == "unchanged transfer" else "R+N"

        rate = None
        if route == "preserve-f1-v2" and pack in replay:
            a = replay[pack]
            rate = (a["fix"] + a["drop"]) / max(1, sum(a.values()))
        elif pack in coverage and pack in decisions and decisions[pack]["historical_profile"] == route \
                and int(coverage[pack]["input_rows"] or 0) > 0:
            c = coverage[pack]
            rate = (int(c["fixed_rows"] or 0) + int(c["dropped_rows"] or 0)) / int(c["input_rows"])
        t_docs = (min(math.ceil(SAMPLE * rate), CAP) if rate is not None else CAP) if tier == "R+T" else 0

        n_set = route if tier == "R+N" else ""
        made = terms.get(pack, {}).get("generator_named", "")
        note = ("model-made text, unlike the human-written reference gold: owners may require new gold"
                if made in ("named", "not named") and tier == "R+T" else "")
        why = {"R+T": "pinned rules applied unchanged; their behaviour is harm-tested on the reference gold, so only "
                      "the B2 text they change needs reading",
               "R+N": "cleaning behaviour is new or modified, so no existing gold has tested it",
               "blocked": plan[pack]["blockers"] or "no cleaning route proposed"}[tier]
        out.append(dict(pack_id=pack, hub_id=t["hub_id"], route=route, **{"class": cls}, tier=tier,
                        reference_gold="; ".join(gold_text) or "none", rules_on_reference_gold=len(rules),
                        rules_pass=" ".join(passed), rules_fail=" ".join(failed), rules_not_tested=" ".join(untested),
                        b2_guards=" ".join(guards), pilot_change_rate="" if rate is None else f"{rate:.4f}",
                        t_documents=t_docs, n_set=n_set, distribution_note=note, why=why))

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

    # reading: T per pack plus controls per gold-plan group; N per pooled route set at the reference yield
    t_groups = OrderedDict()
    for o in out:
        if o["tier"] == "R+T":
            t_groups.setdefault(plan[o["pack_id"]]["pack_ids"], []).append(o)
    t_docs = sum(o["t_documents"] for o in out) + CONTROLS * len(t_groups)
    n_sets = OrderedDict()
    for o in out:
        if o["tier"] == "R+N":
            n_sets.setdefault(o["n_set"], []).append(o)
    n_reads = {}
    for route, rows in n_sets.items():
        refs = {r for o in rows for r in next(t for t in transfers if t["pack_id"] == o["pack_id"])["reference_packs"].split()}
        known = [yields[r] for r in refs if r in yields]
        y = max(known) if known else median_yield
        n_reads[route] = {"packs": len(rows), "yield_used": round(y, 3), "documents": math.ceil(TARGET / y)}
    n_docs = sum(v["documents"] for v in n_reads.values())
    reviewers = lambda docs: math.ceil(2 * docs / MAX_REVIEWS)  # noqa: E731
    print(json.dumps({
        "packs": len(out), "class": dict(Counter(o["class"] for o in out)), "tier": dict(Counter(o["tier"] for o in out)),
        "unchanged_transfers_with_a_rule_failing_or_untested_on_reference_gold":
            sum(1 for o in out if o["class"] == "unchanged transfer" and (o["rules_fail"] or o["rules_not_tested"])),
        "T": {"packs": sum(1 for o in out if o["tier"] == "R+T"), "groups": len(t_groups), "documents": t_docs,
              "reviews": 2 * t_docs, "reviewers_at_100": reviewers(t_docs)},
        "N": {"sets": n_reads, "documents": n_docs, "reviews": 2 * n_docs, "reviewers_at_100": reviewers(n_docs)},
        "all": {"documents": t_docs + n_docs, "reviewers_at_100": reviewers(t_docs + n_docs)},
        "median_yield_data_a": round(median_yield, 3),
    }, indent=1))


if __name__ == "__main__":
    main()
