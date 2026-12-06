"""PRD-3: per-pack readiness and blockers, from items 1 to 4, in the readiness tracker's six gates. Writes one CSV.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-readiness-v1/build_readiness.py

One row per pack: the 167 of the readiness baseline (production-readiness/prd6/readiness-baseline.json) and the eight
addition packs. For each gate of readiness_tracker.GATES the row gives a status and its blockers:
  BLOCKED   it cannot move until a named input exists: access, metadata, a route, a sample or a gold set
  PENDING   work or a decision is outstanding, and nothing stops it from starting
No gate is PASS: no pack has current evidence, so every pack is NOT READY. Approvals (source selection, acquisition,
cleaner adoption, production execution, training admission) are decisions for their owners and are not tracked here.
Inputs, all committed: cleaning-decisions-v2, current/pack_coverage.csv and new-source-prep-v1 (B2), and the PRD-3
outputs prd3-metadata-v1 (item 1), prd3-terms-v1 (item 2), prd3-transfers-v1 (item 3) and prd3-gold-harm-v1 (item 4:
gold_plan.csv for the blockers, gold_coverage.csv for each pack's proposed gold tier).
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS.parent))
from readiness_tracker import GATES  # noqa: E402

OUT = HERE / "pack_readiness.csv"
BASELINE = RESULTS / "production-readiness/prd6/readiness-baseline.json"
COVERAGE = RESULTS / "current/pack_coverage.csv"
ADDITIONS = RESULTS / "new-source-prep-v1/metadata.json"
ITEM1 = RESULTS / "prd3-metadata-v1/reconciliation.csv"
ITEM2 = RESULTS / "prd3-terms-v1/terms_attribution.csv"
ITEM3 = RESULTS / "prd3-transfers-v1/rule_transfers.csv"
ITEM4 = RESULTS / "prd3-gold-harm-v1/gold_plan.csv"
ITEM4_COVERAGE = RESULTS / "prd3-gold-harm-v1/gold_coverage.csv"
MATH_ROUTES = ("math-shared-v1", "nemotron-sft-math-v4-v1")
EXPERIMENTS = ("markup-prose-login-v1", "email-login-safe-v1")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def by_pack_list(rows):
    """{pack_id: row} for files whose rows carry a space-separated pack_ids column."""
    return {pack: row for row in rows for pack in row["pack_ids"].split()}


def gate(blocked, pending):
    return ("BLOCKED" if blocked else "PENDING"), "; ".join(blocked + pending)


def main():
    baseline = [p["pack_id"] for p in json.loads(BASELINE.read_text(encoding="utf-8"))["packs"]]
    coverage = {r["pack_id"]: r for r in read(COVERAGE)}
    additions = {p["pack_id"]: s for s in json.loads(ADDITIONS.read_text(encoding="utf-8"))["sources"] for p in s["packs"]}
    item1 = {}
    for r in read(ITEM1):
        item1.setdefault(r["pack_id"], []).append(r)
    item2, item4 = by_pack_list(read(ITEM2)), by_pack_list(read(ITEM4))
    item3 = {r["pack_id"]: r for r in read(ITEM3)}
    coverage4 = {r["pack_id"]: r for r in read(ITEM4_COVERAGE)}
    packs = baseline + [p for p in additions if p not in baseline]
    if set(packs) != set(item3) or len(packs) != 175:
        raise SystemExit("the baseline and the additions do not match item 3's 175 packs")

    out = []
    for pack in packs:
        cov, add, t3, t4, t2 = coverage.get(pack), additions.get(pack), item3[pack], item4[pack], item2.get(pack)
        route, access = t3["route"], t4["access"]
        no_route = route == "none proposed"

        # metadata_terms: items 1 and 2
        blocked, pending = [], []
        if cov and cov["metadata_complete"] != "True":
            blocked.append(f"metadata incomplete ({cov['missing_fields'] or 'see item 1'})")
        for r in item1.get(pack, []):
            if r["item"] == "metadata gap" and not blocked:
                blocked.append(f"metadata gap: {r['field']} ({r['status']})")
            elif r["item"] in ("revision", "attribution", "licence_source", "addition"):
                pending.append(f"item 1 {r['item']}: {r['status']}")
        if t2:
            pending.append("terms review PENDING (item 2)")
            if t2["generator_named"] == "not named":
                pending.append("generator not named on the card (Team 10 generator rule)")
            # B1 may give a reason after the value ("unclear: card has no licence section ..."); the value decides
            if t2["b1_attribution"].split(" | ")[0].split(":")[0].strip() in ("unknown", "unclear", "no"):
                pending.append(f"B1 attribution: {t2['b1_attribution']}")
        g_meta = gate(blocked, pending)

        # representative_sampling
        blocked, pending = [], []
        if access == "gated-manual":
            blocked.append("manual-gated access: no sample until access is granted")
        if cov and cov["status"] != "executed_candidate":
            blocked.append(f"no historical sample: {cov['blockers']}")
        elif cov:
            pending.append(f"bounded pilot only ({cov['input_rows']} rows), not a representative sample")
        if add:
            pending.append("addition: no representative sample yet")
        if "no sample for this route" in t4["sample_basis"] and not no_route:
            pending.append("no replay or historical sample on the current route (any pilot on it is in "
                           "integration-proposal-v1/validation.json)")
        g_sample = gate(blocked, pending)

        # cleaner_reliability: item 3
        blocked, pending = [], []
        if no_route:
            blocked.append("no cleaning route proposed")
        else:
            pending.append(f"transfer: {t3['transfer_status']}")
            missing = [x for x in t3["reference_rules_not_transferred"].split("; ") if x]
            if missing:
                secret = [x for x in missing if x.startswith("DA-E3-")]
                pending.append(f"{len(missing)} reference rules not transferred"
                               + (" (including the secret rules DA-E3-003/004)" if secret else ""))
            if "cadj-commits" in t3["reference_packs"].split() and t3["lane"] in ("code", "code-adjacent"):
                pending.append("no secret rules: the reference cadj-commits carries none (item 3 part A)")
            pending.append(f"phone and address: {t3['phone_address']}")
            if t3["exception"]:
                pending.append(f"exception: {t3['exception']}")
            if t3["rule_owner_ruling"]:
                pending.append(f"rule owner: {t3['rule_owner_ruling']}")
            if route in EXPERIMENTS:
                pending.append("review votes were cast on an earlier profile")
            if route in MATH_ROUTES:
                pending.append("DA-D3-005 changes some output on a second pass (item 3 part D)")
            pending.append(f"review: {t3['ledger_final_decision']}")
        g_clean = gate(blocked, pending)

        # gold_harm: item 4 (gold_coverage.csv's tier; gold_plan.csv's blockers)
        blocked, pending = [], []
        c4 = coverage4[pack]
        if c4["tier"] == "blocked":
            blocked.append(f"no gold, and gold cannot start: {t4['blockers'] or c4['why']}")
        elif c4["tier"] == "R+T":
            pending.append(f"no B2 gold (NOT_TESTABLE); proposed R+T: rerun on existing gold, then a targeted read of "
                           f"{c4['t_documents']} changed documents plus its group's controls")
        else:
            pending.append(f"no B2 gold (NOT_TESTABLE); proposed R+N: rerun on existing gold, then new gold in the "
                           f"{c4['n_set']} pooled set")
        g_gold = gate(blocked, pending)

        # conversion
        blocked, pending = [], []
        if cov and cov["status"] != "executed_candidate":
            blocked.append("historical conversion blocked")
        elif add and no_route:
            blocked.append("addition with no route: " + ("; ".join(add.get("blockers", [])) or "not proposed"))
        elif add:
            pending.append("addition: bounded pilot conversion only")
        else:
            pending.append("bounded pilot conversion only; full-source conversion not run")
        g_conv = gate(blocked, pending)

        # dispatch_downstream
        g_disp = gate([], ["not in the production pack table; dispatch verification and downstream "
                           "dedup, F2, leak and shard acceptance pending"])

        gates = dict(zip(GATES, (g_meta, g_sample, g_clean, g_gold, g_conv, g_disp)))
        first = next((f"{name}: {g[1]}" for name, g in gates.items() if g[0] == "BLOCKED"), "none blocked")
        row = {"pack_id": pack, "hub_id": t3["hub_id"], "route": route, "gold_tier": t4["tier"],
               "readiness": "NOT READY", "first_blocked_gate": first.split(":")[0],
               "blocked_gates": sum(1 for g in gates.values() if g[0] == "BLOCKED")}
        for name, (status, blockers) in gates.items():
            row[f"{name}_status"], row[f"{name}_blockers"] = status, blockers
        out.append(row)

    columns = list(out[0])
    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps({
        "packs": len(out), "ready": sum(1 for o in out if o["readiness"] != "NOT READY"),
        "packs_with_a_blocked_gate": sum(1 for o in out if o["blocked_gates"]),
        "blocked_by_gate": {g: sum(1 for o in out if o[f"{g}_status"] == "BLOCKED") for g in GATES},
        "first_blocked_gate": dict(sorted(Counter(o["first_blocked_gate"] for o in out).items())),
    }))


if __name__ == "__main__":
    main()
