"""Check harm_v1_4_v1_5.json against the baselines. IDs and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/check_harm.py <harm_v1_4_v1_5.json>

1. Cleaner v1.4, run here, equals the v1.4 results #1449 recorded (harm_baseline_v1_4.json) on every pack: status, gold count, failing
   rules, the gold documents clean() changes or drops, and the shared and new cards alone. The engines, packs and gold sets are then
   the ones of #1449.
2. Cleaner v1.5 against v1.4, by the rules of harm_expected_v1_5.json:
   a. the disabled rules equal spec_v1_5/clean.py's DISABLED_RULES;
   b. the same gold count on every pack; the status the same or FAIL -> PASS; no ERROR;
   c. failing rules: v1.4's without the disabled rules; no new failing rule, also in a pack that already fails;
   d. clean() on gold: a subset of v1.4's documents; any document that leaves the set is on a pack where a disabled rule is in scope;
   e. the shared cards and the five cards new in v1.4, alone: the same documents as v1.4; the new cards 0 changed, 0 dropped, 0 errors;
   f. the waiver: DA-F1-007 alone still changes exactly the two waived en-nemotroncc documents.
Prints every difference; exit 0 when there is none, 1 otherwise.
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = json.loads((HERE / "harm_expected_v1_5.json").read_text(encoding="utf-8"))
base = json.loads((ROOT / expected["baseline_v1_4"]).read_text(encoding="utf-8"))["packs"]
packs = report["packs"]
bad = []
DIS = set(expected["disabled_rules"])
CARDS = expected["shared_cards"] + expected["new_cards_v1_4"]


def ids(row, card):
    return sorted((row["cards_alone"].get(card) or {}).get("affected_ids", []))


# 1. v1.4 against #1449
same14 = 0
for p in sorted(base.keys() | packs.keys()):
    b, r = base.get(p), (packs.get(p) or {}).get("v1.4")
    if b is None or r is None:
        bad.append(f"v1.4 {p}: in {'the run' if b is None else 'the baseline'} only")
        continue
    diff = [k for k in ("status", "gold") if b[k] != r[k]]
    diff += ["rules_not_passing"] if sorted(b["rules_not_passing"]) != sorted(r["rules_not_passing"]) else []
    diff += ["clean_affected_ids"] if sorted(b["clean_affected_ids"] or []) != sorted(r["clean_affected_ids"] or []) else []
    diff += [f"{c} alone" for c in CARDS if ids(b, c) != ids(r, c)]
    if diff:
        bad.append(f"v1.4 DIFFERS from #1449 on {p}: {', '.join(diff)}")
    else:
        same14 += 1
print(f"v1.4 against #1449's v1.4 results: {same14} of {len(base)} packs the same (status, gold count, failing rules, clean() documents, "
      f"{len(CARDS)} cards alone)")

# 2a. the disabled rules
spec = importlib.util.spec_from_file_location("clean_v15", ROOT / "teams/01-data-a/spec_v1_5/clean.py")
c15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c15)
if set(c15.DISABLED_RULES) != DIS:
    bad.append(f"DISABLED_RULES of spec_v1_5/clean.py {sorted(c15.DISABLED_RULES)} differ from the expected {sorted(DIS)}")
print(f"disabled rules: {', '.join(sorted(DIS))}" + ("" if set(c15.DISABLED_RULES) == DIS else "  DIFFERS from spec_v1_5/clean.py"))

# 2b-2d. v1.5 against v1.4
status_moves, left = [], {}
n_status = n_rules = n_clean = 0
for p, r in sorted(packs.items()):
    a, b = r["v1.4"], r["v1.5"]
    if b["gold"] != a["gold"]:
        bad.append(f"v1.5 {p}: gold count {b['gold']}, v1.4 {a['gold']}")
    if b["status"] == "ERROR":
        bad.append(f"v1.5 {p}: ERROR {b['reason']}")
    if b["status"] == a["status"]:
        n_status += 1
    elif (a["status"], b["status"]) == ("FAIL", "PASS"):
        n_status += 1
        status_moves.append(f"{p} FAIL->PASS")
    else:
        bad.append(f"v1.5 {p}: status {a['status']} -> {b['status']} (only FAIL -> PASS is allowed)")
    want = sorted(set(a["rules_not_passing"]) - DIS)
    if sorted(b["rules_not_passing"]) != want:
        bad.append(f"v1.5 {p} ({a['status']} in v1.4): failing rules {sorted(b['rules_not_passing'])}, expected {want}")
    else:
        n_rules += 1
    if a["gold"]:
        ca, cb = set(a["clean_affected_ids"] or []), set(b["clean_affected_ids"] or [])
        if cb - ca:
            bad.append(f"v1.5 {p}: clean() changes or drops gold documents v1.4 left alone: {sorted(cb - ca)}")
        elif (ca - cb) and not b["disabled_rules_in_scope"]:
            bad.append(f"v1.5 {p}: gold documents leave clean()'s set on a pack with no disabled rule in scope: {sorted(ca - cb)}")
        else:
            n_clean += 1
        if ca - cb:
            left[p] = (sorted(ca - cb), b["disabled_rules_in_scope"])
tested = sum(bool(r["v1.4"]["gold"]) for r in packs.values())
print(f"v1.5 status: {n_status} of {len(packs)} packs the same as v1.4 or FAIL -> PASS" + (f" ({', '.join(status_moves)})" if status_moves else ""))
print(f"v1.5 failing rules: {n_rules} of {len(packs)} packs with v1.4's failing rules without the disabled ones")
print(f"v1.5 clean() on gold: {n_clean} of {tested} packs change or drop a subset of v1.4's documents; documents no longer changed: "
      + ("; ".join(f"{p}: {', '.join(i)} (disabled in scope: {', '.join(d)})" for p, (i, d) in left.items()) or "none"))

# 2e-2f. the cards alone
for card in CARDS:
    rows = {p: r for p, r in packs.items() if card in r["v1.5"]["cards_alone"]}
    differ = sorted(p for p, r in rows.items() if ids(r["v1.5"], card) != ids(r["v1.4"], card))
    totals = {k: sum(r["v1.5"]["cards_alone"][card][k] for r in rows.values()) for k in ("changed", "dropped", "errors")}
    hit = {p: ids(r["v1.5"], card) for p, r in rows.items() if ids(r["v1.5"], card)}
    print(f"- {card} alone (v1.5): tested on {len(rows)} packs, changed {totals['changed']}, dropped {totals['dropped']}, "
          f"errors {totals['errors']}" + (f" | {'; '.join(f'{p}: {', '.join(i)}' for p, i in hit.items())}" if hit else "")
          + ("" if not differ else f"  DIFFERS from v1.4 on {', '.join(differ)}"))
    if differ:
        bad.append(f"v1.5 {card} alone differs from v1.4 on {', '.join(differ)}")
    if totals["errors"]:
        bad.append(f"v1.5 {card} alone: {totals['errors']} errors")
    if card in expected["new_cards_v1_4"]:
        if not rows:
            bad.append(f"v1.5 {card}: not tested on any gold pack")
        if totals["changed"] or totals["dropped"]:
            bad.append(f"v1.5 {card} alone: changed {totals['changed']}, dropped {totals['dropped']} (expected 0, 0)")
for card, by_pack in expected["waiver"].items():
    if isinstance(by_pack, dict):
        for p, want in by_pack.items():
            got = ids(packs[p]["v1.5"], card)
            print(f"waiver {card} {p}: v1.5 changes {', '.join(got) or 'none'}" + ("" if got == sorted(want) else "  DIFFERS"))
            if got != sorted(want):
                bad.append(f"waiver {card} {p}: expected {sorted(want)}, v1.5 {got}")

print("\n".join(bad))
print("harm against the baselines: " + ("SAME" if not bad else "DIFFERS"))
sys.exit(0 if not bad else 1)
