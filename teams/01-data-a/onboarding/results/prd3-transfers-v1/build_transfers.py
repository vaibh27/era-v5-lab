"""PRD-3 item 3, part A: per-pack rule transfers, as recorded and as the pinned cleaner scopes them. Writes one CSV.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-transfers-v1/build_transfers.py

One row per B2 pack (the 167 of cleaning-decisions-v2) and per addition pack (new-source-prep-v1, eight). For each:
the route proposed for it, the rule IDs that route runs, its reference packs, the rules those reference packs run in the
pinned cleaner that the route leaves out, the privacy coverage as recorded, any rule exception, the rule owner's ruling
as it applies to the pack, the transfer status and the review-ledger votes. Nothing is decided here: every status is
PENDING.

Routes come from three places, in this order:
  integration_proposal.EXPERIMENT_PACKS   the 26 packs on the opt-in --login-markup-experiments routes
  the rule owner's ruling                 Nemotron-SFT-Math-v4: math-shared-v1 as is, with DA-C8-002 on; the
                                          source-specific nemotron-sft-math-v4-v1 (DA-C8-002 excluded) is not agreed
  pack_cleaning_decisions.csv             every other pack's proposed_profile (v2)
The six other additions have no route proposed.

The ruling is kunal2016's, as owner of the approved rules, on patilvijay23/era-v5-lab#98 (3 Dec): the secret rules
DA-E3-003 and DA-E3-004, the intersection default, and DA-C8-002. It changes no pinned cleaner and no B2 profile.

The cleaner is spec_v1_1/clean.py, loaded in memory by cleaning_trial.load_cleaner after its sha256 pin check; it is
read, never written. For each v2 row the recorded rule IDs are recomputed with source_profiles.Profile against that
cleaner, and any difference is reported in recompute_check.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B2 = HERE.parents[1]
sys.path.insert(0, str(B2))
from cleaning_trial import FINE, MEGA, PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES, NOTEBOOK_ISSUE_PACKS  # noqa: E402
from source_profiles import Profile  # noqa: E402

OUT = HERE / "rule_transfers.csv"
DECISIONS = B2 / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv"
ADDITIONS = B2 / "results/new-source-prep-v1/metadata.json"
LEDGER = B2 / "results/review-import-v1/review_ledger.json"
NEMOTRON = "b2-nemotron-sft-math-v4"
# The experimental routes' rule IDs and coverage, as integration_proposal.prepare() records them.
EXPERIMENT_RULES = ["B2-NFC-001", "B2-BLANK-001", "B2-PROPOSAL-URL-CREDENTIAL-001", "f1_rule.py"]
EXPERIMENT_COVERAGE = {
    "markup_prose": "prose F1 outside recognised markup; supported code parsers; math and unknown code email-only; "
                    "HTML entities/attributes and gold pending",
    "email_login_safe": "email-only with bounded login preservation and URL-password masking; phone/address and "
                        "secret-rule coverage pending",
}
COLUMNS = ("pack_id", "hub_id", "lane", "language", "profile_v2", "route", "route_basis", "rule_ids", "reference_packs",
           "reference_rules_not_transferred", "privacy_coverage", "phone_address", "exception", "rule_owner_ruling",
           "transfer_status", "recompute_check", "ledger_votes", "ledger_final_decision", "status", "decides", "blockers")
DECIDES = "rules: Kunal (approved rules); privacy route: Tejaskumar (policy); production scope: cleaner owner"
# The rule owner's answers (kunal2016 on #98, 3 Dec), and the packs they name.
RULING = "kunal2016, 3 Dec"
COMMITS = {"b2-commitpack-full", "b2-starcoderdata-git-commits"}
WEB_MATH = {"b2-open-web-math", "b2-finemath-3plus", "b2-infiwebmath-3plus"}
NEMOTRON_RULING = ("DA-C8-002 stays on (math-shared-v1 as is) until at least 1,000 seeded rows across all 12 assets "
                   "are counted, with the decision rule fixed first: option A (exclude it) if no problem-field trigger "
                   "is real lost layout, option B (problem field only) if any is; the nemotron-sft-math-v4-v1 "
                   "exclusion is not agreed")


def ruling(pack, route, refs):
    """The rule owner's answers as they apply to one pack; empty when none does."""
    if route == "none proposed":
        return ""
    parts = []
    if route == "preserve-f1-v2" and any(ref.startswith("code-") for ref in refs):
        parts.append("DA-E3-003 and DA-E3-004 transfer; trigger counts per route sample for the record, not a gate")
    elif pack in NOTEBOOK_ISSUE_PACKS or pack in COMMITS:
        parts.append("DA-E3-003 transfers (trigger counts per route sample for the record); "
                     "DA-E3-004 needs trigger counts and a two-person read first")
    elif route in ("email-login-safe-v1", "markup-prose-login-v1") or refs == ["cadj-commits"]:
        parts.append("DA-E3-004 needs trigger counts and a two-person read first")
    if pack in WEB_MATH:
        parts.append("beyond the reference intersection, to count: the fixes DA-A1-005, DA-A6-003, DA-C1-001 and "
                     "DA-C2-001 (counts are enough); the drops DA-C3-004, DA-C5-001, DA-C7-002 and DA-D6-001 (counts "
                     "and a two-person read)")
    if route == "english-shared-v1":
        parts.append("DA-A8-003/004 only if counts show run-together words")
    if pack == NEMOTRON:
        parts.append(NEMOTRON_RULING)
    return f"{'; '.join(parts)} ({RULING})" if parts else ""


def phone_address(route, coverage):
    c = coverage.lower()
    if route == "none proposed":
        return "no route"
    if "no phone/address" in c or ("phone/address" in c and "pending" in c):
        return "not covered (recorded)"
    if route == "markup-prose-login-v1":
        return "prose F1 outside markup only (recorded); math and unknown code email-only"
    return "as the reference packs' F1 (not recorded; part B measures it)"


def not_transferred(rule_ids, references, by_pack):
    kept, missing = set(rule_ids), {}
    for ref in references:
        for rid in by_pack.get(ref, ()):
            if rid not in kept:
                missing.setdefault(rid, []).append(ref)
    return "; ".join(f"{rid} ({', '.join(refs)})" for rid, refs in sorted(missing.items()))


def main():
    cleaner = load_cleaner(CLEAN, PIN)
    by_pack = {}
    for rid, packs in cleaner.SCOPE.items():
        for pack in packs:
            by_pack.setdefault(pack, []).append(rid)
    with open(DECISIONS, encoding="utf-8", newline="") as stream:
        decisions = list(csv.DictReader(stream))
    ledger = {p["pack_id"]: p for p in json.loads(LEDGER.read_text(encoding="utf-8"))["packs"]}
    additions = json.loads(ADDITIONS.read_text(encoding="utf-8"))["sources"]

    out = []
    for r in decisions:
        pack = r["pack_id"]
        recorded = json.loads(r["proposed_rule_ids"] or "[]")
        privacy = json.loads(r["privacy_reference"]) if r["privacy_reference"] else None
        if recorded:
            recomputed = Profile(r["proposed_profile"], cleaner, privacy=privacy).rule_ids
            check = "matches" if recomputed == recorded else "differs: " + " ".join(recomputed)
        else:
            check = "no rules recorded"
        votes = ledger.get(pack, {})
        row = dict(pack_id=pack, hub_id=r["hub_id"], lane=r["lane"], language=r["language"],
                   profile_v2=r["proposed_profile"], recompute_check=check,
                   ledger_votes="; ".join(f"{v['reviewer']}: {v['disposition']}" for v in votes.get("votes", [])),
                   ledger_final_decision=votes.get("final_decision", "not in ledger"),
                   blockers="; ".join(json.loads(r["admission_blockers"] or "[]")))
        if pack in EXPERIMENT_PACKS:
            syntax = EXPERIMENT_PACKS[pack]
            mode = "markup_prose" if syntax in MARKUP_SYNTAXES else "email_login_safe"
            refs = ["sci-finepdfs"] if mode == "markup_prose" else ["cadj-commits"]
            row.update(route="markup-prose-login-v1" if mode == "markup_prose" else "email-login-safe-v1",
                       route_basis=f"integration_proposal.py EXPERIMENT_PACKS (syntax {syntax}; opt-in)",
                       rule_ids=EXPERIMENT_RULES, reference_packs=refs, privacy_coverage=EXPERIMENT_COVERAGE[mode],
                       exception="adds B2-PROPOSAL-URL-CREDENTIAL-001 (URL-password masking, proposed)",
                       transfer_status="changed experimental profile; review pending (votes were cast on profile_v2)")
        else:
            refs = json.loads(r["reference_packs"] or "[]")
            row.update(route=r["proposed_profile"] if recorded else "none proposed",
                       route_basis="pack_cleaning_decisions.csv (v2)", rule_ids=recorded,
                       reference_packs=refs, privacy_coverage=r["coverage_limit"], exception="",
                       transfer_status=r["transfer_status"])
        out.append(row)

    math_rules = Profile("math-shared-v1", cleaner).rule_ids
    for source in additions:
        for p in source["packs"]:
            pack, meta = p["pack_id"], p["metadata"]
            row = dict(pack_id=pack, hub_id=source["hub_id"], lane=meta["lane"], language=meta["language"],
                       profile_v2="not in v2", recompute_check="not in v2", ledger_votes="",
                       ledger_final_decision="not in ledger", blockers="; ".join(source.get("blockers", [])))
            if pack == NEMOTRON:
                row.update(route="math-shared-v1",
                           route_basis="rule owner (kunal2016, 3 Dec): DA-C8-002 stays on, so math-shared-v1 as is; "
                                       "source_profiles.py's nemotron-sft-math-v4-v1 (DA-C8-002 excluded) not agreed",
                           rule_ids=math_rules, reference_packs=[MEGA, FINE],
                           privacy_coverage="shared math F1 (as math-megamath and math-finemath run it)", exception="",
                           transfer_status="math-shared-v1 as is until the DA-C8-002 evidence; review pending")
            else:
                row.update(route="none proposed", route_basis="new-source-prep-v1: no cleaning route proposed",
                           rule_ids=[], reference_packs=[], privacy_coverage="", exception="",
                           transfer_status="not proposed (access, terms or reader blocked)")
            out.append(row)

    for row in out:
        row["reference_rules_not_transferred"] = not_transferred(row["rule_ids"], row["reference_packs"], by_pack)
        row["phone_address"] = phone_address(row["route"], row["privacy_coverage"])
        row["rule_owner_ruling"] = ruling(row["pack_id"], row["route"], row["reference_packs"])
        row["rule_ids"] = " ".join(row["rule_ids"])
        row["reference_packs"] = " ".join(row["reference_packs"])
        row.update(status="PENDING", decides=DECIDES)

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps({
        "rows": len(out), "cleaner_sha256": PIN,
        "route": dict(sorted(Counter(o["route"] for o in out).items())),
        "phone_address": dict(sorted(Counter(o["phone_address"] for o in out).items())),
        "recompute_check": dict(sorted(Counter(o["recompute_check"].split(":")[0] for o in out).items())),
        "rows_missing_reference_rules": sum(1 for o in out if o["reference_rules_not_transferred"]),
        "rows_missing_secret_rules_DA-E3": sum(1 for o in out if "DA-E3-" in o["reference_rules_not_transferred"]),
        "rule_owner_ruling": {
            "secret rules transfer": sum("DA-E3-003 and DA-E3-004 transfer" in o["rule_owner_ruling"] for o in out),
            "DA-E3-003 transfers, DA-E3-004 evidence first": sum("DA-E3-003 transfers" in o["rule_owner_ruling"]
                                                                   for o in out),
            "DA-E3-004 evidence first only": sum(o["rule_owner_ruling"].startswith("DA-E3-004 needs") for o in out),
            "web math candidates": sum("beyond the reference intersection" in o["rule_owner_ruling"] for o in out),
            "English DA-A8-003/004": sum("DA-A8-003/004" in o["rule_owner_ruling"] for o in out),
            "DA-C8-002 stays on": sum("DA-C8-002 stays on" in o["rule_owner_ruling"] for o in out),
            "none": sum(not o["rule_owner_ruling"] for o in out)},
    }))


if __name__ == "__main__":
    main()
