"""Harm-test a B2 pack's candidate cleaner on gold and write one tier's readiness-gate gold_harm report.

  python3 -I -B teams/01-data-a/onboarding/b2_harm.py --tier R --pack PACK \
      --reference-pack IN_MIX_PACK --sample DIR_OR_PARQUET --gold GOLD_CSV [--reference-pack ... --sample ... --gold ...] \
      --implementation-revision REV --execution-request-sha256 SHA --cleaner CANDIDATE.py --cleaner-sha256 SHA \
      --out REPORT.json
  python3 -I -B teams/01-data-a/onboarding/b2_harm.py --tier T|N --pack PACK --sample DIR_OR_PARQUET --gold GOLD_CSV \
      --implementation-revision REV --execution-request-sha256 SHA --authors A[,B] --reviewers C,D \
      --cleaner CANDIDATE.py --cleaner-sha256 SHA --out REPORT.json

Tiers (contracts/readiness-gate.md): R is the regression of the B2 pack's route on its in-mix reference packs' samples
and existing gold, with no new reading; T is the transfer review and N the new gold, both on the pack's own gold, and
both need one or more authors and two or more reviewers, none an author. Each run writes one tier's report, with its
`tier`. The gate takes one report per tier, so an R run covers every reference pack of the route (one --sample and
--gold per --reference-pack) and passes only if each gold set passes. Nothing here combines tiers: every report records
the overall gold/harm result as PENDING, because the gate's preflight accepts a pack only with one PASS report for each
tier of its approved plan (R+T or R+N), so an R report alone never accepts a pack.

Acceptance runs the supplied candidate cleaner's own entry point, clean(), on the gold documents with the B2 pack's ID.
The cleaner is loaded in memory after its sha256 check. A cleaner with no route for the pack is refused, because
clean.py passes an unknown pack's documents through unchanged (the pinned spec_v1_1/clean.py has no B2 route). The
whole clean() runs through harm_test.py's run_rule and _result, imported unchanged, with its limit
max(1, floor(1% of n)); its result is the report's result.

Diagnostics only, which never decide the result: when item 3 records a route for the pack (an opt-in experiment in
integration_proposal.EXPERIMENT_PACKS, the Nemotron-SFT-Math-v4 profile, or the pack's proposed profile in
cleaning-decisions-v2), that route is rebuilt with source_profiles and candidate_privacy on the same cleaner and run
rule by rule and whole, and the gold documents on which it and clean() differ are counted. A second pass of
clean() over its own output is counted too; that criterion is proposed, so it is reported and does not decide the
result. The report holds counts, document IDs and hashes, never text. Exit codes follow harm_test.py: 0 PASS, 1 FAIL,
2 NOT TESTABLE, an error, or bad input.
"""
import sys
sys.dont_write_bytecode = True  # importing harm_test and the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import unicodedata  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "harmtest"))
import harm_test as ht  # noqa: E402
from candidate_privacy import ExperimentalProfile  # noqa: E402
from cleaning_trial import PIN, load_cleaner  # noqa: E402,F401  (PIN and CLEAN: b2_reading_list.py's defaults)
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402,F401
from source_profiles import Profile  # noqa: E402

DECISIONS = ROOT / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv"
TRANSFERS = ROOT / "results/prd3-transfers-v1/rule_transfers.csv"
NEMOTRON = "b2-nemotron-sft-math-v4"
LIMIT, TIMEOUT = Fraction(1), 5
TIERS = ("R", "T", "N")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nfc(doc):
    text = unicodedata.normalize("NFC", doc["text"])
    return ("fix" if text != doc["text"] else "keep"), text


def blank(doc):
    return ("drop", doc["text"]) if not doc["text"].strip() else ("keep", doc["text"])


def alone(profile, function, reference):
    def rule(doc):  # named doc: harm_test.py passes the document dict
        adapted = dict(doc, pack_id=reference)
        if profile.name == "preserve-f1-v2":
            adapted["lang_label"] = profile.privacy["lang_label"]
        return function(adapted)
    return rule


def deployed(pack, cleaner):
    """The supplied cleaner's own entry point. A cleaner with no route for the pack is refused: its clean() would keep
    every document unchanged, and a harm test of that would pass."""
    if pack not in getattr(cleaner, "_FAMILY", {}):
        raise ht.Fatal(f"{pack}: the supplied cleaner has no route for this pack; its clean() would keep every document")

    def candidate(doc):  # named doc: harm_test.py passes the document dict
        return cleaner.clean(dict(doc))
    return candidate


def route(pack, cleaner):
    """Diagnostic: the route item 3 records, rebuilt on the cleaner: (route name, [(rule ID, rule)], whole route)."""
    if pack in EXPERIMENT_PACKS:
        syntax = EXPERIMENT_PACKS[pack]
        mode = "markup_prose" if syntax in MARKUP_SYNTAXES else "email_login_safe"
        profile = ExperimentalProfile({"mode": mode, "syntax": syntax}, cleaner)

        def whole(doc):
            return profile.clean(dict(doc), count=False)
        return ("markup-prose-login-v1" if mode == "markup_prose" else "email-login-safe-v1"), [], whole
    if pack == NEMOTRON:
        profile = Profile("nemotron-sft-math-v4-v1", cleaner)
    else:
        with open(DECISIONS, encoding="utf-8", newline="") as stream:
            rows = {r["pack_id"]: r for r in csv.DictReader(stream)}
        if pack not in rows:
            raise ht.Fatal(f"{pack}: not a B2 pack")
        row = rows[pack]
        if not json.loads(row["proposed_rule_ids"] or "[]"):
            raise ht.Fatal(f"{pack}: no cleaning route proposed")
        privacy = json.loads(row["privacy_reference"]) if row["privacy_reference"] else None
        profile = Profile(row["proposed_profile"], cleaner, privacy=privacy)

    def whole(doc):
        return profile.clean(dict(doc), count=False)
    rules = [("B2-NFC-001", nfc), ("B2-BLANK-001", blank)]
    rules += [(rid, alone(profile, function, reference)) for rid, function, reference in profile.rules]
    return profile.name, rules, whole


def gold_documents(sample, pack, ids, reference=None):
    """{doc_id: document} for the gold IDs, from one Parquet file or every Parquet file under a folder.

    With reference, the documents belong to that in-mix pack (its gold and its 500-document pack) and are handed
    to the B2 route under the B2 pack's ID: the regression rerun of the route on existing gold."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = [sample] if sample.is_file() else sorted(sample.rglob("*.parquet"))
    if not files:
        raise ht.Fatal("no Parquet file in the sample")
    docs, wanted = {}, pa.array(list(ids))
    for path in files:
        names = pq.read_schema(path).names
        if not {"doc_id", "text"} <= set(names):
            raise ht.Fatal(f"{path.name}: the sample needs doc_id and text columns")
        table = pq.read_table(path, columns=["doc_id", "text"] + [c for c in ("pack_id", "lang_label") if c in names])
        table = table.filter(pc.is_in(table["doc_id"], value_set=wanted.cast(table["doc_id"].type)))
        for row in table.to_pylist():
            owner = reference or pack
            if row.setdefault("pack_id", owner) != owner:
                raise ht.Fatal(f"{path.name}: doc_id {row['doc_id']} belongs to pack {row['pack_id']!r}")
            row["pack_id"] = pack
            if row["doc_id"] in docs or not isinstance(row["text"], str):
                raise ht.Fatal(f"{path.name}: duplicate or non-text doc_id {row['doc_id']}")
            docs[row["doc_id"]] = row
    missing = [i for i in ids if i not in docs]
    if missing:
        raise ht.Fatal(f"{len(missing)} gold IDs are not in the sample, e.g. {', '.join(missing[:3])}")
    return {i: docs[i] for i in ids}, files


def people(text):
    return [h.strip() for h in text.split(",") if h.strip()]


def check_people(authors, reviewers):
    folded = {r.casefold() for r in reviewers}
    if not authors:
        raise ht.Fatal("at least one author is required")
    if len(folded) < 2 or len(folded) != len(reviewers):
        raise ht.Fatal("two or more distinct reviewers are required")
    if folded & {a.casefold() for a in authors}:
        raise ht.Fatal("a reviewer is also an author")


def strip_ids(result):
    return {k: v for k, v in result.items() if k not in ("changed_ids", "dropped_ids")}


def outcome(rule, doc):
    """A rule's (action, text), or ("error", the exception's name): the second pass and the diagnostics must not stop
    the run; harm_test.py's run_rule already reports a rule that errors."""
    try:
        return rule(doc)
    except Exception as exc:  # noqa: BLE001
        return "error", type(exc).__name__


def evaluate(pack, candidate, rebuilt, sample, gold, reference=None):
    """One gold set: clean()'s result on it, the second pass, and the diagnostics. (section, result)."""
    name, rules, whole, unbuilt = rebuilt
    try:
        ids = ht.read_gold(gold)
    except ht.NotTestable:
        return {"gold": {"file": gold.name, "sha256": sha(gold), "n": 0}}, "NOT_TESTABLE"
    docs, files = gold_documents(sample, pack, ids, reference)
    n = len(ids)
    accepted = ht._result("clean()", ht.run_rule(candidate, docs, TIMEOUT), n, LIMIT)
    second = []
    for doc_id, doc in docs.items():
        action, out = outcome(candidate, doc)
        if action not in ("drop", "error") and outcome(candidate, dict(doc, text=out)) != ("keep", out):
            second.append(doc_id)
    if whole is None:
        diagnostics = {"gating": False, "rebuilt_route": None, "not_rebuilt": unbuilt}
    else:
        results = [ht._result(rid, ht.run_rule(rule, docs, TIMEOUT), n, LIMIT) for rid, rule in rules]
        rebuilt_whole = ht._result(name, ht.run_rule(whole, docs, TIMEOUT), n, LIMIT)
        differs = [doc_id for doc_id, doc in docs.items() if outcome(whole, doc) != outcome(candidate, doc)]
        diagnostics = {"gating": False, "rebuilt_route": name,
                       "rules": [strip_ids(r) for r in results], "whole_route": strip_ids(rebuilt_whole),
                       "differs_from_clean": {"documents": len(differs), "doc_ids": differs}}
    section = {"gold": {"file": gold.name, "sha256": sha(gold), "n": n},
               "sample": {str(p.relative_to(sample) if sample.is_dir() else p.name): sha(p) for p in files},
               "limit_percent": str(LIMIT), "limit_documents": ht.allowed_documents(n, LIMIT),
               "whole_route": strip_ids(accepted), "affected_ids": accepted["affected_ids"],
               "second_pass": {"changed": len(second), "doc_ids": second, "gating": False},
               "diagnostics": diagnostics}
    return section, accepted["result"]


def combined(results):
    """A tier's result over its gold sets: it passes only when every set passes."""
    for status in ("NOT_TESTABLE", "ERROR", "FAIL"):
        if status in results:
            return status
    return "PASS"


def check_reference_set(pack, references):
    with TRANSFERS.open(encoding="utf-8", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["pack_id"] == pack]
    if len(matches) != 1:
        raise ht.Fatal(f"{pack}: tier R requires one recorded rule transfer")
    expected = set(matches[0]["reference_packs"].split())
    if not expected:
        raise ht.Fatal(f"{pack}: tier R has no recorded reference packs")
    supplied = set(references)
    if supplied != expected:
        missing = ", ".join(sorted(expected - supplied)) or "none"
        unexpected = ", ".join(sorted(supplied - expected)) or "none"
        raise ht.Fatal(f"{pack}: tier R reference packs do not match the recorded route "
                       f"(missing: {missing}; unexpected: {unexpected})")


def run(args):
    references, samples, golds = args.reference_pack or [], args.sample, args.gold
    if args.tier == "R":
        if not references:
            raise ht.Fatal("tier R is the regression on reference packs' gold: give --reference-pack")
        if not len(references) == len(samples) == len(golds) or len(set(references)) != len(references):
            raise ht.Fatal("tier R needs one --sample and one --gold per distinct --reference-pack, in the same order")
        check_reference_set(args.pack, references)
    else:
        if references:
            raise ht.Fatal(f"tier {args.tier} runs on the pack's own gold; --reference-pack belongs to tier R")
        if len(samples) != 1 or len(golds) != 1:
            raise ht.Fatal(f"tier {args.tier} takes one --sample and one --gold")
    authors, reviewers = people(args.authors), people(args.reviewers)
    if args.tier != "R" or authors or reviewers:
        check_people(authors, reviewers)
    cleaner = load_cleaner(args.cleaner, args.cleaner_sha256)
    candidate = deployed(args.pack, cleaner)
    try:
        rebuilt = (*route(args.pack, cleaner), None)
    except ht.Fatal as exc:  # the diagnostic needs item 3's record; acceptance does not
        rebuilt = (None, [], None, str(exc))
    base = {"gate": "gold_harm", "tier": args.tier, "pack_id": args.pack,
            "implementation_revision": args.implementation_revision, "cleaner_sha256": args.cleaner_sha256,
            "execution_request_sha256": args.execution_request_sha256, "entry_point": "clean()", "route": rebuilt[0],
            "harm_test_sha256": sha(ht.__file__), "runner_sha256": sha(__file__),
            "mode": ("regression on " + ", ".join(references) + " gold") if references else "the pack's own gold",
            "overall": {"gold_harm": "PENDING",
                        "decided_by": "the readiness gate's preflight, from one PASS report per tier of the pack's "
                                      "approved plan (R+T or R+N); this report is one tier"}}
    if authors or reviewers:
        base.update(authors=authors, reviewers=reviewers)
    if args.tier != "R":
        section, result = evaluate(args.pack, candidate, rebuilt, samples[0], golds[0])
        return dict(base, result=result, **section), {"PASS": 0, "FAIL": 1}.get(result, 2)
    sections, results = [], []
    for reference, sample, gold in zip(references, samples, golds):
        section, result = evaluate(args.pack, candidate, rebuilt, sample, gold, reference)
        sections.append(dict(section, reference_pack=reference, result=result))
        results.append(result)
    result = combined(results)
    return dict(base, result=result, references=sections), {"PASS": 0, "FAIL": 1}.get(result, 2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", required=True, choices=TIERS)
    p.add_argument("--pack", required=True)
    p.add_argument("--sample", type=Path, required=True, action="append", help="tier R: one per --reference-pack")
    p.add_argument("--gold", type=Path, required=True, action="append", help="tier R: one per --reference-pack")
    p.add_argument("--implementation-revision", required=True)
    p.add_argument("--execution-request-sha256", required=True)
    p.add_argument("--authors", default="", help="required for tiers T and N")
    p.add_argument("--reviewers", default="", help="two or more, none an author; required for tiers T and N")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cleaner", type=Path, required=True, help="the candidate cleaner whose clean() is accepted")
    p.add_argument("--cleaner-sha256", required=True)
    p.add_argument("--reference-pack", action="append",
                   help="tier R, once per reference pack: the matching sample and gold are that in-mix pack's")
    args = p.parse_args(argv)
    try:
        report, code = run(args)
    except ht.Fatal as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sets = report.get("references") or [report]
    print(json.dumps({"pack_id": report["pack_id"], "tier": report["tier"], "result": report["result"],
                      "gold_sets": [{"reference_pack": s.get("reference_pack"), "result": s.get("result", report["result"]),
                                     "n": s.get("gold", {}).get("n"), "limit_documents": s.get("limit_documents")}
                                    for s in sets]}))
    return code


if __name__ == "__main__":
    sys.exit(main())
