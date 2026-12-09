"""Gold harm of cleaner v1.4 and cleaner v1.5 on the sample packs, with main's harm engines. IDs and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/harm_v1_4_v1_5.py --packs <38 sample packs> --records <dir> --out <dir>

The script of the v1.4 preflight (#1449, jobs/logs/2026-12-07-v14-preflight/harm_v1_3_v1_4.py) with the cleaners v1.4 and v1.5. A rule in
the cleaner's DISABLED_RULES (v1.5) never runs in clean(), so it is not tested alone as an active rule: the record lists it under
disabled_rules_in_scope instead.

The loop of spec_v1_3/scripts/run_current_harm.py (which loads spec_v1_3/clean.py only), run once per cleaner: on each pack
of approved_inputs.json with a gold set, every rule of the pack alone and clean() on the gold documents, with the Data A engine
(harmtest/harm_test.py) and, on Data B's packs, the Indic engine (teams/02-data-b/tools/harm_test_indic.py). Both engines are main's.
--records gets each pack's full record per cleaner. --out gets harm_summary_v1_4.csv and harm_summary_v1_5.csv (run_current_harm.py's
columns) and harm_v1_4_v1_5.json: per pack and cleaner the status, the gold count, the documents clean() changes or drops, the rules
that do not pass, and what each shared card and each card new in v1.4 changes alone. check_harm.py compares it with the baselines.
Exit 0 when both cleaners ran on every pack (any status), 1 otherwise.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
A, B = ROOT / "teams/01-data-a", ROOT / "teams/02-data-b"
CLEANERS = {"v1.4": A / "spec_v1_4/clean.py", "v1.5": A / "spec_v1_5/clean.py"}
# the shared cards, and the cards spec_v1_4/sheets/specv1_4_cards.md adds (DA-F1-007 is replaced there by its option A form)
CARDS = ("DA-E3-005", "DA-F1-007", "DA-A1-007", "DA-A1-008", "DA-A1-009", "DA-A3-003", "DA-A3-004")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(tag, path, packs, records, ht, db):
    c = load(f"clean_{tag.replace('.', '_')}", path)
    scope = json.loads((A / "jobs/2026-11-19-first-training/approved_inputs.json").read_text())

    def indic_result(name, fn, docs):
        result = {k: [] for k in ("changed", "dropped", "errors", "joiners", "form")}
        for id_, doc in docs.items():
            def step(text):
                return fn(dict(doc, text=text))
            row = db.run_rule(name, [step], [(doc["pack_id"], id_, doc["text"])], 5)
            for key in result:
                result[key].extend(row[key])
        return {"rule": name, "result": db.verdict_of(result, len(docs), Fraction(1)), **result}

    out, ok = {}, True
    for pack in scope["allowed_train_packs"]:
        team = B if pack.startswith(("ind-", "cadj-")) else A
        gold = team / "gold" / f"{pack}_gold.csv"
        parquet = packs / f"{pack}.parquet"
        record = {"pack": pack, "team": team.name, "supported": pack in c._FAMILY, "gold": str(gold.relative_to(ROOT)),
                  "pack_sha256": sha(parquet), "status": "NOT_TESTABLE"}
        if not gold.exists():
            record["reason"] = "gold file missing"
        else:
            record["gold_sha256"] = sha(gold)
            try:
                ids = ht.read_gold(gold)
                docs = ht.read_pack_docs(parquet, ids)
                for doc in docs.values():
                    doc["pack_id"] = pack
                family = c._FAMILY.get(pack)
                factories = (*c._PIPELINES[family], c._shared_f1_rule, *c._SHARED) if family else ()
                disabled = getattr(c, "DISABLED_RULES", frozenset())
                record["disabled_rules_in_scope"] = sorted({c._ID[f] for f in factories if pack in c.SCOPE[c._ID[f]] and c._ID[f] in disabled})
                rules = [(c._ID[f], f()) for f in factories if pack in c.SCOPE[c._ID[f]] and c._ID[f] not in disabled]
                results = [ht._result(rid, ht.run_rule(fn, docs, 5), len(docs), Fraction(1)) for rid, fn in rules]
                pipeline = ht._result("clean()", ht.run_rule(c.clean, docs, 5), len(docs), Fraction(1))
                record.update(gold_count=len(docs), rules_alone=results, pipeline=pipeline)
                record["status"] = ("ERROR" if any(r["result"] == "ERROR" for r in results + [pipeline])
                                    else "FAIL" if any(r["result"] != "PASS" for r in results + [pipeline]) else "PASS")
                if team == B:
                    record["indic_rules"] = [indic_result(rid, fn, docs) for rid, fn in rules]
                    record["indic_pipeline"] = indic_result("clean()", c.clean, docs)
                    if any(r["result"] != "PASS" for r in record["indic_rules"] + [record["indic_pipeline"]]):
                        record["status"] = "FAIL"
            except ht.NotTestable:
                record["reason"] = "gold set empty"
            except Exception as exc:  # recorded, and the run fails
                record["status"] = "ERROR"
                record["reason"] = type(exc).__name__
                ok = False
        (records / f"{pack}.json").write_text(json.dumps(record, indent=2) + "\n")
        pipeline = record.get("pipeline", {})
        alone = {r["rule"]: r for r in record.get("rules_alone", [])}
        out[pack] = {"status": record["status"], "gold": record.get("gold_count"), "reason": record.get("reason", ""),
                     "disabled_rules_in_scope": record.get("disabled_rules_in_scope", []),
                     "clean_changed": pipeline.get("changed"), "clean_dropped": pipeline.get("dropped"),
                     "clean_affected_ids": pipeline.get("affected_ids"),
                     "rules_not_passing": sorted({r["rule"] for r in record.get("rules_alone", []) + record.get("indic_rules", [])
                                                  if r["result"] != "PASS"}),
                     "cards_alone": {card: {"changed": alone[card]["changed"], "dropped": alone[card]["dropped"],
                                            "errors": alone[card]["errors"], "affected_ids": alone[card]["affected_ids"]}
                                     for card in CARDS if card in alone}}
        print(tag, pack, record["status"], "gold", record.get("gold_count", "-"), "clean()",
              len(pipeline.get("affected_ids", [])) if pipeline else "-", flush=True)
    return sha(path), out, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(A / "harmtest"))
    import harm_test as ht  # noqa: E402
    db = load("indic_harm", B / "tools/harm_test_indic.py")
    report = {"data_a_harm_sha256": sha(ht.__file__), "data_b_harm_sha256": sha(db.__file__), "limit_percent": 1,
              "timeout_seconds": 5, "cleaners": {}, "packs": {}}
    ok = True
    for tag, path in CLEANERS.items():
        records = args.records / tag
        records.mkdir(parents=True, exist_ok=True)
        digest, packs, ran = run(tag, path, args.packs.resolve(), records, ht, db)
        ok &= ran
        report["cleaners"][tag] = {"path": str(path.relative_to(ROOT)), "sha256": digest}
        for pack, row in packs.items():
            report["packs"].setdefault(pack, {})[tag] = row
        with (args.out / f"harm_summary_{tag.replace('.', '_')}.csv").open("w", newline="") as stream:
            fields = ["pack", "status", "supported", "gold_count", "changed", "dropped", "errors", "failing_rules", "reason"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for f in sorted(records.glob("*.json")):
                rec = json.loads(f.read_text())
                pipe = rec.get("pipeline", {})
                writer.writerow({**{k: rec.get(k, "") for k in fields[:4]}, **{k: pipe.get(k, "") for k in ("changed", "dropped", "errors")},
                                 "failing_rules": ";".join(r["rule"] for r in rec.get("rules_alone", []) if r["result"] != "PASS"),
                                 "reason": rec.get("reason", "")})
    tested = {p: r for p, r in report["packs"].items() if r["v1.4"]["gold"]}
    report["summary"] = {
        "packs": len(report["packs"]), "packs_with_gold": len(tested), "gold_documents": sum(r["v1.4"]["gold"] for r in tested.values()),
        "status": {t: {s: sum(r[t]["status"] == s for r in report["packs"].values()) for s in ("PASS", "FAIL", "ERROR", "NOT_TESTABLE")}
                   for t in CLEANERS},
        "cards_alone_affected": {t: {card: sum(len(r[t]["cards_alone"].get(card, {}).get("affected_ids", [])) for r in tested.values())
                                     for card in CARDS} for t in CLEANERS},
        "packs_where_clean_differs": {p: {t: r[t]["clean_affected_ids"] for t in CLEANERS} for p, r in tested.items()
                                      if r["v1.4"]["clean_affected_ids"] != r["v1.5"]["clean_affected_ids"]}}
    (args.out / "harm_v1_4_v1_5.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
