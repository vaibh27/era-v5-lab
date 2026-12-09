"""The harm test of spec_v1_3/scripts/run_current_harm.py, for cleaner v1.3 and cleaner v1.4. IDs and counts only.

  python3 -I harm_v1_4.py --packs <sample packs dir> --records <dir> --out <harm_v1_4.json>

run_current_harm.py loads spec_v1_3/clean.py only. This is its loop, unchanged, run once per cleaner: on each pack of
approved_inputs.json with a gold set, every rule of the pack alone and clean() on the gold documents, with the Data A harm
engine (harmtest/harm_test.py), and on Data B's packs the Indic engine too (teams/02-data-b/tools/harm_test_indic.py). Both
engines are main's, loaded unchanged. --records gets each pack's full record per cleaner; --out gets, per pack and cleaner,
the status, the gold count, the documents clean() changes or drops, the rules that do not pass, and what DA-F1-007 changes
alone.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
A, B = ROOT / "teams/01-data-a", ROOT / "teams/02-data-b"
CLEANERS = {"v1.3": A / "spec_v1_3/clean.py", "v1.4": A / "spec_v1_4/clean.py"}
CARD = "DA-F1-007"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(tag, path, packs, records, ht, db):
    """run_current_harm.py's loop for one cleaner: one record per pack."""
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

    out = {}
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
                rules = [(c._ID[f], f()) for f in factories if pack in c.SCOPE[c._ID[f]]]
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
            except Exception as exc:
                record["status"] = "ERROR"
                record["reason"] = type(exc).__name__
        (records / f"{pack}.json").write_text(json.dumps(record, indent=2) + "\n")
        pipeline = record.get("pipeline", {})
        card = next((r for r in record.get("rules_alone", []) if r["rule"] == CARD), {})
        out[pack] = {"status": record["status"], "gold": record.get("gold_count"),
                     "clean_changed_or_dropped": pipeline.get("affected_ids"),
                     "rules_not_passing": [r["rule"] for r in record.get("rules_alone", []) + record.get("indic_rules", [])
                                           if r["result"] != "PASS"],
                     f"{CARD}_alone": card.get("affected_ids")}
        print(tag, pack, record["status"], "gold", record.get("gold_count", "-"), "clean()",
              len(pipeline.get("affected_ids", [])) if pipeline else "-", flush=True)
    return sha(path), out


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
    for tag, path in CLEANERS.items():
        records = args.records / tag
        records.mkdir(parents=True, exist_ok=True)
        digest, packs = run(tag, path, args.packs.resolve(), records, ht, db)
        report["cleaners"][tag] = {"path": str(path.relative_to(ROOT)), "sha256": digest}
        for pack, row in packs.items():
            report["packs"].setdefault(pack, {})[tag] = row
    tested = {p: r for p, r in report["packs"].items() if r["v1.3"]["gold"]}
    changed = {p: {t: len(r[t]["clean_changed_or_dropped"]) for t in r} for p, r in tested.items()
               if r["v1.3"] != r["v1.4"]}
    report["summary"] = {
        "packs_with_gold": len(tested), "gold_documents": sum(r["v1.3"]["gold"] for r in tested.values()),
        "status": {t: {s: sum(r[t]["status"] == s for r in tested.values()) for s in ("PASS", "FAIL", "ERROR")} for t in CLEANERS},
        f"{CARD}_alone": {t: sum(len(r[t][f"{CARD}_alone"] or []) for r in tested.values()) for t in CLEANERS},
        "packs_that_differ": changed}
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
