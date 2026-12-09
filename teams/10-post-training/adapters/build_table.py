"""Merge run_checks CSVs (check_id,status,evidence,evidence_level,linked_proof) into the table of the 70 checks.

One deterministic command, no hand edits:
    python3 build_table.py CHECKLIST.csv out.csv in1.csv in2.csv ...
Rules:
  FAIL in any source wins and keeps its own evidence text. A check is PASS only if a source ran it and none failed.
  NOT_RUN only if no source ran it. The row keeps the evidence_level of the SELECTED source row (its own run).
  A higher-level proof stays in linked_proof, taken from any source that names one. It is never merged into the level.
  An import crash in one environment is NOT_RUN, but the evidence text keeps the reason.
Input CSVs without the two level columns get level `helper` and an empty linked_proof, never a higher label.
"""
import collections, csv, sys

LEVELS = ("helper", "fake-backend", "small-model-cpu", "native-encoder", "persisted-shards", "real-checkpoint", "gpu")
COLS = ["check_id", "status", "requirement", "evidence", "evidence_level", "linked_proof", "source"]


def read_rows(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        st = r["status"]
        if st == "FAIL" and r["evidence"].startswith(("check crashed: ImportError", "check crashed: ModuleNotFoundError")):
            st = "NOT_RUN"
        lvl = r.get("evidence_level") or "helper"
        if lvl not in LEVELS:
            raise ValueError(f"{path}: {r['check_id']} has unknown evidence_level {lvl!r}")
        out.append({"check_id": r["check_id"], "status": st, "evidence": r["evidence"], "evidence_level": lvl,
                    "linked_proof": r.get("linked_proof") or "", "source": str(path).split("/")[-1]})
    return out


def build(checklist, inputs):
    contract = list(csv.DictReader(open(checklist, encoding="utf-8-sig", newline="")))
    rows = collections.defaultdict(list)
    for f in inputs:
        for r in read_rows(f):
            rows[r["check_id"]].append(r)
    res = []
    for c in contract:
        cid = c["check_id"]
        got = rows.get(cid, [])
        ran = [g for g in got if g["status"] in ("PASS", "FAIL")]
        if any(g["status"] == "FAIL" for g in ran):
            pick = next(g for g in ran if g["status"] == "FAIL")
        elif ran:
            pick = ran[0]
        elif any(g["status"] == "N/A" for g in got):
            pick = next(g for g in got if g["status"] == "N/A")
        elif got:
            pick = got[0]
        else:
            pick = {"status": "NOT_RUN", "evidence": "missing: no check script yet", "evidence_level": "helper", "linked_proof": "", "source": "-"}
        proofs = [pick["linked_proof"]] if pick["linked_proof"] else sorted({g["linked_proof"] for g in got if g["linked_proof"]})
        res.append({"check_id": cid, "status": pick["status"], "requirement": c["requirement"], "evidence": pick["evidence"],
                    "evidence_level": pick["evidence_level"], "linked_proof": proofs[0] if proofs else "", "source": pick["source"]})
    return res


def main(argv):
    checklist, out, *ins = argv
    res = build(checklist, ins)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n"); w.writeheader(); w.writerows(res)
    print(len(res), dict(collections.Counter(r["status"] for r in res)))


if __name__ == "__main__":
    main(sys.argv[1:])
