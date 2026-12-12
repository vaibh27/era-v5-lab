"""Merge run_checks CSVs (check_id,status,evidence,evidence_level,linked_proof) into the table of the 70 checks.

One deterministic command, no hand edits:
    python3 build_table.py CHECKLIST.csv out.csv in1.csv in2.csv ...
Rules:
  FAIL in any source wins and keeps its own evidence text. A check is PASS only if a source ran it and none failed.
  NOT_RUN only if no source ran it. The row keeps the evidence_level of the SELECTED source row (its own run).
  A higher-level proof stays in linked_proof, taken from any source that names one. It is never merged into the level.
  An import crash in one environment is NOT_RUN, but the evidence text keeps the reason.
Input CSVs without the two level columns get level `helper` and an empty linked_proof, never a higher label.

Scope and supersession are inputs, not edits. `--scope evidence_scope.json` holds entries that each name ONE raw row (check_id and the input file) and
either `retire` it (superseded_by names a later input file that ran the same check) or `scope_out` of the selected route; both need a reason. The row is
not selected, stays visible in the sidecar as retired or scoped-out evidence, and a check left with no applicable row is NOT_RUN with the reason in its
evidence. A relevant FAIL that no entry names stays FAIL, and an entry that matches no row (a stale scope) is refused. `--sidecar FILE` (default
OUT.sidecar.json when a scope is given) records the builder's and every input's sha256 and every decision. `--receipts` requires, for each input CSV,
the runner's `<name>.receipt.json` (same CSV hash, runner hash, exact clean source identity, same evidence levels) and records them in the sidecar.
    python3 build_table.py CHECKLIST.csv out.csv in1.csv in2.csv ... --scope evidence_scope.json
"""
import collections, csv, hashlib, json, re, sys
from pathlib import Path

ACTIONS = ("retire", "scope_out")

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


def load_scope(path, rows_by_check):
    """The scope file's entries keyed by (check_id, source file), each checked against the raw rows so a stale entry cannot hide a failure."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != "check-evidence-scope/1" or not isinstance(doc.get("entries"), list):
        raise ValueError(f"{path}: not a check-evidence-scope/1 file with an entries list")
    out = {}
    for e in doc["entries"]:
        key = (e.get("check_id"), e.get("source"))
        if e.get("action") not in ACTIONS:
            raise ValueError(f"{path}: {key} action must be one of {ACTIONS}, not {e.get('action')!r}")
        if not str(e.get("reason") or "").strip():
            raise ValueError(f"{path}: {key} needs a reason")
        if not any(g["source"] == key[1] for g in rows_by_check.get(key[0], [])):
            raise ValueError(f"{path}: {key} matches no row of the inputs: a scope entry names one raw row")
        if key in out:
            raise ValueError(f"{path}: {key} is named twice")
        if e["action"] == "retire":
            later = e.get("superseded_by")
            if not later or later == key[1] or not any(g["source"] == later and g["status"] in ("PASS", "FAIL") for g in rows_by_check[key[0]]):
                raise ValueError(f"{path}: {key} superseded_by must name a different input that ran {key[0]}, not {later!r}")
        out[key] = e
    return out


def check_receipts(inputs):
    """Each raw input CSV must come with `<name>.receipt.json` from the runner: the same CSV (sha256), the runner's hash, the exact source identity (a
    40-hex commit and tree, not dirty) and the evidence levels the CSV rows carry. Returns what the sidecar records; refuses on the first gap."""
    out = []
    for f in inputs:
        f = Path(f)
        rp = f.with_name(f.name + ".receipt.json")
        if not rp.is_file():
            raise ValueError(f"{f.name}: no raw execution receipt ({rp.name}): a table built with receipts needs one per input CSV")
        r = json.loads(rp.read_text(encoding="utf-8"))
        if r.get("schema") != "g10-run-checks-receipt/1":
            raise ValueError(f"{rp.name}: schema {r.get('schema')!r} is not g10-run-checks-receipt/1")
        if r.get("output_csv_sha256") != _sha(f):
            raise ValueError(f"{rp.name}: output_csv_sha256 {r.get('output_csv_sha256')!r} is not the sha256 of {f.name}: the CSV is not the run the receipt hashed")
        if not re.fullmatch(r"[0-9a-f]{64}", str(r.get("runner_sha256") or "")):
            raise ValueError(f"{rp.name}: runner_sha256 {r.get('runner_sha256')!r} is missing or not a sha256")
        for k in ("source_commit", "source_tree"):
            if not re.fullmatch(r"[0-9a-f]{40}", str(r.get(k) or "")):
                raise ValueError(f"{rp.name}: {k} {r.get(k)!r} is not an exact 40-hex git identity")
        if r.get("source_dirty") is not False:
            raise ValueError(f"{rp.name}: source_dirty is {r.get('source_dirty')!r}: a table is built only from runs of a clean, identified source (dirty or unknown refused)")
        levels = {x["check_id"]: x.get("evidence_level") or "helper" for x in r.get("rows") or []}
        for row in read_rows(f):
            if levels.get(row["check_id"]) != row["evidence_level"]:
                raise ValueError(f"{rp.name}: evidence_level of {row['check_id']} is {levels.get(row['check_id'])!r} in the receipt but {row['evidence_level']!r} in {f.name}")
        out.append({"file": f.name, "receipt_sha256": _sha(rp), "runner_sha256": r["runner_sha256"], "source_commit": r["source_commit"],
                    "source_tree": r["source_tree"], "output_csv_sha256": r["output_csv_sha256"]})
    return out


def build(checklist, inputs, scope=None, decisions=None, receipts=False):
    """The 70-row table. `scope` is a path to the scope file (None: every row counts); `decisions`, when a list, receives one record per raw row:
    selected, retired, scoped_out or not_selected, with the row's own status, level and evidence."""
    contract = list(csv.DictReader(open(checklist, encoding="utf-8-sig", newline="")))
    if receipts:
        check_receipts(inputs)
    rows = collections.defaultdict(list)
    for f in inputs:
        for r in read_rows(f):
            rows[r["check_id"]].append(r)
    entries = load_scope(scope, rows) if scope else {}
    res = []
    for c in contract:
        cid = c["check_id"]
        got = rows.get(cid, [])
        out_of_play = {g["source"]: entries[(cid, g["source"])] for g in got if (cid, g["source"]) in entries}
        live = [g for g in got if g["source"] not in out_of_play]
        ran = [g for g in live if g["status"] in ("PASS", "FAIL")]
        if any(g["status"] == "FAIL" for g in ran):
            pick = next(g for g in ran if g["status"] == "FAIL")
        elif ran:
            pick = ran[0]
        elif any(g["status"] == "N/A" for g in live):
            pick = next(g for g in live if g["status"] == "N/A")
        elif live:
            pick = live[0]
        elif out_of_play:      # every row was retired or scoped out: nothing applicable ran, and the reason stays in the evidence
            first = next((g for g in got if out_of_play[g["source"]]["action"] == "scope_out"), got[-1])   # the scoped-out run explains the status
            e = out_of_play[first["source"]]
            pick = {"status": "NOT_RUN", "evidence": f"scoped out ({e['action']}: {e['reason']}); original {first['status']}: {first['evidence']}",
                    "evidence_level": first["evidence_level"], "linked_proof": first["linked_proof"], "source": first["source"]}
        else:
            pick = {"status": "NOT_RUN", "evidence": "missing: no check script yet", "evidence_level": "helper", "linked_proof": "", "source": "-"}
        if decisions is not None:
            for g in got:
                e = out_of_play.get(g["source"])
                chosen = e is None and g is pick
                decisions.append({"check_id": cid, "source": g["source"], "status": g["status"], "evidence_level": g["evidence_level"],
                                  "evidence": g["evidence"], "disposition": {"retire": "retired", "scope_out": "scoped_out"}[e["action"]] if e else
                                  ("selected" if chosen else "not_selected"), **({"reason": e["reason"], "superseded_by": e.get("superseded_by")} if e else {})})
        proofs = [pick["linked_proof"]] if pick["linked_proof"] else sorted({g["linked_proof"] for g in got if g["linked_proof"]})
        res.append({"check_id": cid, "status": pick["status"], "requirement": c["requirement"], "evidence": pick["evidence"],
                    "evidence_level": pick["evidence_level"], "linked_proof": proofs[0] if proofs else "", "source": pick["source"]})
    return res


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv):
    argv = list(argv)
    opts = {}
    use_receipts = "--receipts" in argv
    if use_receipts:
        argv.remove("--receipts")
    for flag in ("--scope", "--sidecar"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 >= len(argv):
                raise SystemExit(f"{flag} needs a file")
            opts[flag] = argv[i + 1]
            del argv[i:i + 2]
    checklist, out, *ins = argv
    decisions = [] if "--scope" in opts or "--sidecar" in opts or use_receipts else None
    res = build(checklist, ins, opts.get("--scope"), decisions, use_receipts)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n"); w.writeheader(); w.writerows(res)
    counts = dict(collections.Counter(r["status"] for r in res))
    if decisions is not None:
        side = Path(opts.get("--sidecar") or Path(out).with_suffix(".sidecar.json"))
        doc = {"schema": "check-table-sidecar/1", "builder_sha256": _sha(__file__), "checklist_sha256": _sha(checklist),
               "scope_sha256": _sha(opts["--scope"]) if "--scope" in opts else None,
               "inputs": [{"file": Path(i).name, "sha256": _sha(i)} for i in ins], "counts": dict(sorted(counts.items())), "decisions": decisions,
               **({"receipts": check_receipts(ins)} if use_receipts else {})}
        side.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(len(res), counts)


if __name__ == "__main__":
    main(sys.argv[1:])
