#!/usr/bin/env python3
"""TSAI's guard for the coverage gate (ruling on TSAI-6, #1148, 3 Dec): draw 100 of the documents that min-hits 1
would flag and the coverage gate (max_coverage >= 0.10) keeps, so a person can read them and count real copies.
If more than 3 of 100 are real copies, TSAI lowers the threshold before the data is used.

    python below_gate_sample.py --records <out-dir> --out <outside-git>/below_gate_sample.jsonl
    python below_gate_sample.py --records <out-dir> --out <outside-git>/below_gate_sample.jsonl \
        --text sft-oasst2=<input.jsonl> --text ... --reading <outside-git>/below_gate_reading.jsonl

The sample file holds set, doc_id, max_coverage, benchmarks and the matched offsets: no text, so it can be
committed. With --text and --reading it also writes, outside Git, the document text around each match for the
reader. It never reads benchmark item text (Team 9 holds the items; the eval firewall stays closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261203  # fixed with the ruling's date, before any count is seen
N = 100
WINDOW = 400  # characters of document text on each side of a matched offset, in the reading file only


def below_gate_rows(records: Path) -> list[dict]:
    """Every below-gate document of every coverage-gate record in `records`, in a fixed order (set, doc_id)."""
    rows = []
    for rec_file in sorted(records.glob("*.record.json")):
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        if rec.get("gate") != "coverage":
            continue
        bf = records / rec["below_gate_file"]["name"]
        data = bf.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["below_gate_file"]["sha256"]:
            raise SystemExit(f"{bf.name} does not match its record's sha256")
        for line in data.decode("utf-8").splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            hits = rec["flagged"].get(b["doc_id"], {}).get("hits", [])
            rows.append({"set": rec["set"], "doc_id": b["doc_id"], "max_coverage": b["max_coverage"],
                         "benchmarks": b["benchmarks"],
                         "offsets": sorted({h["offset"] for h in hits if h.get("offset") is not None})})
    return sorted(rows, key=lambda r: (r["set"], r["doc_id"]))


def draw(rows: list[dict], n: int = N, seed: int = SEED) -> list[dict]:
    return rows if len(rows) <= n else sorted(random.Random(seed).sample(rows, n), key=lambda r: (r["set"], r["doc_id"]))


def reading_rows(sample: list[dict], texts: dict[str, Path], id_field: str = "id", text_field: str = "text") -> list[dict]:
    want = {(r["set"], r["doc_id"]) for r in sample}
    found: dict[tuple[str, str], str] = {}
    for set_id, path in texts.items():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (set_id, str(row.get(id_field)))
                if key in want:
                    found[key] = row.get(text_field) or ""
    out = []
    for r in sample:
        text = found.get((r["set"], r["doc_id"]))
        if text is None:
            out.append({**r, "text_windows": None, "note": "input not given or id not found"})
            continue
        offs = r["offsets"] or [0]
        out.append({**r, "text_windows": [text[max(0, o - WINDOW): o + WINDOW] for o in offs[:3]],
                    "verdict": "", "reader": ""})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", type=Path, required=True, help="decontam_run.py --gate coverage output folder")
    ap.add_argument("--out", type=Path, required=True, help="sample file (ids and coverage only)")
    ap.add_argument("--text", action="append", default=[], metavar="SET=PATH", help="input JSONL of a set")
    ap.add_argument("--reading", type=Path, help="reading file with document text (keep outside Git)")
    a = ap.parse_args(argv)
    rows = below_gate_rows(a.records)
    sample = draw(rows)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample), encoding="utf-8")
    summary = {"below_gate_total": len(rows), "sampled": len(sample), "seed": SEED,
               "sets": sorted({r["set"] for r in rows}), "sample_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest()}
    if a.reading:
        texts = dict(t.split("=", 1) for t in a.text)
        rr = reading_rows(sample, {k: Path(v) for k, v in texts.items()})
        a.reading.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr), encoding="utf-8")
        summary["reading_rows_with_text"] = sum(r["text_windows"] is not None for r in rr)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
