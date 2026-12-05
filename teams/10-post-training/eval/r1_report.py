"""Per category x label readout of an R1 run (effort_stage<S>.jsonl from r1_benchmark.py run).

python r1_report.py RUN_DIR/stageB/effort_stageB.jsonl [RUN_DIR/stageC/effort_stageC.jsonl ...]
Prints one markdown table per file. Correct = checker success 1 over cells that ran (censored cells stay in the
denominator). tok/s = generated tokens / wall seconds over the cells that ran (single stream, batch 1)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def rows(records: list[dict]) -> list[dict]:
    out = []
    cats = sorted({r["category"] for r in records})
    labels = sorted({r["requested_effort"] for r in records}, key=lambda x: int(x[:-1]))
    for c in cats:
        for lab in labels:
            rs = [r for r in records if r["category"] == c and r["requested_effort"] == lab]
            ran = [r for r in rs if r.get("ran")]
            ok = [r for r in ran if (r.get("functional") or {}).get("success") is not None]
            toks = [r["generated_tokens"] for r in ran]
            wall = sum(r["wall_s"] for r in ran)
            out.append({"category": c, "label": lab, "cells": len(rs), "ran": len(ran),
                        "unsupported": len(rs) - len(ran),
                        "correct": sum(r["functional"]["success"] for r in ok), "checked": len(ok),
                        "censored": sum(bool(r.get("censored")) for r in ran),
                        "cap": max((r["enforced_cap"] for r in ran), default=0),
                        "median_tokens": statistics.median(toks) if toks else None,
                        "tok_s": round(sum(toks) / wall, 1) if wall else None})
    return out


def table(rs: list[dict]) -> str:
    head = "| category | label | cells | ran | unsupported | correct / checked | censored at cap | cap | median tokens | tok/s |"
    lines = [head, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rs:
        lines.append(f"| {r['category']} | {r['label']} | {r['cells']} | {r['ran']} | {r['unsupported']} | "
                     f"{r['correct']} / {r['checked']} | {r['censored']} | {r['cap']} | {r['median_tokens']} | "
                     f"{r['tok_s']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for p in (argv if argv is not None else sys.argv[1:]):
        recs = [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
        print(f"### {Path(p).name} ({len(recs)} records)\n\n{table(rows(recs))}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
