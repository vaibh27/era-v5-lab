#!/usr/bin/env python3
"""Chunked layer attention against the unchunked arm at the deepest block where the unchunked arm fits (#1637).

    python -B teams/04-ke2/src/r1_lattn_parity_fit.py --review-root <review checkout at 402885f> --out <folder> \
        --stages <stage list .json> --only <stage name> [<stage name> ...] --dtype bf16 --chunk-sizes <C> [<C> ...] --seed <N>

r1_lattn_chunked.py compares the arms at the deepest block, L-1. Where the unchunked arm does not fit there under the cap
(s8192 on the GPU of the R1 run), that parity compares the chunked arms only with each other. This script finds, per stage, the
deepest block k at which the unchunked arm's forward and backward fit under the cap, then runs bench_lattn_chunked.py
parity at block k for every chunk size, so the chunked arms are compared with the unchunked arm at that sequence length.

How k is found: block k reads k earlier deltas, so the memory grows with k. One untimed step of the unchunked arm
(`time --block k --warmup 0 --steps 1`) is a probe, in its own process under run_capped.py's 90% cap. The probes bisect
k = 1..L-1, starting at L-1. If the unchunked arm still runs out of memory inside parity at k (parity runs the chunked arms
first), k steps down by one and parity runs again, up to three times.

The stages are read as r1_rerun.py reads them, with every value required; --only names the stages to run. dtype, chunk
sizes and seed are required, and the per-slice norm is FIXED_CONFIG's, as in r1_lattn_chunked.py.

Written: <out>/<stage>/fit_probe_block<k>.{json,log}, <out>/<stage>/parity_block<k>_c<C>.{json,log}, and
<out>/parity_fit.json and <out>/parity_fit.md. Logs name the code commit and hold no local path (r1_rerun's scrub).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # teams/04-ke2/src
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1_lattn_chunked as chunked  # noqa: E402
import r1_rerun as r1  # noqa: E402

RETRIES = 3  # parity reruns one block lower when the unchunked arm runs out of memory inside parity


def shape_args(stage: dict, review: Path, a: argparse.Namespace) -> list[str]:
    return ["--review", str(review), "--device", "cuda", "--dtype", a.dtype, "--d-model", str(stage["width"]),
            "--n-layer", str(stage["layers"]), "--batch", str(stage["rows"]), "--seq", str(stage["seq_len"]),
            "--n-heads", str(stage["lattn_heads"]),
            "--per-slice-norm", "on" if r1.FIXED_CONFIG["layer_attention_per_slice_norm"] else "off", "--seed", str(a.seed)]


def launch(cmd: list[str], name: str, d: Path, review: Path, out: Path, code: str) -> dict:
    status, message, capped = r1.run(cmd, d / f"{name}.log", None, code=code, review=review, out_dir=out)
    entry = {"command": r1.shown(cmd, review, out), "status": status, "run_capped": capped}
    if status == "ok":
        entry["result"] = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))
    else:
        entry["message"] = message
    print(f"  {d.name}: {name} {status} {message}", flush=True)
    return entry


def deepest_fitting_block(stage: dict, review: Path, out: Path, a: argparse.Namespace, code: str) -> tuple[int | None, dict]:
    """Bisect k = 1..L-1 for the deepest block whose unchunked step fits under the cap; every probe is recorded."""
    d = out / stage["name"]
    d.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-B", str(HERE / "run_capped.py"), str(chunked.TIMER), "time", *shape_args(stage, review, a)]
    probes: dict[int, dict] = {}

    def fits(k: int) -> bool:
        name = f"fit_probe_block{k}"
        probes[k] = launch([*py, "--arm", "unchunked", "--block", str(k), "--warmup", "0", "--steps", "1",
                            "--json", str(d / f"{name}.json")], name, d, review, out, code)
        if probes[k]["status"] not in ("ok", "OOM"):
            raise SystemExit(f"{stage['name']}: probe at block {k} failed: {probes[k]['message']}")
        return probes[k]["status"] == "ok"

    lo, hi = 0, stage["layers"] - 1  # invariant: lo fits (0 = none found yet), every block above hi is known not to
    if fits(hi):
        return hi, probes
    hi -= 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return (lo or None), probes


def run_stage(stage: dict, review: Path, out: Path, a: argparse.Namespace, code: str) -> dict:
    k, probes = deepest_fitting_block(stage, review, out, a, code)
    rec = {"shape": stage, "probes": {str(b): p for b, p in sorted(probes.items())}, "deepest_fitting_block": k,
           "parity_block": None, "parity": {}, "parity_rows": []}
    if k is None:
        return rec
    d = out / stage["name"]
    py = [sys.executable, "-B", str(HERE / "run_capped.py"), str(chunked.TIMER), "parity", *shape_args(stage, review, a)]
    for block in range(k, max(k - RETRIES, 0), -1):
        res = {}
        for c in a.chunk_sizes:
            name = f"parity_block{block}_c{c}"
            res[f"parity_c{c}"] = launch([*py, "--chunk-size", str(c), "--block", str(block), "--json", str(d / f"{name}.json")],
                                         name, d, review, out, code)
        rec["parity"][str(block)] = res
        unchunked_ran = all(e["status"] == "ok" and "unchunked" in e["result"]["arms_run"] for e in res.values())
        if unchunked_ran:
            rec["parity_block"], rec["parity_rows"] = block, chunked.parity_rows(res)
            break
    return rec


def markdown(report: dict) -> str:
    lines = ["# R1: chunked layer attention against the unchunked arm at the deepest block that fits (#1637)", "",
             f"Code: {report['code_commit']}. {report['gpu']}; torch {report['torch']}. dtype {report['dtype']}, seed "
             f"{report['seed']}. Every process ran under the 90% cap. Chunk sizes: "
             + ", ".join(str(c) for c in report["chunk_sizes"]) + ".", ""]
    for st in report["stages"]:
        v = st["shape"]
        lines += [f"## {v['name']}: width {v['width']}, seq_len {v['seq_len']}, rows {v['rows']}, layers {v['layers']}, "
                  f"lattn_heads {v['lattn_heads']}", "", "Probes (one untimed step of the unchunked arm at block k):", "",
                  "| block k | deltas read | status | peak GiB allocated (cap) |", "|---:|---:|---|---:|"]
        for b, p in st["probes"].items():
            lines.append(f"| {b} | {b} | {p['status']} | {chunked._num((p.get('run_capped') or {}).get('peak_allocated_gib'))} |")
        lines += ["", f"Deepest block where the unchunked arm fits: {st['deepest_fitting_block']}. "
                  f"Parity block: {st['parity_block']}.", ""]
        if st["parity_rows"]:
            lines += ["Each cell: bit-equal or not, the largest absolute difference, and in brackets the largest absolute "
                      "value of the first arm's tensor.", "",
                      "| chunk size | compared | all bit-equal | output | grad x and y | grad deltas |",
                      "|---:|---|---|---|---|---|"]
            for r in st["parity_rows"]:
                lines.append(f"| {r['chunk_size']} | {r['compared']} | {'yes' if r['bit_equal_all'] else 'no'} | "
                             f"{'yes' if r['output_bit_equal'] else 'no'}, {chunked._num(r['output_max_abs_diff'])} "
                             f"({chunked._num(r['output_ref_max_abs'])}) | "
                             f"{'yes' if r['grad_x_y_bit_equal'] else 'no'}, {chunked._num(r['grad_x_y_max_abs_diff'])} "
                             f"({chunked._num(r['grad_x_y_ref_max_abs'])}) | "
                             f"{r['grad_deltas_bit_equal']}, {chunked._num(r['grad_deltas_max_abs_diff'])} "
                             f"({chunked._num(r['grad_deltas_ref_max_abs'])}) |")
            lines.append("")
        else:
            lines += ["No parity against the unchunked arm: it did not fit at any block tried.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review-root", type=Path, required=True, help="the review repo checkout at 402885f (LF endings)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", type=Path, required=True, help="a stage list .json, as for r1_rerun.py")
    ap.add_argument("--only", nargs="+", required=True, metavar="NAME", help="the stages of the list to run")
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16"])
    ap.add_argument("--chunk-sizes", type=int, nargs="+", required=True, help="sequence positions per chunk")
    ap.add_argument("--seed", type=int, required=True, help="seed of the random inputs, every process")
    a = ap.parse_args(argv)
    if any(c < 1 for c in a.chunk_sizes) or len(set(a.chunk_sizes)) != len(a.chunk_sizes):
        ap.error(f"--chunk-sizes {a.chunk_sizes}: each at least 1, none repeated")
    stages = {s["name"]: s for s in r1.stages_from(a.stages, {})}
    unknown = [n for n in a.only if n not in stages]
    if unknown:
        ap.error(f"--only {unknown}: not in the stage list ({', '.join(stages)})")
    review, out = a.review_root.resolve(), a.out.resolve()
    import torch
    report = {"check": "R1: chunked layer attention against the unchunked arm at the deepest block where it fits (#1637)",
              "code_commit": r1.code_commit(), "gpu": r1.gpu_type(), "torch": torch.__version__, "dtype": a.dtype,
              "chunk_sizes": a.chunk_sizes, "seed": a.seed,
              "fixed_config": {"layer_attention_per_slice_norm": r1.FIXED_CONFIG["layer_attention_per_slice_norm"]},
              "stages": []}
    out.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        print(f"{name}: " + ", ".join(f"{k}={stages[name][k]}" for k in r1.REQUIRED), flush=True)
        report["stages"].append(run_stage(stages[name], review, out, a, report["code_commit"]))
    (out / "parity_fit.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    (out / "parity_fit.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(markdown(report))
    return 0 if all(st["parity_rows"] for st in report["stages"]) else 1


if __name__ == "__main__":
    sys.exit(main())
