#!/usr/bin/env python3
"""R1, layer attention in sequence chunks (#1627): unchunked, chunked, and chunked with checkpointing, at every stage.

    python -B teams/04-ke2/src/r1_lattn_chunked.py --review-root <review checkout at 402885f> --out <folder> \
        --dtype bf16 --chunk-sizes <C> [<C> ...] --warmup <W> --steps <S> --seed <N> \
        [--stages <stage list .json>] [--set width=<W> seq_len=<T> ...]
    python -B teams/04-ke2/src/r1_lattn_chunked.py --rebuild-report <out>   (the .md again from the .json; no GPU)

The stages are read as src/r1_rerun.py (#1526) reads them: a stage list, --set, or both, with all seven stage values in
every stage and no default in the code (TSAI, 6 Dec). This comparison uses width, seq_len, rows, layers and lattn_heads;
kegram_n and hash_slots are required by the stage format and recorded, not used. The layer attention's per-slice norm is
FIXED_CONFIG's, as in #1526. The chunk sizes, dtype, warm-up, timed steps and seed are required too.

For every stage, each in its own process under src/run_capped.py (PyTorch's allocator capped at 90% of the card, as in
#1526), with src/timing/bench_lattn_chunked.py:
  time unchunked --all-blocks                 the pinned layer attention as it is (#1526's bf16 arm, repeated)
  time chunked --chunk-size C --all-blocks    #1627's chunked mix, no recompute, for every C
  time chunked_ckpt --chunk-size C --all-blocks   the same with each chunk checkpointed, for every C
  parity --chunk-size C --block L-1           the deepest block's output and gradients: chunked against unchunked, a chunked
                                              rerun, and chunked with checkpointing, for every C
A process that runs out of memory under the cap is recorded as OOM, and the next one starts on a clean GPU.

Written: <out>/r1_lattn_chunked.json and <out>/r1_lattn_chunked.md, and per stage every process's JSON and log. Logs
name the code commit and hold no local path (r1_rerun's scrub).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # teams/04-ke2/src
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r1_rerun as r1  # noqa: E402

TIMER = HERE / "timing" / "bench_lattn_chunked.py"
ADAPTER = HERE / "timing" / "chunked_lattn.py"


def processes(stage: dict, review: Path, d: Path, a: argparse.Namespace) -> dict[str, list[str]]:
    """Every process of one stage, by name, in the order they run."""
    py = [sys.executable, "-B", str(HERE / "run_capped.py"), str(TIMER)]
    shape = ["--review", str(review), "--device", "cuda", "--dtype", a.dtype, "--d-model", str(stage["width"]),
             "--n-layer", str(stage["layers"]), "--batch", str(stage["rows"]), "--seq", str(stage["seq_len"]),
             "--n-heads", str(stage["lattn_heads"]),
             "--per-slice-norm", "on" if r1.FIXED_CONFIG["layer_attention_per_slice_norm"] else "off",
             "--seed", str(a.seed)]
    timing = ["--all-blocks", "--warmup", str(a.warmup), "--steps", str(a.steps)]
    out = {"unchunked": [*py, "time", *shape, "--arm", "unchunked", *timing, "--json", str(d / "unchunked.json")]}
    for c in a.chunk_sizes:
        for arm in ("chunked", "chunked_ckpt"):
            out[f"{arm}_c{c}"] = [*py, "time", *shape, "--arm", arm, "--chunk-size", str(c), *timing,
                                  "--json", str(d / f"{arm}_c{c}.json")]
    for c in a.chunk_sizes:
        out[f"parity_c{c}"] = [*py, "parity", *shape, "--chunk-size", str(c), "--block", str(stage["layers"] - 1),
                               "--json", str(d / f"parity_c{c}.json")]
    return out


def run_stage(stage: dict, review: Path, out: Path, a: argparse.Namespace, code: str) -> dict:
    d = out / stage["name"]
    d.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, cmd in processes(stage, review, d, a).items():
        print(f"  {stage['name']}: {name} ...", flush=True)
        status, message, capped = r1.run(cmd, d / f"{name}.log", None, code=code, review=review, out_dir=out)
        entry = {"command": r1.shown(cmd, review, out), "status": status, "run_capped": capped}
        js = d / f"{name}.json"
        if status == "ok":
            entry["result"] = json.loads(js.read_text(encoding="utf-8"))
        else:
            entry["message"] = message
        res[name] = entry
        print(f"  {stage['name']}: {name} {status} {message}", flush=True)
    return res


def timing_rows(stage: dict, res: dict) -> list[dict]:
    rows = []
    for name, e in res.items():
        if name.startswith("parity_"):
            continue
        arm, _, c = name.rpartition("_c") if name != "unchunked" else (name, "", "")
        row = {"arm": arm, "chunk_size": int(c) if c else None, "status": e["status"],
               "peak_allocated_gib_under_cap": (e.get("run_capped") or {}).get("peak_allocated_gib")}
        if e["status"] == "ok":
            r = e["result"]
            row.update(sum_ms=round(r["ms_per_step_sum_over_timed_blocks"], 1),
                       deepest_ms=round(r["ms_per_block_median"][str(stage["layers"] - 1)], 1),
                       peak_mib=None if r.get("peak_memory_mib") is None else round(r["peak_memory_mib"]))
        else:
            row["message"] = e.get("message", "")
        rows.append(row)
    return rows


def parity_rows(res: dict) -> list[dict]:
    rows = []
    for name, e in res.items():
        if not name.startswith("parity_"):
            continue
        c = int(name[len("parity_c"):])
        if e["status"] != "ok":
            rows.append({"chunk_size": c, "compared": "", "status": e["status"], "message": e.get("message", "")})
            continue
        r = e["result"]
        for nr, (pair, cmp) in enumerate(r["comparisons"].items()):
            g = cmp["grad_deltas"]
            rows.append({"chunk_size": c, "compared": pair, "status": "ok", "bit_equal_all": cmp["bit_equal_all"],
                         "output_bit_equal": cmp["output"]["bit_equal"], "output_max_abs_diff": cmp["output"]["max_abs_diff"],
                         "grad_x_y_bit_equal": cmp["grad_x"]["bit_equal"] and cmp["grad_y"]["bit_equal"],
                         "grad_x_y_max_abs_diff": max(cmp["grad_x"]["max_abs_diff"], cmp["grad_y"]["max_abs_diff"]),
                         "grad_deltas_bit_equal": f"{g['bit_equal']} of {g['count']}", "grad_deltas_max_abs_diff": g["max_abs_diff"],
                         "output_ref_max_abs": cmp["output"]["ref_max_abs"],
                         "grad_x_y_ref_max_abs": max(cmp["grad_x"]["ref_max_abs"], cmp["grad_y"]["ref_max_abs"]),
                         "grad_deltas_ref_max_abs": g["ref_max_abs"],
                         "not_run": r["not_run"] if nr == 0 else {}})
        if not r["comparisons"]:
            rows.append({"chunk_size": c, "compared": "", "status": "nothing to compare", "message": json.dumps(r["not_run"])})
    return rows


def sources(report: dict) -> dict:
    for st in report["stages"]:
        for e in st["processes"].values():
            if e["status"] == "ok":
                r = e["result"]
                return {"lattn.py": r["lattn_sha256"][:8], "matches_pin": r["matches_pin"],
                        "chunked_lattn.py": r["chunked_lattn_sha256"][:8]}
    return {}


def _num(v) -> str:
    """A difference or a magnitude: 3 significant figures."""
    return "" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))


def _ms(v) -> str:
    """A time in ms, or a size in MiB: every digit before the point, one after it for a time."""
    return "" if v is None else (f"{v:,.1f}" if isinstance(v, float) else f"{v:,}")


def markdown(report: dict, rebuilt_by: str | None = None) -> str:
    src = sources(report)
    lines = ["# R1: layer attention unchunked, chunked, and chunked with checkpointing (#1627)", "",
             f"Code: {report['code_commit']}. {report['gpu']}; torch {report['torch']}. dtype {report['dtype']}. Warm-up "
             f"{report['warmup']}, timed steps {report['steps']}, seed {report['seed']}. Every process ran under the 90% cap."]
    if rebuilt_by:
        lines += ["", f"These tables were rebuilt from r1_lattn_chunked.json by the code at {rebuilt_by} (number format "
                  f"only). Every measurement is from the run at {report['code_commit']}."]
    lines += ["", "Chunk sizes: " + ", ".join(str(c) for c in report["chunk_sizes"]) + ". Fixed settings (not stage values): "
             + ", ".join(f"{k} {json.dumps(v)}" for k, v in report["fixed_config"].items()) + "."]
    if src:
        lines += ["", "Source files read (sha256, first 8): " + ", ".join(f"{k} {v}" for k, v in src.items()) + "."]
    lines += ["", "## Shape values used", "", "| stage | width | seq_len | rows | layers | lattn_heads | kegram_n | hash_slots |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for st in report["stages"]:
        v = st["shape"]
        lines.append(f"| {v['name']} | {v['width']} | {v['seq_len']} | {v['rows']} | {v['layers']} | {v['lattn_heads']} | "
                     f"{v['kegram_n']} | {v['hash_slots']} |")
    lines += ["", "kegram_n and hash_slots are not used by this comparison.", "",
              f"## Times and memory ({report['dtype']}; median ms per forward and backward step; layer attention only)", "",
              "| stage | arm | chunk size | sum over blocks, ms | deepest block, ms | peak MiB (timer) | peak GiB allocated (cap) | status |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for st in report["stages"]:
        for r in st["timing"]:
            lines.append(f"| {st['shape']['name']} | {r['arm']} | {_num(r['chunk_size'])} | {_ms(r.get('sum_ms'))} | "
                         f"{_ms(r.get('deepest_ms'))} | {_ms(r.get('peak_mib'))} | {_num(r['peak_allocated_gib_under_cap'])} | "
                         f"{r['status']} |")
    lines += ["", "## Parity, deepest block (output and every input gradient)", "",
              "Each cell: bit-equal or not, the largest absolute difference, and in brackets the largest absolute value of "
              "the first arm's tensor, for scale.", "",
              "| stage | chunk size | compared | all bit-equal | output | grad x and y | grad deltas |",
              "|---|---:|---|---|---|---|---|"]
    notes = []
    for st in report["stages"]:
        for r in st["parity"]:
            if r["status"] != "ok":
                lines.append(f"| {st['shape']['name']} | {r['chunk_size']} | | {r['status']} | | | |")
                notes.append(f"{st['shape']['name']} chunk {r['chunk_size']}: {r.get('message', '')}")
                continue
            lines.append(f"| {st['shape']['name']} | {r['chunk_size']} | {r['compared']} | {'yes' if r['bit_equal_all'] else 'no'} | "
                         f"{'yes' if r['output_bit_equal'] else 'no'}, {_num(r['output_max_abs_diff'])} "
                         f"({_num(r['output_ref_max_abs'])}) | "
                         f"{'yes' if r['grad_x_y_bit_equal'] else 'no'}, {_num(r['grad_x_y_max_abs_diff'])} "
                         f"({_num(r['grad_x_y_ref_max_abs'])}) | "
                         f"{r['grad_deltas_bit_equal']}, {_num(r['grad_deltas_max_abs_diff'])} "
                         f"({_num(r['grad_deltas_ref_max_abs'])}) |")
            for arm, why in r["not_run"].items():
                notes.append(f"{st['shape']['name']} chunk {r['chunk_size']}: {arm} {why}")
    not_timed = [f"{st['shape']['name']} {r['arm']}{'' if r['chunk_size'] is None else ' c' + str(r['chunk_size'])}: "
                 f"{r.get('message', '')}" for st in report["stages"] for r in st["timing"] if r["status"] != "ok"]
    if not_timed:
        lines += ["", "Not timed: " + "; ".join(not_timed) + "."]
    if notes:
        lines += ["", "Parity notes: " + "; ".join(notes) + "."]
    return "\n".join(lines) + "\n"


def rebuild(out: Path) -> int:
    """Rewrite <out>/r1_lattn_chunked.md from <out>/r1_lattn_chunked.json, with no GPU and no timer run. The report says
    which code rebuilt it and which run made the measurements."""
    report = json.loads((out / "r1_lattn_chunked.json").read_text(encoding="utf-8"))
    text = markdown(report, rebuilt_by=r1.code_commit())
    (out / "r1_lattn_chunked.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--rebuild-report"]:
        if len(argv) != 2:
            raise SystemExit("usage: r1_lattn_chunked.py --rebuild-report <out folder of an earlier run>")
        return rebuild(Path(argv[1]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review-root", type=Path, required=True, help="the review repo checkout at 402885f (LF endings)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", type=Path, help="a stage list .json, as for r1_rerun.py")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="a shape value for every stage")
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16"])
    ap.add_argument("--chunk-sizes", type=int, nargs="+", required=True, help="sequence positions per chunk")
    ap.add_argument("--warmup", type=int, required=True, help="untimed steps before timing, every block")
    ap.add_argument("--steps", type=int, required=True, help="timed steps, every block")
    ap.add_argument("--seed", type=int, required=True, help="seed of the random inputs, every process")
    a = ap.parse_args(argv)
    if a.warmup < 0 or a.steps < 1:
        ap.error(f"--warmup {a.warmup} --steps {a.steps}: need warmup >= 0 and steps >= 1")
    if any(c < 1 for c in a.chunk_sizes) or len(set(a.chunk_sizes)) != len(a.chunk_sizes):
        ap.error(f"--chunk-sizes {a.chunk_sizes}: each at least 1, none repeated")
    given = {}
    for item in a.set:
        key, sep, value = item.partition("=")
        if not sep:
            ap.error(f"--set {item!r}: expected key=value")
        given[key] = value
    stages = r1.stages_from(a.stages, given)
    review, a.out = a.review_root.resolve(), a.out.resolve()  # absolute, so the report shows <out>/... (r1_rerun.shown)
    print("R1 layer attention in chunks, shape values used:")
    for st in stages:
        print("  " + ", ".join(f"{k}={st[k]}" for k in ("name", *r1.REQUIRED)), flush=True)
    print(f"  dtype={a.dtype}, chunk sizes={a.chunk_sizes}, warmup={a.warmup}, steps={a.steps}, seed={a.seed}; fixed: "
          + ", ".join(f"{k}={v}" for k, v in r1.FIXED_CONFIG.items()), flush=True)
    import torch
    report = {"check": "R1: layer attention unchunked, chunked and chunked with checkpointing (#1627), per stage, under the cap",
              "code_commit": r1.code_commit(), "gpu": r1.gpu_type(), "torch": torch.__version__, "dtype": a.dtype,
              "chunk_sizes": a.chunk_sizes, "warmup": a.warmup, "steps": a.steps, "seed": a.seed,
              "fixed_config": {"layer_attention_per_slice_norm": r1.FIXED_CONFIG["layer_attention_per_slice_norm"]},
              "stages": []}
    a.out.mkdir(parents=True, exist_ok=True)
    for st in stages:
        res = run_stage(st, review, a.out, a, report["code_commit"])
        report["stages"].append({"shape": st, "timing": timing_rows(st, res), "parity": parity_rows(res), "processes": res})
    (a.out / "r1_lattn_chunked.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    (a.out / "r1_lattn_chunked.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(markdown(report))
    return 0 if all(e["status"] in ("ok", "OOM") for st in report["stages"] for e in st["processes"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
