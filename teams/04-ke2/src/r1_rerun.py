#!/usr/bin/env python3
"""R1 rerun with the shape as a variable: the three #1329 timers for every stage, and the shape values used (T04, 6 Dec 2026).

The admin, Team 4 channel, 6 Dec: "For the R1 rerun you do not wait for stage shapes. Take the shape as a variable (--set or
the stage list), use any realistic value, and print the values used in your report. TSAI passes the real ones in at run
time."

    python -B teams/04-ke2/src/r1_rerun.py --review-root <review checkout at 402885f> --out <folder> \
        --byte-table <raw byte table .npz> --warmup <W> --steps <S> \
        [--stages <stage list .json>] [--set width=<W> seq_len=<T> rows=<B> layers=<L> lattn_heads=<H> kegram_n=<N> hash_slots=<K>]

A stage is a JSON object: a name and seven values, every one required: width, seq_len, rows, layers, lattn_heads, kegram_n,
hash_slots. No stage value has a default in this code (TSAI's rule, 6 Dec: every stage value is a config or CLI variable,
with no default fixed in the code; code and tests run for any value; reports say which values they used). A stage list is a
JSON list of stages, or an object with a "stages" list. The keys of a stage plan may also be spelled model_width or d_model,
sequence_length or seq, batch or batch_size, n_layers or n_layer, heads. --set key=value sets a value for every stage;
given alone, --set makes one stage named "set". Every value used is printed before the timers run, and recorded in the
report, with the timer settings (--warmup, --steps, also required) and the byte table.

For every stage, the three timers of #1329 run, each in its own process (a timer that runs out of memory then stops only
itself, and the next one starts on a clean GPU):
  fp32  src/bench_arch_step.py (#1303), in two processes, --components kegram (kegram_g2, kegram_g3) and --components
        layer_attention (the production layer attention of the deepest block), so that one running out of memory does not
        lose the other's times;
  bf16  kegram_gate/bench_kegram_step.py (#1304): the KE-gram embedding step;
  bf16  kegram_gate/bench_lattn_step.py --all-blocks (#1321): the layer attention of every block, their sum, and the peak
        memory, which is the deepest block's (the team lead's ask).
fp32 and bf16 times are reported apart and never added (TSAI on #1329).
All three run through src/run_capped.py (PyTorch's allocator capped at 90% of the card). Without the cap, a shape that does
not fit can run from shared system memory instead of failing, many times slower and with nothing in the output to say so
(#1329; in the first run of this script, the uncapped fp32 timer gave 4,925 ms at 8,192 tokens for a layer attention that
takes 83 ms at 4,096). With the cap, such a shape raises out-of-memory and is recorded as OOM. The cap's peak memory line
is kept for every timer.
--byte-table names the raw byte table. Its rows give the fp32 config's vocab_size and max_token_bytes, and the report
records its file sha256 and content sha256. #1329 used KE2's p1536 table (results/tables/p1536-s0/raw_table_P32.npz): the
final dictionary's table is not public yet, and a KE-gram step's work per token (32 byte positions) does not depend on the
number of rows. #1303's fp32 timer loads only a table bound to the frozen p1536 tokenizer, so a table of the final
dictionary needs that check widened first.
FIXED_CONFIG holds the settings that are not stage values: the production KE-gram placement (TSAI, 3 Dec: kegram_layers
(1,), the pre_spread join), which #1304's bf16 timer is built for, and the layer attention's per-slice norm off, as in
#1329's config and lattn.py's own default. The report lists them.

Written: <out>/r1_rerun.json (the shape values of every stage as used, each timer's command, status and result) and
<out>/r1_rerun.md (the same as tables), and per stage each timer's own JSON and log.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent  # teams/04-ke2/src
TEAM = HERE.parent
LAB = TEAM.parents[1]
REQUIRED = ("width", "seq_len", "rows", "layers", "lattn_heads", "kegram_n", "hash_slots")  # every one, in every stage
LEAST = {"seq_len": 2, "layers": 2, "hash_slots": 0}  # the smallest value each takes; 1 for the others
FIXED_CONFIG = {"kegram_layers": [1], "kegram_join": "pre_spread", "layer_attention_per_slice_norm": False}  # not stage values
ALIASES = {"model_width": "width", "d_model": "width", "sequence_length": "seq_len", "seq": "seq_len", "batch": "rows",
           "batch_size": "rows", "n_layers": "layers", "n_layer": "layers", "heads": "lattn_heads"}
OOM = re.compile(r"out of memory|OutOfMemoryError", re.I)
TIMERS = ("fp32_kegram", "fp32_lattn_deepest_block", "bf16_kegram_step", "bf16_lattn_all_blocks")


def normalise(stage: dict, given: dict, index: int) -> dict:
    """One stage with the canonical keys, --set values over the stage's own. Every key of REQUIRED must be given."""
    out, spelled = {}, {}
    for source in (stage, given):
        seen = {}
        for key, value in source.items():
            if key == "note":
                continue
            canon = ALIASES.get(key, key)
            if canon not in (*REQUIRED, "name"):
                raise SystemExit(f"stage {stage.get('name', index)}: unknown key {key!r} (known: name, {', '.join(REQUIRED)}"
                                 f", or {', '.join(ALIASES)})")
            if canon in seen and str(seen[canon]) != str(value):
                raise SystemExit(f"stage {stage.get('name', index)}: {canon} is given twice ({spelled[canon]}={seen[canon]}, {key}={value})")
            seen[canon], spelled[canon] = value, key
            out[canon] = value
    out.setdefault("name", f"stage{index}")
    missing = [k for k in REQUIRED if k not in out]
    if missing:
        raise SystemExit(f"stage {out['name']}: no value for {', '.join(missing)} (give it in the stage list or with --set)")
    for k in REQUIRED:
        v = out[k]
        if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and v.isdigit())):
            raise SystemExit(f"stage {out['name']}: {k}={v!r} is not a whole number")
        out[k] = int(v)
        least = LEAST.get(k, 1)
        if out[k] < least:
            raise SystemExit(f"stage {out['name']}: {k}={out[k]} is below {least}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(out["name"])):
        raise SystemExit(f"stage name {out['name']!r}: use letters, digits, '.', '_' or '-'")
    return out


def stages_from(path: Path | None, given: dict) -> list[dict]:
    """The stages to run: the stage list, with every --set value applied to each, or one stage of --set values alone."""
    if path is None:
        if not given:
            raise SystemExit("give --stages <file>, --set key=value ..., or both")
        stages = [normalise({"name": "set"}, given, 0)]
    else:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = data.get("stages") if isinstance(data, dict) else data
        if not isinstance(items, list) or not items or not all(isinstance(s, dict) for s in items):
            raise SystemExit(f"{path}: expected a non-empty list of stage objects (or an object with a 'stages' list)")
        stages = [normalise(s, given, k) for k, s in enumerate(items)]
    names = [s["name"] for s in stages]
    if len(set(names)) != len(names):
        raise SystemExit(f"stage names repeat: {names} (each stage writes its own folder)")
    return stages


def read_table(path: Path) -> dict:
    """The byte table's shape and hashes: its rows give vocab_size and max_token_bytes."""
    import hashlib

    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        if "bytes" not in z.files or z["bytes"].ndim != 2:
            raise SystemExit(f"{path.name}: expected a raw byte table .npz with a (V, P) 'bytes' array")
        v, p = z["bytes"].shape
        content = str(z["table_sha256"]) if "table_sha256" in z.files else None
    return {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "table_sha256": content, "vocab_size": int(v),
            "max_token_bytes": int(p)}


def arch_config(stage: dict, table: dict) -> dict:
    """The #1303 timer's config, in the format of #1329's w4096_s4096_b1.json: the stage's values, the byte table's shape,
    and FIXED_CONFIG."""
    return {"batch_size": stage["rows"], "sequence_length": stage["seq_len"], "vocab_size": table["vocab_size"],
            "model_width": stage["width"], "n_layers": stage["layers"], "max_token_bytes": table["max_token_bytes"],
            "activation_dtype": "float32", "kegram_n": stage["kegram_n"], "kegram_layers": FIXED_CONFIG["kegram_layers"],
            "kegram_join": FIXED_CONFIG["kegram_join"], "hash_slots": stage["hash_slots"],
            "layer_attention_heads": stage["lattn_heads"],
            "layer_attention_per_slice_norm": FIXED_CONFIG["layer_attention_per_slice_norm"]}


HOME_DIRS = ("Users", "home")  # the folders that hold home directories (drive letter or POSIX root)
HOME_PATH = re.compile(r"[A-Za-z]:[\\/]+" + HOME_DIRS[0] + r"[\\/]+[^\\/\s\"']+|/(?:" + "|".join(HOME_DIRS)
                       + r")/[^/\s\"']+", re.I)


def scrub(text: str, roots: dict[str, str]) -> str:
    """Local paths out of a timer's output (tracebacks name files): each known root becomes its label, longest first, in
    both slash forms; any other home folder becomes ~."""
    for root in sorted(roots, key=len, reverse=True):
        for form in {root, root.replace("\\", "/"), root.replace("/", "\\"), root.replace("\\", "\\\\")}:  # last: as JSON escapes it
            text = re.sub(re.escape(form), lambda _m, label=roots[root]: label, text, flags=re.I)
    return HOME_PATH.sub("~", text)


def local_roots(review: Path, out_dir: Path) -> dict[str, str]:
    roots = {}
    for path, label in ((review, "<review>"), (out_dir, "<out>"), (LAB, "<lab>"), (Path(sys.prefix), "<python>"),
                        (Path(sys.base_prefix), "<python>")):
        for form in (str(path), str(path.resolve())):
            roots.setdefault(form, label)
    return roots


def _json_arg(cmd: list[str]) -> Path | None:
    return Path(cmd[cmd.index("--json") + 1]) if "--json" in cmd else None


def run(cmd: list[str], log: Path, stdout_json: Path | None = None, *, code: str, review: Path | None = None,
        out_dir: Path | None = None) -> tuple[str, str, dict | None]:
    """Run one timer; (status, message, run_capped's memory line). Its stdout goes to stdout_json when given, its output
    to log, with local paths replaced (scrub). The log's second line names the code commit the timer ran from."""
    review, out_dir = review or LAB, out_dir or log.parent
    roots = local_roots(review, out_dir)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=LAB, capture_output=True, text=True)
    text = (r.stdout if stdout_json is None else "") + r.stderr
    log.write_text(scrub("$ " + shown(cmd, review, out_dir) + f"\n# code: {code}\n# exit code {r.returncode}, "
                         f"{time.perf_counter() - t0:.1f} s\n" + text, roots), encoding="utf-8", newline="\n")
    lines = scrub(r.stdout + "\n" + r.stderr, roots).splitlines()
    capped = next((json.loads(x[len("run_capped "):]) for x in lines if x.startswith("run_capped {")), None)
    if r.returncode == 0:
        if stdout_json is not None:
            stdout_json.write_text(r.stdout, encoding="utf-8", newline="\n")
        for js in [p for p in (stdout_json, _json_arg(cmd)) if p is not None and p.is_file()]:
            clean = scrub(js.read_text(encoding="utf-8"), roots)
            json.loads(clean)  # still JSON
            js.write_text(clean, encoding="utf-8", newline="\n")
        return "ok", "", capped
    oom = [x.strip() for x in lines if OOM.search(x)]
    rest = [x.strip() for x in scrub(r.stderr, roots).splitlines() if x.strip() and not x.startswith("run_capped {")] or [""]
    return ("OOM", oom[0][:300], capped) if oom else ("error", rest[-1][:300], capped)


def shown(cmd: list[str], review: Path, out_dir: Path) -> str:
    """A command as the report shows it: paths relative to the lab root, the review checkout as <review>, the output
    folder as <out>. No local path is recorded."""
    words = []
    for a in cmd:
        p = Path(a)
        if a == sys.executable:
            words.append("python")
        elif not p.is_absolute():
            words.append(a)
        else:
            p = p.resolve()
            for root, name in ((review.resolve(), "<review>"), (out_dir.resolve(), "<out>"), (LAB, None)):
                if p == root or root in p.parents:
                    rel = p.relative_to(root).as_posix()
                    words.append(rel if name is None else (name if rel == "." else f"{name}/{rel}"))
                    break
            else:
                words.append(f"<{p.name}>")
    return " ".join(words)


def run_stage(stage: dict, review: Path, out: Path, byte_table: Path, table: dict, warmup: int, steps: int, *,
              code: str) -> dict:
    d = out / stage["name"]
    d.mkdir(parents=True, exist_ok=True)
    py, res = [sys.executable, "-B"], {}
    (d / "arch_config.json").write_text(json.dumps(arch_config(stage, table), indent=2) + "\n", encoding="utf-8", newline="\n")
    shape = ["--d-model", str(stage["width"]), "--n-layer", str(stage["layers"]), "--batch", str(stage["rows"]),
             "--seq", str(stage["seq_len"]), "--warmup", str(warmup), "--steps", str(steps)]
    arch = [*py, str(HERE / "run_capped.py"), str(HERE / "bench_arch_step.py"), "--review-root", str(review), "--byte-table",
            str(byte_table), "--config-json", str(d / "arch_config.json"), "--warmup", str(warmup), "--repeats", str(steps)]
    timers = {  # name: (command, its JSON, whether the JSON comes on stdout)
        "fp32_kegram": ([*arch, "--components", "kegram"], d / "fp32_kegram.json", True),
        "fp32_lattn_deepest_block": ([*arch, "--components", "layer_attention"], d / "fp32_lattn_deepest_block.json", True),
        "bf16_kegram_step": ([*py, str(HERE / "run_capped.py"), str(TEAM / "kegram_gate/bench_kegram_step.py"), "--review", str(review), "--table",
                              str(byte_table), "--device", "cuda", "--dtype", "bf16", *shape, "--kegram-n",
                              str(stage["kegram_n"]), "--hash-slots", str(stage["hash_slots"]),
                              "--json", str(d / "bf16_kegram_step.json")],
                             d / "bf16_kegram_step.json", False),
        "bf16_lattn_all_blocks": ([*py, str(HERE / "run_capped.py"), str(TEAM / "kegram_gate/bench_lattn_step.py"),
                                   "--review", str(review), "--device", "cuda", "--dtype", "bf16", *shape, "--n-heads",
                                   str(stage["lattn_heads"]), "--all-blocks", "--json", str(d / "bf16_lattn_all_blocks.json")],
                                  d / "bf16_lattn_all_blocks.json", False),
    }
    for name, (cmd, js, to_stdout) in timers.items():
        print(f"  {stage['name']}: {name} ...", flush=True)
        status, message, capped = run(cmd, d / f"{name}.log", js if to_stdout else None, code=code, review=review,
                                      out_dir=out)
        entry = {"command": shown(cmd, review, out), "status": status, "run_capped": capped}
        if status == "ok":
            entry["result"] = json.loads(js.read_text(encoding="utf-8"))
        else:
            entry["message"] = message
        res[name] = entry
        print(f"  {stage['name']}: {name} {status} {message}", flush=True)
    return res


def summary(stage: dict, res: dict) -> dict:
    """The numbers of one stage: fp32 and bf16 apart."""
    s = {}
    fk, fl = res["fp32_kegram"], res["fp32_lattn_deepest_block"]
    ms = {}
    for t in (fk, fl):
        if t["status"] == "ok":
            ms.update({r["component"]: round(r["median_ms_per_forward_backward_step"], 1) for r in t["result"]["results"]})
            s.setdefault("fp32_sources", {"kegram.py": t["result"]["kegram_source_sha256"][:8],
                                          "lattn.py": t["result"]["layer_attention_source_sha256"][:8]})
    s["fp32_ms"] = {"kegram_g2": ms.get("kegram_g2", fk["status"]), "kegram_g3": ms.get("kegram_g3", fk["status"]),
                    "production_layer_attention": ms.get("production_layer_attention", fl["status"])}
    k = res["bf16_kegram_step"]
    s["bf16_kegram_step_ms"] = round(k["result"]["ms_per_step_median"], 1) if k["status"] == "ok" else k["status"]
    if k["status"] == "ok" and "peak_memory_mib" in k["result"]:
        s["bf16_kegram_step_peak_mib"] = round(k["result"]["peak_memory_mib"])
    if k["status"] == "ok":
        s["bf16_kegram_source"] = {"kegram.py": k["result"]["kegram_sha256"][:8], "matches_pin": k["result"]["matches_pin"]}
    lt = res["bf16_lattn_all_blocks"]
    if lt["status"] == "ok":
        r = lt["result"]
        s["bf16_lattn_sum_ms"] = round(r["ms_per_step_sum_over_timed_blocks"], 1)
        s["bf16_lattn_deepest_block_ms"] = round(r["ms_per_block_median"][str(stage["layers"] - 1)], 1)
        s["bf16_lattn_peak_mib"] = round(r["peak_memory_mib"])
        s["bf16_lattn_source"] = {"lattn.py": r["lattn_sha256"][:8], "matches_pin": r["matches_pin"]}
    else:
        s["bf16_lattn_sum_ms"] = lt["status"]
    s["peak_allocated_gib_under_cap"] = {name: (t.get("run_capped") or {}).get("peak_allocated_gib") for name, t in res.items()}
    return s


def gpu_type() -> str:
    import torch
    if not torch.cuda.is_available():
        return "no CUDA GPU"
    return f"one CUDA GPU, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB (hardware type only)"


def markdown(report: dict) -> str:
    bt = report["byte_table"]
    lines = ["# R1 rerun: the shape values used and the three #1329 timers", "",
             f"Code: {report['code_commit']}. {report['gpu']}; torch {report['torch']}. Warm-up {report['warmup']}, "
             f"timed steps {report['steps']}. fp32 and bf16 times are apart and never added.", "",
             f"Byte table: {bt['path']} (file sha256 {bt['file_sha256'][:8]}, content sha256 {(bt['table_sha256'] or 'none')[:8]}; "
             f"{bt['vocab_size']:,} rows of {bt['max_token_bytes']} bytes).", "",
             "Fixed settings, the same for every stage (not stage values): "
             + ", ".join(f"{k} {json.dumps(v)}" for k, v in report["fixed_config"].items()) + ".", "",
             "## Shape values used", "", "| stage | width | seq_len | rows | layers | lattn_heads | kegram_n | hash_slots |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for st in report["stages"]:
        v = st["shape"]
        lines.append(f"| {v['name']} | {v['width']} | {v['seq_len']} | {v['rows']} | {v['layers']} | {v['lattn_heads']} | "
                     f"{v['kegram_n']} | {v['hash_slots']} |")
    src = {}
    for st in report["stages"]:
        sm = st["summary"]
        for key in ("fp32_sources", "bf16_kegram_source", "bf16_lattn_source"):
            if key in sm:
                src.setdefault(key, sm[key])
    if src:
        lines += ["", "Source files read (sha256, first 8): " + "; ".join(
            f"{key}: " + ", ".join(f"{k} {v}" for k, v in val.items()) for key, val in src.items()) + "."]
    lines += ["", "## Results (median ms per forward and backward step; MiB)", "",
              "| stage | fp32 kegram_g2 | fp32 kegram_g3 | fp32 layer attention, deepest block | bf16 KE-gram step | "
              "bf16 KE-gram peak MiB | bf16 layer attention, sum over blocks | bf16 deepest block | bf16 layer attention peak MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for st in report["stages"]:
        s = st["summary"]
        a = s["fp32_ms"]
        fa = (a["kegram_g2"], a["kegram_g3"], a["production_layer_attention"])
        lines.append(f"| {st['shape']['name']} | {fa[0]} | {fa[1]} | {fa[2]} | {s['bf16_kegram_step_ms']} | {s.get('bf16_kegram_step_peak_mib', '')} | "
                     f"{s['bf16_lattn_sum_ms']} | {s.get('bf16_lattn_deepest_block_ms', '')} | {s.get('bf16_lattn_peak_mib', '')} |")
    lines += ["", "## Peak memory allocated under the 90% cap (run_capped, GiB)", "",
              "| stage | fp32 KE-gram (g2, g3) | fp32 layer attention, deepest block | bf16 KE-gram step | "
              "bf16 layer attention, all blocks |", "|---|---:|---:|---:|---:|"]
    for st in report["stages"]:
        pk = st["summary"].get("peak_allocated_gib_under_cap", {})
        lines.append(f"| {st['shape']['name']} | " + " | ".join("" if pk.get(t) is None else str(pk[t]) for t in TIMERS) + " |")
    oom = [(st["shape"]["name"], name, t["message"]) for st in report["stages"] for name, t in st.get("timers", {}).items()
           if t["status"] != "ok"]
    if oom:
        lines += ["", "Not timed: " + "; ".join(f"{n} {t}: {m}" for n, t, m in oom) + "."]
    return "\n".join(lines) + "\n"


def code_commit() -> str:
    """The lab commit the timers ran from; flagged when the timer code (src/, kegram_gate/) differs from it or is untracked."""
    r = subprocess.run(["git", "-C", str(LAB), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(LAB), "status", "--porcelain", "--", str(HERE), str(TEAM / "kegram_gate")],
                           capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() or "unknown") + (" (with uncommitted or untracked timer code)" if dirty else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review-root", type=Path, required=True, help="the review repo checkout at 402885f (LF endings)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", type=Path, help="a stage list .json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="a shape value for every stage")
    ap.add_argument("--byte-table", type=Path, required=True, help="the raw byte table .npz the KE-gram timers read")
    ap.add_argument("--warmup", type=int, required=True, help="untimed steps before timing, every timer")
    ap.add_argument("--steps", type=int, required=True, help="timed steps, every timer")
    a = ap.parse_args(argv)
    if a.warmup < 0 or a.steps < 1:
        ap.error(f"--warmup {a.warmup} --steps {a.steps}: need warmup >= 0 and steps >= 1")
    given = {}
    for item in a.set:
        key, sep, value = item.partition("=")
        if not sep:
            ap.error(f"--set {item!r}: expected key=value")
        given[key] = value
    stages = stages_from(a.stages, given)
    review, byte_table = a.review_root.resolve(), a.byte_table.resolve()
    table = {"path": shown([str(byte_table)], review, a.out), **read_table(byte_table)}
    print("R1 rerun, shape values used:")
    for st in stages:
        print("  " + ", ".join(f"{k}={st[k]}" for k in ("name", *REQUIRED)), flush=True)
    print(f"  timer settings: warmup={a.warmup}, steps={a.steps}; byte table {table['path']} ({table['vocab_size']:,} x "
          f"{table['max_token_bytes']}); fixed: " + ", ".join(f"{k}={v}" for k, v in FIXED_CONFIG.items()), flush=True)
    import torch
    report = {"check": "R1 rerun: the three #1329 timers per stage, the shape as a variable (the admin, 6 Dec)",
              "code_commit": code_commit(), "gpu": gpu_type(), "torch": torch.__version__, "warmup": a.warmup,
              "steps": a.steps, "byte_table": table, "fixed_config": FIXED_CONFIG, "stages": []}
    a.out.mkdir(parents=True, exist_ok=True)
    for st in stages:
        res = run_stage(st, review, a.out, byte_table, table, a.warmup, a.steps, code=report["code_commit"])
        report["stages"].append({"shape": st, "summary": summary(st, res), "timers": res})
    (a.out / "r1_rerun.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    (a.out / "r1_rerun.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(markdown(report))
    return 0 if all(t["status"] in ("ok", "OOM") for st in report["stages"] for t in st["timers"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
