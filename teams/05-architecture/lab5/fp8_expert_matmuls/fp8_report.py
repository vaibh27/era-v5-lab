"""Tables from the fp8_bench.py JSONL files: what runs on each GPU, the fp8 / bf16 speedups, the M where fp8
starts to win, peak memory and the numerical error.

  python fp8_report.py raw/<run-a>.jsonl raw/<run-b>.jsonl > tables.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp8_bench import ARMS, REFERENCE_SHAPES, ROLES, WIN, crossover_m  # noqa: E402
from fp8_diagnostics import public_diagnostic  # noqa: E402

FP8_ARMS = [a for a in ARMS if a != "bf16"]


def load(paths, skip=(), labels=()):
    """Rows of the JSONL files; skip holds 'file.jsonl:shape' pairs whose rows are left out (e.g. the partial rows of
    a shape that crashed in one run and was rerun in another)."""
    drop = {tuple(x.split(":", 1)) for x in skip}
    names = dict(x.split(":", 1) for x in labels)
    unknown = set(names) - {Path(p).name for p in paths}
    if unknown:
        raise SystemExit(f"--label names files not given: {sorted(unknown)}")
    used, rows, seen = set(), [], defaultdict(list)
    legacy_labels = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["_file"] = Path(p).name
                if r["_file"] in names:
                    r["_label"] = names[r["_file"]]
                elif "cc" in r:
                    device = (r.get("gpu"), r["cc"])
                    r["_label"] = legacy_labels.setdefault(device, f"one cloud GPU (device {len(legacy_labels) + 1})")
                if (r["_file"], r.get("shape")) in drop:
                    used.add((r["_file"], r.get("shape")))
                    continue
                rows.append(r)
                if r.get("level") in ("gemm", "linear", "numerics", "coverage"):
                    key = (gpu_label(r), r["level"], r.get("shape"), r.get("linear"), r.get("M"), r.get("arm"),
                           r.get("role"), bool(r.get("fast_accum")), r.get("dist"))
                    seen[key].append(r["_file"])
    if drop - used:
        raise SystemExit(f"--skip matched no rows: {sorted(':'.join(x) for x in drop - used)}")
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups:
        print(f"warning: {len(dups)} measurement(s) appear more than once (the last file read wins), e.g. "
              f"{next(iter(dups.items()))}", file=sys.stderr)
    return rows


def gpu_label(r):
    """The neutral GPU label, or the explicit label for the row's file."""
    return r.get("_label") or r.get("gpu") or "one cloud GPU"


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    return f"{v:.{nd}f}"


def smi_without_name(line):
    """Read the first device's telemetry from a legacy row."""
    if not isinstance(line, str) or line.startswith("unavailable") or not line.strip():
        return line
    first = line.splitlines()[0]
    return first.partition(", ")[2] or first


def env_table(rows):
    """One line per file with software versions, first-device telemetry and total time."""
    out = ["| file | GPU | torch | CUDA | torchao | triton | driver, clocks, power, temperature at the first start | "
           "processes | bench time | GPU time of GEMM / linear rows |", "|---|---|---|---|---|---|---|---:|---:|---|"]
    first, n, secs = {}, defaultdict(int), defaultdict(float)
    src = defaultdict(lambda: defaultdict(set))
    for r in rows:
        if r["level"] == "env":
            first.setdefault(r["_file"], r)
            n[r["_file"]] += 1
        elif r["level"] == "env_end":
            secs[r["_file"]] += r.get("elapsed_s") or 0.0
        elif r["level"] in ("gemm", "linear") and r.get("gpu_ms_source"):
            rounds = len(r.get("gpu_ms_rounds") or []) or 1
            src[r["_file"]][r["level"]].add(f"{r['gpu_ms_source']} x{rounds}")
    for f, r in first.items():
        timer = " / ".join(", ".join(sorted(src[f][lv])) or "-" for lv in ("gemm", "linear"))
        telemetry = r.get("gpu_telemetry")
        if telemetry is None:
            telemetry = smi_without_name(r.get("nvidia_smi"))
        first_device = (telemetry or "").partition("\n")[0] or "-"
        out.append(f"| `{f}` | {gpu_label(r)} | {r.get('torch')} | {r.get('cuda')} | {r.get('torchao')} | "
                   f"{r.get('triton')} | {first_device} | {n[f]} | {secs[f]:.0f} s | "
                   f"{timer} |")
    return ("`cuda_graph xN`: each arm captured in its own CUDA graph and replayed in N interleaved rounds; "
            "`profiler x1`: the profiler's sum of kernel durations (an earlier method; it leaves out the GPU's own "
            "gaps between kernels, which favours arms with many kernels).\n\n" + "\n".join(out))


def support_table(rows):
    """For each GPU and arm: did the GEMM and the linear step run, and the first error if not."""
    stat = defaultdict(lambda: {"ok": 0, "err": 0, "msg": None})
    gpus = []
    for r in rows:
        if r["level"] not in ("gemm", "linear"):
            continue
        g = gpu_label(r)
        if g not in gpus:
            gpus.append(g)
        s = stat[(g, r["level"], r["arm"])]
        if r.get("status") == "ok":
            s["ok"] += 1
        else:
            s["err"] += 1
            s["msg"] = s["msg"] or r.get("error")
    out = ["| GPU | arm | GEMM rows ok / failed | linear rows ok / failed | first error |", "|---|---|---|---|---|"]
    for g in gpus:
        for arm in ARMS:
            a, b = stat[(g, "gemm", arm)], stat[(g, "linear", arm)]
            if not (a["ok"] or a["err"] or b["ok"] or b["err"]):
                continue
            msg = public_diagnostic(a["msg"] or b["msg"] or "").replace("|", "/").replace("\n", " ")[:160]
            out.append(f"| {g} | {arm} | {a['ok']} / {a['err']} | {b['ok']} / {b['err']} | {msg} |")
    return "\n".join(out)


TIME_NOTE = {
    "gpu_ms": "GPU time per call (CUDA-graph replay, so no host launch gaps; profiler kernel sum if capture failed)",
    "ms": "eager time per call (CUDA events around a loop of calls; includes host launch gaps)",
}


def _speedups(rows, level, key_fields, fast_accum=False, field="gpu_ms"):
    """{(gpu, *key, arm): {M: speedup}} against bf16 at the same key and M, from the time in `field`; None where
    the two were timed by different methods (gpu_ms_source)."""
    base, times, src = {}, defaultdict(dict), {}
    for r in rows:
        if r["level"] != level or r.get("status") != "ok":
            continue
        if level == "gemm" and r.get("fast_accum", False) != fast_accum and r["arm"] != "bf16":
            continue
        if not r.get(field) or not _finite(r):
            continue
        key = (gpu_label(r),) + tuple(r[f] for f in key_fields)
        if r["arm"] == "bf16":
            base[key + (r["M"],)] = r[field]
            src[key + (r["M"],)] = r.get("gpu_ms_source")
        else:
            times[key + (r["arm"],)][r["M"]] = r[field]
            src[key + (r["arm"], r["M"])] = r.get("gpu_ms_source")
    out = {}
    for k, by_m in times.items():
        key, arm = k[:-1], k[-1]
        out[k] = {m: (base[key + (m,)] / t if key + (m,) in base and src.get(key + (m,)) == src.get(k + (m,))
                      else None) for m, t in by_m.items()}
    return out, base


def _shape_order(k):
    """(gpu, shape, linear, ...) in the order of fp8_bench's shape list: up before down."""
    names = list(REFERENCE_SHAPES) + ["T2-dense-fastpath"]
    lin = {"up": 0, "down": 1}.get(k[2], 2)
    return (k[0], names.index(k[1]) if k[1] in names else len(names), k[1], lin)


def linear_tables(rows, field="gpu_ms"):
    sp, base = _speedups(rows, "linear", ("shape", "linear", "d_in", "d_out"), field=field)
    keys = sorted({k[:-1] for k in sp}, key=_shape_order)
    ms = sorted({m for v in sp.values() for m in v})
    parts = []
    for arm in FP8_ARMS:
        if not any(k[-1] == arm for k in sp):
            continue
        hdr = "| GPU | shape | linear (d_in -> d_out) | " + " | ".join(f"M={m}" for m in ms) + " | fp8 wins from M |"
        lines = [f"**{arm}**: bf16 time / fp8 time, forward + backward of one expert linear, all casts included; "
                 f"{TIME_NOTE[field]}",
                 "", hdr, "|" + "---|" * (4 + len(ms))]
        for k in keys:
            v = sp.get(k + (arm,))
            if not v:
                continue
            cells = [fmt_ratio(v.get(m)) for m in ms]
            cx = crossover_m([(m, x) for m, x in v.items() if x is not None])
            lines.append(f"| {k[0]} | {k[1]} | {k[2]} ({k[3]} -> {k[4]}) | " + " | ".join(cells) +
                         f" | {cx if cx is not None else 'not within ' + str(max(v))} |")
        parts.append("\n".join(lines))
    # bf16 reference times
    lines = [f"**bf16 reference**, ms per forward + backward ({TIME_NOTE[field]})", "",
             "| GPU | shape | linear | " + " | ".join(f"M={m}" for m in ms) + " |", "|" + "---|" * (3 + len(ms))]
    for k in keys:
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} ({k[3]} -> {k[4]}) | " +
                     " | ".join(fmt(base.get(k + (m,)), 3) for m in ms) + " |")
    parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _finite(r) -> bool:
    """False when the row recorded a NaN or inf output (GEMM output, or y / dx / dW of a linear step)."""
    return all(r.get(f, True) is not False for f in ("finite", "finite_first", "finite_last", "finite_graph"))


def _torchao_fast_accum(arm, role):
    """use_fast_accum as torchao 0.18 runs each GEMM: Float8LinearConfig's gemm_config_output (the forward GEMM)
    has use_fast_accum=True for its tensorwise and rowwise recipes; the backward GEMMs and the blockwise recipe
    (F.scaled_mm default) use False."""
    return role == "fwd" and arm in ("fp8_tensor", "fp8_row")


def expert_times(rows, level="linear", field="gpu_ms"):
    """{(gpu, shape, M): {arm: (ms, [ms per round] or None)}} for one whole expert.

    A whole expert is modelled as two up linears (gate and up, timed separately, so x is quantized twice; no
    gate/up fusion) plus one down linear; the SwiGLU elementwise product is not included.
    level "linear": the forward + backward step of each linear (rows with non-finite outputs left out).
    level "gemm": the sum of its three GEMMs with operands already in fp8, use_fast_accum off.
    level "gemm_torchao": the same GEMMs with use_fast_accum as torchao runs them (on in the per-tensor and
    per-row forward GEMM); where those rows were not measured (some historical runs), the use_fast_accum-off row is used.
    """
    rows = [r for r in rows if r.get("status") == "ok" and r.get(field) and r.get("linear") in ("up", "down")]
    src = "gemm" if level.startswith("gemm") else "linear"
    pick = {}
    for r in rows:
        if r["level"] != src:
            continue
        if not _finite(r):
            continue
        part = (r["linear"], r.get("role"))
        k = (gpu_label(r), r["shape"], r["M"], r["arm"], part)
        if src == "gemm":
            want = level == "gemm_torchao" and _torchao_fast_accum(r["arm"], r["role"])
            fa = bool(r.get("fast_accum"))
            if fa == want:
                pick[k] = r  # the wanted row (replaces a fallback)
            elif not fa and k not in pick:
                pick[k] = r  # use_fast_accum off as a fallback until the wanted row turns up
            continue
        pick[k] = r
    t = defaultdict(dict)
    parts = defaultdict(list)
    srcs = {}
    for (g, s, m, arm, part), r in pick.items():
        parts[(g, s, m, arm)].append(((2 if part[0] == "up" else 1), r))
    need = 2 if src == "linear" else 6
    for (g, s, m, arm), items in parts.items():
        if len(items) != need:
            continue
        if field == "gpu_ms" and len({r.get("gpu_ms_source") for _, r in items}) > 1:
            continue  # parts timed by different methods
        total = sum(w * r[field] for w, r in items)
        rounds = [r.get("gpu_ms_rounds") for _, r in items]
        per_round = None
        if field == "gpu_ms" and all(rounds) and len({len(x) for x in rounds}) == 1:
            per_round = [sum(w * r["gpu_ms_rounds"][i] for w, r in items) for i in range(len(rounds[0]))]
        t[(g, s, m)][arm] = (total, per_round)
        srcs[(g, s, m, arm)] = items[0][1].get("gpu_ms_source")
    if field == "gpu_ms":  # compare an fp8 arm with bf16 only when both were timed by the same method
        for (g, s, m), arms in t.items():
            if "bf16" in arms:
                for arm in [a for a in arms if a != "bf16" and srcs[(g, s, m, a)] != srcs[(g, s, m, "bf16")]]:
                    del arms[arm]
    return dict(t)


def fmt_ratio(v):
    """Two decimals, three near the 1.05 win threshold (so 1.049 and 1.051 do not both print as 1.05)."""
    if v is None:
        return "-"
    return f"{v:.3f}" if 1.0 <= v <= 1.1 else f"{v:.2f}"


def _ratio_cell(base, arm):
    """'1.13' or '1.13 (1.10-1.15)': bf16 / fp8 from the medians, and the range over the timing rounds."""
    (bt, br), (at, ar) = base, arm
    cell = fmt_ratio(bt / at)
    if br and ar and len(br) == len(ar):
        rs = [b / a for b, a in zip(br, ar)]
        cell += f" ({min(rs):.2f}-{max(rs):.2f})"
    return cell


def expert_tables(rows, level="linear"):
    t = expert_times(rows, level)
    ms = sorted({k[2] for k in t})
    names = list(REFERENCE_SHAPES)
    keys = sorted({k[:2] for k in t}, key=lambda k: (k[0], names.index(k[1]) if k[1] in names else 99))
    lines = ["| GPU | shape | arm | " + " | ".join(f"M={m}" for m in ms) + f" | fp8 wins (> {WIN}x) from M |",
             "|" + "---|" * (4 + len(ms))]
    for g, s in keys:
        for arm in FP8_ARMS:
            cells, pts = [], []
            for m in ms:
                e = t.get((g, s, m), {})
                if arm in e and "bf16" in e:
                    cells.append(_ratio_cell(e["bf16"], e[arm]))
                    pts.append((m, e["bf16"][0] / e[arm][0]))
                else:
                    cells.append("-")
            if not pts:
                continue
            cx = crossover_m(pts)
            lines.append(f"| {g} | {s} | {arm} | " + " | ".join(cells) +
                         f" | {cx if cx is not None else 'not within ' + str(max(m for m, _ in pts))} |")
    return "\n".join(lines)


def gemm_tables(rows, fast_accum=False, field="gpu_ms"):
    sp, _ = _speedups(rows, "gemm", ("shape", "linear", "d_in", "d_out", "role"), fast_accum=fast_accum,
                      field=field)
    keys = sorted({k[:-1] for k in sp}, key=lambda k: _shape_order(k) + (ROLES.index(k[5]),))
    arms = [a for a in FP8_ARMS if any(k[-1] == a for k in sp)]
    hdr = "| GPU | shape | linear | GEMM | " + " | ".join(f"{a}: from M (best x)" for a in arms) + " |"
    lines = [hdr, "|" + "---|" * (4 + len(arms))]
    for k in keys:
        cells = []
        for a in arms:
            v = sp.get(k + (a,))
            if not v:
                cells.append("-")
                continue
            cx = crossover_m(list(v.items()))
            best = max((s for s in v.values() if s is not None), default=None)
            cells.append(f"{cx if cx is not None else 'none'} ({fmt_ratio(best)})")
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[5]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def memory_table(rows, m=2048):
    by = defaultdict(dict)
    for r in rows:
        if r["level"] == "linear" and r.get("status") == "ok" and r["M"] == m:
            by[(gpu_label(r), r["shape"], r["linear"])][r["arm"]] = r.get("peak_mb")
    arms = [a for a in ARMS if any(a in v for v in by.values())]
    lines = [f"| GPU | shape | linear | " + " | ".join(arms) + " |", "|" + "---|" * (3 + len(arms))]
    for k in sorted(by):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(fmt(by[k].get(a), 1) for a in arms) + " |")
    return f"Extra memory at the peak of one forward + backward, MB, at M = {m}:\n\n" + "\n".join(lines)


def coverage_table(rows):
    """Lab rule 6: gradient coverage of every linear-level row, fast path (each fp8 arm) against bf16."""
    by = defaultdict(lambda: defaultdict(set))
    where = defaultdict(set)  # shape -> M values checked
    for r in rows:
        if r["level"] in ("linear", "coverage") and r.get("status") == "ok" and r.get("grad_coverage"):
            for param, state in r["grad_coverage"].items():
                by[(gpu_label(r), r["arm"])][param].add(state)
            where[r["shape"]].add(r["M"])
    if not by:
        return "No gradient-coverage fields in these files (they predate the check)."
    checked = "; ".join(f"{s}: M {', '.join(str(m) for m in sorted(ms))}" for s, ms in sorted(where.items()))
    lines = ["| GPU | arm | weight gradient | input gradient |", "|---|---|---|---|"]
    for (g, arm), d in sorted(by.items(), key=lambda kv: (kv[0][0], ARMS.index(kv[0][1]) if kv[0][1] in ARMS else 99)):
        lines.append(f"| {g} | {arm} | {', '.join(sorted(d['weight']))} | {', '.join(sorted(d['input']))} |")
    return ("After one forward and backward of each linear checked, each gradient is `covered` (present, not all "
            "zero), `none` or `zero`; the fp8 arms are the fast path, bf16 the reference. Checked: " + checked +
            ".\n\n" + "\n".join(lines))


def numerics_table(rows):
    """Worst value over the shapes, per GPU, input distribution and arm."""
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        vals = [r.get(f) for f in ("relfro_y", "relfro_dx", "relfro_dw")]
        if r["level"] == "numerics" and r.get("status") == "ok" and r.get("finite", True) and \
                all(v is not None and v == v for v in vals):  # v == v is False for NaN
            k = (gpu_label(r), r["dist"], r["arm"])
            for f in ("relfro_y", "relfro_dx", "relfro_dw", "worstrow_y", "worstrow_dx"):
                if r.get(f) is not None:
                    agg[k][f].append(r[f])
    order = {a: i for i, a in enumerate(ARMS + [a + "_emulated" for a in ("fp8_tensor", "fp8_row", "fp8_block")])}
    lines = ["| GPU | inputs | arm | y | dx | dW | worst token row of y | worst token row of dx |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for k in sorted(agg, key=lambda k: (k[0], k[1], order.get(k[2], 99))):
        v = agg[k]
        cells = [f"{max(v[f]):.2e}" if v[f] else "-" for f in
                 ("relfro_y", "relfro_dx", "relfro_dw", "worstrow_y", "worstrow_dx")]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(cells) + " |")
    return ("Relative Frobenius error against fp32 (same bf16 inputs, TF32 off), the largest over the shapes at "
            "M = 2048; `_emulated` rows are the quantized math in fp32 without the GPU kernel:\n\n" + "\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--skip", nargs="*", default=[], help="file.jsonl:shape pairs to leave out")
    p.add_argument("--label", nargs="*", default=[], help="file.jsonl:label pairs naming that file's rows")
    a = p.parse_args(argv)
    rows = load(a.jsonl, a.skip, a.label)
    sections = [
        ("Runs", env_table(rows)),
        ("What runs on each GPU", support_table(rows)),
        ("One whole expert (2 x up + down), forward + backward, every cast: fp8 speedup over bf16 (GPU time)",
         expert_tables(rows, "linear")),
        ("One whole expert, GEMMs only (operands already in fp8, use_fast_accum as torchao runs them): fp8 "
         "speedup over bf16 (GPU time)", expert_tables(rows, "gemm_torchao")),
        ("One whole expert, GEMMs only, use_fast_accum off everywhere", expert_tables(rows, "gemm")),
        ("Expert linear, forward + backward: fp8 speedup over bf16 (GPU time)", linear_tables(rows)),
        ("Expert linear, forward + backward: fp8 speedup over bf16 (eager time, launch gaps included)",
         linear_tables(rows, field="ms")),
        ("Single GEMMs (operands already quantized, GPU time): M from which fp8 wins, and the best speedup",
         gemm_tables(rows)),
        ("Single GEMMs with use_fast_accum=True (GPU time)", gemm_tables(rows, fast_accum=True)),
        ("Gradient coverage (lab rule 6)", coverage_table(rows)),
        ("Peak memory", memory_table(rows)),
        ("Numerical error", numerics_table(rows)),
    ]
    print("\n\n".join(f"### {t}\n\n{b}" for t, b in sections))


if __name__ == "__main__":
    main()
