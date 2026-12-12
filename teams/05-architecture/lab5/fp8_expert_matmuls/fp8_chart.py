"""Chart for README.md: speedup of one whole expert (gate + up + down, forward + backward) in fp8 over bf16,
against the tokens routed to the expert (M), one panel per expert shape and one group per run.

  python fp8_chart.py raw/<run-a>.jsonl raw/<run-b>.jsonl --out fp8_speedup

writes fp8_speedup-light.svg and fp8_speedup-dark.svg (GitHub shows one through <picture>). Times are the GPU
times (gpu_ms: kernel time, no launch gaps) of the linear-level rows. Colors are the dataviz reference palette's first three categorical slots
(validated all-pairs in both modes); every line is also labelled at its end, and tables.md has the tables.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp8_bench import REFERENCE_SHAPES  # noqa: E402
from fp8_report import expert_times, gpu_label, load  # noqa: E402

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "axis": "#c3c2b7", "series": ["#2a78d6", "#eb6834", "#1baf7a"]},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "axis": "#383835", "series": ["#3987e5", "#d95926", "#199e70"]},
}
SERIES = [("fp8_tensor", "per-tensor"), ("fp8_row", "per-row"), ("fp8_block", "block 1x128 / 128x128")]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def expert_speedups(rows):
    """{gpu: {shape: {series: [(M, speedup)]}}}; the block series uses cuBLAS where it runs, else Triton."""
    times = expert_times(rows, "linear")
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    block_kernel = {}
    profiled = {gpu_label(r) for r in rows if r.get("level") == "linear" and r.get("gpu_ms_source") == "profiler"}
    for (g, s, m), arms in sorted(times.items()):
        if "bf16" not in arms:
            continue
        for arm, _ in SERIES:
            cand = [arm] if arm != "fp8_block" else ["fp8_block", "fp8_block_triton"]
            for a in cand:
                if a in arms:
                    out[g][s][arm].append((m, arms["bf16"][0] / arms[a][0]))
                    if arm == "fp8_block":
                        block_kernel[g] = "cuBLAS kernel" if a == "fp8_block" else "Triton kernel"
                    break
    for g in profiled:  # flag rows timed by the profiler's kernel sum, the earlier method
        block_kernel[g] = (block_kernel.get(g, "-") + "; full step timed by the profiler kernel sum, "
                           "which favours fp8")
    return out, block_kernel


def svg(data, block_kernel, theme: str) -> str:
    th = THEMES[theme]
    gpus = list(data)
    shapes = [s for s in REFERENCE_SHAPES if any(s in data[g] for g in gpus)]
    pw, ph, gap_x, gap_y = 196, 150, 22, 72
    left, top, right = 58, 118, 128
    per_row = 4  # panels per row; more shapes wrap onto further rows
    cols = min(len(shapes), per_row)
    nrows = math.ceil(len(shapes) / per_row)
    width = max(940, left + cols * pw + (cols - 1) * gap_x + right)
    group_gap = 40  # space for the next group's title
    height = top + len(gpus) * nrows * (ph + gap_y) + (len(gpus) - 1) * group_gap + 10
    ys = [s for g in gpus for sh in data[g].values() for pts in sh.values() for _, s in pts]
    lo = 2 ** math.floor(math.log2(min(ys + [0.5])))
    hi = 2 ** math.ceil(math.log2(max(ys + [2.0])))
    x_lo, x_hi = math.log2(128), math.log2(16384)

    def X(px, m):
        return px + (math.log2(m) - x_lo) / (x_hi - x_lo) * pw

    def Y(py, v):
        return py + ph - (math.log2(v) - math.log2(lo)) / (math.log2(hi) - math.log2(lo)) * ph

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family=\'{FONT}\' role="img" aria-labelledby="t d">',
         '<title id="t">fp8 speedup over bf16 for one MoE expert, forward and backward</title>',
         '<desc id="d">Small multiples: one panel per expert shape, one group per run; x is tokens per expert on a '
         'log scale, y is bf16 time divided by fp8 time on a log scale; above 1 means fp8 is faster.</desc>',
         f'<rect width="{width}" height="{height}" fill="{th["surface"]}"/>',
         f'<text x="{left}" y="28" font-size="16" font-weight="600" fill="{th["ink"]}">fp8 speedup over bf16, one '
         f'expert (gate + up + down), forward + backward</text>',
         f'<text x="{left}" y="48" font-size="12" fill="{th["ink2"]}">bf16 time / fp8 time from GPU time (no launch gaps), '
         f'every cast included; above the 1x line fp8 is faster. x: tokens routed to the expert.</text>']
    # legend
    lx = left
    for i, (arm, name) in enumerate(SERIES):
        o.append(f'<line x1="{lx}" y1="68" x2="{lx + 18}" y2="68" stroke="{th["series"][i]}" stroke-width="2" '
                 f'stroke-linecap="round"/><circle cx="{lx + 9}" cy="68" r="4" fill="{th["series"][i]}" '
                 f'stroke="{th["surface"]}" stroke-width="2"/>')
        o.append(f'<text x="{lx + 24}" y="72" font-size="12" fill="{th["ink2"]}">{name}</text>')
        lx += 34 + 7 * len(name)
    for gi, g in enumerate(gpus):
        py0 = top + gi * (nrows * (ph + gap_y) + group_gap)
        kern = block_kernel.get(g)
        o.append(f'<text x="{left}" y="{py0 - 12}" font-size="13" font-weight="600" fill="{th["ink"]}">{g}'
                 f'{f" (block: {kern})" if kern else ""}</text>')
        for si, s in enumerate(shapes):
            c, r = si % per_row, si // per_row
            px = left + c * (pw + gap_x)
            py = py0 + r * (ph + gap_y)
            d, h = REFERENCE_SHAPES[s]
            o.append(f'<text x="{px}" y="{py + ph + 34}" font-size="11" fill="{th["ink2"]}">{s}</text>')
            o.append(f'<text x="{px}" y="{py + ph + 48}" font-size="10" fill="{th["muted"]}">d {d}, expert {h}</text>')
            # grid: y ticks at powers of two, x ticks at 128, 1k, 16k
            v = lo
            while v <= hi + 1e-9:
                y = Y(py, v)
                stroke = th["axis"] if abs(v - 1.0) < 1e-9 else th["grid"]
                o.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px + pw}" y2="{y:.1f}" stroke="{stroke}" '
                         f'stroke-width="1"/>')
                if c == 0:
                    lab = f"{v:g}x"
                    o.append(f'<text x="{px - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" '
                             f'fill="{th["muted"]}" style="font-variant-numeric: tabular-nums">{lab}</text>')
                v *= 2
            for m, lab in ((128, "128"), (1024, "1k"), (16384, "16k")):
                x = X(px, m)
                o.append(f'<text x="{x:.1f}" y="{py + ph + 16}" font-size="10" text-anchor="middle" '
                         f'fill="{th["muted"]}">{lab}</text>')
            ends = []
            for i, (arm, name) in enumerate(SERIES):
                pts = sorted(data[g].get(s, {}).get(arm, []))
                if not pts:
                    continue
                col = th["series"][i]
                path = " ".join(f"{'M' if k == 0 else 'L'}{X(px, m):.1f},{Y(py, sp):.1f}" for k, (m, sp) in
                                enumerate(pts))
                o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" '
                         f'stroke-linecap="round"/>')
                for m, sp in pts:  # hover values on every point
                    o.append(f'<circle cx="{X(px, m):.1f}" cy="{Y(py, sp):.1f}" r="9" fill="transparent">'
                             f'<title>{name}, M {m}: {sp:.2f}x</title></circle>')
                m, sp = pts[-1]
                o.append(f'<circle cx="{X(px, m):.1f}" cy="{Y(py, sp):.1f}" r="4" fill="{col}" '
                         f'stroke="{th["surface"]}" stroke-width="2"><title>{name}, M {m}: {sp:.2f}x</title></circle>')
                ends.append([Y(py, sp) + 4, X(px, m) + 8, f"{name.split(' ')[0]} {sp:.2f}x"])
            if c == per_row - 1 or si == len(shapes) - 1:  # direct labels at the line ends of each row's last panel
                ends.sort()
                for k in range(1, len(ends)):
                    ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
                for y, x, text in ends:
                    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="11" fill="{th["ink2"]}">{text}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--out", default="fp8_speedup")
    p.add_argument("--skip", nargs="*", default=[], help="file.jsonl:shape pairs to leave out")
    p.add_argument("--label", nargs="*", default=[], help="file.jsonl:label pairs naming that file's row")
    a = p.parse_args(argv)
    data, kern = expert_speedups(load(a.jsonl, a.skip, a.label))
    if not data:
        raise SystemExit("no linear-level rows with GPU times")
    for theme in THEMES:
        Path(f"{a.out}-{theme}.svg").write_text(svg(data, kern, theme))
    print(f"wrote {a.out}-light.svg and {a.out}-dark.svg")


if __name__ == "__main__":
    main()
