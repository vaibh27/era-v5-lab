#!/usr/bin/env python3
"""Build the peer table (Markdown) from the record files, the published scores and Team 9's earlier rows.

    python build_table.py --runs results/ --out results/peer_table_v1.md

Inputs: every eval-mini v1 file in --runs (run_peer.py outputs and the lab checkpoint's run_lab_ckpt.py output, each
next to its .items.jsonl when there is one), published_scores.json, and ../results/eval_mini_v1.json (earlier
public-model rows on the same items). Every number in the output is read from those files; nothing is typed in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent

# eval_lab_v1 Tier A (freeze set) and Tier B (diagnostics), in the order of eval_lab_v1.yaml
TIER_A = ["mmlu", "milu_Hindi", "milu_Telugu", "milu_Tamil", "milu_Bengali"]
TIER_B = ["arc_challenge", "hellaswag", "leaderboard_mmlu_pro", "belebele_hin_Deva", "belebele_tel_Telu",
          "belebele_tam_Taml"]
SHORT = {"mmlu": "MMLU", "milu_Hindi": "MILU hi", "milu_Telugu": "MILU te", "milu_Tamil": "MILU ta",
         "milu_Bengali": "MILU bn", "arc_challenge": "ARC-C", "hellaswag": "HellaSwag",
         "leaderboard_mmlu_pro": "MMLU-Pro", "belebele_hin_Deva": "Belebele hi", "belebele_tel_Telu": "Belebele te",
         "belebele_tam_Taml": "Belebele ta", "arc_average": "ARC (Easy + Challenge)", "piqa": "PIQA",
         "arc_easy": "ARC-Easy"}
LAB_PROFILES = {"mini", "code_indic"}
# TSAI on #909 (HellaSwag, wikiHow DMCA): "Internal scoring is allowed. TSAI decides what appears in public tables."
# So the public table holds its numbers back; --internal shows them (for the Team 9 lead and the design 1 owners).
HELD = {"hellaswag": "held (#909)"}
BOOT_N, BOOT_SEED = 2000, 0


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text())["records"]


def is_lab_item_set(r: dict) -> bool:
    return r["profile"] in LAB_PROFILES and not any(n.startswith("TEST RUN") for n in r.get("notes", []))


def row_name(r: dict) -> str:
    if r["checkpoint"]:
        c = r["checkpoint"]
        return f"ours: {c['run']} step {c['step']:,}"
    return r["model"].split("/")[-1]


def hardware_type(hw) -> str:
    """The hardware type for the tables, not the model name (lab rule: hardware type only). The record files keep the
    device string as run_peer.py wrote it, e.g. "<name>, 15360 MiB + <name>, 15360 MiB" becomes "2 x 16 GB GPU"."""
    if not hw:
        return "–"
    parts = [p.strip() for p in str(hw).split(" + ")]

    def one(p: str) -> str:
        uni = re.search(r"(\d+) GB unified memory", p)
        if uni:
            return f"{uni.group(1)} GB Apple-silicon laptop"
        mib = re.search(r"(\d+) MiB", p)
        size = f"{-(-int(mib.group(1)) // 2048) * 2} GB " if mib else ""  # reported MiB up to the even GB size
        if "Laptop GPU" in p:
            return f"{size}laptop GPU" if size else "Laptop GPU"
        return f"{size}GPU" if size or "NVIDIA" in p or "cuda" in p.lower() else p

    kinds = [one(p) for p in parts]
    return f"{len(kinds)} x {kinds[0]}" if len(kinds) > 1 and len(set(kinds)) == 1 else " + ".join(kinds)


def cell(r: dict | None, held: dict = {}, task: str | None = None) -> str:
    """A score, or the held label for a held task: also when its records were left out of the committed files."""
    t = task or (r["task"] if r is not None else None)
    if t in held:
        return held[t]
    return "–" if r is None else f"{r['value']:.1f}"


def item_values(items: Path, task: str, metric: str) -> list[float]:
    if not items.exists():
        return []
    return [x[metric] for x in map(json.loads, open(items)) if x["task"] == task and metric in x]


def boot(groups: list[list[float]], n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float] | None:
    """95% percentile bootstrap interval (points) of the item-weighted mean over the groups, each resampled on its own
    (one group per task, so a pooled score keeps each task's item count)."""
    import random

    groups = [g for g in groups if g]
    if not groups:
        return None
    rng, total = random.Random(seed), sum(len(g) for g in groups)
    means = sorted(100 * sum(sum(rng.choice(g) for _ in g) for g in groups) / total for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def pooled(rows: dict, tasks: list[str]) -> tuple[float, float, int] | None:
    """Item-weighted mean over the tasks, with its binomial standard error (as the guard pools the freeze set)."""
    got = [rows.get(t) for t in tasks]
    if any(g is None for g in got):
        return None
    n = sum(g["n_items"] for g in got)
    p = sum(g["value"] * g["n_items"] for g in got) / n
    return p, 100 * math.sqrt((p / 100) * (1 - p / 100) / n), n


def paired(items_a: Path, items_b: Path, task: str, metric: str) -> dict | None:
    """Same items scored two ways: difference b - a, agreement, and the discordant counts."""
    def read(p):
        out = {}
        for line in open(p):
            x = json.loads(line)
            if x["task"] == task and metric in x:
                out[x["doc_id"]] = x[metric]
        return out
    a, b = read(items_a), read(items_b)
    common = sorted(set(a) & set(b))
    if not common:
        return None
    n = len(common)
    worse = sum(a[k] > b[k] for k in common)          # right in a, wrong in b
    better = sum(b[k] > a[k] for k in common)
    return {"n": n, "diff": 100 * (better - worse) / n, "agree": 100 * (n - worse - better) / n, "a_only": worse,
            "b_only": better}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="folder with the eval-mini v1 files of the peer runs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--published", type=Path, default=HERE / "published_scores.json")
    ap.add_argument("--earlier", type=Path, default=TEAM / "results" / "eval_mini_v1.json")
    ap.add_argument("--backend-check", nargs=2, metavar=("HF_FILE", "GGUF_FILE"),
                    help="two record files of one model, HF and GGUF backend, for the backend check")
    ap.add_argument("--canary-log", type=Path, action="append", default=[],
                    help="canary_scan.py log of a run (repeatable); its summary line goes into the runs table")
    ap.add_argument("--internal", action="store_true",
                    help="also show the numbers held from public tables (HellaSwag, #909); not for the repo")
    a = ap.parse_args(argv)
    held = {} if a.internal else HELD

    files = sorted(p for p in a.runs.glob("*.json") if not p.name.endswith(".state.json"))
    records = [(p, r) for p in files for r in load(p)]
    published = json.loads(a.published.read_text())
    lines = ["# Peer table v1: our checkpoint and open models of similar active size, on Team 9's reported tasks", "",
             f"Built by `peer_table/build_table.py` from {len(files)} record file(s) in `{a.runs}`, "
             f"`published_scores.json` and `{a.earlier.name}`. Scores in %, primary metric of each task "
             "(acc; ARC-C and HellaSwag acc_norm). Chance is 25% on every Tier A/B task.", ""]

    # ---- table 1: Tier A + B, same items, same scoring ------------------------------------------------------------
    rows = defaultdict(dict)       # (name, format, backend) -> task -> record
    source = {}                    # (name, format, backend) -> record file
    for p, r in records:
        if r["primary"] and is_lab_item_set(r):
            rows[(row_name(r), r["format"], r["backend"])][r["task"]] = r
            source[(row_name(r), r["format"], r["backend"])] = p
    lines += ["## 1. Tier A and Tier B of eval_lab_v1 (same items, prompts, shots, seeds and scoring)", "",
              "| Model | Format | " + " | ".join(SHORT[t] for t in TIER_A) + " | **Tier A pooled** | "
              + " | ".join(SHORT[t] for t in TIER_B) + " |",
              "|---|---|" + "---:|" * (len(TIER_A) + 1 + len(TIER_B))]
    for (name, fmt, backend), got in sorted(rows.items(), key=lambda kv: (not kv[0][0].startswith("ours"), kv[0])):
        pa = pooled(got, TIER_A)
        pa_s = "–" if pa is None else f"**{pa[0]:.1f}** ±{pa[1]:.1f}"
        lines.append(f"| {name} | {fmt} | " + " | ".join(cell(got.get(t), held, t) for t in TIER_A) + f" | {pa_s} | "
                     + " | ".join(cell(got.get(t), held, t) for t in TIER_B) + " |")
    run_models = {r["model"] for _, r in records}
    for model, entry in published["models"].items():   # run_as: the repo scored for this model (Sarvam's own GGUF)
        if not run_models & {model, *entry.get("run_as", [])}:
            lines.append(f"| {entry.get('label', model.split('/')[-1])} | published only, not run here (section 3) | "
                         + " | ".join("–" for _ in TIER_A + TIER_B) + " | – |")
    n_items = {t: next((g[t]["n_items"] for g in rows.values() if t in g), None) for t in TIER_A + TIER_B}
    lines += ["", "Items per task: " + ", ".join(f"{SHORT[t]} {n_items[t]}" for t in TIER_A + TIER_B if n_items[t])
              + ". Standard error at 50% accuracy: 5.0 points on 100 items, 1.6 on the 970 pooled Tier A items. "
              "Tier B tasks are diagnostics, not cleared for contamination (eval_lab_v1.yaml).", ""]
    backends = sorted({(fmt, backend) for (_, fmt, backend) in rows})
    lines += ["Backends: " + "; ".join(f"{fmt} = {backend}" for fmt, backend in backends) + ".", ""]
    if held:
        lines += ["HellaSwag: TSAI on #909 (wikiHow DMCA): internal scoring is allowed and TSAI decides what appears in "
                  "public tables, so its numbers are held here and sent to the Team 9 lead only.", ""]

    # ---- table 1b: bootstrap intervals from the per-item rows -------------------------------------------------------
    lines += [f"### 1b. 95% bootstrap intervals ({BOOT_N:,} resamples of the items, seed {BOOT_SEED}; per-item rows "
              "from `<record file>.items.jsonl`)", "",
              "| Model | Format | " + " | ".join(SHORT[t] for t in TIER_A) + " | **Tier A pooled** | "
              + " | ".join(SHORT[t] for t in TIER_B) + " |",
              "|---|---|" + "---|" * (len(TIER_A) + 1 + len(TIER_B))]
    for key, got in sorted(rows.items(), key=lambda kv: (not kv[0][0].startswith("ours"), kv[0])):
        items = source[key].with_name(source[key].name + ".items.jsonl")
        vals = {t: item_values(items, t, got[t]["metric"]) for t in TIER_A + TIER_B if t in got}

        def ci(tasks):
            if any(t in held for t in tasks):
                return next(held[t] for t in tasks if t in held)
            b = boot([vals.get(t, []) for t in tasks]) if all(vals.get(t) for t in tasks) else None
            return "–" if b is None else f"{b[0]:.1f}–{b[1]:.1f}"
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(ci([t]) for t in TIER_A) + f" | {ci(TIER_A)} | "
                     + " | ".join(ci([t]) for t in TIER_B) + " |")

    # ---- runs: hardware, time, truncation, canary scan ---------------------------------------------------------------
    lines += ["", "### 1c. Runs", "", "| Record file | Model | Revision | Format | Backend | Hardware | Load (s) | "
              "Scoring time per task call (s) | Requests truncated |", "|---|---|---|---|---|---|---:|---|---|"]
    def calls(secs, item_sets):
        """lm_eval_lab scores a spec group (item_set "spec:...") in one call, so its tasks share one time: shown once,
        names joined by '+', the longest of their times. Held tasks are left out."""
        groups = {}
        for k, v in secs.items():
            if k in held:
                continue
            key = item_sets[k] if str(item_sets.get(k, "")).startswith("spec:") else k
            g = groups.setdefault(key, [0.0, []])
            g[0] = max(g[0], float(v)); g[1].append(SHORT.get(k, k))
        return ", ".join(f"{'+'.join(sorted(names))} {round(v, 1)}" for v, names in groups.values())

    for p in files:
        doc = json.loads(p.read_text())
        info = next((json.loads(n[len("run_info: "):]) for n in doc.get("notes", []) if n.startswith("run_info: ")), {})
        r0 = doc["records"][0] if doc["records"] else {}
        secs = info.get("seconds") or {}
        trunc = info.get("truncated")
        lines.append(f"| `{p.name}` | {r0.get('model', '–')} | `{str(r0.get('model_revision', ''))[:12]}` | "
                     f"{r0.get('format', '–')} | {r0.get('backend', '–')} | {hardware_type(r0.get('hardware'))} | "
                     f"{info.get('load_s', '–')} | " + calls(secs, {r["task"]: r["item_set"] for r in doc["records"]})
                     + " | " + ("–" if trunc is None else str(sum(trunc.values()))) + " |")
    for log in a.canary_log:
        summary = [ln.strip() for ln in log.read_text().splitlines() if "with_canary" in ln]
        lines.append(f"\nCanary scan (`canary_scan.py --lab-only`, `{log.name}`): "
                     + (summary[-1] if summary else "no summary line found"))

    # ---- table 2: published numbers in the same setting ------------------------------------------------------------
    lines += ["", "## 2. Published numbers in the setting we ran (full split, the publisher's shots)", "",
              "| Model | Benchmark | Published | Setting (as stated) | Ours | Format | Diff | Within 2 points? |",
              "|---|---|---:|---|---:|---|---:|---|"]
    others = []
    for model, entry in published["models"].items():
        for s in entry["scores"]:
            m = None if s.get("held") else s.get("match")
            ours = [r for _, r in records if r["model"] in {model, *entry.get("run_as", [])} and m and r["task"] == m["task"]
                    and r["num_fewshot"] == m["num_fewshot"] and r["item_set"] == m["item_set"]
                    and r["metric"] == m["metric"] and r["task"] not in held]
            if not ours:
                others.append((model, s))
                continue
            for r in ours:
                d = r["value"] - s["value"]
                lines.append(f"| {model.split('/')[-1]} | {s['benchmark']} | {s['value']:.2f} | {s['setting']} | "
                             f"{r['value']:.2f} ±{r['stderr']} (n={r['n_items']:,}) | {r['format']} | {d:+.2f} | "
                             f"{'yes' if abs(d) <= 2 else 'no'} |")
    lines += ["", "## 3. Published numbers with no run here in the same setting (not compared)", "",
              "| Model | Benchmark | Published | Setting (as stated) | Source |", "|---|---|---:|---|---|"]
    for model, s in others:
        src = published["sources"][published["models"][model]["source"]]
        value = f"held ({s['held']})" if s.get("held") else s["value"]
        lines.append(f"| {published['models'][model].get('label', model.split('/')[-1])} | {s['benchmark']} | {value} | {s['setting']} | "
                     f"[{src['title'].split(',')[0]}]({src['url']}) |")

    # ---- table 4: backend check -----------------------------------------------------------------------------------
    if a.backend_check:
        hf_file, gg_file = (Path(x) for x in a.backend_check)
        hf_recs = {r["task"]: r for r in load(hf_file) if r["primary"]}
        gg_recs = {r["task"]: r for r in load(gg_file) if r["primary"]}
        lines += ["", f"## 4. Backend check: one model, two backends ({hf_file.name} vs {gg_file.name})", "",
                  "| Task | HF | GGUF | Diff | Items agreeing | Right only in HF | Right only in GGUF |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for t in TIER_A + TIER_B:
            if t in held:
                lines.append(f"| {SHORT[t]} | {held[t]} | | | | | |")
            elif t in hf_recs and t in gg_recs:
                pr = paired(hf_file.with_name(hf_file.name + ".items.jsonl"),
                            gg_file.with_name(gg_file.name + ".items.jsonl"), t, hf_recs[t]["metric"])
                agree = "–" if pr is None else f"{pr['agree']:.1f}% of {pr['n']}"
                lines.append(f"| {SHORT[t]} | {hf_recs[t]['value']:.2f} | {gg_recs[t]['value']:.2f} | "
                             f"{gg_recs[t]['value'] - hf_recs[t]['value']:+.2f} | {agree} | "
                             f"{'–' if pr is None else pr['a_only']} | {'–' if pr is None else pr['b_only']} |")

    # ---- table 5: Team 9's earlier rows on the same items -----------------------------------------------------------
    earlier = defaultdict(dict)
    for r in load(a.earlier):
        if r["primary"] and r["profile"] in LAB_PROFILES and r["task"] in TIER_A + TIER_B:
            if (r["profile"] == "mini" and r["item_set"] in ("limit:10", "limit:500", "limit:400")) or \
                    r["profile"] == "code_indic" and r["item_set"].startswith("spec:"):
                earlier[(r["model"].split("/")[-1], r["dtype"], hardware_type(r["hardware"]))][r["task"]] = r
    lines += ["", f"## 5. Earlier Team 9 rows on the same items (`results/{a.earlier.name}`, not rerun)", "",
              "| Model | dtype | Device | " + " | ".join(SHORT[t] for t in TIER_A + TIER_B) + " |",
              "|---|---|---|" + "---:|" * len(TIER_A + TIER_B)]
    for (name, dtype, device), got in sorted(earlier.items()):
        lines.append(f"| {name} | {dtype} | {device} | " + " | ".join(cell(got.get(t), held, t) for t in TIER_A + TIER_B)
                     + " |")

    lines += ["", "## Inputs", ""] + [f"- `{p.name}`: sha256 `{hashlib.sha256(p.read_bytes()).hexdigest()[:16]}`"
                                       for p in files + [a.published, a.earlier]]
    a.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(rows)} rows in table 1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
