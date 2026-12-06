"""D6 check runs (W1 x 3 seeds, B0 seed 1236, Sswap x 2 seeds): the analysis frozen in teams/01-data-a/mix/d6_check_plan_v1.md.

    python d6_v1_check.py --runs-dir <d6-runs> --weights-dir <weights> --out <analysis/check>

Implements the plan exactly and nothing else:
* objective: the equal-weight mean of five lanes (english, code, math, science from H1; code-adjacent from H2; weights/caps_noindic.yaml),
  every delta paired by seed: arm minus B0 at the same seed;
* the W1 outcome table (refuted, confirmed, larger gain, smaller gain, inconclusive; the first row that applies), the fixed prediction
  -0.0208 [-0.0270, -0.0147], its LOO-widened interval [-0.033, -0.009], and the comparison of the code-adjacent delta with Aup's -0.0419;
* every lane and seed: each seed's delta (document-bootstrap 95% interval, 5,000 resamples), the 3-seed mean (10,000 resamples), the predicted
  change with its interval; H1 english, code, math, science, Indic pooled and indic_mean, each Indic language, H1 pooled; H2 per lane and pooled;
* the regression rule of section 2 of d6_mix_v1.md (mean delta > 0, |delta| above the larger 3-seed range of W1 and B0, interval excludes 0),
  the expected regressions (english, science) against their LOO-widened intervals, and the flag for any other regressing lane;
* Indic: the same rule plus the paired delta, its SE and t (abs(t) >= 3 is flagged);
* Sswap: H1 sci and H2 science in both seeds, and the code side check (H1 code, predicted +0.049);
* the B0 3-seed ranges.

The bootstrap, the per-document files, the RNG seeds and the pooled-bits-over-bytes values are those of proxy/analyze.py (imported read-only; it is
unchanged since 7c14e38b). New here: the outcome logic, the objective's bootstrap (same draws), the reports. Writes check_report.md, check.json, check.log.
`--standin` runs the same code paths on existing arms (for example Aup as W1) and labels every output as a dry test, not a result.
"""
import sys
sys.dont_write_bytecode = True
import argparse, datetime, hashlib, json, platform, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


def _scrub(text):
    """The outputs are committed: write the home folder as ~ so no local user name is in them."""
    return text.replace(str(Path.home()), "~")
MIX_DIR = HERE.parents[2]                      # teams/01-data-a/mix
DEFAULT_PROXY = MIX_DIR / "proxy"
DEFAULT_WEIGHTS = MIX_DIR / "weights"
DEFAULT_OUT = HERE.parent / "analysis" / "check"
DEFAULT_RUNS = Path.home() / "Workspace" / "era-v5-data" / "d6-runs"
ANALYZE_REF_COMMIT = "7c14e38b"

# ------------------------------------------------------------------------------------------------ frozen constants (the plan)
SETUP_LINE = ("*Setup: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run "
              "(6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule "
              "(5% warmup, 10% decay), gradient clip 1.0.*")
PRED_OBJ = (-0.0208, -0.0270, -0.0147)          # point, 95% interval (fit, parameter uncertainty only), d6_mix_v1.md section 6
OBJ_LOO_RMS = 0.0059
WIDE_OBJ = (-0.033, -0.009)                     # the plan's widened interval (rounded as written there)
AUP_CADJ = -0.0419                              # Aup's observed H2 code-adjacent delta (2-seed mean), d6_mix_v1.md section 4
# predicted lane change of W1 vs B0 (point, lo, hi) and the lane's LOO RMS: d6_mix_v1.md section 6; key = (level, kind, name)
PRED_LANES = {
    ("h1", "lane", "english"): (0.0360, 0.0309, 0.0408, 0.0043),
    ("h1", "lane", "code"): (-0.0611, -0.0746, -0.0474, 0.0129),
    ("h2", "lane", "code-adjacent"): (-0.0733, -0.0838, -0.0628, 0.0153),
    ("h1", "lane", "math"): (-0.0401, -0.0596, -0.0212, 0.0083),
    ("h1", "lane", "science"): (0.0345, 0.0282, 0.0407, 0.0058),
    ("h1", "lane", "indic_mean"): (0.0012, -0.0320, 0.0340, 0.0079),   # "indic (not in objective)" is the fit target h1 indic_mean
}
# the plan's widened intervals of the two expected regressions (predicted interval +/- the lane's LOO RMS)
WIDE_EXPECTED = {("h1", "lane", "english"): (0.0266, 0.0451), ("h1", "lane", "science"): (0.0224, 0.0465)}
SSWAP_PRED = {"h1_sci": -0.005, "h2_science": -0.008, "h1_code": 0.049}
T_FLAG = 3.0
OBJ_LANES = [("english", "h1", "slice", ["en"]), ("code", "h1", "slice", ["code"]), ("math", "h1", "slice", ["math"]),
             ("science", "h1", "slice", ["sci"]), ("code-adjacent", "h2", "lane", None)]  # None: the packs of the lane
LEGACY_ARMS = ["Cup", "Mup", "Sup", "Aup", "Eup", "Cdn", "E30C42"]
OBJ_KEY = ("h1", "objective", "objective")


# ------------------------------------------------------------------------------------------------------ decision logic (pure)
def decide_w1(obj_deltas, cadj_mean, n_seeds_expected=3):
    """The W1 outcome table, first row that applies. obj_deltas: the seed-paired objective deltas (arm - B0). cadj_mean: the mean H2
    code-adjacent delta. Returns (outcome, {row: bool of its own condition}, reason). Boundaries: the confirmed interval is closed
    [-0.033, -0.009]; 'larger' is strictly below -0.033; 'smaller' is strictly above -0.009; refuted when mean >= 0 or the
    code-adjacent mean is >= Aup's -0.0419 (no better)."""
    d = [float(x) for x in obj_deltas]
    if len(d) != n_seeds_expected:
        raise ValueError(f"W1 needs {n_seeds_expected} seed-paired deltas, got {len(d)}")
    mean = float(np.mean(d))
    all_neg = all(x < 0 for x in d)
    lo, hi = WIDE_OBJ
    cond = {
        "refuted": bool(mean >= 0 or cadj_mean >= AUP_CADJ),
        "confirmed": bool(all_neg and lo <= mean <= hi),
        "larger gain than predicted": bool(all_neg and mean < lo),
        "smaller gain than predicted": bool(all_neg and hi < mean < 0),
        "inconclusive": True,
    }
    why = {"refuted": f"mean {mean:+.4f} >= 0" if mean >= 0 else f"code-adjacent mean {cadj_mean:+.4f} is not better than Aup's {AUP_CADJ:+.4f}"}
    for name, ok in cond.items():
        if ok:
            return name, cond, why.get(name, "")
    raise AssertionError("unreachable")


def decide_sswap(h1_sci, h2_sci):
    """Sswap outcome from the H1 sci and H2 science deltas of every seed: all below 0 -> help; all at or above 0 -> little; else inconclusive."""
    v = [float(x) for x in list(h1_sci) + list(h2_sci)]
    if all(x < 0 for x in v):
        return "science tokens help"
    if all(x >= 0 for x in v):
        return "science tokens worth little at this scale"
    return "inconclusive"


def within(x, lo, hi):
    return bool(lo <= x <= hi)


def regresses(delta, counts):
    """Plan: mean delta above 0 and it passes the decision rule of section 2 (|delta| > larger range AND interval excludes 0)."""
    return bool(delta > 0 and counts)


def indic_t(delta, se):
    return float(delta / se) if se and se > 0 else float("nan")


def lane_class(level, kind, name):
    if (level, kind, name) in WIDE_EXPECTED:
        return "expected"
    if (level == "h1" and (kind == "slice" and name in INDIC_SLICES or (kind, name) in (("lane", "indic"), ("lane", "indic_mean")))) or \
            (level == "h2" and (kind, name) == ("lane", "indic")):
        return "indic"
    return "other"


INDIC_SLICES = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")


# ------------------------------------------------------------------------------------------------------------ small helpers
def fmt(x, dp=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{dp}f}"


def fmt_ci(d, lo, hi, mark=""):
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]{mark}"


def mark_of(r):
    return "*" if r["counts"] else ("†" if r["ci_excludes_0"] else "")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)


def table(caption, header, rows, seeds_note=None):
    """Caption, TSAI's setup line, then the table (the layout of d6_mix_v1.md)."""
    out = [f"**{caption}**", "", SETUP_LINE]
    if seeds_note:
        out += ["", seeds_note]
    out += ["", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------------------------- core values
def run_values(AN, run):
    """{(level, kind, name): bpb} for one run: the same pooled bits over bytes as analyze.compare_level (indic_mean: mean of the 11 slices)."""
    out = {}
    for level, df, col in (("h1", run.h1, "slice"), ("h2", run.h2, "pack")):
        if df is None:
            continue
        for kind, name, names, agg in AN.groups_for(level, df):
            out[(level, kind, name)] = AN.group_value(df, col, names, "pooled" if agg == "pooled" else "mean")
    return out


def objective_of(vals):
    return float(np.mean([vals[(lv, "slice", names[0])] if lv == "h1" else vals[(lv, "lane", lane)] for lane, lv, kind, names in OBJ_LANES]))


def lane_objective_vals(vals):
    return {lane: (vals[("h1", "slice", names[0])] if lv == "h1" else vals[("h2", "lane", lane)]) for lane, lv, kind, names in OBJ_LANES}


def relabel(run, arm):
    return type(run)(arm, run.seed, run.lanes, run.h1, run.h2, run.path, in_fit=False)


def objective_boot(AN, runs_by, arm, base, seeds, n_boot, seed):
    """Bootstrap of the objective delta (arm - base, paired over `seeds`, per-document bits averaged over them): the same strata, the same RNG
    draws (per stratum name) and the same pooled-bits-over-bytes as analyze.compare_level, so each lane's interval equals the lane row's."""
    first = runs_by[(base, seeds[0])]
    strata, names_of = {}, {}
    for lane, level, kind, names in OBJ_LANES:
        df1 = getattr(first, level)
        col = "slice" if level == "h1" else "pack"
        if names is None:
            names = sorted(set(df1[df1["lane"] == lane]["pack"]))
        names_of[lane] = (level, names)
        for s in names:
            sel = (df1[col] == s).to_numpy()
            ab = np.mean([getattr(runs_by[(arm, k)], level)["bits"].to_numpy() for k in seeds], axis=0)[sel]
            bb = np.mean([getattr(runs_by[(base, k)], level)["bits"].to_numpy() for k in seeds], axis=0)[sel]
            strata[s] = (df1["bytes"].to_numpy()[sel].astype(float), {"arm": ab, "base": bb})
    sums = AN.bootstrap_sums(strata, n_boot, seed)
    lanes = {}
    for lane, (level, names) in names_of.items():
        lanes[lane] = AN.boot_group(sums, names, "arm", "pooled") - AN.boot_group(sums, names, "base", "pooled")
    obj = np.mean([lanes[l] for l in lanes], axis=0)
    ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    return {"obj": ci(obj), "lanes": {l: ci(v) for l, v in lanes.items()}}


# ------------------------------------------------------------------------------------------------------------------ run checks
def run_checks(runs_by, keys, weights_dir, log):
    """Manifest / eval consistency of the runs used. Returns (rows, n_fail)."""
    ref_key = next((k for k in keys if k[0] == "B0"), keys[0])
    ref = json.loads((Path(runs_by[ref_key].path) / "run_manifest.json").read_text())
    ref_h1 = json.loads((Path(runs_by[ref_key].path) / "eval" / "h1_summary.json").read_text())
    same_fields = ["steps", "step_tokens", "total_tokens", "code_files_sha256", "train_shard_manifests_sha256", "train_shard_set_sha256",
                   "tokenizer_sha256", "vocab_size", "model", "params", "optimizer", "optim_config", "grad_clip", "torch", "device_name", "exclude_packs"]
    rows, n_fail = [], 0
    for k in keys:
        p = Path(runs_by[k].path)
        m = json.loads((p / "run_manifest.json").read_text())
        h1 = json.loads((p / "eval" / "h1_summary.json").read_text())
        h2 = json.loads((p / "eval" / "h2_summary.json").read_text())
        res = {}
        for f in same_fields:
            res[f] = (m.get(f) == ref.get(f))
        res["arm/seed = folder"] = (m["arm"] == k[0] and int(m["seed"]) == k[1] and p.name == f"s{k[1]}" and p.parent.name == k[0])
        wf = Path(weights_dir) / f"{k[0]}.yaml"
        if wf.exists():
            res["lane_weights = weights/<arm>.yaml"] = all(abs(float(m["lane_weights"][l]) - float(v)) < 1e-9 for l, v in yaml.safe_load(wf.read_text())["lanes"].items())
            res["weights_sha256 = sha256(weights/<arm>.yaml)"] = (m.get("weights_sha256") == sha256_file(wf))
        else:
            res["lane_weights = weights/<arm>.yaml"] = None
        res["h1 eval: seed, weights_name"] = (int(h1["seed"]) == k[1] and h1["weights_name"] == k[0] and int(h2["seed"]) == k[1] and h2["weights_name"] == k[0])
        res["h1 eval: file sha, tokens, bytes (549,042 / 3,775,551)"] = (h1["eval_file_sha256"] == ref_h1["eval_file_sha256"] and h1["pooled"]["tokens"] == 549042 and h1["pooled"]["bytes"] == 3775551)
        res["eval tokenizer = training tokenizer"] = (h1["tokenizer_sha256"] == m["tokenizer_sha256"] == h2["tokenizer_sha256"])
        res["total_tokens = 99,991,552"] = (m["total_tokens"] == 99991552 and m["steps"] == 6103)
        failed = [c for c, ok in res.items() if ok is False]
        n_fail += len(failed)
        rows.append({"run": f"{k[0]} s{k[1]}", "checks": res, "failed": failed})
        if failed:
            log(f"CHECK FAILED {k[0]} s{k[1]}: {failed}")
    return rows, n_fail


def provenance(runs_by, keys):
    out = {}
    for k in keys:
        p = Path(runs_by[k].path)
        files = {"run_manifest.json": p / "run_manifest.json", "eval/h1_summary.json": p / "eval" / "h1_summary.json",
                 "eval/h2_summary.json": p / "eval" / "h2_summary.json", "eval/h1_docs.csv": p / "eval" / "h1_docs.csv",
                 "eval/h2_docs.csv.gz": p / "eval" / "h2_docs.csv.gz"}
        out[f"{k[0]}/s{k[1]}"] = {n: sha256_file(f) for n, f in files.items() if f.exists()}
    return out


def analysis_code_status(proxy_dir):
    """sha256 of the analysis code in use, and its git difference against 7c14e38b (the plan: any change is listed)."""
    info = {"analyze.py_sha256": sha256_file(Path(proxy_dir) / "analyze.py"), "reference_commit": ANALYZE_REF_COMMIT, "diff_vs_reference": None}
    try:
        top = subprocess.run(["git", "-C", str(proxy_dir), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
        rel = str((Path(proxy_dir) / "analyze.py").resolve().relative_to(Path(top).resolve()))
        d = subprocess.run(["git", "-C", top, "diff", "--stat", ANALYZE_REF_COMMIT, "--", rel], capture_output=True, text=True)
        wt = subprocess.run(["git", "-C", top, "status", "--short", "--", rel], capture_output=True, text=True)
        info["diff_vs_reference"] = (d.stdout.strip() or "none") if d.returncode == 0 else f"git diff failed: {d.stderr.strip()[:200]}"
        info["worktree_status"] = wt.stdout.strip() or "clean"
        info["head"] = subprocess.run(["git", "-C", top, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        info["diff_vs_reference"] = f"unavailable ({type(e).__name__})"
    return info


# -------------------------------------------------------------------------------------------------------------------- analysis
def row_keys_for_report():
    """(level, kind, name, label) of every reported row, in table order."""
    h1 = [("h1", "lane", "english", "english (en)"), ("h1", "lane", "code", "code"), ("h1", "lane", "math", "math"),
          ("h1", "lane", "science", "science (sci)"), ("h1", "lane", "indic", "indic (pooled)"),
          ("h1", "lane", "indic_mean", "indic_mean (11 slices)")]
    h1 += [("h1", "slice", s, f"indic: {s}") for s in INDIC_SLICES]
    h1 += [("h1", "pooled", "pooled", "H1 pooled (15 slices)")]
    h2 = [("h2", "lane", l, f"H2 {l}") for l in ("english", "code", "code-adjacent", "math", "science", "indic")]
    h2 += [("h2", "pooled", "pooled", "H2 pooled (all packs)")]
    return h1 + h2


def compare_both(AN, runs, base, n_boot, seed, log, tag):
    t0 = time.time()
    rows = AN.compare_level(runs, "h1", base, n_boot, seed, "slice") + AN.compare_level(runs, "h2", base, n_boot, seed, "pack")
    log(f"  compare_level {tag}: {len(rows)} rows, {n_boot} resamples, {time.time() - t0:.0f} s")
    return rows


def paired_noise(V, arms, seeds2, targets):
    """Pooled variance of one seed's paired delta over `arms` (the 7 non-baseline arms of the 16 runs, seeds 1234 and 1235): the
    estimator of paired_noise_by_target.csv, s2d = mean over arms of (d1 - d2)^2 / 2. SE of a mean over n seeds = sqrt(s2d / n)."""
    out = {}
    for t in targets:
        d1 = np.array([V[(a, seeds2[0])][t] - V[("B0", seeds2[0])][t] for a in arms])
        d2 = np.array([V[(a, seeds2[1])][t] - V[("B0", seeds2[1])][t] for a in arms])
        out[t] = {"s2d": float(np.mean((d1 - d2) ** 2 / 2)), "n_arms": len(arms)}
    return out


def analyse(args, log):
    sys.path.insert(0, str(Path(args.proxy_dir).resolve()))
    import analyze as AN  # noqa: E402  (read-only import)
    t_start = time.time()
    log(f"d6_v1_check {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}  python {platform.python_version()} "
        f"numpy {np.__version__} pandas {pd.__version__}")
    log("args:", json.dumps({k: str(v) for k, v in vars(args).items()}))
    base, w1, ss = args.baseline, args.w1_arm, args.sswap_arm
    w1_seeds = [int(s) for s in args.w1_seeds.split(",")]
    ss_seeds = [int(s) for s in args.sswap_seeds.split(",")] if ss else []
    b0_seeds = [int(s) for s in args.b0_seeds.split(",")]
    n_w1 = len(w1_seeds)
    expect_n = 3
    if n_w1 != expect_n and not args.standin:
        raise SystemExit(f"the plan has {expect_n} W1 seeds; got {w1_seeds} (use --standin for a dry test)")

    runs = AN.load_runs(args.runs_dir, args.weights_dir)
    by = {(r.arm, r.seed): r for r in runs}
    need = [(base, s) for s in b0_seeds] + [(w1, s) for s in w1_seeds] + [(ss, s) for s in ss_seeds]
    missing = [f"{a}/s{s}" for a, s in need if (a, s) not in by]
    if missing:
        raise SystemExit(f"missing runs under {args.runs_dir}: {', '.join(missing)}")
    for a, s in need:
        if by[(a, s)].h2 is None:
            raise SystemExit(f"{a}/s{s}: no eval/h2_docs.csv.gz")
    sel = [by[k] for k in need]
    AN.check_same_docs(sel)  # H1 documents and bytes identical in every run (raises otherwise)
    log(f"runs used: {[f'{a}/s{s}' for a, s in need]}  ({len(runs)} run folders found)")

    # ---- run checks and provenance
    checks, n_fail = run_checks(by, need, args.weights_dir, log)
    log(f"run checks: {sum(len(c['checks']) for c in checks)} checks, {n_fail} failed")
    prov = provenance(by, need)

    # ---- per-run values
    V = {k: run_values(AN, by[k]) for k in need}
    legacy = [a for a in LEGACY_ARMS if all((a, s) in by for s in (1234, 1235))]
    for a in legacy:
        for s in (1234, 1235):
            if (a, s) not in V:
                V[(a, s)] = run_values(AN, by[(a, s)])
    for s in (1234, 1235):
        if (base, s) not in V:
            V[(base, s)] = run_values(AN, by[(base, s)])
    # cross-check against the summary files of the runs (pooled bits / bytes must agree to 1e-9)
    worst = 0.0
    for (a, s) in need:
        p = Path(by[(a, s)].path) / "eval"
        h1 = json.loads((p / "h1_summary.json").read_text()); h2 = json.loads((p / "h2_summary.json").read_text())
        for lane, key in (("english", "en"), ("code", "code"), ("math", "math"), ("science", "sci")):
            worst = max(worst, abs(V[(a, s)][("h1", "slice", key)] - h1["lanes"][lane]["bpb"]), abs(V[(a, s)][("h1", "lane", lane)] - h1["lanes"][lane]["bpb"]))
        worst = max(worst, abs(V[(a, s)][("h2", "lane", "code-adjacent")] - h2["lanes"]["code-adjacent"]["bpb"]),
                    abs(V[(a, s)][("h1", "pooled", "pooled")] - h1["pooled"]["bpb"]))
    log(f"max |per-document value - summary json value| over the objective lanes and H1 pooled: {worst:.2e}")
    if worst > 1e-9:
        log("WARNING: per-document values differ from the summary files")

    # ---- bootstrap comparisons (analyze.compare_level; the same per-stratum RNG draws as the 16-run analysis)
    base_runs = [by[(base, s)] for s in b0_seeds]
    def pack(arm_list):  # arm_list: [(arm, seeds, label)] -> runs with `label` as arm
        out = list(base_runs)
        for arm, seeds, label in arm_list:
            out += [relabel(by[(arm, s)], label) for s in seeds]
        return out
    log("bootstrap:")
    mean_arms = [(w1, w1_seeds, w1)] + ([(ss, ss_seeds, ss)] if ss else [])
    rows_mean = compare_both(AN, pack(mean_arms), base, args.boot_mean, args.rng_seed, log, "means")
    seed_arms = [(w1, [s], f"{w1}@{s}") for s in w1_seeds] + [(ss, [s], f"{ss}@{s}") for s in ss_seeds]
    rows_seed = compare_both(AN, pack(seed_arms), base, args.boot_seed, args.rng_seed, log, "per seed")
    R = {(r["level"], r["kind"], r["name"], r["arm"]): r for r in rows_mean + rows_seed}

    # ---- objective: per-seed deltas, bootstrap intervals
    obs_by_run = {}
    for k in need:
        lv = lane_objective_vals(V[k])
        obs_by_run[f"{k[0]}/s{k[1]}"] = {**lv, "objective": float(np.mean(list(lv.values())))}
    def obj_delta(arm, seeds):
        return [obj_of(V[(arm, s)]) - obj_of(V[(base, s)]) for s in seeds]
    def obj_of(vals):
        return objective_of(vals)
    runs_by_label = {(a, s): by[(a, s)] for (a, s) in need}
    obj = {}
    for arm, seeds in [(w1, w1_seeds)] + ([(ss, ss_seeds)] if ss else []):
        d_seed = obj_delta(arm, seeds)
        mean_ci = objective_boot(AN, runs_by_label, arm, base, seeds, args.boot_mean, args.rng_seed)
        seed_ci = {s: objective_boot(AN, runs_by_label, arm, base, [s], args.boot_seed, args.rng_seed) for s in seeds}
        lane_delta = {l: [lane_objective_vals(V[(arm, s)])[l] - lane_objective_vals(V[(base, s)])[l] for s in seeds] for l, *_ in OBJ_LANES}
        obj[arm] = {"seeds": seeds, "per_seed": d_seed, "mean": float(np.mean(d_seed)), "mean_ci": mean_ci["obj"],
                    "seed_ci": {s: seed_ci[s]["obj"] for s in seeds}, "lane_deltas_by_seed": lane_delta,
                    "lane_ci_mean": mean_ci["lanes"], "lane_ci_seed": {s: seed_ci[s]["lanes"] for s in seeds}}
        # consistency: the objective code's lane intervals equal analyze.compare_level's (same strata, same draws)
        gap = 0.0
        for lane, lv, kind, names in OBJ_LANES:
            key = ("h1", "slice", names[0], arm) if lv == "h1" else ("h2", "lane", lane, arm)
            r = R[key]
            gap = max(gap, abs(r["delta_ci_lo"] - mean_ci["lanes"][lane][0]), abs(r["delta_ci_hi"] - mean_ci["lanes"][lane][1]),
                      abs(r["delta_vs_base"] - np.mean(lane_delta[lane])))
        obj[arm]["consistency_gap_vs_compare_level"] = float(gap)
        log(f"objective {arm}: per-seed [{', '.join(f'{x:+.4f}' for x in d_seed)}], mean {obj[arm]['mean']:+.4f} {np.round(mean_ci['obj'], 4).tolist()}; "
            f"max gap lane CI vs analyze.compare_level {gap:.2e}")

    # ---- W1 decision
    wo = obj[w1]
    cadj_key = ("h2", "lane", "code-adjacent", w1)
    cadj_mean = R[cadj_key]["delta_vs_base"]
    aup_exact = None
    if all(("Aup", s) in by for s in (1234, 1235)):
        aup_exact = float(np.mean([V[("Aup", s)][("h2", "lane", "code-adjacent")] - V[(base, s)][("h2", "lane", "code-adjacent")] for s in (1234, 1235)]))
    decision = decide_w1(wo["per_seed"], cadj_mean, n_w1)  # n_w1 is 3 unless --standin
    log(f"W1 decision: {decision[0]}  conditions {decision[1]}  {decision[2]}")
    if aup_exact is not None and (cadj_mean >= AUP_CADJ) != (cadj_mean >= aup_exact):
        log(f"WARNING: the code-adjacent mean {cadj_mean:+.6f} lies between the plan's -0.0419 and Aup's exact {aup_exact:+.6f}: the Aup comparison depends on the rounding")

    # ---- noise for the Indic t (pooled paired noise of the 16 runs) and per-row table data
    targets = [(lv, k, n) for lv, k, n, _ in row_keys_for_report()]
    pooled_arms = [a for a in legacy if a != w1]
    noise = paired_noise(V, pooled_arms, (1234, 1235), targets)

    def lane_rows(arm, seeds, include_pred):
        out = []
        for lv, kind, name, label in row_keys_for_report():
            rm = R[(lv, kind, name, arm)]
            per_seed = []
            for s in seeds:
                rs = R[(lv, kind, name, f"{arm}@{s}")]
                d = V[(arm, s)][(lv, kind, name)] - V[(base, s)][(lv, kind, name)]
                per_seed.append({"seed": s, "delta": float(d), "lo": rs["delta_ci_lo"], "hi": rs["delta_ci_hi"]})
            d_mean = float(np.mean([p["delta"] for p in per_seed]))
            assert abs(d_mean - rm["delta_vs_base"]) < 1e-12, (lv, kind, name)
            b0_vals = [V[(base, s)][(lv, kind, name)] for s in b0_seeds]
            row = {"level": lv, "kind": kind, "name": name, "label": label, "class": lane_class(lv, kind, name), "per_seed": per_seed,
                   "mean": d_mean, "lo": rm["delta_ci_lo"], "hi": rm["delta_ci_hi"], "threshold": rm["threshold"],
                   "range_arm": rm["spread_arm"], "range_b0": rm["spread_base"], "exceeds": rm["exceeds_seed_spread"],
                   "ci_excludes_0": rm["ci_excludes_0"], "counts": rm["counts"], "regresses": regresses(d_mean, rm["counts"]),
                   "b0_by_seed": dict(zip(b0_seeds, b0_vals)), "arm_by_seed": {s: V[(arm, s)][(lv, kind, name)] for s in seeds}}
            if include_pred and (lv, kind, name) in PRED_LANES:
                pt, lo, hi, loo = PRED_LANES[(lv, kind, name)]
                row["pred"] = {"point": pt, "lo": lo, "hi": hi, "loo_rms": loo, "wide_lo": round(lo - loo, 4), "wide_hi": round(hi + loo, 4),
                               "inside_interval": within(d_mean, lo, hi)}
                if (lv, kind, name) in WIDE_EXPECTED:
                    wl, wh = WIDE_EXPECTED[(lv, kind, name)]
                    row["pred"].update({"wide_lo": wl, "wide_hi": wh})
                row["pred"]["inside_wide"] = within(d_mean, row["pred"]["wide_lo"], row["pred"]["wide_hi"])
                row["pred"]["above_wide_top"] = bool(d_mean > row["pred"]["wide_hi"])
            if row["class"] == "indic":
                n = len(seeds)
                se_pool = float(np.sqrt(noise[(lv, kind, name)]["s2d"] / n))
                dl = [p["delta"] for p in per_seed]
                se_own = float(np.std(dl, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                row["indic"] = {"se_pooled": se_pool, "t_pooled": indic_t(d_mean, se_pool), "df_pooled": noise[(lv, kind, name)]["n_arms"],
                                "se_own": se_own, "t_own": indic_t(d_mean, se_own), "df_own": n - 1,
                                "flag_t": bool(abs(indic_t(d_mean, se_pool)) >= T_FLAG),
                                "own_t_at_least_flag": bool(np.isfinite(se_own) and abs(indic_t(d_mean, se_own)) >= T_FLAG)}
            out.append(row)
        return out

    w1_rows = lane_rows(w1, w1_seeds, True)
    flags = []
    for r in w1_rows:
        key = (r["level"], r["kind"], r["name"])
        if r["class"] == "expected":
            r["flag"] = "above the top of the widened interval" if r["pred"]["above_wide_top"] else ""
        elif r["class"] == "indic":
            parts = []
            if r["regresses"]:
                parts.append("Indic regression (rule)")
            if r["indic"]["flag_t"]:
                parts.append(f"abs(t) >= {T_FLAG:g}")
            r["flag"] = ", ".join(parts)
        else:
            r["flag"] = ("unexpected regression" + (" (H2 counterpart of an expected lane)" if (r["level"], r["name"]) in (("h2", "english"), ("h2", "science")) else "")) if r["regresses"] else ""
        if r["flag"]:
            flags.append(f"{r['label']}: {r['flag']}")
    log(f"flags: {flags if flags else 'none'}")

    # ---- Sswap
    sw = None
    if ss:
        s_rows = lane_rows(ss, ss_seeds, False)
        pick = lambda lv, kind, name: next(r for r in s_rows if (r["level"], r["kind"], r["name"]) == (lv, kind, name))
        h1s, h2s, h1c = pick("h1", "lane", "science"), pick("h2", "lane", "science"), pick("h1", "lane", "code")
        outcome = decide_sswap([p["delta"] for p in h1s["per_seed"]], [p["delta"] for p in h2s["per_seed"]])
        sw = {"arm": ss, "seeds": ss_seeds, "outcome": outcome, "rows": s_rows,
              "h1_sci": h1s, "h2_science": h2s, "h1_code": h1c, "pred": SSWAP_PRED}
        log(f"Sswap outcome: {outcome}")

    # ---- B0 ranges (3 seeds) and the Indic seed shift
    b0_rows = []
    for lv, kind, name, label in row_keys_for_report():
        vals = [V[(base, s)][(lv, kind, name)] for s in b0_seeds]
        two = [V[(base, s)][(lv, kind, name)] for s in b0_seeds if s in (1234, 1235)]
        wv = [V[(w1, s)][(lv, kind, name)] for s in w1_seeds]
        b0_rows.append({"level": lv, "kind": kind, "name": name, "label": label, "b0_by_seed": dict(zip(b0_seeds, vals)),
                        "b0_range_all": float(max(vals) - min(vals)), "b0_range_1234_1235": float(max(two) - min(two)) if len(two) == 2 else None,
                        "b0_mean": float(np.mean(vals)), "w1_range": float(max(wv) - min(wv))})
    shift = {}
    for tgt in (("h1", "lane", "indic_mean"), ("h1", "slice", "bn"), ("h2", "lane", "indic")):
        shift[".".join(tgt)] = {a: {s: V[(a, s)][tgt] for s in sorted({k[1] for k in V if k[0] == a and k in need})} for a in (base, w1)}
    # the 16-run shift s1235 - s1234 for comparison (B0 and the 7 other arms)
    shift_legacy = {a: {".".join(tgt): V[(a, 1235)][tgt] - V[(a, 1234)][tgt] for tgt in (("h1", "lane", "indic_mean"), ("h1", "slice", "bn"), ("h2", "lane", "indic"))}
                    for a in [base] + legacy}

    # ---- optional: validation against the stored 16-run analysis (stand-in only)
    validation = None
    if args.existing_summary and args.standin:
        ex = pd.read_csv(args.existing_summary)
        gaps = []
        for r in rows_mean:
            if r["arm"] != w1 or r["arm"] == base:
                continue
            m = ex[(ex.level == r["level"]) & (ex.kind == r["kind"]) & (ex.name == r["name"]) & (ex.arm == w1)]
            if len(m) != 1 or "delta_ci_lo" not in r or r.get("paired_seeds") != 2:
                continue
            m = m.iloc[0]
            gaps.append(max(abs(m.delta_vs_base - r["delta_vs_base"]), abs(m.delta_ci_lo - r["delta_ci_lo"]), abs(m.delta_ci_hi - r["delta_ci_hi"])))
        validation = {"stored_summary": str(args.existing_summary), "rows_compared": len(gaps), "max_abs_gap": float(max(gaps)) if gaps else None}
        log(f"validation against {args.existing_summary}: {len(gaps)} rows (delta, CI lo, CI hi) of {w1}, max |gap| {validation['max_abs_gap']:.2e}")

    res = {
        "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "standin": bool(args.standin),
        "inputs": {"runs_dir": str(args.runs_dir), "baseline": base, "w1_arm": w1, "w1_seeds": w1_seeds, "sswap_arm": ss, "sswap_seeds": ss_seeds,
                   "b0_seeds": b0_seeds, "bootstrap_mean": args.boot_mean, "bootstrap_per_seed": args.boot_seed, "rng_seed": args.rng_seed},
        "constants": {"pred_objective": PRED_OBJ, "objective_loo_rms": OBJ_LOO_RMS, "widened_objective": WIDE_OBJ, "aup_code_adjacent": AUP_CADJ,
                      "pred_lanes": {".".join(k): v for k, v in PRED_LANES.items()}, "wide_expected": {".".join(k): v for k, v in WIDE_EXPECTED.items()},
                      "sswap_pred": SSWAP_PRED, "t_flag": T_FLAG, "setup_line": SETUP_LINE},
        "w1": {"objective": wo, "decision": {"outcome": decision[0], "conditions": decision[1], "reason": decision[2]},
               "code_adjacent_mean_delta": cadj_mean, "aup_code_adjacent_exact": aup_exact, "rows": w1_rows, "flags": flags},
        "sswap": sw, "objective_by_run": obs_by_run, "b0_ranges": b0_rows, "indic_seed_shift": shift, "indic_seed_shift_16_runs": shift_legacy,
        "pooled_paired_noise": {".".join(k): v for k, v in noise.items()}, "pooled_noise_arms": pooled_arms,
        "run_checks": checks, "run_checks_failed": n_fail, "provenance_sha256": prov, "analysis_code": analysis_code_status(args.proxy_dir),
        "validation_against_stored": validation, "bootstrap_rows": {"means": rows_mean, "per_seed": rows_seed},
        "elapsed_s": round(time.time() - t_start, 1)}
    return res


# ------------------------------------------------------------------------------------------------------------------ the report
def seeds_note(seeds, arm):
    return f"*Seeds in this table: {arm} {', '.join(str(s) for s in seeds)} (each paired with B0 at the same seed).*"


def build_report(res):
    w1 = res["inputs"]["w1_arm"]; seeds = res["inputs"]["w1_seeds"]; n = len(seeds)
    wo = res["w1"]["objective"]; dec = res["w1"]["decision"]
    L = []
    standin = res["standin"]
    L.append(f"# D6 check runs: results of the frozen plan{' (STAND-IN DRY TEST, not a result)' if standin else ''}")
    L.append("")
    if standin:
        L.append(f"> **STAND-IN: {w1} stands in for W1 with its {n} seeds{', ' + res['inputs']['sswap_arm'] + ' for Sswap' if res['inputs']['sswap_arm'] else ''}. "
                 "This run only proves that the code paths work. None of its outcomes is a W1 or Sswap result.**")
        L.append("")
    L.append("Analysis of `teams/01-data-a/mix/d6_check_plan_v1.md` (frozen before the runs; rules are not changed here). Deltas are arm minus B0 at the same seed; "
             "negative is better. Bootstrap: documents resampled within each slice or pack, 95% interval (2.5 and 97.5 percentiles), "
             f"{res['inputs']['bootstrap_mean']:,} resamples for the multi-seed means and {res['inputs']['bootstrap_per_seed']:,} for each seed, "
             f"RNG seed {res['inputs']['rng_seed']} (the code and seeds of `proxy/analyze.py`). `*` passes the rule of section 2 (|delta| above the larger "
             f"{n}-seed range of {w1} and B0, interval excludes 0); `†` interval excludes 0 but |delta| is not above the threshold.")
    L.append("")
    if res["run_checks_failed"]:
        L.append(f"> **{res['run_checks_failed']} run check(s) FAILED. See the run-checks table at the end before using any number below.**")
        L.append("")
    # ---- 1. decision
    L.append(f"## 1. {w1} decision" + (" (stand-in)" if standin else ""))
    L.append("")
    pt, lo, hi = PRED_OBJ
    rows = []
    for i, s in enumerate(seeds):
        c = wo["seed_ci"][s]
        rows.append([f"seed {s}", fmt_ci(wo["per_seed"][i], c[0], c[1]), "", ""])
    rows.append([f"{n}-seed mean", fmt_ci(wo["mean"], *wo["mean_ci"]), f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]", f"[{WIDE_OBJ[0]:+.3f}, {WIDE_OBJ[1]:+.3f}]"])
    L.append(table("Objective (equal-weight mean of english, code, math, science, code-adjacent), delta vs B0, 95% document-bootstrap interval",
                   ["", "observed delta [interval]", "predicted [interval]", "predicted, widened by the LOO RMS 0.0059"], rows, seeds_note(seeds, w1)))
    cadj = next(r for r in res["w1"]["rows"] if (r["level"], r["name"]) == ("h2", "code-adjacent"))
    aup_txt = f" (Aup exact from these runs: {res['w1']['aup_code_adjacent_exact']:+.4f})" if res["w1"]["aup_code_adjacent_exact"] is not None else ""
    L.append(table("W1 outcome table (ordered; the first row that applies)",
                   ["outcome", "rule", "this row's condition holds", "applies"],
                   [[o, r_, "yes" if dec["conditions"][o] else "no", "**YES**" if o == dec["outcome"] else ""]
                    for o, r_ in [("refuted", f"mean >= 0, or mean code-adjacent delta >= Aup's {AUP_CADJ:+.4f}"),
                                  ("confirmed", f"all {n} deltas < 0 and mean in [{WIDE_OBJ[0]:+.3f}, {WIDE_OBJ[1]:+.3f}]"),
                                  ("larger gain than predicted", f"all {n} < 0 and mean < {WIDE_OBJ[0]:+.3f}"),
                                  ("smaller gain than predicted", f"all {n} < 0 and mean between {WIDE_OBJ[1]:+.3f} and 0"),
                                  ("inconclusive", "anything else")]], seeds_note(seeds, w1)))
    L.append(f"**Outcome: {dec['outcome']}**" + (f" ({dec['reason']})" if dec["reason"] else "") + (" *(stand-in)*" if standin else "") + ".  ")
    L.append(f"Objective mean {wo['mean']:+.4f} {np.round(wo['mean_ci'], 4).tolist()}; per seed [{', '.join(f'{x:+.4f}' for x in wo['per_seed'])}]. "
             f"Code-adjacent (H2) mean delta {cadj['mean']:+.5f} against Aup's {AUP_CADJ:+.4f}{aup_txt}; "
             f"{'better than' if cadj['mean'] < AUP_CADJ else 'not better than'} Aup.")
    L.append("")
    # objective by lane and seed
    rows = []
    for lane, *_ in OBJ_LANES:
        ds = wo["lane_deltas_by_seed"][lane]
        rows.append([lane] + [f"{d:+.4f}" for d in ds] + [f"{np.mean(ds):+.4f}"])
    rows.append(["**objective**"] + [f"{d:+.4f}" for d in wo["per_seed"]] + [f"{wo['mean']:+.4f}"])
    L.append(table("The five lanes of the objective: delta vs B0 by seed", ["lane"] + [f"s{s}" for s in seeds] + [f"{n}-seed mean"], rows, seeds_note(seeds, w1)))
    # observed bpb per run
    keys = [f"{base_}/s{s}" for base_, ss_ in [(res["inputs"]["baseline"], res["inputs"]["b0_seeds"]), (w1, seeds)] + ([(res['inputs']['sswap_arm'], res['inputs']['sswap_seeds'])] if res["inputs"]["sswap_arm"] else []) for s in ss_]
    rows = [[k] + [f"{res['objective_by_run'][k][l]:.4f}" for l, *_ in OBJ_LANES] + [f"{res['objective_by_run'][k]['objective']:.4f}"] for k in keys]
    L.append(table("Observed bpb of the objective lanes, every run used", ["run"] + [l for l, *_ in OBJ_LANES] + ["objective"], rows))

    # ---- 2. lanes
    L.append(f"## 2. {w1}: every lane, every seed" + (" (stand-in)" if standin else ""))
    L.append("")
    def lane_table(title, sel, extra_cols=True):
        hdr = ["lane"] + [f"s{s}" for s in seeds] + [f"{n}-seed mean [95% interval]", f"threshold (B0 {n}-seed range, {w1} range)", "predicted [interval]", "regresses / flag"]
        rows = []
        for r in sel:
            cells = [r["label"]] + [fmt_ci(p["delta"], p["lo"], p["hi"]) for p in r["per_seed"]]
            cells.append(fmt_ci(r["mean"], r["lo"], r["hi"], mark_of({"counts": r["counts"], "ci_excludes_0": r["ci_excludes_0"]})))
            cells.append(f"{r['threshold']:.4f} ({r['range_b0']:.4f}, {r['range_arm']:.4f})")
            if "pred" in r:
                p = r["pred"]
                cells.append(f"{p['point']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]")
            else:
                cells.append("-")
            tag = []
            if r["regresses"]:
                tag.append("REGRESSES")
            if r.get("flag"):
                tag.append("FLAG: " + r["flag"])
            cells.append("; ".join(tag) if tag else "")
            rows.append(cells)
        return table(title, hdr, rows, seeds_note(seeds, w1))
    rws = res["w1"]["rows"]
    L.append(lane_table("H1 (heldout_v1), delta vs B0 by seed and mean", [r for r in rws if r["level"] == "h1" and r["kind"] in ("lane", "pooled")]))
    L.append(lane_table("H1 Indic languages, delta vs B0 by seed and mean", [r for r in rws if r["level"] == "h1" and r["kind"] == "slice"]))
    L.append(lane_table("H2 (validation shards), delta vs B0 by seed and mean", [r for r in rws if r["level"] == "h2"]))
    L.append("No predicted change is fixed in the plan for the other lanes (shown as `-`); the plan fixes the five objective lanes and indic_mean.\n")

    # ---- 3. regressions
    L.append("## 3. Regressions")
    L.append("")
    reg = [r for r in rws if r["regresses"]]
    rows = []
    for key in (("h1", "lane", "english"), ("h1", "lane", "science")):
        r = next(r for r in rws if (r["level"], r["kind"], r["name"]) == key)
        p = r["pred"]
        rows.append([r["label"], f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]", "yes" if r["regresses"] else "no",
                     f"{p['point']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]", f"[{p['wide_lo']:+.4f}, {p['wide_hi']:+.4f}]",
                     "yes" if p["inside_wide"] else ("ABOVE the top: flagged" if p["above_wide_top"] else "below the bottom (a smaller rise than predicted)")])
    L.append(table("Expected regressions: english and science (H1)", ["lane", f"observed {n}-seed delta [interval]", "regresses by the rule", "predicted [interval]", "predicted, widened by the lane's LOO RMS", "observed inside the widened interval"],
                   rows, seeds_note(seeds, w1)))
    other = [r for r in rws if r["class"] == "other" and r["regresses"]]
    L.append("**Other lanes that regress (not expected, flagged):** " + (", ".join(f"{r['label']} ({r['mean']:+.4f} {np.round([r['lo'], r['hi']], 4).tolist()})" for r in other) if other else "none") + ".  ")
    L.append("**All flags:** " + ("; ".join(res["w1"]["flags"]) if res["w1"]["flags"] else "none") + ".")
    L.append("")
    L.append("Flags do not change the W1 decision on the objective; they are listed beside it. H2 english and H2 science are not in the plan's expected set (its predictions are the H1 lanes), so a rise there is listed as an unexpected regression.")
    L.append("")

    # ---- 4. Indic
    L.append("## 4. Indic")
    L.append("")
    hdr = ["slice / lane", f"{n}-seed delta [95% interval]", "regresses (rule)", f"SE (pooled paired noise of the 16 runs, df {len(res['pooled_noise_arms'])})", "t", f"SE (own {n} seed deltas, df {n - 1}; information only)", "t (own)", "flag"]
    rows = []
    for r in [r for r in rws if r["class"] == "indic"]:
        i = r["indic"]
        rows.append([r["label"], fmt_ci(r["mean"], r["lo"], r["hi"], mark_of({"counts": r["counts"], "ci_excludes_0": r["ci_excludes_0"]})),
                     "yes" if r["regresses"] else "no", f"{i['se_pooled']:.4f}", f"{i['t_pooled']:+.1f}", f"{i['se_own']:.4f}", f"{i['t_own']:+.1f}", r["flag"]])
    L.append(table(f"Indic: delta vs B0 (paired by seed, mean of {n}), the rule, SE and t. abs(t) >= {T_FLAG:g} is flagged", hdr, rows, seeds_note(seeds, w1)))
    L.append(f"The pooled SE is the estimator of `analysis/paired_noise_by_target.csv`: SE of a mean of {n} seed-paired deltas = sqrt(s2d / {n}), where s2d = mean over the {len(res['pooled_noise_arms'])} non-baseline arms "
             f"({', '.join(res['pooled_noise_arms'])}) of (d1234 - d1235)^2 / 2. The own SE uses only the {n} seed deltas of {w1} (df {n - 1}, rough). A row is flagged when abs(t) of the pooled SE reaches {T_FLAG:g} (the estimator used for the 16 runs); the own-SE t is shown for information and is not used (df {n - 1}).")
    L.append("")

    # ---- 5. Sswap
    sw = res["sswap"]
    if sw:
        ss_seeds = sw["seeds"]
        L.append(f"## 5. {sw['arm']}: science tokens vs the English cut ({len(ss_seeds)} seeds)" + (" (stand-in)" if standin else ""))
        L.append("")
        rows = []
        for lab, key, pred in [("H1 sci", "h1_sci", SSWAP_PRED["h1_sci"]), ("H2 science", "h2_science", SSWAP_PRED["h2_science"]), ("H1 code (side check)", "h1_code", SSWAP_PRED["h1_code"])]:
            r = sw[key]
            rows.append([lab] + [fmt_ci(p["delta"], p["lo"], p["hi"]) for p in r["per_seed"]] + [fmt_ci(r["mean"], r["lo"], r["hi"], mark_of({"counts": r["counts"], "ci_excludes_0": r["ci_excludes_0"]})), f"{pred:+.3f}"])
        L.append(table(f"{sw['arm']} delta vs B0 (paired by seed)", ["lane"] + [f"s{s}" for s in ss_seeds] + [f"{len(ss_seeds)}-seed mean", "fit predicts"], rows, seeds_note(ss_seeds, sw["arm"])))
        L.append(f"**Outcome: {sw['outcome']}**" + (" *(stand-in)*" if standin else "") + f" (rule: H1 sci and H2 science below 0 in both seeds = science tokens help; both at or above 0 in both seeds = worth little at this scale; anything else inconclusive).")
        L.append("")
        hdr = ["lane"] + [f"s{s}" for s in ss_seeds] + [f"{len(ss_seeds)}-seed mean [95% interval]"]
        rows = [[r["label"]] + [fmt_ci(p["delta"], p["lo"], p["hi"]) for p in r["per_seed"]] + [fmt_ci(r["mean"], r["lo"], r["hi"], mark_of({"counts": r["counts"], "ci_excludes_0": r["ci_excludes_0"]}))]
                for r in sw["rows"] if r["kind"] in ("lane", "pooled") and not (r["level"] == "h1" and r["name"] == "indic") ]
        L.append(table(f"{sw['arm']}: all lanes, delta vs B0 (added for context; not in the plan)", hdr, rows, seeds_note(ss_seeds, sw["arm"])))

    # ---- 6. B0 ranges
    L.append("## 6. B0 ranges")
    L.append("")
    b0seeds = res["inputs"]["b0_seeds"]
    hdr = ["lane"] + [f"B0 s{s}" for s in b0seeds] + [f"B0 range ({len(b0seeds)} seeds)", "B0 range (s1234, s1235)", f"{w1} range"]
    rows = [[b["label"]] + [f"{b['b0_by_seed'][s]:.4f}" for s in b0seeds] + [f"{b['b0_range_all']:.4f}", "-" if b["b0_range_1234_1235"] is None else f"{b['b0_range_1234_1235']:.4f}", f"{b['w1_range']:.4f}"] for b in res["b0_ranges"]]
    L.append(table("B0 bpb by seed and its range (max - min); the larger of the B0 and arm ranges is the threshold of the rule", hdr, rows))
    sh = res["indic_seed_shift"]; shl = res["indic_seed_shift_16_runs"]
    rows = []
    for tgt, d in sh.items():
        for a, sv in d.items():
            ks = sorted(sv)
            rows.append([tgt, a, " / ".join(f"s{k} {sv[k]:.4f}" for k in ks), ", ".join(f"s{k} - s{ks[0]} {sv[k] - sv[ks[0]]:+.4f}" for k in ks[1:])])
    L.append(table("Indic seed shift: is seed 1235's shift typical? (bpb by seed, and later seeds minus the first)", ["target", "arm", "bpb by seed", "shifts"], rows))
    rows = [[a] + [f"{shl[a][t]:+.4f}" for t in ("h1.lane.indic_mean", "h1.slice.bn", "h2.lane.indic")] for a in shl]
    L.append(table("The 16 runs: s1235 minus s1234 for every arm", ["arm", "H1 indic_mean", "H1 bn", "H2 indic"], rows))

    # ---- 7. code and checks
    ac = res["analysis_code"]
    L.append("## 7. Analysis code and checks")
    L.append("")
    L.append(f"* Analysis code: `proxy/analyze.py` sha256 `{ac['analyze.py_sha256'][:16]}...`; difference against `{ac['reference_commit']}` (`git diff --stat`): **{ac['diff_vs_reference']}**; working tree: {ac.get('worktree_status', '?')}; repo HEAD {ac.get('head', '?')}.")
    L.append("* Reused unchanged from `analyze.py`: `load_runs`, `check_same_docs`, `groups_for`, `group_value`, `compare_level` (paired by seed over the shared seeds, per-document bits averaged over them), `bootstrap_sums` and `boot_group` (per-stratum RNG `SeedSequence([20261130, crc32(name)])`).")
    L.append(f"* New in `d6_v1_check.py` (the only differences from the 7c14e38b analysis): the outcome logic, the bootstrap of the objective (same strata and draws as `compare_level`; its lane intervals match `compare_level`'s to {res['w1']['objective']['consistency_gap_vs_compare_level']:.1e}), the per-seed comparisons (`compare_level` with one seed per arm label), the Indic t with the pooled paired noise, and the reports.")
    L.append("* The setup line above each table is TSAI's, verbatim from `d6_mix_v1.md`; it names seeds 1234 and 1235 (the 16 runs), so each table here adds the seeds it actually uses.")
    if res["validation_against_stored"]:
        v = res["validation_against_stored"]
        L.append(f"* Stand-in validation: {v['rows_compared']} rows (delta, interval low and high) of {w1} recomputed here against the stored 16-run `analysis_summary.csv`: max absolute gap {v['max_abs_gap']:.2e}.")
    L.append("")
    names = list(res["run_checks"][0]["checks"])
    rows = [[c["run"], f"{sum(1 for v in c['checks'].values() if v)} of {sum(1 for v in c['checks'].values() if v is not None)}", ", ".join(c["failed"]) or "none"] for c in res["run_checks"]]
    L.append(table("Run checks: each run against the first B0 run and the mix files", ["run", "checks passed", "failed"], rows))
    L.append("The checks: " + "; ".join(names) + ".")
    L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS), help="folder with <arm>/s<seed>/{run_manifest.json, eval/} for B0, W1 and Sswap (and the 16 runs)")
    p.add_argument("--weights-dir", default=str(DEFAULT_WEIGHTS), help="teams/01-data-a/mix/weights")
    p.add_argument("--proxy-dir", default=str(DEFAULT_PROXY), help="folder of analyze.py (imported read-only)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output folder: check_report.md, check.json, check.log")
    p.add_argument("--baseline", default="B0")
    p.add_argument("--b0-seeds", default="1234,1235,1236")
    p.add_argument("--w1-arm", default="W1")
    p.add_argument("--w1-seeds", default="1234,1235,1236")
    p.add_argument("--sswap-arm", default="Sswap", help="'' to skip")
    p.add_argument("--sswap-seeds", default="1234,1235")
    p.add_argument("--boot-mean", type=int, default=10000, help="resamples for the multi-seed means (as for the 16 runs)")
    p.add_argument("--boot-seed", type=int, default=5000, help="resamples for each seed (as in section 8)")
    p.add_argument("--rng-seed", type=int, default=20261130, help="bootstrap seed of analyze.py")
    p.add_argument("--standin", action="store_true", help="dry test: run the same code on existing arms (e.g. --w1-arm Aup --w1-seeds 1234,1235 --b0-seeds 1234,1235 "
                   "--sswap-arm Sup --sswap-seeds 1234,1235); every output is labelled a stand-in")
    p.add_argument("--existing-summary", default=None, help="with --standin: the stored analysis_summary.csv of the 16 runs, to validate the recomputed intervals")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log()
    try:
        res = analyse(a, log)
    except SystemExit as e:
        log(f"STOP: {e}")
        (out / "check.log").write_text(_scrub("\n".join(log.lines) + "\n"))
        raise
    report = build_report(res)
    (out / "check_report.md").write_text(_scrub(report))
    (out / "check.json").write_text(_scrub(json.dumps(res, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))))
    log(f"wrote {out}/check_report.md, check.json, check.log ({res['elapsed_s']} s)")
    (out / "check.log").write_text(_scrub("\n".join(log.lines) + "\n"))
    return 3 if res["run_checks_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
