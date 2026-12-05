"""Print every number in results/grpo_full_lora_dt_compare.md from its evidence folder (no GPU, no network).

    python report.py [--evidence DIR] [--v3-drop-list rl_math_pool_v1_v3_drop_list.json]

--v3-drop-list (Team 1 #914, teams/01-data-a/post_training/) adds how many of the screened training and held-out
problems Team 9's v3 check (#909) flagged.
"""
import argparse
import importlib.util
import json
import math
import random
import statistics as st
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[2] / "results" / "grpo_full_lora_dt_compare_evidence"
ARMS = ("full", "lora", "dt")
RUN = "rerun1"  # the evidence files are <RUN>_<arm>_summary.json etc.
PAPER_05B_MASK_MB = 0.457  # the released Qwen2.5-0.5B GRPO mask file (results/dt_paper_size_threshold.md, section 3)

_spec = importlib.util.spec_from_file_location("g10_heldout", HERE.parents[1] / "heldout.py")
heldout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(heldout)


def heldout_change(start: list[float], end: list[float], seed: int) -> dict:
    """heldout.paired_bootstrap without its 4-decimal rounding (so the printed 0.1-point bounds round once), checked
    against it."""
    import torch  # noqa: PLC0415
    d = torch.tensor(end, dtype=torch.float64) - torch.tensor(start, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    means = d[torch.randint(0, len(d), (10_000, len(d)), generator=g)].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    out = {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    ref = heldout.paired_bootstrap(start, end, seed=seed)
    if any(abs(round(out[k], 4) - ref[k]) > 1e-9 for k in ("diff", "ci_low", "ci_high")):
        raise ValueError(f"does not match heldout.paired_bootstrap: {out} vs {ref}")
    return out


def load(ev: Path) -> dict:
    out = {}
    for arm in ARMS:
        rows = [json.loads(x) for x in (ev / f"{RUN}_{arm}_metrics.jsonl").read_text().splitlines() if x.strip()]
        out[arm] = {"cfg": yaml.safe_load((ev / f"{RUN}_{arm}.yaml").read_text()),
                    "summary": json.loads((ev / f"{RUN}_{arm}_summary.json").read_text()),
                    "call": json.loads((ev / f"{RUN}_{arm}_call.json").read_text()),
                    "evals": [json.loads(x) for x in (ev / f"{RUN}_{arm}_evals.jsonl").read_text().splitlines()
                              if x.strip()],
                    "steps": [r for r in rows if "times_s" in r]}
    return out


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def less(frac: float) -> str:
    """1 - new/old as 'x% less' or 'x% more'."""
    return f"{100 * abs(frac):.1f}% {'less' if frac >= 0 else 'more'}"


def pt(x: float) -> str:
    return f"{100 * x:+.1f}"


def block_means(steps: list[dict], size: int = 10) -> list[float]:
    tr = [r["train_reward"] for r in steps]
    return [st.mean(tr[i:i + size]) for i in range(0, len(tr), size)]


def _diffs(a: list[dict], b: list[dict], first: int, last: int) -> list[float]:
    """Per-step train-reward differences a - b over steps first..last. The arms share each step's prompts and sampling
    seed, so the rows are paired by step number (checked)."""
    pa = [x for x in a if first <= x["step"] <= last]
    pb = [y for y in b if first <= y["step"] <= last]
    if [x["step"] for x in pa] != [y["step"] for y in pb] or not pa:
        raise ValueError("the two arms do not cover the same steps")
    return [x["train_reward"] - y["train_reward"] for x, y in zip(pa, pb)]


def _boot(fn, rng: random.Random, n: int) -> tuple[float, float]:
    vals = sorted(fn() for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def paired_diff(a, b, first: int, last: int, seed: int = 0, n: int = 10000):
    """Mean of a - b over steps first..last, with a bootstrap 95% interval over those steps (within this one run)."""
    d = _diffs(a, b, first, last)
    rng = random.Random(seed)
    return (st.mean(d), *_boot(lambda: st.mean(rng.choices(d, k=len(d))), rng, n))


def paired_climb(a, b, seed: int = 0, n: int = 10000):
    """How much the gap a - b grew from steps 1-10 to steps 31-40, with a bootstrap over steps in each block."""
    d0, d1 = _diffs(a, b, 1, 10), _diffs(a, b, 31, 40)
    rng = random.Random(seed)
    return (st.mean(d1) - st.mean(d0),
            *_boot(lambda: st.mean(rng.choices(d1, k=len(d1))) - st.mean(rng.choices(d0, k=len(d0))), rng, n))


def forgetting(ev: Path) -> None:
    """Bits per byte on G5 held-out v1 for the base and each arm's step-40 weights (forget_<arm>.json, written by
    sft/bench/evaluate.py --metrics forget on the folders forgetting_models.py builds). sft/tests/forgetting.py also
    needs eval-mini benchmark rows, which are not run here (eval firewall), so its bits-per-byte rule is applied here,
    with its default limit."""
    import inspect  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("g10_forgetting", HERE.parents[2] / "sft" / "tests" / "forgetting.py")
    fmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fmod)
    limit = inspect.signature(fmod.compare).parameters["max_bpb_rise"].default
    rep = {arm: json.loads((ev / f"forget_{arm}.json").read_text()) for arm in ("base",) + ARMS}
    built = dict(ln.split(": ", 1) for ln in (ev / "forgetting_models.txt").read_text().splitlines() if ln.strip())
    for arm, r in rep.items():  # the scored model is the one forgetting_models.py built
        if built[arm].split()[-1] != r["model_safetensors_sha256"]:
            raise ValueError(f"forget_{arm}.json scored another model than forgetting_models.txt lists")
    b = rep["base"]
    fb = b["forgetting"]
    print(f"\n== forgetting: bits per byte on G5 held-out v1 ({fb['documents']:,} documents, {fb['tokens']:,} tokens,"
          f" {fb['windows']:,} windows of {fb['window']}), {b['compute_dtype']} on {b['device']}, step-40 weights;"
          f" forgetting.py's rule: forgetting if it rises by more than {limit}")
    print(f"  base: {fb['bpb_all']:.4f}")
    for arm in ARMS:
        r = rep[arm]
        fa = r["forgetting"]
        differ = [k for k in ("heldout_sha256", "window", "tokens", "windows") if fa[k] != fb[k]]
        differ += [k for k in ("tokenizer_sha256", "device", "compute_dtype", "torch") if r[k] != b[k]]
        if differ:
            raise ValueError(f"forget_{arm}.json differs from the base report in {differ}")
        d = fa["bpb_all"] - fb["bpb_all"]
        groups = ", ".join(f"{g.split('/')[-1].removesuffix('_bpb')} {fa['groups'][g] - fb['groups'][g]:+.4f}"
                           for g in fb["groups"])
        sl = {k: fa["slices"][k] - fb["slices"][k] for k in fb["slices"]}
        lo, hi = min(sl, key=sl.get), max(sl, key=sl.get)
        print(f"  {arm}: {fa['bpb_all']:.4f}, change {d:+.4f} ({100 * d / fb['bpb_all']:+.2f}%) | groups {groups} |"
              f" {sum(v > 0 for v in sl.values())} of {len(sl)} slices up, from {lo} {sl[lo]:+.4f} to {hi} {sl[hi]:+.4f}"
              f" | {'FORGETTING' if d > limit else 'no forgetting'} by the {limit} rule")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, default=EVIDENCE)
    ap.add_argument("--v3-drop-list", type=Path)
    a = ap.parse_args(argv)
    ev = a.evidence
    R = load(ev)

    print("== setup (identical in all arms unless listed)")
    t0 = R["full"]["cfg"]["train"]
    shared = ("algo", "steps", "prompts_per_step", "k", "max_new", "temperature", "ppo_epochs", "kl_coef", "grad_clip",
              "eval_every", "eval_k", "sampler", "vllm", "micro_rows")
    for key in shared:
        vals = {arm: R[arm]["cfg"]["train"].get(key) for arm in ARMS}
        same = len({json.dumps(v) for v in vals.values()}) == 1
        print(f"  {key}: {t0.get(key) if same else vals}")
    print(f"  seed: {R['full']['cfg']['seed']} (all arms: {all(R[x]['cfg']['seed'] == R['full']['cfg']['seed'] for x in ARMS)})")
    print(f"  model: {R['full']['cfg']['model']['path'].rsplit('/', 1)[-1]}, {R['full']['cfg']['model']['dtype']}; "
          f"one 24 GB cloud GPU per arm (the same model in all three: {len({R[x]['summary']['gpu_name'] for x in ARMS}) == 1});"
          f" versions {R['full']['summary']['versions']}")
    for arm in ARMS:
        s, t = R[arm]["summary"], R[arm]["cfg"]["train"]
        extra = t.get("lora") or ({k: t["dt"][k] for k in ("targets", "eta", "prior_strength", "alpha_start",
                                                            "alpha_end", "alpha_steps", "lambda")} if "dt" in t else {})
        print(f"  {arm}: lr {t['lr']}, optimizer {s['optimizer']['kind']}, trainable {s['trainable_params']:,} {extra}")

    seed = R["full"]["cfg"]["seed"]
    print(f"\n== held-out sampled mean reward (256 problems x eval_k samples at temperature 1), by step; change step 0 -> 40"
          f" with the loop's own paired"
          f" bootstrap over problems (heldout.paired_bootstrap, seed {seed}), recomputed from the per-problem scores")
    for arm in ARMS:
        evs = R[arm]["evals"]
        sc = {int(e["step"]): e["scores"] for e in evs}
        hc = heldout_change(sc[0], sc[max(sc)], seed)
        curve = ", ".join(f"{int(e['step'])}: {pct(e['pass'])}" for e in evs)
        print(f"  {arm}: {curve} | change {pt(hc['diff'])} pt ({pt(hc['ci_low'])} to {pt(hc['ci_high'])}),"
              f" excludes 0: {hc['ci_excludes_zero']}")
    solved = {arm: {i for e in R[arm]["evals"] for i, v in enumerate(e["scores"]) if v > 0} for arm in ARMS}
    print("  problems solved at least once across the five checkpoints: "
          + ", ".join(f"{arm} {len(solved[arm])}" for arm in ARMS) + " of 256")
    for arm in ARMS:
        e0, e1 = R[arm]["evals"][0], R[arm]["evals"][-1]
        f0, f1 = 1 - e0["truncated"], 1 - e1["truncated"]
        print(f"  {arm}: cut off at max_new {pct(e0['truncated'])} -> {pct(e1['truncated'])}, mean tokens"
              f" {e0['mean_tokens']:.0f} -> {e1['mean_tokens']:.0f}; score among finished answers if cut-off answers scored 0:"
              f" {pct(e0['pass'] / f0)} -> {pct(e1['pass'] / f1)}; finishing more often accounts for"
              f" {pt((f1 - f0) * (e0['pass'] / f0))} to {pt((f1 - f0) * (e1['pass'] / f1))} pt of the {pt(e1['pass'] - e0['pass'])} pt"
              f" (finish first / accuracy first)")
    ses = []
    for arm in ARMS:
        sc = {int(e["step"]): e["scores"] for e in R[arm]["evals"]}
        d = [x - y for x, y in zip(sc[max(sc)], sc[0])]
        ses.append(st.stdev(d) / math.sqrt(len(d)))
    print(f"  standard error of a step-0 -> 40 change: {100 * min(ses):.2f} to {100 * max(ses):.2f} pt, so a change"
          f" needs to exceed about {100 * 1.96 * max(ses):.1f} pt (1.96 standard errors) to be told from zero, and a"
          f" true change would be caught 80% of the time only from about {100 * 2.8 * max(ses):.1f} pt")

    print("\n== drift from the start policy (kl_to_start: the trainer with its start weights vs now, k3 on held-out"
          " completions) and cut-off share, by step")
    for arm in ARMS:
        rc = R[arm]["summary"]["routing_curve"]
        print(f"  {arm}: kl " + ", ".join(f"{c['step']}: {c['kl_to_start']:.4f}" for c in rc)
              + " | cut off at max_new " + ", ".join(pct(c["truncated"]) for c in rc))
    print("  sampler (vLLM) vs trainer mismatch k3, mean over steps (a different measure): "
          + ", ".join(f"{arm} {R[arm]['summary']['mean_mismatch_k3']:.5f}" for arm in ARMS))
    for arm in ARMS:
        mm = [r["mismatch_k3"] for r in R[arm]["steps"]]
        print(f"    {arm}: step 1 {mm[0]:.5f}; by 10-step block " + " / ".join(f"{st.mean(mm[i:i + 10]):.5f}"
                                                                         for i in range(0, len(mm), 10)))

    print("\n== training reward (the screened training problems; every arm gets the same prompts at each step)")
    for arm in ARMS:
        b = block_means(R[arm]["steps"])
        mixed = [r["groups_used"] for r in R[arm]["steps"]]
        print(f"  {arm}: steps 1-10 / 11-20 / 21-30 / 31-40: " + " / ".join(pct(x) for x in b)
              + f" | climb (31-40 minus 1-10) {pt(b[-1] - b[0])} pt,"
                f" 31-40 minus step 1 {pt(b[-1] - R[arm]['steps'][0]['train_reward'])} pt"
              + f" | groups with mixed rewards per step (of 64): median {st.median(mixed)}")
    s1 = {arm: R[arm]["steps"][0] for arm in ARMS}
    print("  step-1 rollouts identical in full and lora (same base, prompts, seed): "
          f"{s1['full']['passes'] == s1['lora']['passes'] and s1['full']['tokens'] == s1['lora']['tokens']};"
          f" step-1 train reward full {pct(s1['full']['train_reward'])}, lora {pct(s1['lora']['train_reward'])},"
          f" dt {pct(s1['dt']['train_reward'])} (step 1 samples before any update; DT's mask starts with deletions)")
    for x in ("full", "dt"):
        blocks = [st.mean(_diffs(R[x]["steps"], R["lora"]["steps"], i, i + 9)) for i in (1, 11, 21, 31)]
        print(f"  {x} - lora by 10-step block: " + " / ".join(pt(b_) for b_ in blocks) + " pt")
    print(f"  a fresh draw at step 1 gives {pct(R['full']['steps'][0]['train_reward'])} (full FT and LoRA)")
    for x, y in (("full", "lora"), ("dt", "lora"), ("full", "dt")):
        m0, lo0, hi0 = paired_diff(R[x]["steps"], R[y]["steps"], 1, 10)
        m, lo, hi = paired_diff(R[x]["steps"], R[y]["steps"], 31, 40)
        c, clo, chi = paired_climb(R[x]["steps"], R[y]["steps"])
        print(f"  {x} - {y}: steps 1-10 {pt(m0)} pt ({pt(lo0)} to {pt(hi0)}), steps 31-40 {pt(m)} pt ({pt(lo)} to"
              f" {pt(hi)}), gap grew {pt(c)} pt ({pt(clo)} to {pt(chi)}); bootstrap over steps within this one run")
    n_prompts = len((ev / "train_ids_screened.txt").read_text().split())
    draws = t0["prompts_per_step"] * t0["steps"]
    print(f"  prompt draws {draws:,} over {n_prompts} training problems = {draws / n_prompts:.1f} visits each")

    forgetting(ev)

    print("\n== gradient coverage (grad_nonzero_share: the share of probed entries, up to 512 fixed positions per"
          " trained tensor, with a nonzero gradient)")
    for arm in ARMS:
        g = [r["grad_nonzero_share"] for r in R[arm]["steps"]]
        print(f"  {arm}: step 1 {pct(g[0], 2)}, step 40 {pct(g[-1], 2)}, min {pct(min(g), 2)}, max {pct(max(g), 2)}")
    live = [r["dt_live_share"] for r in R["dt"]["steps"]]
    print(f"  DT mask logits whose sigmoid slope is nonzero in fp32 (dt_live_share): step 1 {pct(live[0], 2)}, step 10"
          f" {pct(live[9], 2)}, step 40 {pct(live[-1], 2)}; alpha {R['dt']['steps'][0]['dt_alpha']:,.0f} -> "
          f"{R['dt']['steps'][-1]['dt_alpha']:,.0f}")
    sr = R["lora"]["summary"]["lora"].get("sync_retained")
    if sr:
        print(f"  LoRA's share of the update the bf16 merge keeps (lora_sync_retained, logged at every sync): step 1"
              f" {pct(sr['first'], 0)}, step 40 {pct(sr['last'], 0)}, min {pct(sr['min'], 0)} (floor {pct(sr['floor'], 0)})")
    print("  fp32 master copies of the trained values: " + ", ".join(
        f"{arm} {R[arm]['summary'].get('fp32_master_params', 0):,}" for arm in ARMS))
    r1 = {arm: R[arm]["steps"][0]["rollout_tokens_per_s"] for arm in ARMS}
    print("  vLLM rollout rate at step 1, one container per arm (same weights for full and lora): "
          + ", ".join(f"{arm} {v:,.0f} tok/s" for arm, v in r1.items())
          + f"; highest / lowest {max(r1.values()) / min(r1.values()):.3f}")

    print("\n== time per step on one 24 GB cloud GPU (median over 40 steps, seconds)")
    med = {}
    for arm in ARMS:
        rows = R[arm]["steps"]
        parts = {k: st.median(r["times_s"][k] for r in rows) for k in ("rollout", "reward", "old_logprobs", "train", "sync")}
        med[arm] = {"step": st.median(r["step_s"] for r in rows), **parts,
                    "method": st.median(r["times_s"]["old_logprobs"] + r["times_s"]["train"] + r["times_s"]["sync"]
                                        for r in rows)}
        print(f"  {arm}: step {med[arm]['step']:.1f} = " + ", ".join(f"{k} {v:.1f}" for k, v in parts.items())
              + f" | rollout {st.median(r['rollout_tokens_per_s'] for r in rows):,.0f} tok/s,"
                f" {st.median(r['sampled_tokens'] for r in rows):,.0f} tokens/step,"
                f" slowest sync {max(r['times_s']['sync'] for r in rows):.3f}")
    print("  per kept completion token (old log-probs and the update run on the groups with mixed rewards only),"
          " median over steps, microseconds:")
    per = {}
    for arm in ARMS:
        rows = R[arm]["steps"]
        per[arm] = {k: st.median(f(r) / r["tokens"] * 1e6 for r in rows) for k, f in (
            ("old_logprobs", lambda r: r["times_s"]["old_logprobs"]), ("update", lambda r: r["times_s"]["train"]),
            ("method", lambda r: r["times_s"]["old_logprobs"] + r["times_s"]["train"] + r["times_s"]["sync"]))}
        print(f"    {arm}: kept tokens/step median {st.median(r['tokens'] for r in rows):,.0f};"
              + ", ".join(f" {k} {v:.1f}" for k, v in per[arm].items()))
    tot = {arm: sum(r["times_s"]["old_logprobs"] + r["times_s"]["train"] + r["times_s"]["sync"] for r in R[arm]["steps"])
           / sum(r["tokens"] for r in R[arm]["steps"]) for arm in ARMS}
    print("  by totals (sum of method time over sum of kept tokens): " + ", ".join(
        f"{arm} vs full {less(1 - tot[arm] / tot['full'])}" for arm in ("lora", "dt")))
    full_m = max(r["peak_torch_gb"] for r in R["full"]["steps"])
    for arm in ("lora", "dt"):
        print(f"  {arm} vs full, per kept token: old log-probs {less(1 - per[arm]['old_logprobs'] / per['full']['old_logprobs'])},"
              f" update {less(1 - per[arm]['update'] / per['full']['update'])}, old log-probs + update + sync"
              f" {less(1 - per[arm]['method'] / per['full']['method'])}")
    for arm in ("lora", "dt"):
        m_ = max(r["peak_torch_gb"] for r in R[arm]["steps"]) / full_m
        print(f"  {arm} vs full: step time {less(1 - med[arm]['step'] / med['full']['step'])}, update"
              f" {less(1 - med[arm]['train'] / med['full']['train'])}, old log-probs + update + sync"
              f" {less(1 - med[arm]['method'] / med['full']['method'])}, peak memory {less(1 - m_)}")

    print("\n== memory (peak torch memory of the arm's process; the colocated vLLM engine runs in it) and what the method"
          " stores")
    scr = json.loads((ev / "screen1_screen.json").read_text())
    print(f"  the screen (same process layout, vLLM at {R['full']['cfg']['train']['vllm']['gpu_memory_utilization']:.0%}"
          f" as in the arms, no training) peaked at {scr['peak_torch_gb']} GB")
    for arm in ARMS:
        s = R[arm]["summary"]
        peak = max(r["peak_torch_gb"] for r in R[arm]["steps"])
        if arm == "full":
            store = f"all {s['trainable_params']:,} weights, {2 * s['trainable_params'] / 1e6:,.0f} MB in bf16"
        elif arm == "lora":
            store = (f"adapter {s['trainable_params']:,} values, {2 * s['trainable_params'] / 1e6:.1f} MB in bf16"
                     f" ({s['lora']['adapter_bytes_fp32'] / 1e6:.1f} MB in fp32), computed from the count (no adapter"
                     f" file was saved)")
        else:
            fin = s["deletion_tuning"]["deletion_final"]
            store = (f"mask over {fin['targeted']:,} gate weights: {fin['targeted'] / 8 / 1e6:.1f} MB as a packed"
                     f" bitmap, {4 * fin['deleted'] / 1e6:.2f} MB as int32 indices of the {fin['deleted']:,} deleted"
                     f" weights (the paper's released 0.5B mask file: {PAPER_05B_MASK_MB} MB)")
        print(f"  {arm}: peak {peak:.1f} GB | stores {store}")

    d = R["dt"]["summary"]["deletion_tuning"]
    rows = R["dt"]["steps"]
    print("\n== Deletion Tuning mask")
    for tag, k in (("start", "deletion_at_init"), ("end", "deletion_final")):
        x = d[k]
        print(f"  {tag}: {x['deleted']:,} of {x['targeted']:,} gate weights deleted = {100 * x['deleted_frac_of_targeted']:.4f}%"
              f" ({100 * x['deleted_frac_of_all_weights']:.4f}% of all {x['model_weights']:,} weights)")
    fl = [r["dt_newly_deleted"] + r["dt_restored"] for r in rows]
    print("  per-step flips by 10-step block: " + " / ".join(f"{sum(fl[i:i + 10]):,}" for i in range(0, 40, 10))
          + f" ({pct(sum(fl[:10]) / sum(fl), 0)} in steps 1-10)")
    print(f"  per-step flips summed over 40 steps (a weight can flip more than once): "
          f"{sum(r['dt_newly_deleted'] for r in rows):,} to deleted, {sum(r['dt_restored'] for r in rows):,} back;"
          f" net {d['deletion_final']['deleted'] - d['deletion_at_init']['deleted']:+,}; alpha"
          f" {rows[0]['dt_alpha']:,.0f} at step 1 -> {rows[-1]['dt_alpha']:,.0f} at step 40; mask logits changed:"
          f" {pct(R['dt']['summary']['trainable_weight_change']['share_changed'])}")

    print("\n== weight sync check (sampler vs trainer k3: before the change / unsynced / synced / restored)")
    for arm in ARMS:
        c = R[arm]["summary"]["vllm_sync_check"]
        vals = [v for k, v in c.items() if isinstance(v, float)]
        print(f"  {arm}: ok {c['ok']} | " + " / ".join(f"{v:.4f}" for v in vals)
              + f" | unsynced/synced {vals[1] / vals[2]:,.0f}x, synced/before {vals[2] / vals[0]:.1f}x")

    print(f"\n== screen (the first run's, on pool v1: base model, first {scr['n']:,} training problems x {scr['k']}"
          f" samples; the 437 problems used here are its kept problems that are in the post-#914 pool)")
    print(f"  passes histogram {scr['histogram']}; kept (1 to {scr['k'] - 1} of {scr['k']}): {scr['mixed']};"
          f" pass rate {pct(scr['pass_rate'])}; cut off at max_new {pct(scr['truncated'])}; mean {scr['mean_tokens']} tokens")

    spend = [json.loads(x) for x in (ev / "spend.jsonl").read_text().splitlines()]
    print("\n== Modal cost (USD; in-container seconds x a 24 GB GPU + 4 CPU + 16 GiB list price; start-up and the weights"
          " download not counted)")
    print(f"  {RUN} per arm: " + ", ".join(f"{arm} {R[arm]['call']['usd']:.2f} ({R[arm]['call']['seconds'] / 3600:.2f} h)"
                                         for arm in ARMS))
    by_kind = {}
    for x in spend:
        by_kind[x["kind"]] = by_kind.get(x["kind"], 0) + x["usd"]
    est = sum(x["usd"] for x in spend if "estimate" in x.get("note", "") or "killed" in x["kind"])
    print(f"  all runs: {sum(x['usd'] for x in spend):.2f}, of which {est:.2f} estimated (runs stopped before they"
          f" reported) (" + ", ".join(f"{k} {v:.2f}" for k, v in by_kind.items() if abs(v) > 1e-9) + ")")

    if a.v3_drop_list:
        flagged = {x["doc_id"]: x["item_ids"] for x in json.loads(a.v3_drop_list.read_text())["flagged_docs"]}
        print(f"\n== Team 9 v3 check (#909) flags in {a.v3_drop_list.name} ({len(flagged)} docs)")
        for name in ("train_ids_screened.txt", "heldout_ids.txt"):
            ids = set((ev / name).read_text().split())
            hit = sorted(ids & set(flagged))
            items = sorted({i.split(":")[0] for d_ in hit for i in flagged[d_]})
            print(f"  {name} ({len(ids)}): {len(hit)} flagged, benchmarks {items}")


if __name__ == "__main__":
    main()
