#!/usr/bin/env python3
"""Statistics for the A3 result file (CPU, seconds): speed-up with a paired prompt-bootstrap interval, per category,
the end-to-end wall-clock ratio, the speed-up on the prompts whose text equals the model alone's, and (with --logs) the
mean number of tokens produced per verify step. Added as a follow-up to the A3 run.
    python a3_stats.py --a3 results/a3_dspark_fixed_order.json [--logs <folder of a3_server_*.log>] --out results/a3_stats.json
Prints a markdown table too. Bootstrap: resample the 20 prompts with replacement, the same prompts in every mode (paired),
10,000 resamples, seed 1, 2.5/97.5 percentiles; it does not include run-to-run noise (one server run per mode).
Mean accepted length per verify step = 1 + accepted drafts per verify step; llama-server prints 'mean len' per request, and
the number of steps of a request is recovered as accepted / (mean len - 1)."""
import argparse, json, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--a3", required=True); ap.add_argument("--logs", default=None); ap.add_argument("--out", required=True)
a = ap.parse_args()
A3 = json.load(open(a.a3)); runs = {r["mode"]: r for r in A3["runs"]}
al = runs["alone"]["per_prompt"]
n = len(al)
T0 = np.array([x["generated_tokens"] for x in al], float); S0 = np.array([x["predicted_ms"] for x in al], float)
rng = np.random.default_rng(1); B = 10000; ii = rng.integers(0, n, (B, n))
out = {"setup": dict(prompts=n, max_tokens=A3["max_tokens"], bootstrap_resamples=B, bootstrap_seed=1, one_run_per_mode=True,
                     mode_order=[r["mode"] for r in A3["runs"]])}
rows = []


def agg(pp, idx=None):
    t = np.array([x["generated_tokens"] for x in pp], float); s = np.array([x["predicted_ms"] for x in pp], float)
    if idx is not None: t, s = t[idx], s[idx]
    return t.sum(axis=-1) / (s.sum(axis=-1) / 1000)


def mean_len(path):
    L = [l for l in open(path) if "draft acceptance" in l and "mean len" in l]
    acc = steps = 0.0; per = []
    for l in L:
        m = re.search(r"\(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)", l)
        accepted, ln = int(m.group(1)), float(m.group(3))
        if ln > 1: acc += accepted; steps += accepted / (ln - 1)
        per.append(ln)
    return dict(requests=len(L), mean_len_aggregate=1 + acc / steps, mean_of_request_values=float(np.mean(per)))


for mode, r in runs.items():
    pp = r["per_prompt"]
    assert [x["id"] for x in pp] == [x["id"] for x in al]
    e = dict(mode=mode, generated_tokens=int(sum(x["generated_tokens"] for x in pp)), agg_gen_tps=float(agg(pp)),
             per_prompt_tps_min=min(x["gen_tps"] for x in pp), per_prompt_tps_max=max(x["gen_tps"] for x in pp),
             wall_s_total=sum(x["wall_s"] for x in pp), same_text_as_alone=r.get("same_text_as_alone"))
    if mode != "alone":
        T = np.array([x["generated_tokens"] for x in pp], float); S = np.array([x["predicted_ms"] for x in pp], float)
        sp = (T.sum() / S.sum()) / (T0.sum() / S0.sum())
        bs = (T[ii].sum(1) / S[ii].sum(1)) / (T0[ii].sum(1) / S0[ii].sum(1))
        e.update(speedup=float(sp), speedup_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 drafted=r["drafted"], accepted=r["accepted"], accept_rate_per_drafted=r["accept_rate"],
                 wall_clock_ratio_alone_over_mode=sum(x["wall_s"] for x in al) / sum(x["wall_s"] for x in pp))
        for cat in ("chat", "reason"):
            q = [x for x in pp if x["category"] == cat]; qa = [x for x in al if x["category"] == cat]
            e[f"agg_gen_tps_{cat}"] = float(agg(q)); e[f"speedup_{cat}"] = float(agg(q) / agg(qa)); e[f"accept_rate_{cat}"] = sum(x["draft_n_accepted"] for x in q) / sum(x["draft_n"] for x in q)
        same = [i for i, (x, y) in enumerate(zip(pp, al)) if x["text_sha256"] == y["text_sha256"]]
        e["speedup_same_text_prompts_only"] = float(agg(pp, same) / agg(al, same)); e["same_text_prompts"] = len(same)
        e["differing_prompts"] = [pp[i]["id"] for i in range(n) if i not in same]
        sps = np.array([x["gen_tps"] / y["gen_tps"] for x, y in zip(pp, al)])
        e["per_prompt_speedup_min_median_max"] = [float(sps.min()), float(np.median(sps)), float(sps.max())]
        if a.logs:
            e["mean_accepted_length_per_verify_step"] = mean_len(f"{a.logs}/a3_server_{mode.replace(':', '_')}.log")
    else:
        for cat in ("chat", "reason"): e[f"agg_gen_tps_{cat}"] = float(agg([x for x in al if x["category"] == cat]))
    rows.append(e)
out["modes"] = rows
json.dump(out, open(a.out, "w"), indent=1)
print("| mode (one run each) | aggregate tok/s | speed-up [95% prompt bootstrap] | chat | reason | wall-clock ratio | drafted / accepted | accepted per drafted | tokens per verify step | same text as alone |")
print("|---|---|---|---|---|---|---|---|---|---|")
for e in rows:
    if e["mode"] == "alone":
        print(f"| alone | {e['agg_gen_tps']:.2f} | 1 | 1 | 1 | 1 | | | 1 | 20/20 |"); continue
    ml = e.get("mean_accepted_length_per_verify_step")
    print(f"| {e['mode']} | {e['agg_gen_tps']:.2f} | {e['speedup']:.2f} [{e['speedup_ci95'][0]:.2f}, {e['speedup_ci95'][1]:.2f}] | {e['speedup_chat']:.2f} | {e['speedup_reason']:.2f} | "
          f"{e['wall_clock_ratio_alone_over_mode']:.2f} | {e['drafted']} / {e['accepted']} | {100 * e['accept_rate_per_drafted']:.1f}% | {('%.2f' % ml['mean_len_aggregate']) if ml else 'n/a'} | {e['same_text_as_alone']}/{n} |")
