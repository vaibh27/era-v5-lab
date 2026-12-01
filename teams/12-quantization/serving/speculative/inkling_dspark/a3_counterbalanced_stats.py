#!/usr/bin/env python3
"""Statistics for the counterbalanced A3 file (CPU, seconds): speed-up against the model alone pooled over the three rounds,
a 95% interval from a paired bootstrap over prompts and rounds, the per-round values, a position effect (does the same mode
run faster or slower by position in the round?), acceptance and the same-text counts.
    python a3_counterbalanced_stats.py --a3 results/a3_counterbalanced.json [--fixed results/a3_dspark_fixed_order.json]
        --out results/a3_counterbalanced_stats.json
Design (run_a3_counterbalanced.py): 3 rounds x 3 modes, a Latin square, so each mode runs once in each position and each round
has all three modes. Speeds are aggregate tokens per second = total generated tokens / total decode time (the server's
`predicted_ms`) over the 20 prompts of a launch. The speed-up of a mode is its aggregate over the three rounds divided by the
model alone's over the same three rounds (a ratio of pooled sums); the per-round speed-up uses the alone launch of that round.
Bootstrap (10,000 resamples, seed 1, 2.5 / 97.5 percentiles): each resample draws 20 prompts and 3 rounds with replacement,
independently, and takes all (round, prompt) cells of that grid, the same cells for every mode (paired). That puts the
run-to-run variation (three rounds) into the interval as well as the choice of prompts. `ci95_prompts_only` resamples the
prompts only, the rounds as they ran (what the fixed-order file's interval did).
Position effect: for each mode, the speed of each of its three launches divided by the mean of its three launches, then the
mean over the three modes by position (so 1.00 means the average speed); the ratios position 2 / 1 and 3 / 1 get a prompt
bootstrap. The round effect is computed the same way. In a Latin square position and round are not mixed up with mode, but
each mode-position cell is one launch, so the three values behind each mean are listed too."""
import argparse, json
import numpy as np

B = 10000
SEED = 1
DRAFT_MODES = ("dspark:default", "dspark:7")


def _grid(data):
    """Arrays over (round, prompt) per mode: tokens, decode ms, wall s, drafted, accepted; prompts in the stored (id) order."""
    rounds = data["design"]["rounds"]
    by = {(l["round"], l["mode"]): l for l in data["launches"]}
    ids = [x["id"] for x in by[(1, rounds[0][0])]["per_prompt"]]
    cat = [x["category"] for x in by[(1, rounds[0][0])]["per_prompt"]]
    g = {}
    for mode in rounds[0]:
        t, s, w, d, a, sha = [], [], [], [], [], []
        for r in range(1, len(rounds) + 1):
            pp = by[(r, mode)]["per_prompt"]
            assert [x["id"] for x in pp] == ids, (r, mode)
            t.append([x["generated_tokens"] for x in pp]); s.append([x["predicted_ms"] for x in pp]); w.append([x["wall_s"] for x in pp])
            d.append([x.get("draft_n") or 0 for x in pp]); a.append([x.get("draft_n_accepted") or 0 for x in pp])
            sha.append([x["text_sha256"] for x in pp])
        g[mode] = dict(T=np.array(t, float), S=np.array(s, float), W=np.array(w, float), D=np.array(d, float), A=np.array(a, float), sha=sha)
    pos = {(l["round"], l["mode"]): l["position"] for l in data["launches"]}
    return by, ids, cat, g, pos


def _tps(T, S, axis=None):
    return T.sum(axis=axis) / (S.sum(axis=axis) / 1000)


def verify_steps(launches):
    """Tokens per verify step = 1 + accepted drafts per step, and drafted tokens per step. llama-server prints 'mean len' (that
    first number) per request; the steps of a request are recovered as accepted / (mean len - 1)."""
    acc = steps = drafted = 0.0
    for l in launches:
        for x in l["per_prompt"]:
            if x["mean_len"] > 1:
                acc += x["draft_n_accepted"]; steps += x["draft_n_accepted"] / (x["mean_len"] - 1); drafted += x["draft_n"]
    return 1 + acc / steps, drafted / steps


def stats(data, fixed=None):
    rounds = data["design"]["rounds"]; R = len(rounds)
    by, ids, cat, g, pos = _grid(data)
    N = len(ids)
    rng = np.random.default_rng(SEED)
    ii = rng.integers(0, N, (B, N)); rr = rng.integers(0, R, (B, R))
    chat = np.array([c == "chat" for c in cat])
    out = dict(setup=dict(prompts=N, rounds=R, max_tokens=data["max_tokens"], round_modes=rounds, prompt_order_seed=data["design"]["prompt_order_seed"],
                          warmup_prompt=data["design"]["warmup_prompt"], bootstrap_resamples=B, bootstrap_seed=SEED,
                          bootstrap="prompts and rounds drawn independently with replacement; the same (round, prompt) cells for every mode"))
    # ----------------------------------------------------------------------------------------------- per launch
    launches = []
    for l in data["launches"]:
        pp = l["per_prompt"]; T = np.array([x["generated_tokens"] for x in pp], float); S = np.array([x["predicted_ms"] for x in pp])
        e = dict(round=l["round"], position=l["position"], mode=l["mode"], agg_gen_tps=float(_tps(T, S)), generated_tokens=int(T.sum()),
                 wall_s_total=float(sum(x["wall_s"] for x in pp)), warmup_gen_tps=l["warmup"]["gen_tps"], load_s=l["load_s"])
        alone = by[(l["round"], "alone")]["per_prompt"]
        e["same_text_as_alone_same_round"] = sum(x["text_sha256"] == y["text_sha256"] for x, y in zip(pp, alone))
        if l["mode"] != "alone":
            e["drafted"] = sum(x["draft_n"] for x in pp); e["accepted"] = sum(x["draft_n_accepted"] for x in pp)
            e["accept_rate_per_drafted"] = e["accepted"] / e["drafted"]
            e["mean_accepted_length_per_verify_step"] = verify_steps([l])[0]
        launches.append(e)
    out["launches"] = launches
    # ----------------------------------------------------------------------------------------------- per mode
    A = g["alone"]
    alone_pooled = float(_tps(A["T"], A["S"]))
    first_alone_sha = None
    if fixed is not None:
        first_alone_sha = {x["id"]: x["text_sha256"] for x in next(r for r in fixed["runs"] if r["mode"] == "alone")["per_prompt"]}
    modes = []
    for mode in rounds[0]:
        M = g[mode]
        e = dict(mode=mode, agg_gen_tps_pooled=float(_tps(M["T"], M["S"])),
                 agg_gen_tps_by_round=[float(_tps(M["T"][r], M["S"][r])) for r in range(R)],
                 agg_gen_tps_by_position=[None] * R,
                 agg_gen_tps_chat=float(_tps(M["T"][:, chat], M["S"][:, chat])), agg_gen_tps_reason=float(_tps(M["T"][:, ~chat], M["S"][:, ~chat])),
                 wall_s_total_by_round=[float(M["W"][r].sum()) for r in range(R)])
        for r in range(R):
            e["agg_gen_tps_by_position"][pos[(r + 1, mode)] - 1] = e["agg_gen_tps_by_round"][r]
        if mode != "alone":
            sp = float(_tps(M["T"], M["S"]) / _tps(A["T"], A["S"]))
            num = M["T"][rr[:, :, None], ii[:, None, :]].sum((1, 2)) / M["S"][rr[:, :, None], ii[:, None, :]].sum((1, 2))
            den = A["T"][rr[:, :, None], ii[:, None, :]].sum((1, 2)) / A["S"][rr[:, :, None], ii[:, None, :]].sum((1, 2))
            bs = num / den
            bp = (M["T"][:, ii].sum((0, 2)) / M["S"][:, ii].sum((0, 2))) / (A["T"][:, ii].sum((0, 2)) / A["S"][:, ii].sum((0, 2)))
            by_round = [float(_tps(M["T"][r], M["S"][r]) / _tps(A["T"][r], A["S"][r])) for r in range(R)]
            e.update(speedup=sp, speedup_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     speedup_ci95_prompts_only=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
                     speedup_by_round=by_round, speedup_by_round_min_max=[min(by_round), max(by_round)],
                     speedup_chat=float(_tps(M["T"][:, chat], M["S"][:, chat]) / _tps(A["T"][:, chat], A["S"][:, chat])),
                     speedup_reason=float(_tps(M["T"][:, ~chat], M["S"][:, ~chat]) / _tps(A["T"][:, ~chat], A["S"][:, ~chat])),
                     wall_clock_ratio_alone_over_mode=float(A["W"].sum() / M["W"].sum()),
                     drafted=int(M["D"].sum()), accepted=int(M["A"].sum()), accept_rate_per_drafted=float(M["A"].sum() / M["D"].sum()),
                     accept_rate_by_round=[float(M["A"][r].sum() / M["D"][r].sum()) for r in range(R)],
                     accept_rate_chat=float(M["A"][:, chat].sum() / M["D"][:, chat].sum()), accept_rate_reason=float(M["A"][:, ~chat].sum() / M["D"][:, ~chat].sum()),
                     mean_accepted_length_per_verify_step=verify_steps([by[(r, mode)] for r in range(1, R + 1)])[0],
                     drafted_per_verify_step=verify_steps([by[(r, mode)] for r in range(1, R + 1)])[1])
            same = [[M["sha"][r][i] == A["sha"][r][i] for i in range(N)] for r in range(R)]
            e["same_text_as_alone_by_round"] = [int(sum(s)) for s in same]
            e["differing_prompts_by_round"] = [[ids[i] for i in range(N) if not s[i]] for s in same]
            allsame = [i for i in range(N) if all(same[r][i] for r in range(R))]
            e["prompts_same_text_in_every_round"] = len(allsame)
            e["speedup_same_text_prompts_only"] = float(_tps(M["T"][:, allsame], M["S"][:, allsame]) / _tps(A["T"][:, allsame], A["S"][:, allsame]))
        else:
            e["same_text_across_rounds"] = int(sum(len({A["sha"][r][i] for r in range(R)}) == 1 for i in range(N)))
            if first_alone_sha is not None:
                e["same_text_as_fixed_order_alone_by_round"] = [int(sum(A["sha"][r][i] == first_alone_sha[ids[i]] for i in range(N))) for r in range(R)]
        modes.append(e)
    out["modes"] = modes
    # ----------------------------------------------------------------------------------------------- position and round effect
    def launch_tps(Tm, Sm, r, sub):
        return Tm[r][sub].sum(-1) / (Sm[r][sub].sum(-1) / 1000)

    def effects(index_of):                                    # index_of(round, mode) -> 0-based position or round
        """Mean over modes, by index, of (speed of a launch) / (mean speed of that mode's launches); point and prompt bootstrap."""
        def run(sub):
            tot = {}
            for m, mode in enumerate(rounds[0]):
                v = np.array([launch_tps(g[mode]["T"], g[mode]["S"], r, sub) for r in range(R)])        # (R,) or (R, B)
                v = v / v.mean(axis=0)
                for r in range(R):
                    tot.setdefault(index_of(r + 1, mode), []).append(v[r])
            return [np.mean(tot[k], axis=0) for k in range(R)], tot
        pt, parts = run(slice(None))
        bt, _ = run(ii)
        res = dict(mean_normalised_speed=[float(x) for x in pt],
                   per_mode_normalised_speed=[{mode: float(parts[k][m]) for m, mode in enumerate(rounds[0])} for k in range(R)])
        for k in range(1, R):
            ratio = bt[k] / bt[0]
            res[f"ratio_{k + 1}_over_1"] = float(pt[k] / pt[0])
            res[f"ratio_{k + 1}_over_1_ci95_prompts"] = [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]
        return res
    out["position_effect"] = effects(lambda r, mode: pos[(r, mode)] - 1)
    out["round_effect"] = effects(lambda r, mode: r - 1)
    out["position_effect_per_mode"] = {mode: dict(agg_gen_tps_by_position=e["agg_gen_tps_by_position"],
                                                  ratio_3_over_1=e["agg_gen_tps_by_position"][2] / e["agg_gen_tps_by_position"][0])
                                       for mode, e in zip(rounds[0], modes)}
    out["alone_pooled_gen_tps"] = alone_pooled
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a3", required=True); ap.add_argument("--fixed", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.load(open(a.a3)); fixed = json.load(open(a.fixed)) if a.fixed else None
    res = stats(data, fixed)
    json.dump(res, open(a.out, "w"), indent=1)
    print("| mode | pooled tokens per second | speed-up [95% prompts and rounds] | per round | wall-clock ratio | drafted / accepted | accepted per drafted | tokens per verify step | same text as alone, by round |")
    print("|---|---|---|---|---|---|---|---|---|")
    for e in res["modes"]:
        if e["mode"] == "alone":
            print(f"| alone | {e['agg_gen_tps_pooled']:.2f} | 1 | 1 | 1 | | | 1 | |"); continue
        print(f"| {e['mode']} | {e['agg_gen_tps_pooled']:.2f} | {e['speedup']:.2f} [{e['speedup_ci95'][0]:.2f}, {e['speedup_ci95'][1]:.2f}] | "
              f"{' / '.join('%.2f' % x for x in e['speedup_by_round'])} | {e['wall_clock_ratio_alone_over_mode']:.2f} | {e['drafted']} / {e['accepted']} | "
              f"{100 * e['accept_rate_per_drafted']:.1f}% | {e['mean_accepted_length_per_verify_step']:.2f} | {' / '.join(str(x) for x in e['same_text_as_alone_by_round'])} |")
    pe = res["position_effect"]
    print("position effect (mean normalised speed by position 1, 2, 3):", [round(x, 3) for x in pe["mean_normalised_speed"]],
          "ratio 3/1", round(pe["ratio_3_over_1"], 3), [round(x, 3) for x in pe["ratio_3_over_1_ci95_prompts"]])


if __name__ == "__main__":
    main()
