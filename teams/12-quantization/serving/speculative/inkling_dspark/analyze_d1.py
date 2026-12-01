#!/usr/bin/env python3
"""D1 analysis: reads the LOCAL files <data>/d1_{alone_1,alone_2,dspark_3}.json written by run_d1_chat.py (token ids, text,
top-2 log-probabilities; never commit them) and the A3 result file, and writes NUMBERS ONLY (no text, no token ids) to --out.
    python analyze_d1.py --data <local dir> --a3 results/a3_dspark_fixed_order.json --out results/d1_dspark_divergence.json"""
import argparse, hashlib, json, math, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--a3", required=True); ap.add_argument("--out", required=True)
args = ap.parse_args()
OUT = args.out
assert not os.path.exists(OUT), "refusing to overwrite " + OUT
L = {m: json.load(open(f"{args.data}/d1_{m}.json")) for m in ["alone_1", "alone_2", "dspark_3"]}
ids = [r["id"] for r in L["alone_1"]["per_prompt"]]
for m in L: assert [r["id"] for r in L[m]["per_prompt"]] == ids
def sha_ids(x): return hashlib.sha256((",".join(map(str, x))).encode()).hexdigest()
def sha_text(r): return hashlib.sha256(((r["reasoning_content"] or "") + "\x00" + (r["content"] or "")).encode()).hexdigest()
def gap_at(r, p):
    t = r["top2"][p]; (i1, l1), (i2, l2) = t[0], t[1]
    return dict(top1_logprob=l1, top2_logprob=l2, gap_nats=l1 - l2, p1=math.exp(l1), p2=math.exp(l2),     # no token ids are stored
                chosen_is=("top1" if r["ids"][p] == i1 else "top2" if r["ids"][p] == i2 else "outside_top2"))
def allgaps(r): return np.array([t[0][1] - t[1][1] for t in r["top2"]])
ALLG = {}
def pooled_gaps(m):
    if m not in ALLG: ALLG[m] = np.concatenate([allgaps(r) for r in L[m]["per_prompt"]])
    return ALLG[m]
def compare(a, b, ma, mb):
    ia, ib = a["ids"], b["ids"]; n = min(len(ia), len(ib))
    p = next((i for i in range(n) if ia[i] != ib[i]), None)
    if p is None and len(ia) == len(ib): return dict(identical=True)
    if p is None: return dict(identical=False, kind="one output is a prefix of the other", first_diff_pos=n, n_a=len(ia), n_b=len(ib))
    ga, gb = gap_at(a, p), gap_at(b, p); aa, ab = allgaps(a), allgaps(b)
    # does each path rank the other path's token in its top-2?
    cross_a = next((l for i, l in a["top2"][p] if i == ib[p]), None); cross_b = next((l for i, l in b["top2"][p] if i == ia[p]), None)
    return dict(identical=False, kind="token differs", first_diff_pos=p, n_a=len(ia), n_b=len(ib), a=ga, b=gb,
                other_token_in_a_top2=cross_a is not None, other_token_in_b_top2=cross_b is not None,
                frac_positions_with_smaller_gap_a=float((pooled_gaps(ma) < ga["gap_nats"]).mean()), frac_positions_with_smaller_gap_b=float((pooled_gaps(mb) < gb["gap_nats"]).mean()), n_positions_with_smaller_gap_a=int((pooled_gaps(ma) < ga["gap_nats"]).sum()), n_positions_with_smaller_gap_b=int((pooled_gaps(mb) < gb["gap_nats"]).sum()), n_positions_pooled=int(len(pooled_gaps(ma))))
def prefix_logprob_diff(a, b):  # chosen-token logprob over the common identical prefix
    ia, ib = a["ids"], b["ids"]; n = min(len(ia), len(ib)); p = next((i for i in range(n) if ia[i] != ib[i]), n)
    if p == 0: return None
    d = np.abs(np.array(a["logprob"][:p]) - np.array(b["logprob"][:p])); return dict(n=p, max_abs=float(d.max()), n_bitwise_different=int((d > 0).sum()))
res = dict(prompts=ids, note="numbers only: no text and no token ids (hashes of them are kept); the raw files of run_d1_chat.py are local and not for commit", per_prompt=[], summary={})
pairs = [("alone_1", "alone_2"), ("alone_1", "dspark_3"), ("alone_2", "dspark_3")]
for k, pid in enumerate(ids):
    R = {m: L[m]["per_prompt"][k] for m in L}
    e = dict(id=pid, category=R["alone_1"]["category"], prompt_tokens=R["alone_1"]["prompt_tokens"],
             n_tokens={m: len(R[m]["ids"]) for m in R}, completion_tokens={m: R[m]["completion_tokens"] for m in R}, finish_reason={m: R[m]["finish_reason"] for m in R},
             ids_sha256={m: sha_ids(R[m]["ids"]) for m in R}, text_sha256={m: sha_text(R[m]) for m in R},
             draft_n=R["dspark_3"]["draft_n"], draft_n_accepted=R["dspark_3"]["draft_n_accepted"])
    for a, b in pairs:
        e[f"{a}_vs_{b}"] = compare(R[a], R[b], a, b)
        e[f"{a}_vs_{b}"]["prefix_chosen_logprob_diff"] = prefix_logprob_diff(R[a], R[b])
    res["per_prompt"].append(e)
S = res["summary"]
for a, b in pairs:
    key = f"{a}_vs_{b}"; d = [e for e in res["per_prompt"] if not e[key]["identical"]]
    S[key] = dict(n_prompts=len(ids), n_identical=len(ids) - len(d), differing=[e["id"] for e in d])
# gap statistics over all positions of alone_1 (reference for 'near tie')
allg = np.concatenate([allgaps(r) for r in L["alone_1"]["per_prompt"]])
S["alone_1_all_positions_gap_nats"] = dict(n=int(len(allg)), median=float(np.median(allg)), p10=float(np.percentile(allg, 10)), p05=float(np.percentile(allg, 5)), p01=float(np.percentile(allg, 1)), min=float(allg.min()),
                                          frac_below_0p1=float((allg < 0.1).mean()), frac_below_0p5=float((allg < 0.5).mean()))
a3 = json.load(open(args.a3))["runs"]
a3alone = next(r for r in a3 if r["mode"] == "alone")["per_prompt"]; a3d = next(r for r in a3 if r["mode"] == "dspark:default")["per_prompt"]
S["same_text_as_A3"] = dict(alone_1=sum(sha_text(r) == q["text_sha256"] for r, q in zip(L["alone_1"]["per_prompt"], a3alone)), alone_2=sum(sha_text(r) == q["text_sha256"] for r, q in zip(L["alone_2"]["per_prompt"], a3alone)),
                           dspark_3=sum(sha_text(r) == q["text_sha256"] for r, q in zip(L["dspark_3"]["per_prompt"], a3d)), of=len(ids))
S["alone_runs_bitwise_logprobs"] = dict(prompts_with_any_logprob_difference=sum(any(x != y for x, y in zip(r1["logprob"], r2["logprob"])) or any(t1 != t2 for t1, t2 in zip(r1["top2"], r2["top2"])) for r1, r2 in zip(L["alone_1"]["per_prompt"], L["alone_2"]["per_prompt"])))
S["dspark_totals"] = dict(draft_n=sum(e["draft_n"] or 0 for e in res["per_prompt"]), accepted=sum(e["draft_n_accepted"] or 0 for e in res["per_prompt"]))
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(S, indent=1))
for e in res["per_prompt"]:
    for key in ["alone_1_vs_alone_2", "alone_1_vs_dspark_3", "alone_2_vs_dspark_3"]:
        c = e[key]
        if not c["identical"]:
            print(e["id"], key, c["kind"], "pos", c["first_diff_pos"], "n", c["n_a"], c["n_b"], *( [f"gap_a={c['a']['gap_nats']:.4f} gap_b={c['b']['gap_nats']:.4f} chosen {c['a']['chosen_is']}/{c['b']['chosen_is']} n_smaller {c['n_positions_with_smaller_gap_a']}/{c['n_positions_with_smaller_gap_b']} of {c['n_positions_pooled']} other_in_top2 {c['other_token_in_a_top2']}/{c['other_token_in_b_top2']} prefix_lp_diff {c['prefix_chosen_logprob_diff']}"] if c["kind"]=="token differs" else []))
