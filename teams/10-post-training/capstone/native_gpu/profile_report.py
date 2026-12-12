"""Build the V3-PT-010 profile of one rl_job_v1 run from its own files (rl/metrics.jsonl, step jsons, the run folder manifest), through
capstone/native_profile.build_profile; add p50/p95 step time, useful-token and trained-target rates, peak memory, and the start costs.

    python profile_report.py OUTDIR LABEL DECODER DEVICE_LABEL [DECLARATION.json] > profile_LABEL.json

The workload identity is DERIVED from the run's own artifacts (checkpoint content, codec and template pins, the ordered task cohort and its prompt
content, the verifier and stop protocol, the full semantic config) and recorded in OUTDIR/run_identity.json. DECLARATION.json is optional: its
`thresholds` are the quality and retention thresholds (policy, required there or in the train config), and any identity field it also states is only
CHECKED against the derived one; a disagreement refuses before a profile is made.
"""
"""Build the V3-PT-010 profile of one rl_job_v1 run from its own files (rl/metrics.jsonl, step jsons, the run's own configuration), through
capstone/native_profile.build_profile; add p50/p95 step time, useful-token and trained-target rates, peak memory, and the start costs.

    python profile_report.py OUTDIR LABEL DECODER DEVICE_LABEL [DECLARATION.json] > profile_LABEL.json

The workload identity is SEALED by the job before the trainer is dispatched (OUTDIR/run_identity.json; native_profile.seal_run_identity) from the run's own
configuration: its adapter configuration and the run folder that names (model dimensions and vocabularies), the selected task file and cohort, the
checkpoint, the codec pins and the template. This collector only VERIFIES it: a folder with no sealed identity, artifacts that changed since the seal,
a completion record that does not name it, or a missing selected task file refuses. Nothing is read from a home folder. DECLARATION.json is optional:
its `thresholds` are the quality and retention thresholds (policy, required there or in the train config), and any identity field it also states is
only CHECKED against the sealed one.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_profile as npf  # noqa: E402

out, label, decoder, device_label = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
rows = [json.loads(l) for l in (out / "rl" / "metrics.jsonl").read_text().splitlines() if l.strip()]
steps = [r for r in rows if "times_s" in r]
cfg = json.loads(json.dumps(__import__("yaml").safe_load((out / "rl_config.yaml").read_text())))
declaration = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else {}
ident = npf.verify_run_identity(out, cfg, declaration.get("thresholds"), declaration)
if decoder != ident["decoder"]:    # V9-PT-002: the decoder label must be the one the run's own train config selected
    raise SystemExit(f"decoder {decoder!r} is not the run's own train.sampler {ident['decoder']!r}: refusing")
chosen = ident["selected_model"]
model = chosen["model"]
plen_min, plen_max, plen_mean = ident["prompt_tokens_min_max_mean"]
step_s = [r["step_s"] for r in steps]
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]  # nearest rank over the measured steps
rss = out / "peak_rss.json"        # written by run_rl.py at exit: the process's peak resident set, for a run on a device without an allocator record
counts = npf.counts_from_steps(steps, json.loads(rss.read_text())["peak_gib"] if rss.is_file() else None)          # raises for no update, no trained target or no measured memory: no invented positive numbers
sampled = sum(r["sampled_tokens"] for r in steps)
state_s = sum(json.loads(l)["state_saved"]["write_s"] for l in (out.parent / f"{out.name}.log").read_text().splitlines() if l.startswith('{"state_saved"')) \
    if (out.parent / f"{out.name}.log").exists() else 0.0
phases = npf.phases_from_run(out, steps, state_s)
outer = json.loads((out / "summary.json").read_text())["outer_wall_seconds"]
steps_total = sum(step_s)
profile_in = {
    "valid_vocab_size": chosen["valid_vocab_size"], "head_vocab_size": chosen["head_vocab_size"], "model": model,
    "compute_dtype": cfg["train"].get("autocast", "fp32"), "storage_dtype": ident["labels"]["storage_dtype"], "context": chosen["context"],
    "prompt_tokens": plen_max, "action_tokens": cfg["train"]["max_new"], "groups": cfg["train"]["prompts_per_step"], "k": cfg["train"]["k"],
    "decoder": decoder, "verifier": ident["labels"]["verifier"], "optimizer": ident["labels"]["optimizer"],
    "device": device_label, "phases_s": phases, "outer_wall_s": outer, **{k: v for k, v in counts.items() if k != "peak_memory_kind"},
    "workload": ident["workload"], "workload_source": ident["workload_source"], "run_identity": ident["run_identity"],
    "controls": npf.controls_from_train(cfg["train"]),
}
prof = npf.build_profile(profile_in)
extra = {"label": label, "prompt_tokens_min_max_mean": [plen_min, plen_max, plen_mean],
         "steps": len(steps), "updates": counts["updates"], "optimizer_steps": counts["optimizer_steps"], "rollout_rounds": counts["rollout_rounds"],
         "learner_target_exposures": counts["learner_target_exposures"], "step_s_p50": q(step_s, 0.5), "step_s_p95": q(step_s, 0.95), "step_s_first": step_s[0],
         "step_s_median_after_first": statistics.median(step_s[1:]) if len(step_s) > 1 else None,
         "useful_action_tokens": sampled, "trained_target_tokens": counts["accepted_target_tokens"],
         "useful_action_tokens_per_s_of_steps": round(sampled / steps_total, 1),
         "trained_targets_per_s_of_steps": round(counts["accepted_target_tokens"] / steps_total, 1),
         "useful_action_tokens_per_paid_s": round(sampled / prof["paid_seconds"], 1),
         "trained_targets_per_paid_s": round(counts["accepted_target_tokens"] / prof["paid_seconds"], 1),
         "rollout_tokens_per_s_median": statistics.median(r["rollout_tokens_per_s"] for r in steps),
         "state_write_s": state_s, "outer_wall_s": outer, "adapter_config_s": phases["config"], "residual_overhead_s": phases["overhead"],
         "peak_memory_gib": counts["peak_memory_gib"], "peak_memory_kind": counts["peak_memory_kind"]}
print(json.dumps({"profile": prof, "measured": extra}, indent=1, default=str))
