"""Final-native post-training throughput profile (V3-PT-010): the record, its validation, and the matrix of EXISTING supported controls to measure.

A profile is measured on the actual model and device: valid and head vocabulary, model shape, compute and storage dtype, context, prompt and
action lengths, groups, decoder, verifier and optimizer, the phase seconds (warmup/compilation, sampling, verifier, rescoring, update, restart:
none may be dropped), accepted target tokens, complete updates, and peak memory. Rates are computed from the measured seconds. An extrapolation
or a product of component speedups is refused. Nothing here runs a model: the command plan below is what is run once the final checkpoint exists.

    python native_profile.py plan --dictionary-dir DIR --encoder FILE --out DIR
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

PHASES = ("warmup", "sample", "verify", "rescore", "update", "restart")
OPTIONAL_PHASES = ("config", "overhead")   # the adapter-config build, and whatever the outer run spent outside every named phase
PRE_RL_STEPS = ("env", "guard", "g5_source", "pins", "pool", "tricks", "sft", "rate", "plan")   # job steps before the RL step: start-up, not training
OUTER_TOLERANCE = 0.05
REQUIRED = ("valid_vocab_size", "head_vocab_size", "model", "compute_dtype", "storage_dtype", "context", "prompt_tokens", "action_tokens", "groups", "k",
            "decoder", "verifier", "optimizer", "device", "phases_s", "accepted_target_tokens", "updates", "peak_memory_gib")
DECODERS = ("policy", "g5_batch")


class ProfileError(ValueError):
    pass


def head_logits_gib(positions: int, head_vocab: int, bytes_per: int) -> float:
    """Memory of one logits tensor over `positions` positions at the head width (arithmetic, not a measured peak)."""
    return positions * head_vocab * bytes_per / 2**30


def build_profile(raw: dict) -> dict:
    for key in REQUIRED:
        if key not in raw or raw[key] is None:
            raise ProfileError(f"{key} is required")
    if "extrapolated_from" in raw or raw.get("measured") is False:
        raise ProfileError("a profile is measured on the chosen model and device; an extrapolation (for example from the B5 proxy) is not one")
    if not 0 < raw["valid_vocab_size"] <= raw["head_vocab_size"] or raw["valid_vocab_size"] == raw["head_vocab_size"]:
        raise ProfileError("valid_vocab_size must be below head_vocab_size (the padded-only columns exist) and positive")
    if raw["decoder"] not in DECODERS:
        raise ProfileError(f"decoder must be one of {DECODERS}")
    if raw["prompt_tokens"] + raw["action_tokens"] > raw["context"]:
        raise ProfileError("prompt_tokens + action_tokens exceed the context")
    for key in ("updates", "accepted_target_tokens"):
        if not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] <= 0:
            raise ProfileError(f"{key} must be a positive integer")
    if not isinstance(raw["peak_memory_gib"], (int, float)) or raw["peak_memory_gib"] <= 0:
        raise ProfileError("peak_memory_gib must be a positive measured number")
    phases = raw["phases_s"]
    for ph in PHASES:
        if ph not in phases:
            raise ProfileError(f"phases_s.{ph} is required: warmup, verifier, rescoring and restart costs stay visible")
        if not isinstance(phases[ph], (int, float)) or phases[ph] < 0:
            raise ProfileError(f"phases_s.{ph} must be a non-negative number of seconds")
    for ph in OPTIONAL_PHASES:
        if ph in phases and (not isinstance(phases[ph], (int, float)) or phases[ph] < 0):
            raise ProfileError(f"phases_s.{ph} must be a non-negative number of seconds")
    paid = float(sum(phases[p] for p in (*PHASES, *(q for q in OPTIONAL_PHASES if q in phases))))
    if paid <= 0:
        raise ProfileError("no paid seconds were measured")
    outer = raw.get("outer_wall_s")
    if outer is not None and (not isinstance(outer, (int, float)) or outer <= 0 or abs(paid - outer) > OUTER_TOLERANCE * outer):
        raise ProfileError(f"the phases add up to {paid:.1f} s but the outer wall clock is {outer} s (tolerance {OUTER_TOLERANCE:.0%}): "
                           "a phase is missing from the profile")
    return {**raw, "measured": True, "paid_seconds": paid, "accepted_tokens_per_paid_second": raw["accepted_target_tokens"] / paid,
            "updates_per_paid_second": raw["updates"] / paid,
            "head_logits_gib_1024": head_logits_gib(1024, raw["head_vocab_size"], 4)}


def counts_from_steps(rows: list[dict], process_peak_gib: float | None = None) -> dict:
    """updates, trained target tokens and peak memory of a run's step records. A run with no step, no optimizer update, no trained target or no measured
    memory is incomplete: it raises instead of returning an invented positive number (the collector used to coerce them to 1, 1 and 0.01)."""
    if not rows:
        raise ProfileError("no step was measured")
    updated = [r for r in rows if r.get("optimizer_stepped")]
    if not updated:
        raise ProfileError("no optimizer update was measured: the run is incomplete, not a profile")
    targets = sum(int(r.get("tokens") or 0) for r in updated)
    if targets <= 0:
        raise ProfileError("no trained target token was measured: the run is incomplete, not a profile")
    peaks = [r["peak_torch_gb"] for r in rows if isinstance(r.get("peak_torch_gb"), (int, float)) and not isinstance(r.get("peak_torch_gb"), bool)]
    if peaks and max(peaks) > 0:
        return {"updates": len(updated), "accepted_target_tokens": targets, "peak_memory_gib": max(peaks), "peak_memory_kind": "device allocator"}
    if isinstance(process_peak_gib, (int, float)) and not isinstance(process_peak_gib, bool) and process_peak_gib > 0:   # a run with no device (the trainer
        return {"updates": len(updated), "accepted_target_tokens": targets, "peak_memory_gib": float(process_peak_gib),   # records none): the process peak
                "peak_memory_kind": "process resident set"}
    raise ProfileError("no peak memory was measured: the run is incomplete, not a profile")


def phases_from_run(out, rows: list[dict], state_write_s: float) -> dict:
    """phases_s of one rl_job_v1 run from its own files: each job step's seconds (start-up: env, guard, pins, pool, tricks, rate, plan; the timed
    adapter_config build), the RL step's inner phases from its step records, the saved-state writes, and the model load, gate, screen and evaluation
    inside the RL step as warmup. `overhead` is the residual against summary.json's outer_wall_seconds (the job's monotonic clock over everything);
    phases that already exceed it are an error, so no phase can go missing or be counted twice."""
    out = Path(out)

    def seconds(name):
        f = out / f"{name}.json"
        if not f.is_file():
            return None
        return float(json.loads(f.read_text())["seconds"])
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").is_file() else {}
    outer = summary.get("outer_wall_seconds")
    if not isinstance(outer, (int, float)) or outer <= 0:
        raise ProfileError("summary.json has no outer_wall_seconds: run the job that records its outer wall clock")
    cfg, rl = seconds("adapter_config"), seconds("rl")
    if cfg is None:
        raise ProfileError("adapter_config.json is missing: the configuration build was not timed as its own step")
    if rl is None:
        raise ProfileError("rl.json is missing")
    inner = sum(float(r["step_s"]) for r in rows)
    start = sum(v for v in (seconds(n) for n in PRE_RL_STEPS) if v is not None)
    got = lambda k: round(sum(float(r["times_s"].get(k, 0.0)) for r in rows), 3)  # noqa: E731
    phases = {"warmup": round(start + max(0.0, rl - inner - state_write_s), 3), "config": round(cfg, 3), "sample": got("rollout"), "verify": got("reward"),
              "rescore": got("old_logprobs"), "update": got("train"), "restart": round(float(state_write_s), 3)}
    rest = outer - sum(phases.values())
    if rest < -OUTER_TOLERANCE * outer:
        raise ProfileError(f"the named phases add up to {sum(phases.values()):.1f} s, more than the outer wall clock {outer} s")
    phases["overhead"] = round(max(0.0, rest), 3)
    return phases


def matrix() -> list[dict]:
    """The small matrix of the existing supported controls: policy versus g5_batch, bounded sampler rows, micro rows and head checkpointing."""
    out = []
    for dec, rows, micro, ck in itertools.product(DECODERS, (32, 128), (1, 4), (False, True)):
        if dec == "policy" and rows != 128:
            continue          # sampler_max_rows only bounds g5_batch
        out.append({"decoder": dec, "sampler_max_rows": rows, "micro_rows": micro, "head_checkpoint": ck})
    return out


def plan_commands(dictionary_dir: str, encoder: str, out: str, extra: str = "") -> list[str]:
    cmds = []
    for i, c in enumerate(matrix()):
        cmds.append(f"python capstone/rl_job_v1.py --native-config native.yaml --sampler {c['decoder']} --sampler-max-rows {c['sampler_max_rows']} "
                    f"--micro-rows {c['micro_rows']}" + (" --head-checkpoint" if c["head_checkpoint"] else "") +
                    f" --out {out}/cell{i:02d} {extra}".rstrip() + f"   # native.yaml: dictionary_dir {dictionary_dir}, encoder {encoder}")
    return cmds


def blockers(model_checkpoint, dictionary_dir, encoder) -> list[str]:
    out = []
    if not model_checkpoint or not Path(model_checkpoint).is_file():
        out.append("final model checkpoint")
    if not Path(dictionary_dir).is_dir() or not any(Path(dictionary_dir).glob("MANIFEST.json")):
        out.append("dictionary_dir contents (MANIFEST.json)")
    if not Path(encoder).is_file():
        out.append("encoder binary")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--dictionary-dir", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-checkpoint")
    a = ap.parse_args(argv)
    b = blockers(a.model_checkpoint, a.dictionary_dir, a.encoder)
    print(json.dumps({"blockers": b, "commands": plan_commands(a.dictionary_dir, a.encoder, a.out)}, indent=1))
    return 2 if b else 0


if __name__ == "__main__":
    sys.exit(main())
