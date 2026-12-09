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
import hashlib
import json
import math
import re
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


def is_measure(x) -> bool:
    """A real finite number that is not a bool: the only thing a clock, a peak or a count may be."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def need_measure(name: str, x, positive: bool = False) -> float:
    if not is_measure(x) or x < 0 or (positive and x <= 0):
        raise ProfileError(f"{name} must be a finite {'positive' if positive else 'non-negative'} number, not {x!r}")
    return x


def need_count(name: str, x, minimum: int = 1) -> int:
    if not isinstance(x, int) or isinstance(x, bool) or x < minimum:
        raise ProfileError(f"{name} must be an integer of at least {minimum}, not {x!r}")
    return x


def head_logits_gib(positions: int, head_vocab: int, bytes_per: int) -> float:
    """Memory of one logits tensor over `positions` positions at the head width (arithmetic, not a measured peak)."""
    return positions * head_vocab * bytes_per / 2**30


WORKLOAD_VERSION = "native-workload/1"
WORKLOAD_HASHES = ("checkpoint_sha256", "dictionary_sha256", "encoder_sha256", "template_sha256", "task_split_sha256")
WORKLOAD_TEXT = ("verifier_version", "stop_protocol")
WORKLOAD_RECORDS = ("update_schedule", "thresholds")
ALLOWED_CONTROLS = ("sampler_max_rows", "micro_rows", "head_checkpoint")   # the performance controls two comparable profiles may differ in (plus the decoder)
DIMENSIONS = ("valid_vocab_size", "head_vocab_size", "context", "prompt_tokens", "action_tokens", "groups", "k")


def workload_digest(w: dict) -> str:
    return hashlib.sha256(json.dumps(w, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_workload(w, raw: dict) -> str:
    """The versioned work contract a promotion comparison needs: the checkpoint, dictionary, encoder and template identities, the ordered task split, the
    verifier and stop protocol, the prompt and action profile, the update schedule and the quality thresholds. Returns its digest."""
    if not isinstance(w, dict) or w.get("version") != WORKLOAD_VERSION:
        raise ProfileError(f"workload.version must be {WORKLOAD_VERSION!r}")
    for k in WORKLOAD_HASHES:
        if not isinstance(w.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", w[k]):
            raise ProfileError(f"workload.{k} must be a lowercase sha256 hex digest, not {w.get(k)!r}")
    for k in WORKLOAD_TEXT:
        if not isinstance(w.get(k), str) or not w[k].strip():
            raise ProfileError(f"workload.{k} is required")
    for k in WORKLOAD_RECORDS:
        if not isinstance(w.get(k), dict) or not w[k]:
            raise ProfileError(f"workload.{k} is required and must be a non-empty record")
    for k in ("prompt_tokens", "action_tokens"):
        need_count(f"workload.{k}", w.get(k))
        if w[k] != raw[k]:
            raise ProfileError(f"workload.{k} {w[k]} is not the profile's {k} {raw[k]}")
    return workload_digest(w)


def work_counters(raw: dict) -> dict:
    """The optional trainer counters: optimizer steps, rollout rounds, unique target tokens and learner target exposures (every optimizer pass over a
    target). All or none; they must agree with each other and with `updates`, so a repeated-epoch run cannot be reported as one update per round."""
    names = ("optimizer_steps", "rollout_rounds", "unique_target_tokens", "learner_target_exposures")
    if not any(k in raw for k in names):
        return {}
    for k in names:
        if k not in raw:
            raise ProfileError(f"{k} is required when any of {', '.join(names)} is given")
        need_count(k, raw[k])
    steps, rounds, uniq, expo = (raw[k] for k in names)
    if steps < rounds:
        raise ProfileError(f"optimizer_steps {steps} is below rollout_rounds {rounds}: every round that updates takes at least one step")
    if raw["updates"] != steps:
        raise ProfileError(f"updates {raw['updates']} must equal optimizer_steps {steps}")
    if uniq != raw["accepted_target_tokens"]:
        raise ProfileError("unique_target_tokens must equal accepted_target_tokens")
    if (steps == rounds and expo != uniq) or (steps > rounds and not uniq < expo <= uniq * (steps - rounds + 1)):
        raise ProfileError(f"learner_target_exposures {expo} is not possible for {uniq} unique targets over {steps} steps in {rounds} rounds")
    return {"optimizer_steps": steps, "rollout_rounds": rounds, "unique_target_tokens": uniq, "learner_target_exposures": expo}


def build_profile(raw: dict) -> dict:
    for key in REQUIRED:
        if key not in raw or raw[key] is None:
            raise ProfileError(f"{key} is required")
    if "extrapolated_from" in raw or raw.get("measured") is False:
        raise ProfileError("a profile is measured on the chosen model and device; an extrapolation (for example from the B5 proxy) is not one")
    for key in DIMENSIONS:
        need_count(key, raw[key])
    if not 0 < raw["valid_vocab_size"] <= raw["head_vocab_size"] or raw["valid_vocab_size"] == raw["head_vocab_size"]:
        raise ProfileError("valid_vocab_size must be below head_vocab_size (the padded-only columns exist) and positive")
    if raw["decoder"] not in DECODERS:
        raise ProfileError(f"decoder must be one of {DECODERS}")
    if raw["prompt_tokens"] + raw["action_tokens"] > raw["context"]:
        raise ProfileError("prompt_tokens + action_tokens exceed the context")
    for key in ("updates", "accepted_target_tokens"):
        need_count(key, raw[key])
    need_measure("peak_memory_gib", raw["peak_memory_gib"], positive=True)
    phases = raw["phases_s"]
    for ph in PHASES:
        if ph not in phases:
            raise ProfileError(f"phases_s.{ph} is required: warmup, verifier, rescoring and restart costs stay visible")
        need_measure(f"phases_s.{ph}", phases[ph])
    for ph in OPTIONAL_PHASES:
        if ph in phases:
            need_measure(f"phases_s.{ph}", phases[ph])
    counters = work_counters(raw)
    extra = {}
    if raw.get("workload") is not None:
        extra["workload_sha256"] = validate_workload(raw["workload"], raw)
    bad = sorted(set(raw.get("controls") or {}) - set(ALLOWED_CONTROLS))
    if bad:
        raise ProfileError(f"control {bad[0]!r} is not an allowed performance control {ALLOWED_CONTROLS}: it changes the work, not its speed")
    paid = float(sum(phases[p] for p in (*PHASES, *(q for q in OPTIONAL_PHASES if q in phases))))
    if paid <= 0:
        raise ProfileError("no paid seconds were measured")
    outer = raw.get("outer_wall_s")
    if outer is not None:
        need_measure("outer_wall_s", outer, positive=True)
    if outer is not None and abs(paid - outer) > OUTER_TOLERANCE * outer:
        raise ProfileError(f"the phases add up to {paid:.1f} s but the outer wall clock is {outer} s (tolerance {OUTER_TOLERANCE:.0%}): "
                           "a phase is missing from the profile")
    return {**raw, "measured": True, "paid_seconds": paid, "accepted_tokens_per_paid_second": raw["accepted_target_tokens"] / paid,
            "updates_per_paid_second": raw["updates"] / paid, **{f"{k}_per_paid_second": v / paid for k, v in counters.items() if k != "rollout_rounds"},
            "head_logits_gib_1024": head_logits_gib(1024, raw["head_vocab_size"], 4), **extra}


def _check_rows(rows: list[dict]) -> None:
    """Every clock and peak a step record carries must be finite."""
    for r in rows:
        for key in ("step_s", "peak_torch_gb"):
            if key in r and r[key] is not None and not is_measure(r[key]):
                raise ProfileError(f"{key} of step {r.get('step')} is not a finite number: {r[key]!r}")
        for k, v in (r.get("times_s") or {}).items():
            if not is_measure(v):
                raise ProfileError(f"times_s.{k} of step {r.get('step')} is not a finite number: {v!r}")


def counts_from_steps(rows: list[dict], process_peak_gib: float | None = None) -> dict:
    """Optimizer steps, rollout rounds, unique trained targets, learner target exposures and peak memory of a run's step records. A round that
    ran several optimizer epochs carries an `epochs` list: each epoch is one optimizer step and one more learner exposure of the same targets.
    A run with no step, no optimizer update, no trained target or no measured memory is incomplete: it raises instead of returning an invented
    positive number, and a non-finite clock or peak is refused rather than carried into a rate."""
    if not rows:
        raise ProfileError("no step was measured")
    _check_rows(rows)
    updated = [r for r in rows if r.get("optimizer_stepped")]
    if not updated:
        raise ProfileError("no optimizer update was measured: the run is incomplete, not a profile")
    epochs = []
    for r in updated:
        e = r.get("epochs")
        if e is not None and (not isinstance(e, list) or not e):
            raise ProfileError(f"epochs of step {r.get('step')} must be a non-empty list, not {e!r}")
        n = 1 if e is None else len(e)
        if "optimizer_steps" in r and r["optimizer_steps"] != n:
            raise ProfileError(f"optimizer_steps {r['optimizer_steps']!r} of step {r.get('step')} contradicts its {n} recorded optimizer epoch(s)")
        epochs.append(n)
    tokens = [need_measure(f"tokens of step {r.get('step')}", r.get("tokens") or 0) for r in updated]
    targets = int(sum(tokens))
    if targets <= 0:
        raise ProfileError("no trained target token was measured: the run is incomplete, not a profile")
    exposures = int(sum(t * n for t, n in zip(tokens, epochs)))
    work = {"updates": sum(epochs), "optimizer_steps": sum(epochs), "rollout_rounds": len(updated), "accepted_target_tokens": targets,
            "unique_target_tokens": targets, "learner_target_exposures": exposures}
    peaks = [r["peak_torch_gb"] for r in rows if is_measure(r.get("peak_torch_gb"))]
    if peaks and max(peaks) > 0:
        return {**work, "peak_memory_gib": max(peaks), "peak_memory_kind": "device allocator"}
    if is_measure(process_peak_gib) and process_peak_gib > 0:   # a run with no device (the trainer records none): the process peak
        return {**work, "peak_memory_gib": float(process_peak_gib), "peak_memory_kind": "process resident set"}
    raise ProfileError("no peak memory was measured: the run is incomplete, not a profile")


_COMPARE_KEYS = ("valid_vocab_size", "head_vocab_size", "model", "compute_dtype", "storage_dtype", "context", "groups", "k", "verifier", "optimizer", "device")


def _differs(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def compare_profiles(a: dict, b: dict, exploratory: bool = False) -> dict:
    """A comparison of two profiles of the same hardware, model, route and verifier. Promotion needs both profiles to carry the same workload contract
    (`workload`, see validate_workload): the decoder and the controls in ALLOWED_CONTROLS may differ, nothing else about the work. Without a matching
    contract the comparison is refused, or with `exploratory=True` returned labelled unmatched. Equal accepted work compares the whole-job rate;
    unequal work is labelled and compared per learner exposure only, never as a whole-job speedup."""
    notes = []
    wa, wb = a.get("workload"), b.get("workload")
    differs_in = None
    if wa is None or wb is None:
        if not exploratory:
            raise ProfileError("a comparison needs the workload contract on both profiles (workload): without it the work is not shown to be the same")
        notes.append("exploratory: no workload contract on one or both profiles, the work is unmatched")
    elif a.get("workload_sha256") != b.get("workload_sha256"):
        differs_in = _differs(wa, wb)
        if not exploratory:
            raise ProfileError(f"the profiles differ in workload ({', '.join(differs_in)}): a matched comparison needs one workload contract")
        notes.append(f"exploratory: unmatched work, the workload differs in {', '.join(differs_in)}")
    for k in _COMPARE_KEYS + (() if exploratory else ("prompt_tokens", "action_tokens")):
        if a.get(k) != b.get(k):
            raise ProfileError(f"the profiles differ in {k}: a comparison needs the same model, device, route and verifier")
    same = not notes and a["accepted_target_tokens"] == b["accepted_target_tokens"] and a.get("learner_target_exposures") == b.get("learner_target_exposures")
    out = {"same_work": same, "outer_time_ratio": a["paid_seconds"] / b["paid_seconds"], "workload_sha256": a.get("workload_sha256") if not notes else None,
           "cold_restart_s": {"a": a["phases_s"]["warmup"] + a["phases_s"]["restart"], "b": b["phases_s"]["warmup"] + b["phases_s"]["restart"]}}
    if wa is not None and not notes:
        out["thresholds"] = wa["thresholds"]
    if differs_in is not None:
        out["workload_differs_in"] = differs_in
    if not same and not notes:
        notes.append("unequal accepted work: the outer-time ratio is not a whole-job speedup; compare the per-exposure rates "
                     f"({a['accepted_target_tokens']} versus {b['accepted_target_tokens']} unique targets)")
    if notes:
        out["note"] = "; ".join(notes)
    ka, kb = "learner_target_exposures_per_paid_second", "learner_target_exposures_per_paid_second"
    if ka in a and kb in b:
        out["per_exposure_rate_ratio"] = b[kb] / a[ka]
    return out


def phases_from_run(out, rows: list[dict], state_write_s: float) -> dict:
    """phases_s of one rl_job_v1 run from its own files: each job step's seconds (start-up: env, guard, pins, pool, tricks, rate, plan; the timed
    adapter_config build), the RL step's inner phases from its step records, the saved-state writes, and the model load, gate, screen and evaluation
    inside the RL step as warmup. `overhead` is the residual against summary.json's outer_wall_seconds (the job's monotonic clock over everything);
    phases that already exceed it are an error, so no phase can go missing or be counted twice."""
    out = Path(out)
    _check_rows(rows)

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
