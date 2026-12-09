"""What the RL loop supports today, stated and enforced (audit PT-016).

The implemented route is single-turn and synchronous: the trainer samples one completion per prompt with the current policy, scores
it and updates once per step. There is no per-turn environment loop, no observation/prefill action-mask builder, no context-compaction
history, no replay or off-policy consumption ledger. A configuration with a setting the trainer does not read (so, any request for those) is refused before a model is loaded,
so a PASS claim for the single-turn route is never read as a claim for multi-turn or asynchronous RL. Enable one of those only
together with its own trajectory/environment/behaviour-consumption code and tests.

Also here: the identity stamped on each step's record (behaviour identity, policy version, sha256 of the exact sampled ids)."""
from __future__ import annotations

import hashlib
import json

SUPPORTED_MODE = "single_turn_sync"


class CapabilityError(ValueError):
    pass


# The keys the trainer reads, per config section: an ALLOW-list. Anything else (a multi-turn, async, replay or any other setting nothing in
# the single-turn synchronous loop reads) is refused, whatever it is called. test_followups.py derives the same sets from train.py's source
# (train() reads cfg["train"]; the task builders read the task block; the toy task takes its constructor arguments) and requires equality,
# so a key added to the trainer fails that test until it is listed here on purpose.
ALLOWED = {
    "train": frozenset({
        "algo", "autocast", "clip_eps", "cohort_eval_k", "deadline_unix", "dt", "dt_gate_optim", "eval_every", "eval_k",
        "exposure_budget", "extra_eval_max_new", "fail_on_lost_update", "fp32_master", "freeze_shared_experts", "grad_clip", "head_checkpoint", "heldout_max_new", "k",
        "keep_zero", "kl_coef", "kl_to_start", "log_zero_share", "logprob_gate", "lora", "lr", "max_new", "max_steps_this_call",
        "max_train_seconds", "micro_rows", "min_stored_update_ratio", "muon_lr", "optimizer", "ppo_epochs", "prompts_per_step",
        "quant", "retry_attempts", "reward_pool", "reward_workers", "rollout_check", "route_replay", "router_trainable", "routing_log",
        "routing_probe", "sampler", "sampler_max_rows", "save_trainable", "save_trainable_dtype", "screen", "state_dir",
        "state_every", "steps", "temperature", "time_sync", "tis_clip", "tis_mode", "tr_epsilon", "trainable", "update_mode",
        "verify_sync", "vllm", "weight_decay"}),
    "task": frozenset({
        "kind", "seed", "chat_template_kwargs", "heldout", "heldout_ids", "instruction_file", "require_verifier", "subgroup_key",
        "tasks", "train", "train_ids",                                   # stdio / math / code_tasks
        "vocab", "prompt_len", "offset", "n_train", "n_heldout", "low", "rule"}),   # toy task constructor
}


def check_capabilities(cfg: dict) -> str:
    """Returns the supported mode, or raises CapabilityError naming every setting that is not one the single-turn synchronous
    trainer reads (and any capabilities.mode other than single_turn_sync)."""
    problems = []
    caps = cfg.get("capabilities")
    if caps is not None:
        mode = caps.get("mode") if isinstance(caps, dict) else caps
        if mode != SUPPORTED_MODE:
            problems.append(f"capabilities.mode {mode!r}")
    for section, allowed in ALLOWED.items():
        unknown = sorted(k for k in (cfg.get(section) or {}) if k not in allowed)
        problems += [f"{section}.{k}" for k in unknown]
    if problems:
        raise CapabilityError("only the single-turn synchronous RL route is implemented, and only the settings its trainer reads are "
                              "allowed; refused: " + "; ".join(problems))
    return SUPPORTED_MODE


def behavior_identity(cfg: dict, stop_id, sampler_kind: str) -> str:
    """sha256 of what fixes the behaviour policy's protocol for the run: model block, stop id, sampler and sampling settings."""
    t = cfg["train"]
    payload = {"model": cfg["model"], "stop_id": stop_id, "sampler": sampler_kind,
               "sampling": {k: t.get(k) for k in ("temperature", "k", "max_new")}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def sampled_ids_sha256(prompts, rolls) -> str:
    """sha256 of the exact sampled integer ids (the action extent of every row, in prompt and row order)."""
    h = hashlib.sha256()
    for p, r in zip(prompts, rolls):
        for row, m in zip(r.seq[:, len(p):], r.cmask):
            ids = row[m].tolist()
            h.update(len(ids).to_bytes(4, "little") + b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids))
    return h.hexdigest()
