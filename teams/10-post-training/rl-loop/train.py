"""RL loop v0: group-relative policy optimisation with a frozen MoE router.

    python teams/10-post-training/rl-loop/train.py --config teams/10-post-training/rl-loop/config/smoke_tiny_olmoe.yaml

One step: take `prompts_per_step` training prompts, sample `k` completions for each, score them, drop groups whose
rewards are all equal, and take `ppo_epochs` optimiser steps on the clipped surrogate of the chosen algorithm (grpo,
dr_grpo, rloo or gspo; see grpo.py). `algo: objective_v1` instead uses the lead's Session 18 objective
(rl/objective_v1.md): centred rewards, dropped tied groups, plain -A*log pi with a closed trust-region mask on the
ratio to the sampling policy, one batch-global token denominator; it has no clipping, IS weight or reference KL.
Every `eval_every` steps the held-out prompts are scored (that is the number Gate 4 should be judged on, not the training reward). The router is frozen before training and its checksum must
be identical at the end; the run fails otherwise.

Writes to `out_dir` (default ./out, the TSAI job rule): metrics.jsonl (one line per step), summary.json.

Model kinds (config `model.kind`):
    tiny_olmoe   a random tiny OLMoE from a config (no download); for smoke tests on a laptop
    hf           AutoModelForCausalLM.from_pretrained(model.path), e.g. a local copy of allenai/OLMoE-1B-7B-0125-Instruct.
                 Rollouts end on the tokenizer's eos, or on model.stop_token (one token, e.g. "<|im_end|>" for a chat
                 template whose turn end is not the eos, as with SmolLM2 base + G10 ChatML).
    team5        Team 5's harness LanguageModel (teams/05-architecture/harness/week2/model.py), built with their own
                 config loader from model.arm + model.resolution, plus model.overrides; the KE2 code table is a
                 seeded stand-in until Team 5 ships the real model on 18 Nov (smoke only)
    team5_adapter  Team 5's real checkpoint through team5_adapter.py (model.adapter_config): pinned G5 code,
                 strict checkpoint/KE2/tokenizer checks, G10 chat codec, router and trainable sets from the adapter.
                 Exits 3 with out_dir/status.json = WAITING_FOR_G5_ARTIFACT until the checkpoint exists. A fixture
                 adapter config needs model.allow_fixture_smoke: true and writes smoke_summary.json, never summary.json.
                 model.kv_cache: true samples through rl-loop/g5_decode.py (KV cache built from G5's own modules).
Task kinds (config `task.kind`): toy (see tasks.py), code_tasks (rl/tasks via rl/reward.py; needs an hf tokenizer).

GPU-run options (config `train.*`, all optional):
    sampler        policy | g5_batch | hf_batch | vllm (rollout.py) | quant (quant_rollout.py). Default hf_batch for HF
                   models, policy otherwise.
                   g5_batch (G5 only): every prompt of a step in one KV-cached decode; sampler_max_rows (default 128)
                   caps the rows decoded together. hf_batch: sampler_max_rows (default unset = all rows in one
                   generate) caps the rows of one generate, e.g. a 512-row screen on a 16 GB GPU.
    vllm           kwargs for the colocated engine, e.g. {gpu_memory_utilization: 0.3, max_model_len: 2048}
    quant          with sampler: quant: {scheme: copy | bf16 | fp16 | int8_dynamic | w8a8_sim | w4a16_sim, max_k3, guard}.
                   Training rollouts come from a copy of the current weights under `scheme`, with its own log-probs, so
                   the mismatch is logged and tis_clip / objective_v1's tr_epsilon apply as for vllm; temperature must be
                   1.0. Held-out, cohort and extra evaluations stay on the learner. guard (default true) also scores the
                   held-out set with the copy (heldout_reward_quant). max_k3: stop after a step whose mismatch_k3 is
                   above it (exit code 4; a resumed run stays stopped). Not with dt or logprob_gate. On CUDA without
                   time_sync, a row's optim_step_s is host launch time, not the update's run time
    rollout_check  with sampler: quant on Team 5's model: {dir, every: 10, action: report | stop, control, min_bpb,
                   max_pending: 3}. Every `every` steps (and at the last step) the learner and the rollout copy are written
                   to dir for Team 9's mini-benchmark, which a separate evaluation job runs; score files that have arrived
                   are judged (rollout_check.py). action stop ends the run after a worse verdict (exit code 4, stays stopped)
    lora           {r: 4, alpha: 8.0}: LoRA as the RL method, with the SFT bench's own code (sft/bench/train.py
                   apply_method "lora": every q/k/v/o/gate/up/down_proj nn.Linear wrapped, B = 0 so step 0 equals the base
                   model). Only lora_A / lora_B train; the sampler (vLLM) gets the merged W + (alpha / r) B A under the Hugging
                   Face weight names. Hugging Face models only (kind hf or tiny_olmoe); not with dt, trainable patterns
                   or sampler quant (which would quantize the base weights and drop the adapter). With the vLLM sampler
                   each step logs lora_sync_retained (the share of the update the bf16 merge keeps; on a bf16
                   checkpoint a small update rounds back to W) and warns once below min_retained (default 0.5)
    fp32_master    default true: trainable weights in fp32 under bf16 autocast (policy.use_fp32_master)
    autocast       bf16 | unset (default): force bf16 autocast for the policy's forward. Needed for a G5 checkpoint,
                   which is stored in fp32 (fp32_master then converts nothing and the run would be all-fp32)
    tis_clip       truncated importance sampling for the vLLM/trainer gap (grpo.tis_weights), e.g. 2.0
    routing_log    expert load and top-k flip rates (routing.py); routing_probe = held-out prompts in the probe
    kl_to_start    K3 KL(current || step 0) on held-out completions at every eval
    tr_epsilon     objective_v1 only: trust-region half-width, default 0.2 (kl_coef and tis_clip must be unset)
    fail_on_lost_update  objective_v1 only, default true: raise when, of the probed trainable entries that had a
                   nonzero gradient, fewer than min_stored_update_ratio (default 0.5) changed in storage after the
                   optimizer step (a small update rounded away in bf16); false = warn and log only
    update_mode    auto (default) | train | eval | train_quiet. eval: old_lp and the update forward run in eval mode, the
                   samplers' mode, so a train-only random layer (an output head's vocabulary dropout) cannot put noise into
                   the ratio; not with dt. train_quiet: model.train() but every train-mode-random module (train_mode_randomness)
                   in eval, so Deletion Tuning keeps its soft masks and the head is quiet. auto resolves from the MODULES,
                   not a config name: no train-mode randomness -> train (the historical behaviour, identity unchanged);
                   randomness -> eval, or train_quiet with dt. The summary records requested, resolved and why.
    logprob_gate   opt-in (true, or {mean_abs_tol: 0.01, outside_frac_tol: 0.005, eps, prompts: 1, max_new: 256}):
                   before the screen and the first update, sample k completions of the first train prompt(s) with an own
                   generator, score them as the update will and compare with the behaviour log-probs at identical
                   weights; stop with an error above the tolerance; logprob_gate.json and summary["logprob_gate"]. Not with dt
    save_trainable_dtype  bfloat16 (default) | float32: dtype of the save_trainable file. float32 keeps updates
                   smaller than bf16 rounding (lr 1e-6 GRPO on fp32 weights)
    time_sync      default false: on CUDA, synchronize before each phase clock read so times_s splits a step exactly
                   (sampling = rollout, scoring = reward, update = old_logprobs + train); rows then carry times_synced.
                   Off, the clocks read host time only and queued GPU work can land in a later phase
Lab 5 guards (#201, #204, #207), all off or diagnostic-only unless set, so existing configs compute what they did:
    algo decoupled_objective_v1  quant_objective.py (#204): objective_v1's batch-global T and closed mask, but the mask
                   is the learner's own trust region exp(new_lp - old_lp) and the sampler gap is a truncated IS weight
                   min(exp(old_lp - rollout_lp), tis_clip) (tis_clip default 2.0, null = no weight; tis_mode truncate |
                   symmetric; tr_epsilon; kl_coef adds k3 to a reference, token mean over the batch T). With no rollout_lp
                   (on-policy samplers) it is objective_v1 bit for bit. Not with dt
    quant_mask_audit  logged by itself, every step, for algo objective_v1 when the rollouts carry rollout_lp (vllm,
                   quant): quant_objective.audit_mask_starvation's share of real tokens the sampler-ratio mask removes
                   (outside_band_frac, lt_0.1_outside_frac) and whether it warned (QuantMaskStarvationWarning above 2%)
    gspo           algo gspo checks clip_eps once at start (GSPOClipWarning above grpo.GSPO_CLIP_WARN_ABOVE; summary
                   gspo_clip_check) and logs gspo_ratio (grpo.gspo_ratio_stats of the last epoch's sequence ratios, all
                   kept groups) on every step with an update
    completion_length  every row: rollout.completion_length_stats of the step's training rollouts (one host transfer)
    route_replay   default false (absent from the state identity unless true). Team 5 models only (model.kind team5 or
                   team5_adapter; sampler policy, g5_batch or quant): the update forward of every PPO epoch runs the routes
                   the rollout's model chose (team5_route_replay.py, R3), chunk by chunk with each chunk's backward inside
                   its binding. Routes come from the rollouts (r.routes) when a sampler attaches them; else from the quant
                   sampler's copy, recorded inside the copy's own rollout_lp forward, or, for samplers that are the learner,
                   from the old_lp forward itself (no extra forward in either case). Rows log route_flip_rate (share of token-layer top-k
                   sets the learner would have chosen differently, epoch 1) and route_flip_rate_epochs when ppo_epochs > 1
metrics.jsonl adds per-step timings (rollout, reward, old_logprobs, train, sync), sampled tokens and tokens/s,
GPU memory, and the sampler/trainer mismatch. summary.json adds the paired-bootstrap CI of the held-out change,
the trainable-weight change, and the library versions.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hashlib
import itertools
import json
import math
import os
import random
import threading
import re
import sys
import time
import warnings
from pathlib import Path

import torch
import yaml
from torch import no_grad  # decorator without a dot: pr-guard reads '+@a.b' as an email

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capability_gate  # noqa: E402
import grpo  # noqa: E402
import rl_guards  # noqa: E402
import heldout  # noqa: E402
import lora_sync_guard  # noqa: E402
import exposure_guard  # noqa: E402
import exposure_artifact  # noqa: E402
import quant_objective  # noqa: E402
import retry_ledger  # noqa: E402
import quant_rollout  # noqa: E402
import rollout  # noqa: E402
import rollout_check  # noqa: E402
import router  # noqa: E402
import routing  # noqa: E402
import tasks  # noqa: E402
from policy import HFPolicy, completion_logprobs, hf_policy, module_policy, use_fp32_master  # noqa: E402

TEAM5_HARNESS = HERE.parents[1] / "05-architecture" / "harness"
DECOUPLED_V1 = "decoupled_objective_v1"  # quant_objective.decoupled_objective_v1_terms (#204) in objective_v1's trainer
TRAIN_ALGOS = grpo.ALL_ALGOS + (DECOUPLED_V1,)
MUON_LR_STALL_WARN_AT = 2e-5  # Studies 24-25: 1e-5 muon_lr stalled while 1e-4..3e-4 learned and 1e-3 collapsed syntax


class MuonLRScaleWarning(UserWarning):
    """optimizer='hybrid_muon'/'muon' with muon_lr omitted or left at an AdamW-scale value (<= 2e-5)."""


# --- building the model and the task --------------------------------------------------------------

def stop_id(tok, mcfg: dict) -> int | None:
    """The token that ends a rollout: model.stop_token when set (e.g. "<|im_end|>", the end of a G10 ChatML turn, which
    SmolLM2's tokenizer does not use as its eos), else the tokenizer's eos; None with stop_at_eos: false."""
    if tok is None or not mcfg.get("stop_at_eos", True):
        if mcfg.get("stop_token") or mcfg.get("stop_token_id") is not None:
            raise ValueError("model.stop_token needs a tokenizer and stop_at_eos: true")
        return None
    sid = mcfg.get("stop_token_id")
    if sid is not None:  # the id itself, for a unit encoder that cannot encode a marker string to one id (the final dictionary)
        if mcfg.get("stop_token") is not None:
            raise ValueError("set model.stop_token or model.stop_token_id, not both")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid < 0:
            raise TypeError("model.stop_token_id must be a non-negative integer")
        return sid
    name = mcfg.get("stop_token")
    if name is None:
        return tok.eos_token_id
    if not isinstance(name, str):
        raise TypeError("model.stop_token must be a token string")
    ids = tok.encode(name, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == getattr(tok, "unk_token_id", None):
        raise ValueError(f"model.stop_token {name!r} is not a single token of this tokenizer (got {ids})")
    return ids[0]


def stop_below_head(sid: int | None, model) -> int | None:
    """A stop id at or past the loaded model's head width can never be sampled, so the run would never stop: refused at
    launch. A model without an output-embedding accessor (a loader stand-in) is not checked."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if sid is not None and head is not None and sid >= int(head.weight.shape[0]):
        raise ValueError(f"model.stop_token_id {sid} is not below the model's head width {int(head.weight.shape[0])}")
    return sid


def build_model(mcfg: dict, device: str):
    kind = mcfg["kind"]
    if kind == "tiny_olmoe":
        from transformers import OlmoeConfig, OlmoeForCausalLM  # noqa: PLC0415
        cfg = OlmoeConfig(eos_token_id=None, bos_token_id=None, pad_token_id=None, **mcfg["config"])
        return hf_policy(OlmoeForCausalLM(cfg), None, device), None
    if kind == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
        dtype = getattr(torch, mcfg.get("dtype", "float32"))
        # V3-PT-009: a local snapshot directory (its files are hashed into the protocol identity), or a Hub id with an IMMUTABLE revision
        # (40-hex commit) that reaches both loaders; a Hub alias (no revision, or a branch name) is mutable and is refused before any load.
        local = os.path.isdir(str(mcfg["path"]))
        rev = mcfg.get("revision")
        if not local and not (isinstance(rev, str) and re.fullmatch(r"[0-9a-f]{40}", rev)):
            raise ValueError(f"model.path {mcfg['path']!r} is not a local snapshot directory: a Hub model needs model.revision as a 40-hex commit "
                             f"(got {rev!r}); a branch or alias would resolve mutable cached files")
        extra = {} if local else {"revision": rev}
        model = AutoModelForCausalLM.from_pretrained(mcfg["path"], dtype=dtype, local_files_only=True, **extra)
        resolved = getattr(getattr(model, "config", None), "_commit_hash", None)
        if not local and resolved is not None and resolved != rev:
            raise ValueError(f"the loaded snapshot resolved to {resolved}, not the declared model.revision {rev}")
        try:
            tok = AutoTokenizer.from_pretrained(mcfg["path"], local_files_only=True, **extra)
        except (OSError, ValueError):
            tok = None  # the toy task needs no tokenizer
        if mcfg.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable()
        return hf_policy(model, stop_below_head(stop_id(tok, mcfg), model), device), tok
    if kind == "team5":
        import numpy as np  # noqa: PLC0415
        sys.path.insert(0, str(TEAM5_HARNESS))
        from week2.config import load, load_runtime, merge  # noqa: PLC0415
        from week2.model import LanguageModel  # noqa: PLC0415
        team5 = TEAM5_HARNESS.parent
        spec = merge(load_runtime(team5 / mcfg["arm"]), load(team5 / mcfg["resolution"]))["model"]
        moe = mcfg.get("overrides", {}).pop("moe", {}) if mcfg.get("overrides") else {}
        spec.update(mcfg.get("overrides", {}))
        spec["moe"].update(moe)
        if mcfg.get("ke_table") == "init_state":
            # the real code table is in the checkpoint (embedding.rows / embedding.lengths): build a placeholder of its
            # shape, which the strict init_state load then replaces (a missing key fails that load)
            if not mcfg.get("init_state"):
                raise ValueError("model.ke_table init_state needs model.init_state (the file that holds the code table)")
            rows = np.zeros((spec["vocab_size"], int(spec["ke_max_pos"])), dtype=np.uint8)
            lengths = np.ones(spec["vocab_size"], dtype=np.int64)
        else:
            rng = np.random.default_rng(mcfg.get("ke2_seed", 7))  # stand-in KE2 code table until Team 5's model lands
            rows = rng.integers(0, 256, (spec["vocab_size"], 4), dtype=np.uint8)
            lengths = rng.integers(1, 5, spec["vocab_size"], dtype=np.int16)
        policy = module_policy(LanguageModel(spec, rows, lengths), None, device, split_head=True)
        policy.model_spec = spec  # train.rollout_check writes it beside the weights
        return policy, None
    if kind == "team5_adapter":
        import team5_adapter  # noqa: PLC0415
        return team5_adapter.build_policy_and_codec(mcfg["adapter_config"], device, mcfg.get("effort", "4k"),
                                                    bool(mcfg.get("allow_fixture_smoke", False)),
                                                    bool(mcfg.get("kv_cache", False)))
    raise ValueError(f"unknown model.kind {kind!r}")


def build_task(tcfg: dict, tokenizer, seed: int, pool=None):
    if tcfg["kind"] == "toy":
        # task.seed pins the prompts independently of the run seed (same held-out prompts for every run of a comparison)
        return tasks.ToyTask(**{k: v for k, v in tcfg.items() if k not in ("kind", "seed")}, seed=tcfg.get("seed", seed))
    if tcfg["kind"] == "code_tasks":
        if tokenizer is None:
            raise ValueError("code_tasks needs model.kind hf (a tokenizer)")
        return tasks.RewardEnvTask(tokenizer, tasks.code_task_prompts(tcfg["train"]),
                                   tasks.code_task_prompts(tcfg["heldout"]))
    if tcfg["kind"] == "math":
        return math_task(tcfg, tokenizer)
    if tcfg["kind"] == "stdio":
        return stdio_task(tcfg, tokenizer, pool)
    raise ValueError(f"unknown task.kind {tcfg['kind']!r}")


def math_task(tcfg: dict, tokenizer):
    """MATH-style tasks (rl-data/build_math.py records) scored by rl-data/math_check.py.

    task: {kind: math, tasks: <jsonl>, train_ids: <file>, heldout_ids: <file>, instruction_file: <file or null>,
           chat_template_kwargs: <mapping, optional>}
    The instruction file is written by a team member (TSAI 3 Nov rule) and holds the user message with {problem};
    without it the raw problem text is the prompt. chat_template_kwargs go to apply_chat_template, e.g. {effort: 1k}
    so G10 ChatML v0 prompts carry the effort line the SFT rows were rendered with.
    """
    import importlib.util  # noqa: PLC0415
    if tokenizer is None:
        raise ValueError("math tasks need model.kind hf (a tokenizer)")
    spec = importlib.util.spec_from_file_location("g10_math_check", HERE.parent / "rl-data" / "math_check.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    by_id = {}
    for line in Path(tcfg["tasks"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            by_id[t["id"]] = t
    instr = Path(tcfg["instruction_file"]).read_text(encoding="utf-8") if tcfg.get("instruction_file") else None
    if instr is not None and "{problem}" not in instr:
        raise ValueError("instruction_file needs a {problem} placeholder")

    def items(ids_file):
        ids = [x.strip() for x in Path(ids_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} ids not in {tcfg['tasks']}, e.g. {missing[:3]}")
        return [(i, instr.replace("{problem}", by_id[i]["problem"]) if instr else by_id[i]["problem"]) for i in ids]

    def reward_fn(env_id: str, text: str):
        r = mc.score(by_id[env_id], text)
        return float(r["reward"]), r

    kwargs = tcfg.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise TypeError("task.chat_template_kwargs must be a mapping")
    return tasks.RewardEnvTask(tokenizer, items(tcfg["train_ids"]), items(tcfg["heldout_ids"]), reward_fn,
                               template_kwargs=kwargs)


def stdio_task(tcfg: dict, tokenizer, pool=None):
    """stdin/stdout program tasks (rl-data/build.py records, e.g. RL data v1 code_contests) scored by
    rl-data/stdio_check.py in Docker only (require_docker_runner refuses G10_STDIO_RUNNER=local and local_unisolated).

    task: {kind: stdio, tasks: <jsonl>, train_ids: <file>, heldout_ids: <file>}
    The known-answer preflight and the runner-failure errors are always on (an infrastructure outcome is never a reward).
    The prompt is the record's human-written statement as the user message. No instruction text is added: the team
    has not written one, and assistant-written text may not become RL prompts (TSAI 3 Nov rule).
    """
    import importlib.util  # noqa: PLC0415
    require_docker_runner()
    if tokenizer is None:
        raise ValueError("stdio tasks need model.kind hf (a tokenizer)")
    spec = importlib.util.spec_from_file_location("g10_stdio_check", HERE.parent / "rl-data" / "stdio_check.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    by_id = {}
    for line in Path(tcfg["tasks"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            by_id[t["id"]] = t

    def items(ids_file):
        ids = [x.strip() for x in Path(ids_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} ids not in {tcfg['tasks']}")
        return [(i, by_id[i]["statement"]) for i in ids]

    reasons, lock = collections.Counter(), threading.Lock()
    if tcfg.get("require_verifier", True) is not True:  # known-answer preflight and runner-failure errors are not optional (audit PT-015)
        raise ValueError("task.require_verifier cannot be turned off: an infrastructure failure must never be scored as a wrong answer")
    require_verifier = True

    def score_stdio(samples):
        results = pool.score(samples) if pool is not None else [sc.score(record, text) for record, text in samples]
        buckets = [reason_bucket(result, text) for result, (_, text) in zip(results, samples)]
        if require_verifier:
            for result, bucket in zip(results, buckets):
                # "timeout on a test" is a candidate timeout (a model outcome); exactly "timeout" is the outer runner deadline.
                if bucket in ("runner_failure", "outer_timeout"):
                    raise StdioRunnerFailure(f"stdio verifier runner failed: {result.get('reason', 'unknown reason')}")
        return results, buckets

    if require_verifier:
        probe = {"id": "stdio-preflight", "tests": [{"input": "7\n", "output": "8\n"}]}
        correct = "```python\nprint(int(input()) + 1)\n```"
        wrong = "```python\nprint(int(input()) - 1)\n```"
        _, buckets = score_stdio([(probe, correct), (probe, wrong)])
        if buckets != ["pass", "wrong_answer"]:
            raise RuntimeError(f"stdio verifier preflight expected a pass and a wrong answer, got {buckets}")

    def reward_fn(env_id: str, text: str):
        results, buckets = score_stdio([(by_id[env_id], text)])
        with lock:
            reasons.update(buckets)
        return float(results[0]["reward"]), results[0]

    task = tasks.RewardEnvTask(tokenizer, items(tcfg["train_ids"]), items(tcfg["heldout_ids"]), reward_fn)
    task.reason_counts, task.reason_lock = reasons, lock
    sub_key = tcfg.get("subgroup_key", "judge")  # observer: which slice of the input mixture a prompt belongs to
    task.subgroup_of = lambda prompt: str(by_id[task._items[tuple(prompt)]].get(sub_key, "unknown"))
    if pool is not None:  # score in the small worker processes (score_pool.py), same score() and same order
        def batch_reward(pairs):
            res, buckets = score_stdio([(by_id[task._items[tuple(p)]], task.decode(c)) for p, c in pairs])
            with lock:
                reasons.update(buckets)
            return [float(r["reward"]) for r in res]
        task.batch_reward = batch_reward
    return task


class StdioRunnerFailure(RuntimeError):
    """The scorer failed, not the model: the one failure the retry path re-scores (RL-14)."""
    infrastructure = True


_REWARD_MODULE = None


def _reward_module():
    """rl/reward.py (the outcome taxonomy lives there), loaded by path once."""
    global _REWARD_MODULE
    if _REWARD_MODULE is None:
        import importlib.util  # noqa: PLC0415
        spec = importlib.util.spec_from_file_location("g10_train_reward", HERE.parent / "rl" / "reward.py")
        _REWARD_MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_REWARD_MODULE)
    return _REWARD_MODULE


def reason_bucket(r: dict, output: str | None = None) -> str:
    """Why a completion scored what it did (observer metric), from rl/reward.py's six-way outcome classifier. The legacy names stay:
    pass, wrong_answer, runtime_error, timeout, no_code, outer_timeout (the runner's own deadline) and runner_failure (infrastructure);
    abstain is new and only appears when the actor's text is given."""
    outcome = _reward_module().classify_outcome(r, output)
    why = str(r.get("reason", ""))
    if outcome == "correct":
        return "pass"
    if outcome == "infrastructure":
        return "outer_timeout" if why == "timeout" else "runner_failure"
    if outcome == "incorrect":
        return "wrong_answer" if why.startswith("wrong answer") else "runtime_error"
    return {"timeout": "timeout", "malformed": "no_code", "abstain": "abstain"}[outcome]


def pop_reasons(task) -> dict | None:
    """Counts since the last call (one scoring phase), or None for tasks that do not record reasons."""
    counts = getattr(task, "reason_counts", None)
    if counts is None:
        return None
    with task.reason_lock:
        out = dict(sorted(counts.items()))
        counts.clear()
    return out


def prompt_order_sha256(task, prompts: list[list[int]]) -> str:
    """Identify a score vector's ordered prompt tokens and environment IDs without logging either."""
    env_ids = getattr(task, "_items", {})
    ordered = [(env_ids.get(tuple(tokens)), tokens) for tokens in prompts]
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest()


# --- durable state ---------------------------------------------------------------------------------
# A run with train.state_dir keeps everything needed to continue after a kill: fp32 trainable weights, optimizer
# moments, every random stream, the screened cohort and the step. Files are written to a temporary name and renamed,
# then LATEST.json is replaced the same way; the previous state file is kept until the next one is complete.
# Evaluations and step metrics are append-only files, so a result exists on disk as soon as it is measured.

STATE_VERSION = 1


def _file_or_value(v):
    if isinstance(v, str) and os.path.isfile(v):
        return "sha256:" + hashlib.sha256(Path(v).read_bytes()).hexdigest()
    return v


ALLOW_UNISOLATED_RUNNER_FOR_TESTS = False  # set only by tests that run trusted fixture programs; never in a run


def require_docker_runner() -> None:
    """Rewards from code are checked in Docker only, as the report scripts already insist (eval/stage_*_report.py): any other
    G10_STDIO_RUNNER (local, local_unisolated) is refused."""
    if os.environ.get("G10_STDIO_RUNNER", "docker") != "docker" and not ALLOW_UNISOLATED_RUNNER_FOR_TESTS:
        raise SystemExit("refusing: code must be checked in Docker (G10_STDIO_RUNNER=docker)")


def _hash_files(v):
    """v with every string that names a file replaced by that file's sha256 (recursively through dicts and lists)."""
    if isinstance(v, dict):
        return {k: _hash_files(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_hash_files(x) for x in v]
    return _file_or_value(v)


_TOKENIZER_PROBES = ("Hello world", "  two  spaces\n\ttab", "caf\u00e9 / cafe\u0301", "\uff21\uff22\uff23 ABC", "12345 3.14159 1,000",
                     "def f(x):\n    return x ** 2\n", "\u0915\u094d\u0937\u093f \u0ba4\u0bae\u0bbf\u0bb4\u0bcd \U0001f600", "<|im_end|>")


def _tokenizer_serialization(tok) -> str | None:
    """The tokenizer's own serialisation (normaliser, pre-tokenizer, merges, model, added tokens) when it has one."""
    for owner in (tok, getattr(tok, "backend_tokenizer", None), getattr(tok, "_tokenizer", None)):
        fn = getattr(owner, "to_str", None)
        if callable(fn):
            try:
                return hashlib.sha256(str(fn()).encode()).hexdigest()
            except Exception:  # noqa: BLE001  (a tokenizer whose serialisation fails is identified by its behaviour below)
                continue
    return None


def _tokenizer_behaviour(tok) -> str | None:
    """sha256 of the ids the tokenizer actually produces for a fixed battery of strings (normalisation, pre-tokenisation,
    merges and specials all show up here), for a tokenizer that has no serialisation to hash."""
    enc = getattr(tok, "encode", None)
    if not callable(enc):
        return None
    out = []
    for text in _TOKENIZER_PROBES:
        try:
            ids = enc(text)
        except Exception as exc:  # noqa: BLE001
            ids = f"error:{type(exc).__name__}"
        out.append([int(i) for i in ids] if not isinstance(ids, str) else ids)
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def _tokenizer_sha256(tok) -> str | None:
    """Content identity of a tokenizer object: vocabulary (token -> id), chat template, special-token map and eos id,
    its own serialisation (normaliser, pre-tokenizer, merges) and the ids it produces for a fixed probe battery."""
    if tok is None:
        return None
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else None
    payload = {"class": type(tok).__name__, "vocab": sorted(vocab.items()) if vocab else None,
               "chat_template": getattr(tok, "chat_template", None), "special": getattr(tok, "special_tokens_map", None),
               "eos": getattr(tok, "eos_token_id", None), "serialisation": _tokenizer_serialization(tok),
               "behaviour": _tokenizer_behaviour(tok)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _checkpoint_manifest(path) -> dict | None:
    """File manifest of a local checkpoint directory: relative name, size and sha256 of every file (weights, config,
    tokenizer files). A frozen base weight replaced in the same directory changes it. None when path is not a directory
    (a hub id: the revision in the model block is then what pins it). One streaming pass at launch."""
    if not isinstance(path, str) or not os.path.isdir(path):
        return None
    root, files = Path(path), {}
    for f in sorted(p for p in root.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 23), b""):
                h.update(chunk)
        files[str(f.relative_to(root))] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
    return files


def protocol_identity(mcfg: dict, policy, tok, adapter, sampler: str | None = None) -> dict:
    """The resolved protocol a rollout and its log-probabilities depend on: the whole model block (stop_token, stop_token_id,
    stop_at_eos, effort, adapter_config with its files hashed), the stop id actually used, the tokenizer's content hash and,
    for a Team 5 adapter, the tokenizer sha256 in its manifest. A saved state is continued only when all of it is equal."""
    out = {"model_config": _hash_files(mcfg), "stop_id": policy.eos_id, "tokenizer_sha256": _tokenizer_sha256(tok)}
    manifest = _checkpoint_manifest(mcfg.get("path"))  # the frozen base weights and config, not just the path string
    if manifest is not None:
        out["base_checkpoint"] = manifest
    elif mcfg.get("kind") == "hf":
        out["hub_revision"] = mcfg.get("revision")      # a Hub id: the immutable revision build_model required and passed to the loaders
    if sampler == "vllm":  # the stop set is explicit (the engine's default EOS is off); older states used the implicit one
        out["vllm_stop_contract"] = "explicit-stop-set-v1"
    for key in ("dictionary_sha256", "encoder_sha256"):  # declared in the model block; a different dictionary or encoder is another protocol
        v = mcfg.get(key)
        if v is not None and not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
            raise ValueError(f"model.{key} must be a lower-case hex sha256")
        out[key] = v
    if adapter is not None:
        out["adapter_tokenizer_sha256"] = adapter.manifest["tokenizer"]["sha256"]
        out["adapter_status"] = getattr(adapter, "status", None)
        out["adapter_native"] = adapter.manifest.get("native")  # loaded dictionary / encoder / marker pins, valid vocabulary (PT-002)
    return out


def state_identity(cfg: dict, trainable_named, *, init_state_sha256: str | None = None,
                   keep_zero_identity: dict | None = None, protocol: dict) -> dict:
    """What must match for a saved state to be continued. `steps`, deadlines and paths may differ between calls."""
    if not protocol:  # the resolved protocol (protocol_identity) is part of every identity; there is no identity without it
        raise ValueError("state_identity needs the resolved protocol (train.protocol_identity)")
    t = cfg["train"]
    keys = ("algo", "k", "max_new", "temperature", "lr", "prompts_per_step", "ppo_epochs", "trainable", "tr_epsilon",
            "micro_rows", "weight_decay", "fp32_master", "sampler", "clip_eps", "kl_coef", "grad_clip", "screen")
    if "heldout_max_new" in t:
        keys += ("heldout_max_new",)
    if t.get("autocast") is not None:  # preserve identities of runs saved before this option existed
        keys += ("autocast",)
    if t.get("head_checkpoint"):  # changes rounding only, but say so in the identity; absent = off (older states)
        keys += ("head_checkpoint",)
    if t.get("sampler_max_rows") is not None:  # chunking changes which random draws each row gets
        keys += ("sampler_max_rows",)
    if t.get("quant") is not None:  # another scheme is another sampler
        keys += ("quant",)
    if t.get("dt"):  # only present for Deletion Tuning runs, so states saved before train.dt existed stay valid
        keys += ("dt",)
    if t.get("vllm"):  # engine dtype, max_model_len, memory share, eager mode: they change the sampled numbers
        keys += ("vllm",)
    if str(t.get("dt_gate_optim", "adamw")) != "adamw":  # DT gate optimizer routing; absent = adamw (older states)
        keys += ("dt_gate_optim",)
    if t.get("lora"):  # likewise only for LoRA runs
        keys += ("lora",)
    if t.get("update_mode", "train") != "train":  # default runs keep the identities they had
        keys += ("update_mode",)
    if t.get("optimizer", "adamw") != "adamw":  # absent = AdamW (states saved before train.optimizer existed)
        keys += ("optimizer", "muon_lr")
    if t.get("algo") == DECOUPLED_V1:  # its IS weight is part of the objective (train() resolves the defaults into t)
        keys += ("tis_clip", "tis_mode")
    if t.get("tis_clip") is not None and t.get("algo") != DECOUPLED_V1:  # the sampling correction of the ordinary algorithms
        keys += ("tis_clip", "tis_mode")
    if t.get("route_replay"):  # opt-in; false or absent keeps the identities runs had before the option existed
        keys += ("route_replay",)
    if t.get("freeze_shared_experts"):  # opt-in; false or absent preserves older state identities
        keys += ("freeze_shared_experts",)
    model = {k_: cfg["model"].get(k_) for k_ in ("kind", "path", "dtype", "config")}
    if init_state_sha256 is not None:
        model["init_state_sha256"] = init_state_sha256
    train = {k_: t.get(k_) for k_ in keys}
    if isinstance(train.get("lora"), dict):  # min_retained only sets when to warn, so a resume may change it
        train["lora"] = {k_: v for k_, v in train["lora"].items() if k_ != "min_retained"}
    if keep_zero_identity is not None:
        train["keep_zero"] = keep_zero_identity
    names = "\n".join(f"{n}:{tuple(p_.shape)}" for n, p_ in trainable_named)
    ident = {"version": STATE_VERSION, "seed": int(cfg.get("seed", 1234)), "model": model,
             "task": {k_: _file_or_value(v) for k_, v in sorted(cfg["task"].items())},
             "train": train,
             "trainable_sha256": hashlib.sha256(names.encode()).hexdigest()}
    ident["protocol"] = protocol  # a state saved before the protocol was recorded has no such key and is refused by load_state
    return ident


def save_state(state_dir: Path, step: int, payload: dict, keep: int = 2) -> dict:
    state_dir.mkdir(parents=True, exist_ok=True)
    name = f"state.step{step:06d}.pt"
    tmp = state_dir / (name + ".tmp")
    c0 = time.time()
    torch.save(payload, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, state_dir / name)
    rec = {"step": step, "file": name, "bytes": (state_dir / name).stat().st_size,
           "identity_sha256": hashlib.sha256(json.dumps(payload["identity"], sort_keys=True).encode()).hexdigest(),
           "saved_unix": time.time(), "write_s": round(time.time() - c0, 2)}
    latest_tmp = state_dir / "LATEST.json.tmp"
    latest_tmp.write_text(json.dumps(rec))
    os.replace(latest_tmp, state_dir / "LATEST.json")
    for old in sorted(state_dir.glob("state.step*.pt"))[:-keep]:
        old.unlink()
    return rec


def load_state(state_dir: Path, identity: dict) -> dict | None:
    """The newest complete state, or None when there is none. A state from a different run is an error, not a
    silent restart: continuing someone else's weights or cohort would be worse than stopping."""
    latest = state_dir / "LATEST.json"
    if not latest.exists():
        return None
    rec = json.loads(latest.read_text())
    files = [state_dir / rec["file"]] + sorted((f for f in state_dir.glob("state.step*.pt")
                                               if f.name != rec["file"]), reverse=True)
    for i, f in enumerate(files):
        if not f.exists() or (i == 0 and f.stat().st_size != rec["bytes"]):
            continue
        try:
            payload = torch.load(f, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001  (a torn file: try the previous one)
            print(json.dumps({"state_unreadable": f.name, "error": repr(e)[:200]}), flush=True)
            continue
        if payload["identity"] != identity:
            diff = sorted(k_ for k_ in set(payload["identity"]) | set(identity)
                          if payload["identity"].get(k_) != identity.get(k_))
            raise RuntimeError(f"{f} belongs to a different run (differs in {diff}); refusing to continue it")
        payload["_file"] = f.name
        return payload
    raise RuntimeError(f"{state_dir} has LATEST.json but no readable state file")


def read_jsonl(path: Path, max_step: int | None = None) -> list[dict]:
    """Rows of an append-only file. With max_step, rows from steps after the restored state are dropped and the file
    is rewritten (those steps will be redone, so their old rows must not be counted twice)."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if max_step is not None:
        kept = [r for r in rows if r["step"] <= max_step]
        if len(kept) != len(rows):
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
            os.replace(tmp, path)
        rows = kept
    return rows


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_dt():
    """teams/10-post-training/dt/mask.py (the Deletion Tuning port), loaded by path."""
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("g10_dt_mask", HERE.parent / "dt" / "mask.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_bench():
    """teams/10-post-training/sft/bench/train.py (LoRALinear and apply_method, the SFT bench's LoRA), loaded by path."""
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("g10_sft_bench", HERE.parent / "sft" / "bench" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lora_merged_weights(model, lora_cls) -> list[tuple[str, torch.Tensor]]:
    """What a LoRA policy samples with: W + (alpha / r) B A for every wrapped layer, under its Hugging Face weight
    name (the wrapper takes the original Linear's place, so its module name is the original one)."""
    return [(f"{name}.weight", m.merged_weight()) for name, m in model.named_modules() if isinstance(m, lora_cls)]


def lora_stream(model, lora_cls, on_stats=None):
    """The LoRA sync as #202's streaming merge (lora_sync_guard.iter_merged_lora_weights): yields (Hugging Face
    name.weight, bf16(W + (alpha / r) B A)) one wrapped layer at a time, the bytes rollout.VLLMSampler.sync sends for
    lora_merged_weights, without an fp32 copy of every merged weight. With on_stats it measures the retained share in
    the same pass and calls on_stats(summary) once the stream is used up."""
    return lora_sync_guard.iter_merged_lora_weights(
        [(n, m) for n, m in model.named_modules() if isinstance(m, lora_cls)], torch.bfloat16,
        check_retention=on_stats is not None, warn=False, on_stats=on_stats)


def lora_share(summary: dict) -> dict:
    """lora_sync_guard's summary as the loop logs it: retained (None when the update is zero) and changed."""
    return {"retained": round(summary["retained_proj"], 4) if summary.get("delta_norm") else None,
            "changed": round(summary.get("changed_frac", 0.0), 6)}


def lora_sync_retained(model, lora_cls) -> dict:
    """How much of the LoRA update a bf16 sampler holds, from #202's measure: retained = <got, delta> / |delta|^2 summed
    over the wrapped layers, with got = bf16(W + delta) - bf16(W), what vLLM is sent (so an fp32 base is measured
    right too). 1.0 when the sampler holds the whole update, near 0 when it rounds away; changed = the share of merged
    entries that differ from bf16(W). When W is on the bf16 grid (a bf16 checkpoint), an update much smaller than its
    rounding step rounds back to W. The trainer's own forward under bf16 autocast adds the adapter's output to the bf16
    W x and rounds it, so a small update is partly lost there too. The step loop
    takes the same numbers from the sync's own stream at every vLLM sync; after a resume the summary's `first` is the
    first step of that call."""
    box: dict = {}
    for _ in lora_stream(model, lora_cls, on_stats=box.update):
        pass
    return lora_share(box)


def dt_hard_weights(dtmask, model) -> list[tuple[str, torch.Tensor]]:
    """What a Deletion Tuning policy samples with: W * 1[G > 0] for every masked layer, under its Hugging Face
    weight name. The sampler must hold these, never the soft-masked training weights."""
    return [(f"{name}.weight", m.base_weight * (m.gate > 0).to(m.base_weight.dtype))
            for name, m in dtmask.masked_layers(model)]


def score_completions(task, pairs: list[tuple[list[int], list[int]]], workers: int = 1) -> list[float]:
    """task.reward over (prompt, completion) pairs, in order. workers > 1 scores in threads (the stdio checker runs
    each program in a subprocess, so threads overlap); workers == 1 is the original sequential loop."""
    if getattr(task, "batch_reward", None) is not None:
        return task.batch_reward(pairs)
    if workers <= 1:
        return [task.reward(p, c) for p, c in pairs]
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda pc: task.reward(*pc), pairs))


def load_init_state(model, sd: dict) -> list[str]:
    """Strict load of a trained state dict, except for tied weights the file holds once.

    safetensors stores a shared tensor once, so a tied-head model (lm_head.weight is embed_tokens.weight) saved by
    save_pretrained or save_model has no lm_head.weight key, and load_state_dict(strict=True) refused it (defect B4,
    results/tsai_rehearsal_20261130.md). A missing key is accepted only when its parameter is the same tensor as a
    parameter whose key is in the file; any other missing or unexpected key still fails. Returns the accepted keys.
    """
    names_of: dict[int, list[str]] = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        names_of.setdefault(id(p), []).append(n)
    alias = {n: ns for ns in names_of.values() if len(ns) > 1 for n in ns}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    tied = sorted(k for k in missing if any(o in sd for o in alias.get(k, ()) if o != k))
    bad = sorted(set(missing) - set(tied))
    if bad or unexpected:
        raise RuntimeError(f"model.init_state does not match the model: missing {bad[:5]} ({len(bad)}), "
                           f"unexpected {sorted(unexpected)[:5]} ({len(unexpected)})")
    return tied


def initializer_parent(path: Path, digest: str, paid: bool) -> dict | None:
    """The snapshot reference a final SFT model carries (V10-PT-002), checked against these exact bytes. None only for an unpaid run with no sidecar.

    A sidecar for other bytes, or one that is not a version 1 reference, is always refused. A missing one is refused for a paid launch: an unknown
    ancestry is not started from."""
    try:
        return exposure_artifact.read(path, digest)["snapshot"]
    except exposure_artifact.ExposureArtifactError as exc:
        if paid or exposure_artifact.sidecar_path(path).is_file():
            raise exposure_guard.ExposureRefused(f"the initializer has no verifiable exposure parent: {exc}") from exc
        return None


def bind_initializer_parent(exposure, parent: dict | None) -> None:
    """Carry the verified parent: on this ledger the accepted lineage moves to it, on another ledger it is composed as an explicit foreign parent."""
    if parent is None:
        return
    if parent["ledger_id"] == exposure.ledger.ledger_id:
        exposure.restore(parent)
    else:
        exposure.accept_foreign_parent(parent)


def set_trainable(model, patterns: list[str] | None) -> int:
    """If patterns are given, train only matching parameters (e.g. attention); the router stays frozen regardless."""
    if patterns:
        rx = [re.compile(p) for p in patterns]
        for n, p in model.named_parameters():
            p.requires_grad_(any(r.search(n) for r in rx))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- evaluation and training ----------------------------------------------------------------------

def evaluate(sampler, task, prompts, k: int, max_new: int, temperature: float, gen, workers: int = 1):
    """Per-problem pass@1 (mean reward over k samples) and the rollouts (reused as the routing probe)."""
    rolls = sampler.sample(prompts, k, max_new, temperature, gen)
    pairs = [(p, row[m].tolist()) for p, r in zip(prompts, rolls) for row, m in zip(r.seq[:, len(p):], r.cmask)]
    flat = score_completions(task, pairs, workers)
    per_problem, i = [], 0
    for r in rolls:
        n = r.seq.shape[0]
        per_problem.append(sum(flat[i:i + n]) / n)
        i += n
    return per_problem, rolls


def length_stats(rolls, max_new: int, eos_id) -> dict:
    """Share of completions that hit the token cap without ending (a cut answer scores 0), and mean length. eos_id is the whole declared
    stop set (None, one id or several, see rollout.policy_stops): a row whose last token is any of them ended."""
    n = cut = toks = 0
    stops = rollout.stop_set(eos_id)
    for r in rolls:
        lens = r.cmask.sum(1)
        last = r.seq[torch.arange(r.seq.shape[0]), r.seq.shape[1] - r.cmask.shape[1] + lens.clamp_min(1) - 1]
        hit = lens == max_new
        if stops:
            hit = hit & ~torch.isin(last, torch.tensor(stops, dtype=last.dtype, device=last.device))
        cut += int(hit.sum())
        toks += int(lens.sum())
        n += lens.numel()
    return {"truncated": round(cut / max(n, 1), 4), "mean_tokens": round(toks / max(n, 1), 1)}


def phase_clock(sync_device: str | None):
    """Clock for the per-step phase times. With a CUDA device, wait for the queued GPU work before reading the time, so
    each phase owns its kernels (train.time_sync); without one, plain host time (the default, no added synchronization)."""
    if sync_device is None:
        return time.time

    def clock() -> float:
        torch.cuda.synchronize(sync_device)
        return time.time()
    return clock


def gpu_memory(device: str = "cuda") -> dict:
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"peak_torch_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "gpu_used_gb": round((total - free) / 2**30, 2), "gpu_total_gb": round(total / 2**30, 2)}


def versions() -> dict:
    out = {"torch": torch.__version__}
    for mod in ("transformers", "vllm"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


class StartWeights:
    """The trainable weights at step 0, kept on the CPU, for the KL-to-start metric (cheaper than a second model)."""

    def __init__(self, model):
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.saved = [p.detach().to("cpu", copy=True) for _, p in self.params]

    @torch.no_grad()
    def change(self) -> dict:
        """How far the trainable weights moved: share of entries that changed, and ||w - w0|| / ||w0||."""
        changed = total = 0
        diff_sq = base_sq = 0.0
        for (_, p), s in zip(self.params, self.saved):
            w = p.detach().to("cpu", torch.float32)
            s32 = s.to(torch.float32)
            changed += int((w != s32).sum())
            total += w.numel()
            diff_sq += float((w - s32).pow(2).sum())
            base_sq += float(s32.pow(2).sum())
        return {"share_changed": changed / max(total, 1), "relative_l2": (diff_sq ** 0.5) / max(base_sq ** 0.5, 1e-30)}

    @torch.no_grad()
    def swap(self):
        for (_, p), s in zip(self.params, self.saved):
            tmp = p.detach().to("cpu", copy=True)
            p.copy_(s.to(p.device))
            s.copy_(tmp)


@no_grad()
def kl_to_start(policy, start: StartWeights, rolls, prompts) -> float:
    """K3 estimate of KL(current || start) per completion token, on completions sampled from the current policy."""
    cur = [completion_logprobs(policy, r.seq, len(p)) for p, r in zip(prompts, rolls)]
    start.swap()
    try:
        ref = [completion_logprobs(policy, r.seq, len(p)) for p, r in zip(prompts, rolls)]
    finally:
        start.swap()
    num = den = 0.0
    for c, f, r in zip(cur, ref, rolls):
        m = r.cmask.float()
        d = (f - c) * m
        num += float(((torch.exp(d) - d - 1) * m).sum())
        den += float(m.sum())
    return num / max(den, 1.0)


def set_head_checkpoint(policy, t: dict) -> bool:
    """train.head_checkpoint (default off): run the head in checkpointed chunks under autograd (policy.py
    completion_logprobs). Only policies that give hidden/head (Team 5's) can; asking for it elsewhere is an error."""
    on = bool(t.get("head_checkpoint", False))
    if on and getattr(policy, "_hidden", None) is None:
        raise ValueError("train.head_checkpoint needs a policy with hidden/head (Team 5's model); this one has none")
    policy.head_checkpoint = on
    return on


def chunked_logprobs(policy, seq: torch.Tensor, plen: int, micro_rows: int | None) -> torch.Tensor:
    """completion_logprobs over row chunks: the [rows, T, vocab] fp32 logits are the memory peak (C1/C2 ran out of
    memory on an 80 GB H100 at step 84 with 8 rows x ~1,500 tokens x 50,304 vocab)."""
    if not micro_rows or micro_rows >= seq.shape[0]:
        return completion_logprobs(policy, seq, plen)
    return torch.cat([completion_logprobs(policy, seq[i:i + micro_rows], plen)
                      for i in range(0, seq.shape[0], micro_rows)], 0)


UPDATE_MODES = ("train", "eval", "train_quiet")


def train_mode_randomness(model) -> list[str]:
    """Modules whose forward is random in train mode only: torch dropout with p > 0, and any module with a numeric
    `tok_dropout` > 0 (Team 5's KASHead: vocabulary dropout on head.tok_u rows, teams/05-architecture/harness/week2/
    kas_v2.py). Detected from the module tree, so a renamed config or arm cannot hide it."""
    found = []
    for name, m in model.named_modules():
        p = getattr(m, "tok_dropout", None)
        if isinstance(m, torch.nn.modules.dropout._DropoutNd) and float(m.p) > 0:
            found.append(f"{name or '<model>'}: {type(m).__name__}(p={m.p})")
        elif isinstance(p, (int, float)) and not isinstance(p, bool) and p > 0:
            found.append(f"{name or '<model>'}: {type(m).__name__}.tok_dropout={p}")
    return found


def resolve_update_mode(requested, model, dt: bool) -> dict:
    """The update mode a run uses. auto (or unset) never refuses: a refused one-shot job is a lost job."""
    rand = train_mode_randomness(model)
    if requested in (None, "auto"):
        mode = ("train_quiet" if dt else "eval") if rand else "train"
        why = ("no train-mode randomness: historical train mode" if not rand else
               f"train-mode randomness would add noise to the ratio: {mode}" + (" (dt needs train-mode soft masks)" if dt else ""))
    else:
        mode, why = requested, "explicit" + (f"; WARNING train-mode randomness present and update_mode train: the ratio "
                                             f"carries its noise" if rand and requested == "train" else "")
    return {"requested": requested or "auto", "resolved": mode, "train_mode_randomness": rand, "reason": why}
GATE_MEAN_ABS_TOL = 0.01      # nats; work/lpgate-2026-11-23/PREREG.md (fixed before any run)
GATE_OUTSIDE_FRAC_TOL = 0.005  # share of real tokens whose equal-weights ratio leaves [1 - eps, 1 + eps]


def update_forward_mode(model, update_mode: str) -> None:
    """Module mode of the forwards that feed the ratio. "train" (default) is the trainer's historical behaviour: the update
    runs after model.train(), and old_lp in whatever mode the model is in (eval at step 1, train mode after). "eval" runs
    old_lp and the update in eval mode, the mode every sampler here uses, so train-only layers (dropout, e.g. an output
    head's vocabulary dropout) cannot put noise into ratio = exp(new_lp - old_lp). Gradients flow the same in eval mode.
    "train_quiet": model.train(), then every module train_mode_randomness names goes back to eval (DT soft masks stay)."""
    model.train(update_mode != "eval")
    if update_mode == "train_quiet":
        names = {r.split(":")[0] for r in train_mode_randomness(model)}
        for name, m in model.named_modules():
            if (name or "<model>") in names:
                m.training = False  # this module only: DT masks below it (if any) keep train mode


def logprob_gate(policy, model, items, update_mode: str, eps: float, micro_rows: int | None,
                 mean_abs_tol: float = GATE_MEAN_ABS_TOL, outside_frac_tol: float = GATE_OUTSIDE_FRAC_TOL) -> dict:
    """Identical-weights check before the first update: score sampled tokens with the training forward exactly as the
    update will (module mode `update_mode`, same autocast, same row chunks) and compare with the behaviour policy.

    items: (seq [k, P+T], cmask [k, T], plen, behaviour_lp [k, T] or None). The behaviour log-probs are the sampler's
    own (vLLM rollout_lp) when it reports them; otherwise the eval-mode full forward under the same autocast, i.e. the
    sampler's mode and dtype without its KV cache (the cache's own gap is measured offline, work/lpgate-2026-11-23).
    One extra forward when the reference is given; two when it is not. One host sync. Never changes the weights."""
    was = model.training
    gaps, refs = [], []
    with torch.no_grad():
        for seq, cmask, plen, ref in items:
            if ref is None:
                model.eval()
                ref = chunked_logprobs(policy, seq, plen, micro_rows)
                refs.append("eval_forward")
            else:
                refs.append("rollout_lp")
            update_forward_mode(model, update_mode)
            cur = chunked_logprobs(policy, seq, plen, micro_rows)
            gaps.append((grpo.f64(cur) - grpo.f64(ref))[grpo.home(cmask)])
    model.train(was)
    d = torch.cat(gaps) if gaps else torch.zeros(0, dtype=torch.float64)
    n = int(d.numel())
    if n == 0:
        return {"ok": True, "tokens": 0, "note": "no real tokens"}
    a = d.abs()
    r = torch.exp(d)
    vals = torch.stack([a.max(), a.mean(), ((r < 1 - eps) | (r > 1 + eps)).double().mean(),
                        torch.isfinite(d).all().double()]).tolist()  # one host sync
    rec = {"tokens": n, "max_abs": float(f"{vals[0]:.4g}"), "mean_abs": float(f"{vals[1]:.4g}"),
           "outside_frac": round(vals[2], 6), "finite": bool(vals[3]), "eps": eps, "update_mode": update_mode,
           "reference": sorted(set(refs)), "mean_abs_tol": mean_abs_tol, "outside_frac_tol": outside_frac_tol}
    rec["ok"] = rec["finite"] and vals[1] <= mean_abs_tol and vals[2] <= outside_frac_tol
    return rec


def clip_grad_finite(params, max_norm: float) -> float:
    """Clip the gradient norm and refuse a non-finite one. Called before every optimizer.step: a NaN or inf gradient
    raises here, so the weights, the optimizer moments and its step counter are never touched by that step."""
    params = list(params)
    try:
        gn = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    except RuntimeError as exc:
        raise ValueError(f"non-finite gradient norm; optimizer step refused ({exc})") from exc
    return float(gn)


def backward_group(policy, group, algo: str, clip_eps: float, kl_coef: float, n_groups: int,
                   micro_rows: int | None, bind=None, seq_ratios: list | None = None) -> tuple[float, dict]:
    """Loss and backward for one group, optionally in row chunks. Every loss in grpo.py is a mean over the group's
    rows (grpo, gspo) or a sum divided by rows x T (dr_grpo, rloo), so a chunk's loss times rows_in_chunk / k is
    its exact share, and the summed gradients equal the one-shot gradient.

    The reference KL (kl_coef > 0) is the group-global token mean: the k3 term of grpo.policy_loss summed over each
    chunk's valid tokens and divided by the valid-token count of the whole group, so every chunking gives the same
    value as the unchunked group. (Before 11 Nov it was normalised per chunk and weighted by row share, which is
    wrong for uneven completion lengths.) With kl_coef == 0 this function computes exactly what it did before.

    bind(c), when given, is called before row chunk c's forward (route replay binds that chunk's routes). seq_ratios,
    when given (gspo), receives each chunk's detached sequence ratio exp(mean token log-ratio), grpo.policy_loss's own
    formula, as a device tensor (the caller reads them once per step with grpo.gspo_ratio_stats)."""
    seq, cmask, adv, old_lp, ref_lp, plen, isw = group
    k = seq.shape[0]
    step = micro_rows if micro_rows and micro_rows < k else k
    use_kl = ref_lp is not None and kl_coef > 0
    n_valid = float(cmask.float().sum().clamp_min(1))  # group-global KL denominator
    total, agg = 0.0, {"clip_frac": 0.0, "ratio_mean": 0.0, "kl": 0.0}
    for i in range(0, k, step):
        sl = slice(i, min(i + step, k))
        rows = sl.stop - sl.start
        if bind is not None:
            bind(i // step)
        new_lp = completion_logprobs(policy, seq[sl], plen)
        if seq_ratios is not None:
            m_ = cmask[sl].float()
            lr_ = torch.where(cmask[sl].bool(), new_lp.detach() - old_lp[sl], torch.zeros_like(new_lp))  # padding NaN stays out
            seq_ratios.append(torch.exp(lr_.sum(-1) / m_.sum(-1).clamp_min(1)))
        loss, st = grpo.policy_loss(new_lp, old_lp[sl], adv[sl], cmask[sl], algo, clip_eps, None, 0.0,
                                    None if isw is None else isw[sl])
        share = rows / k
        obj = loss * share
        if use_kl:
            m = cmask[sl].float()
            d = torch.where(cmask[sl].bool(), ref_lp[sl] - new_lp, torch.zeros_like(new_lp))  # select, never NaN * 0
            e_ = torch.exp(d)
            if not bool(torch.isfinite(e_).all()):
                raise ValueError("non-finite reference-KL term (log-ratio overflows exp)")
            kl_part = ((e_ - d - 1) * m).sum() / n_valid  # same k3 as grpo.policy_loss
            obj = obj + kl_coef * kl_part
            agg["kl"] += float(kl_part.detach())
        if not bool(torch.isfinite(obj.detach())):  # refuse before any gradient exists for this chunk
            raise ValueError("non-finite objective before backward")
        (obj / n_groups).backward()
        total += float(loss.detach()) * share / n_groups
        if use_kl:
            total += kl_coef * float(kl_part.detach()) / n_groups
        for key in ("clip_frac", "ratio_mean"):
            agg[key] += st[key] * share
    return total, agg


def backward_objective_v1(policy, group, eps: float, n_tokens: int, micro_rows: int | None, bind=None):
    """Loss and backward for one kept group under objective_v1, optionally in row chunks.

    group = (seq, cmask, adv, sampler_lp, None, plen, None); sampler_lp is the log-probability of each sampled token
    under the policy that sampled it (vLLM's rollout_lp when present, else the trainer's pre-update old_lp).
    n_tokens is the real-token count of ALL kept groups in the step, so each chunk's numerator / n_tokens is its exact
    share of the batch loss and any chunking (or grouping) sums to the same gradient. Returns device tensors only.
    bind(c), when given, is called before row chunk c's forward (route replay)."""
    seq, cmask, adv, sampler_lp, hard_lp, plen, _ = group
    k = seq.shape[0]
    step = micro_rows if micro_rows and micro_rows < k else k
    total, agg = None, {}
    for i in range(0, k, step):
        sl = slice(i, min(i + step, k))
        if bind is not None:
            bind(i // step)
        new_lp = completion_logprobs(policy, seq[sl], plen)
        num, st = grpo.objective_v1_terms(new_lp, sampler_lp[sl], adv[sl], cmask[sl], eps)
        if hard_lp is not None:  # Deletion Tuning: the trainer's soft-mask policy vs the same weights hard-masked
            st = {**st, **soft_hard_terms(new_lp.detach(), hard_lp[sl], cmask[sl], eps)}
        part = num / n_tokens
        part.backward()
        total = part.detach() if total is None else total + part.detach()
        for key, v in st.items():
            agg[key] = v if key not in agg else agg[key] + v
    return total, agg


def backward_decoupled_v1(policy, group, eps: float, n_tokens: int, micro_rows: int | None, tis_clip: float | None,
                          tis_mode: str, kl_coef: float = 0.0, bind=None):
    """backward_objective_v1 for algo decoupled_objective_v1 (quant_objective.decoupled_objective_v1_terms, #204).

    group = (seq, cmask, adv, old_lp, ref_lp, plen, rollout_lp or None): the learner trust region is on old_lp (the
    trainer's own pre-update log-probs), the truncated IS weight on old_lp - rollout_lp. Same contract as
    backward_objective_v1: each chunk's numerator / n_tokens (the batch-global real-token count) is its exact share, so
    any chunking or grouping sums to the same gradient; returns device tensors only. kl_coef > 0 with ref_lp adds
    kl_coef * sum of the k3 term over this chunk's real tokens / n_tokens (decoupled_objective_v1_loss's token-mean KL,
    taken over the batch T)."""
    seq, cmask, adv, old_lp, ref_lp, plen, rollout_lp = group
    k = seq.shape[0]
    step = micro_rows if micro_rows and micro_rows < k else k
    use_kl = ref_lp is not None and kl_coef > 0
    total, agg = None, {}
    for i in range(0, k, step):
        sl = slice(i, min(i + step, k))
        if bind is not None:
            bind(i // step)
        new_lp = completion_logprobs(policy, seq[sl], plen)
        num, st = quant_objective.decoupled_objective_v1_terms(
            new_lp, old_lp[sl], None if rollout_lp is None else rollout_lp[sl], adv[sl], cmask[sl], eps, tis_clip,
            tis_mode)
        if use_kl:
            real = cmask[sl].bool()
            d = torch.where(real, ref_lp[sl].detach() - new_lp, 0.0)
            kl_sum = torch.where(real, torch.exp(d) - d - 1, 0.0).sum()
            num = num + kl_coef * kl_sum
            st = {**st, "kl_sum": kl_sum.detach().double()}
        part = num / n_tokens
        part.backward()
        total = part.detach() if total is None else total + part.detach()
        for key, v in st.items():
            agg[key] = v if key not in agg else agg[key] + v
    return total, agg


def route_chunks(routes: dict, k: int, micro_rows: int | None) -> list[dict]:
    """One group's recorded routes {layer: [k, T, K]} split into the row chunks the backward functions use."""
    step = micro_rows if micro_rows and micro_rows < k else k
    return [{i: r[s:s + step] for i, r in routes.items()} for s in range(0, k, step)]


SOFT_HARD_KEYS = ("sh_k3_sum", "sh_abs_sum", "sh_outside")


def soft_hard_terms(soft_lp: torch.Tensor, hard_lp: torch.Tensor, cmask: torch.Tensor, eps: float) -> dict:
    """Soft/hard mask gap on the real tokens, same engine (HF), same weights, same tokens: r = log pi_soft - log
    pi_hard. Sums (device tensors, no host sync) of K3 = exp(r) - 1 - r and |r|, and the count of tokens whose
    soft/hard ratio alone falls outside [1 - eps, 1 + eps], i.e. tokens the trust-region mask would drop from the
    mask gap even with a perfect sampler. Callers divide by the real-token count."""
    m = cmask.bool()
    r = torch.where(m, soft_lp - hard_lp, torch.zeros_like(soft_lp))
    ratio = torch.exp(r)
    return {"sh_k3_sum": torch.where(m, ratio - 1 - r, torch.zeros_like(r)).sum(dtype=grpo.sum_dtype(r)),
            "sh_abs_sum": r.abs().sum(dtype=grpo.sum_dtype(r)),
            "sh_outside": (m & ((ratio < 1 - eps) | (ratio > 1 + eps))).sum()}


class UpdateProbe:
    """Did the optimizer step change the STORED trainable weights? Samples up to n entries of every trainable tensor
    (strided, fixed positions), snapshots them and their gradients before a step and, after it, compares the share of
    entries whose stored value changed with the share that had a nonzero gradient (AdamW moves every such entry by
    about lr). In bf16 storage a small update rounds back to the old value, so stored/expected falls far below 1.
    One host sync per step."""

    def __init__(self, named, n: int = 512):
        self.views = []
        for _, p in named:
            flat = p.detach().view(-1)
            stride = max(1, flat.numel() // n)
            self.views.append((p, stride, min(n, flat.numel())))
        self.saved = None

    @torch.no_grad()
    def _sample(self):
        return [p.detach().view(-1)[::s][:m].clone() for p, s, m in self.views]

    @torch.no_grad()
    def before(self):
        self.saved = self._sample()
        self.graded = [(p.grad.view(-1)[::s][:m] != 0) if p.grad is not None else torch.zeros(m, dtype=torch.bool,
                       device=p.device) for p, s, m in self.views]

    @torch.no_grad()
    def shares(self) -> tuple[float, float]:
        """(share of probed entries whose stored value changed, share that had a nonzero gradient)."""
        now = self._sample()
        changed = torch.stack([(a != b).sum() for a, b in zip(now, self.saved)]).sum()
        graded = torch.stack([g.sum() for g in self.graded]).sum()
        total = max(sum(int(a.numel()) for a in now), 1)
        both = torch.stack([changed, graded]).tolist()
        return both[0] / total, both[1] / total


@no_grad()
def check_vllm_sync(policy, vllm, prompts, trainable_named, max_new: int = 16) -> dict:
    """Prove that sync() really changes what vLLM samples (lessons file: a silent sync failure looks like
    "RL does not learn"). Zero every q_proj weight in the HF model, and measure the sampler/trainer gap (K3 on
    vLLM's samples) three ways: before the change, after the change without a sync, and after a sync. Then put
    the weights back and sync again. A working sync gives: unsynced gap >> synced gap ~ baseline gap."""
    def gap():
        rolls = vllm.sample(prompts, 2, max_new, 1.0, None)
        ks = [grpo.mismatch(completion_logprobs(policy, r.seq, len(p)), r.rollout_lp, r.cmask)["k3"]
              for p, r in zip(prompts, rolls)]
        return sum(ks) / len(ks)

    targets = [(n, p) for n, p in trainable_named if n.endswith("q_proj.weight")]
    if not targets:
        return {"skipped": "no trainable q_proj weights"}
    base = gap()
    saved = [p.detach().clone() for _, p in targets]
    for _, p in targets:
        p.zero_()
    unsynced = gap()
    vllm.sync(trainable_named)
    synced = gap()
    for (_, p), s_ in zip(targets, saved):
        p.copy_(s_)
    vllm.sync(trainable_named)
    restored = gap()
    ok = unsynced > 10 * max(synced, 1e-4) and synced < 10 * base + 0.05 and restored < 10 * base + 0.05
    return {"baseline_k3": base, "zeroed_unsynced_k3": unsynced, "zeroed_synced_k3": synced,
            "restored_k3": restored, "ok": bool(ok), "sync_path": vllm.sync_path}


@no_grad()
def check_vllm_sync_lora(policy, vllm, prompts, model, lora_cls, max_new: int = 16) -> dict:
    """The sync check for LoRA: give every wrapped layer of the first block a random B (so W + (alpha / r) B A moves
    well away from W in q/k/v/o and the MLP of that block), and measure the sampler/trainer gap before the change,
    after it without a sync, and after syncing the merged weights; then restore B and sync again. Working sync:
    unsynced gap >> synced gap ~ baseline gap. (One perturbed layer moved Qwen2.5-0.5B too little: unsynced k3 was
    only 8.6x the synced one, under the 10x the check asks for.)"""
    def gap():
        rolls = vllm.sample(prompts, 2, max_new, 1.0, None)
        ks = [grpo.mismatch(completion_logprobs(policy, r.seq, len(p)), r.rollout_lp, r.cmask)["k3"]
              for p, r in zip(prompts, rolls)]
        return sum(ks) / len(ks)

    wrapped = [(n, m) for n, m in model.named_modules() if isinstance(m, lora_cls)]
    block = wrapped[0][0].rsplit(".", 2)[0] + "."  # e.g. model.layers.0.
    layers = [(n, m) for n, m in wrapped if n.startswith(block)]
    gen = torch.Generator().manual_seed(0)
    base = gap()
    saved = [m.lora_B.detach().clone() for _, m in layers]
    for (_, m), s_ in zip(layers, saved):
        m.lora_B.copy_(torch.randn(s_.shape, generator=gen).to(s_))
    unsynced = gap()
    vllm.sync(lora_stream(model, lora_cls))
    synced = gap()
    for (_, m), s_ in zip(layers, saved):
        m.lora_B.copy_(s_)
    vllm.sync(lora_stream(model, lora_cls))
    restored = gap()
    ok = unsynced > 10 * max(synced, 1e-4) and synced < 10 * base + 0.05 and restored < 10 * base + 0.05
    return {"baseline_k3": base, "perturbed_layer": f"{block}* ({len(layers)} layers)", "perturbed_unsynced_k3": unsynced,
            "perturbed_synced_k3": synced, "restored_k3": restored, "ok": bool(ok), "sync_path": vllm.sync_path}


@no_grad()
def check_vllm_sync_dt(policy, vllm, prompts, dtmask, model, max_new: int = 16) -> dict:
    """The sync check for Deletion Tuning: delete one whole masked layer (all its logits negative), and measure the
    sampler/trainer gap before the change, after it without a sync, and after syncing the hard-masked weights; then
    restore the logits and sync again. Working sync: unsynced gap >> synced gap ~ baseline gap."""
    def gap():
        rolls = vllm.sample(prompts, 2, max_new, 1.0, None)
        ks = [grpo.mismatch(completion_logprobs(policy, r.seq, len(p)), r.rollout_lp, r.cmask)["k3"]
              for p, r in zip(prompts, rolls)]
        return sum(ks) / len(ks)

    was_training = model.training
    model.eval()  # hard mask: the policy the sampler is supposed to hold
    name, layer = dtmask.masked_layers(model)[0]
    base = gap()
    saved = layer.gate.detach().clone()
    layer.gate.fill_(-1.0)
    unsynced = gap()
    vllm.sync(dt_hard_weights(dtmask, model))
    synced = gap()
    layer.gate.copy_(saved)
    vllm.sync(dt_hard_weights(dtmask, model))
    restored = gap()
    model.train(was_training)
    ok = unsynced > 10 * max(synced, 1e-4) and synced < 10 * base + 0.05 and restored < 10 * base + 0.05
    return {"baseline_k3": base, "deleted_layer": name, "deleted_unsynced_k3": unsynced, "deleted_synced_k3": synced,
            "restored_k3": restored, "ok": bool(ok), "sync_path": vllm.sync_path}


def train(cfg: dict) -> dict:
    """train._train behind the global exposure budget (train.exposure_budget, OFF by default; V3-PK-005): a step that fails frees its hold and
    rolls the ledger's accepted lineage back to the last checkpoint (the attempt stays spent), then the error propagates."""
    t = cfg["train"]
    guard = exposure_guard.from_config(t.get("exposure_budget"), Path(cfg.get("out_dir", "out")).name, paid_launch=t.get("paid_launch"))
    try:
        return _train(cfg, guard)
    except BaseException as exc:
        if guard is not None:
            guard.fail_quietly(exc)       # a failing ledger must not hide the error that is propagating
        raise


def _train(cfg: dict, exposure=None) -> dict:
    capability_gate.check_capabilities(cfg)  # single-turn synchronous only; refused before anything is created
    if cfg["task"].get("kind") == "stdio":
        require_docker_runner()  # before any model, folder or state exists
    seed = int(cfg.get("seed", 1234))
    random.seed(seed)
    torch.manual_seed(seed)
    device = cfg.get("device", "cpu")
    out = Path(cfg.get("out_dir", "out"))
    out.mkdir(parents=True, exist_ok=True)
    t = cfg["train"]
    if t.get("save_trainable_dtype", "bfloat16") not in ("bfloat16", "float32"):
        raise ValueError("train.save_trainable_dtype must be bfloat16 or float32")
    algo, k, max_new = t["algo"], int(t["k"]), int(t["max_new"])
    temperature = float(t["temperature"])
    if temperature != 1.0:
        # Every training sampler (policy, g5_batch, hf_batch, vllm, quant) scores with raw log_softmax(logits) and uses
        # those values as pi_sampler / old_lp. Sampling at T != 1 draws from softmax(logits / T), so the stored
        # denominator would not be the sampling distribution (PT-005). Refused before any model is loaded.
        raise ValueError(f"training needs temperature 1.0 (got {temperature:g}): the trainer scores with the raw model "
                         "distribution, so a tempered sampler would make the sampler ratio and the trust-region mask wrong")
    if algo not in TRAIN_ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {TRAIN_ALGOS}")
    decoupled = algo == DECOUPLED_V1
    v1 = algo == grpo.OBJECTIVE_V1 or decoupled  # objective_v1's trainer path: batch-global T, closed mask, no clipping
    adv_algo = grpo.OBJECTIVE_V1 if decoupled else algo  # decoupled keeps objective_v1's advantages r - mean(r)
    if t.get("tis_mode") is not None and not decoupled:
        raise ValueError("train.tis_mode is for algo decoupled_objective_v1")
    tis_mode = None
    if decoupled:  # resolve the IS defaults into t, so the state identity records what the run computes
        tis_mode = t.get("tis_mode") or "truncate"
        tis_clip_d = (None if t["tis_clip"] is None else float(t["tis_clip"])) if "tis_clip" in t else 2.0
        if tis_mode not in quant_objective.TIS_MODES:
            raise ValueError(f"train.tis_mode must be one of {quant_objective.TIS_MODES}")
        if tis_clip_d is not None and not 1.0 <= tis_clip_d < float("inf"):
            raise ValueError("train.tis_clip must be finite and >= 1 (or null for no IS weight) with decoupled_objective_v1")
        t = {**t, "tis_clip": tis_clip_d, "tis_mode": tis_mode}
    gspo_clip = None
    if algo == "gspo":  # once at start: a GRPO-sized clip on GSPO's sequence ratio almost never clips (grpo.py)
        ce_ = float(t.get("clip_eps", 0.2))
        gspo_clip = {"clip_eps": ce_, "warn_above": grpo.GSPO_CLIP_WARN_ABOVE, "paper_clip": list(grpo.GSPO_PAPER_CLIP),
                     "warned": ce_ > grpo.GSPO_CLIP_WARN_ABOVE}
        if gspo_clip["warned"]:
            warnings.warn(f"gspo clip_eps={ce_:g} on the sequence ratio is a token-level value; the GSPO paper clips at "
                          f"1 - {grpo.GSPO_PAPER_CLIP[0]:g} / 1 + {grpo.GSPO_PAPER_CLIP[1]:g} (rows log gspo_ratio to "
                          "calibrate it)", grpo.GSPOClipWarning, stacklevel=2)
    route_replay = bool(t.get("route_replay", False))
    if route_replay and cfg["model"]["kind"] not in ("team5", "team5_adapter"):
        raise ValueError("train.route_replay replays Team 5 MoE routes: model.kind team5 or team5_adapter only")
    if v1 and not decoupled:  # refuse silent additions to the lead's contract
        if float(t.get("kl_coef", 0)) > 0:
            raise ValueError("objective_v1 has no reference-KL term (rl/objective_v1.md); set kl_coef: 0")
        if t.get("tis_clip"):
            raise ValueError("objective_v1 uses the sampler ratio only as a mask; tis_clip would add IS weighting")
    tr_eps = float(t.get("tr_epsilon", grpo.TR_EPSILON))
    update_mode = t.get("update_mode")  # None/auto: resolved from the model's modules once it is built
    if update_mode not in (None, "auto", *UPDATE_MODES):
        raise ValueError(f"train.update_mode must be one of {('auto',) + UPDATE_MODES}")
    if update_mode == "eval" and t.get("dt"):
        raise ValueError("train.update_mode eval is not for Deletion Tuning: its mask layers are soft only in train mode")
    gate_cfg = t.get("logprob_gate")  # opt-in identical-weights check before the first update (logprob_gate)
    if gate_cfg is True:
        gate_cfg = {}
    if gate_cfg not in (None, False) and not isinstance(gate_cfg, dict):
        raise ValueError("train.logprob_gate must be true or a mapping {mean_abs_tol, outside_frac_tol, eps, prompts, max_new}")
    if isinstance(gate_cfg, dict) and t.get("dt"):
        raise ValueError("train.logprob_gate is not for Deletion Tuning: its soft (train) and hard (eval) masks differ by design")
    gate_rec = None
    state_dir = Path(t["state_dir"]) if t.get("state_dir") else None
    state_every = int(t.get("state_every", t.get("eval_every", 10)))
    deadline = float(t["deadline_unix"]) if t.get("deadline_unix") is not None else None
    cohort_k = int(t.get("cohort_eval_k", 0))
    call_steps = int(t["max_steps_this_call"]) if t.get("max_steps_this_call") else None
    max_train_s = float(t["max_train_seconds"]) if t.get("max_train_seconds") is not None else None
    time_sync = bool(t.get("time_sync", False)) and str(device).startswith("cuda")
    clock = phase_clock(device if time_sync else None)
    sampler_kind = t.get("sampler") or ("hf_batch" if cfg["model"]["kind"] in ("hf", "tiny_olmoe") else "policy")
    if sampler_kind == "vllm" and cfg["model"].get("init_state"):
        raise ValueError("model.init_state is incompatible with the vLLM sampler; use a sampler backed by the trainer")
    if cfg["model"]["kind"] == "team5_adapter" and sampler_kind not in ("policy", "g5_batch", "quant"):
        raise ValueError(f"sampler {sampler_kind} is not available for the G5 LanguageModel; use sampler: policy or g5_batch")
    if route_replay and sampler_kind not in ("policy", "g5_batch", "quant"):
        raise ValueError(f"train.route_replay records routes with sampler policy, g5_batch or quant, not {sampler_kind}")
    quant_cfg = t.get("quant")
    if (sampler_kind == "quant") != (quant_cfg is not None):
        raise ValueError("train.sampler: quant and train.quant come together")
    if quant_cfg is not None:
        unknown = set(quant_cfg) - {"scheme", "max_k3", "guard"}
        if unknown or quant_cfg.get("scheme") not in quant_rollout.SCHEMES:
            raise ValueError(f"train.quant needs scheme (one of {quant_rollout.SCHEMES}) and optionally max_k3, guard; "
                             f"got {quant_cfg}")
        if temperature != 1.0:
            raise ValueError("train.sampler quant needs temperature 1.0 (sampler ratio contract)")
        if t.get("dt") or gate_cfg not in (None, False):
            raise ValueError("train.sampler quant is not for Deletion Tuning or logprob_gate: the sampler differs by design")
    max_k3 = float(quant_cfg["max_k3"]) if quant_cfg and quant_cfg.get("max_k3") is not None else None
    quant_guard = bool(quant_cfg.get("guard", True)) if quant_cfg else False
    check = None
    if t.get("rollout_check") is not None:
        if sampler_kind != "quant" or cfg["model"]["kind"] not in ("team5", "team5_adapter"):
            raise ValueError("train.rollout_check needs sampler quant and a Team 5 model (model.kind team5 or "
                             "team5_adapter): Team 9's scorer builds Team 5's model only")
        check = rollout_check.RolloutCheck(t["rollout_check"])
    if sampler_kind == "g5_batch" and cfg["model"]["kind"] != "team5_adapter":
        raise ValueError("sampler g5_batch is for the G5 LanguageModel (model.kind team5_adapter)")
    if t.get("dt"):  # capability matrix (PT-007): every unsupported Deletion Tuning combination fails here, before any model exists
        if cfg["model"]["kind"] == "team5_adapter":
            raise ValueError("Deletion Tuning inside the RL loop is not supported for the G5 adapter. Supported G5 experiment: "
                             "DT-SFT (capstone/sft_g5.py --method dt) and then ordinary RL on the baked weights with keep_zero. "
                             "In-loop DT on G5 needs its own adapter integration and validation first.")
        if not v1 or decoupled or t.get("trainable"):
            raise ValueError("train.dt needs algo objective_v1 (not decoupled_objective_v1 or GRPO), an hf model and no "
                             "train.trainable patterns")
    pool = None
    if int(t.get("reward_pool", 0)) > 0:  # before any model loads: the workers must be forked from a small process
        if cfg["task"]["kind"] != "stdio":
            raise ValueError("train.reward_pool is for task.kind stdio")
        import score_pool  # noqa: PLC0415
        pool = score_pool.ScorePool(int(t["reward_pool"]))
    vllm = None
    if sampler_kind == "vllm":  # vLLM reserves its share of the GPU first, then the training model loads
        vllm = rollout.VLLMSampler(cfg["model"]["path"], seed=seed, **t.get("vllm", {}))
    policy, tok = build_model(cfg["model"], device)
    init_state_info = None
    behavior_sha = capability_gate.behavior_identity(cfg, policy.eos_id, sampler_kind)  # frozen for the run (synchronous: one version per step)
    if cfg["model"].get("init_state"):  # a trained state dict (e.g. SFT output) for the same architecture
        from safetensors.torch import load  # noqa: PLC0415
        ip = Path(cfg["model"]["init_state"])
        raw = ip.read_bytes()
        want = cfg["model"].get("init_state_sha256")
        got = hashlib.sha256(raw).hexdigest()
        if want and want != got:
            raise ValueError(f"model.init_state sha256 {got} != expected {want}")
        tied_skipped = load_init_state(policy.model, load(raw))
        del raw
        init_state_info = {"path": str(ip), "sha256": got}
        if exposure is not None:   # V10-PT-002: the initializer's exposure parent is read from its sidecar for exactly these bytes, before anything is spent
            init_state_info["exposure_parent"] = initializer_parent(ip, got, exposure_guard.paid_launch_requested(t.get("paid_launch")))
        if tied_skipped:
            init_state_info["tied_keys_not_in_file"] = tied_skipped
    task = build_task(cfg["task"], tok, seed) if pool is None else build_task(cfg["task"], tok, seed, pool)

    model = policy.model
    mode_rec = resolve_update_mode(update_mode, model, bool(t.get("dt")))
    update_mode = mode_rec["resolved"]
    print(json.dumps({"update_mode": mode_rec}), flush=True)
    t = {**t, "update_mode": update_mode}  # the resolved mode is what state_identity sees (key only when != train)
    cfg = {**cfg, "train": t}
    adapter = getattr(tok, "adapter_result", None)  # team5_adapter: one router/trainable set for everything below
    if adapter is not None:
        if t.get("trainable") or cfg.get("router_patterns") or t.get("router_trainable"):
            raise ValueError("model.kind team5_adapter takes trainable and router sets from the adapter config only")
        patterns = tuple(adapter.bundle.selection["router_patterns"])
    else:
        set_trainable(model, t.get("trainable"))
        patterns = tuple(cfg.get("router_patterns", router.ROUTER_PATTERNS))
    router_trainable = bool(t.get("router_trainable", False))  # control runs only; Gate 4 keeps the router frozen
    dense = bool(cfg["model"].get("dense", False))  # explicit opt-out for dense models (no router to freeze)
    if dense and (adapter is not None or router_trainable):
        raise ValueError("model.dense is for dense HF models only")
    if dense:
        frozen = []
    elif router_trainable:
        frozen = []
        for _, p_ in router.router_params(model, patterns):
            p_.requires_grad_(True)
    else:
        frozen = router.freeze_router(model, patterns)
        router.assert_router_frozen(model, patterns)
    if adapter is not None and frozen != adapter.bundle.selection["router_names"]:
        raise RuntimeError(f"frozen routers {frozen} differ from the adapter's {adapter.bundle.selection['router_names']}")
    checksum_before = "dense model: no router" if dense else router.router_checksum(model, patterns)
    bias_before = router.router_bias_checksum(model)
    dt_cfg, dtmask, dt_info = t.get("dt"), None, None
    if dt_cfg:  # Deletion Tuning as the RL method: the only trainable tensors are the mask logits
        if not v1 or decoupled or adapter is not None or t.get("trainable"):
            raise ValueError("train.dt needs algo objective_v1, an hf model and no train.trainable patterns")
        dtmask = load_dt()
        dt_total = int(dt_cfg.get("alpha_steps", int(t["steps"]) * int(t.get("ppo_epochs", 1))))
        dt_names = dtmask.convert(model, dtmask.TARGET_SETS[dt_cfg.get("targets", "gate")],
                                  float(dt_cfg.get("alpha_start", 100.0)), float(dt_cfg.get("alpha_end", 1000.0)),
                                  dt_total, seed=seed)
        n_cal = int(dt_cfg.get("calib_prompts", 64))
        cal = ({"input_ids": torch.tensor([p_], dtype=torch.long), "attention_mask": torch.ones(1, len(p_), dtype=torch.long)}
               for p_ in task.train[:n_cal])  # prompts only, as in the official GRPO calibration
        with policy.autocast():
            scores = dtmask.wanda_scores(model, cal, device)
        dt_info = {"targets": dt_cfg.get("targets", "gate"), "masked_layers": len(dt_names), "alpha_steps": dt_total,
                   "alpha": [float(dt_cfg.get("alpha_start", 100.0)), float(dt_cfg.get("alpha_end", 1000.0))],
                   "lambda": float(dt_cfg.get("lambda", 1e-5)), "calib_prompts": min(n_cal, len(task.train)),
                   "wanda_prior": dtmask.apply_wanda_prior(model, scores, float(dt_cfg.get("eta", 1 / 2048)),
                                                           float(dt_cfg.get("prior_strength", 3.0))),
                   "deletion_at_init": dtmask.deletion_stats(model), "band_at_init": dtmask.band_stats(model),
                   "official": dtmask.OFFICIAL}
        del scores
        model.eval()
    lora_cfg, lora_cls, lora_info = t.get("lora"), None, None
    lora_warned, lora_retained = False, []  # the bf16 sampler's share of the LoRA update, per synced step
    if lora_cfg:  # LoRA as the RL method: the only trainable tensors are lora_A / lora_B (the SFT bench's code)
        if (dt_cfg or adapter is not None or t.get("trainable") or sampler_kind == "quant"
                or cfg["model"]["kind"] not in ("hf", "tiny_olmoe")):
            raise ValueError("train.lora needs a Hugging Face model (kind hf or tiny_olmoe), no train.dt, no "
                             "train.trainable patterns and no sampler quant")
        bench = load_bench()
        lora_cls = bench.LoRALinear
        lora_info = bench.apply_method(model, "lora", argparse.Namespace(
            lora_r=int(lora_cfg.get("r", 4)), lora_alpha=float(lora_cfg.get("alpha", 8.0)), seed=seed))
        if not lora_info["wrapped_modules"]:
            raise ValueError(f"train.lora wrapped no layer (targets {lora_info['targets']})")
    freeze_shared = bool(t.get("freeze_shared_experts", False))
    shared_patterns = tuple(cfg.get("shared_expert_patterns", router.SHARED_EXPERT_PATTERNS))
    shared_frozen = router.freeze_shared_experts(model, shared_patterns) if freeze_shared else []
    shared_checksum_before = router.shared_expert_checksum(model, shared_patterns) if freeze_shared else None
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_fp32 = use_fp32_master(policy) if t.get("fp32_master", True) and not dt_cfg else 0
    if t.get("autocast") is not None:
        # Explicit compute dtype. A G5 checkpoint is stored in fp32 (train_week2 keeps fp32 weights under CUDA bf16
        # autocast), so use_fp32_master converts nothing and, without this, the policy runs entirely in fp32. G5's KE2
        # projection also returns fp32 by design, so bf16-stored G5 weights only run under autocast.
        if t["autocast"] != "bf16":
            raise ValueError("train.autocast must be bf16 or unset")
        policy.amp_dtype = torch.bfloat16
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    kz_cfg, kz, kz_log = t.get("keep_zero"), None, {"max_deleted_nonzero": 0}
    kz_identity = None
    if kz_cfg is not None or t.get("log_zero_share"):
        import keep_zero as keep_zero_mod  # noqa: PLC0415
        masks, enforce = {}, False
        if kz_cfg is not None:
            if not kz_cfg.get("path"):
                raise ValueError("train.keep_zero.path must name the baked keep mask")
            masks, digests = keep_zero_mod.load_masks_with_digests(kz_cfg["path"])
            for key, digest in digests.items():
                expected = kz_cfg.get(key)
                if expected is not None and expected != digest:
                    raise ValueError(f"train.keep_zero {key} {digest} != expected {expected}")
            enforce = bool(kz_cfg.get("enforce", False))
            kz_identity = {**digests, "enforce": enforce}
            kz_log["mask"] = {"path": str(kz_cfg["path"]), **digests}
        kz = keep_zero_mod.KeepZero(trainable_named, masks, enforce, float(t.get("weight_decay", 0.0)))
        kz_log.update(masked_entries=kz.n_masked, deleted_at_start=kz.n_deleted0,
                      deleted_share_of_masked_at_start=round(kz.n_deleted0 / max(kz.n_masked, 1), 6),
                      deleted_nonzero_at_start=kz.deleted_nonzero(), zero_share_at_start=round(kz.zero_share(), 6),
                      enforce=enforce if kz_cfg is not None else None)
        if kz_log["deleted_nonzero_at_start"]:
            raise ValueError(f"{kz_log['deleted_nonzero_at_start']} deleted weights are nonzero before RL starts")

    lora_stats: dict = {}  # filled by the LoRA sync stream once vllm.sync has used it up

    def sync_named():  # what the sampler must hold after an update
        if dt_cfg:
            return dt_hard_weights(dtmask, model)
        if lora_cfg:
            lora_stats.clear()
            return lora_stream(model, lora_cls, on_stats=lora_stats.update)
        return trainable_named
    pad_id = tok.pad_token_id if tok is not None and tok.pad_token_id is not None else None
    if sampler_kind == "quant":
        sampler = quant_rollout.QuantRolloutSampler(policy, quant_cfg["scheme"], pad_id,
                                                    router_patterns=() if dense else patterns)
    else:
        if sampler_kind == "g5_batch":
            max_rows = {"max_rows": int(t.get("sampler_max_rows", 128))}
        elif sampler_kind == "hf_batch":  # unset: one generate for every row, as before the option existed
            max_rows = {"max_rows": int(t["sampler_max_rows"]) if t.get("sampler_max_rows") is not None else None}
        else:
            max_rows = {}
        sampler = rollout.make_sampler(sampler_kind, policy, vllm, pad_id, **max_rows)
    eval_sampler = getattr(sampler, "exact", sampler)  # a quantized sampler trains; the learner is what gets evaluated
    ref = None
    if float(t.get("kl_coef", 0)) > 0:
        ref = copy.deepcopy(policy)
        ref.model.requires_grad_(False)
        ref.model.eval()
    start_w = StartWeights(model)  # CPU copy of the trainable weights: weight-change check, and KL to start
    opt_kind = str(t.get("optimizer", "adamw"))
    lr_val = float(t["lr"])
    muon_lr_explicit = "muon_lr" in t and t["muon_lr"] is not None
    muon_lr_val = float(t["muon_lr"]) if muon_lr_explicit else lr_val
    if opt_kind in ("hybrid_muon", "muon") and (
        not muon_lr_explicit or (muon_lr_val <= MUON_LR_STALL_WARN_AT and muon_lr_val <= 2.0 * lr_val)
    ):
        warnings.warn(
            f"optimizer={opt_kind!r} with muon_lr={muon_lr_val:g} (lr={lr_val:g}, explicit={muon_lr_explicit}): "
            f"Muon spectral-norm updates stalled at 1e-5 in Studies 24-25; set an explicit muon_lr "
            f"(1e-4..3e-4 operating band on external surrogates; 1e-3 collapsed syntax) and calibrate on your model.",
            MuonLRScaleWarning,
            stacklevel=2,
        )
    capstone_dir = str(HERE.parent / "capstone")
    if capstone_dir not in sys.path:
        sys.path.insert(0, capstone_dir)
    import hybrid_optim as ho  # noqa: PLC0415  capstone/hybrid_optim.py
    opt = ho.build_optimizer(
        trainable_named,
        kind=opt_kind,
        lr=lr_val,
        muon_lr=muon_lr_val,
        wd=float(t.get("weight_decay", 0.0)),
        # RL's AdamW has always run torch's default betas; hybrid Muon's AdamW group takes 0.95, as Team 5's does
        betas=(0.9, 0.999) if opt_kind == "adamw" else (0.9, 0.95),
        dt_gate_optim=str(t.get("dt_gate_optim", "adamw")),
        skip_zero_grad_muon=True,
    )
    if kz is not None:
        raw_opt = opt.named[0][1] if len(opt.named) == 1 else opt
        kz.check_optimizer(raw_opt)
    tis_clip = float(t["tis_clip"]) if t.get("tis_clip") else None
    micro_rows = int(t["micro_rows"]) if t.get("micro_rows") else None
    set_head_checkpoint(policy, t)
    probe_w = UpdateProbe(trainable_named) if v1 else None
    dt_layer0 = dtmask.masked_layers(model)[0][1] if dt_cfg else None
    # DT logits far from zero are saturated (gradient far below Adam's eps), so most of them rightly do not move:
    # the lost-update rule, written for ordinary weights, would misfire. The shares are still logged.
    fail_on_lost = bool(t.get("fail_on_lost_update", not dt_cfg))
    min_stored = float(t.get("min_stored_update_ratio", 0.5))
    reward_workers = int(t.get("reward_workers", 1))
    retry_cap = int(t.get("retry_attempts", 1))          # RL-14: attempts per sample when the scorer (not the model) fails; 1 = no retry
    ledger = retry_ledger.RetryLedger(retry_cap)
    if retry_cap > 1 and reward_workers > 1:
        raise ValueError("train.retry_attempts > 1 is wired for reward_workers 1 only (the pooled scorer is retried by its own pool)")
    raw_reward = task.reward                              # the training groups retry through score_group; evaluation and screening through this wrapper
    if retry_cap > 1:
        eval_calls = itertools.count()

        def task_reward_with_retry(p, c):
            return retry_ledger.score_group(ledger, f"eval:{next(eval_calls)}", "eval", "unknown", [c], lambda c_: raw_reward(p, c_))[0]

        task.reward = task_reward_with_retry
    log_routing = bool(t.get("routing_log", False)) and bool(routing.router_modules(model))
    t5rr, rr_copy = None, {}
    if route_replay:
        import team5_route_replay as t5rr  # noqa: PLC0415
        # refuses here, before any sampling: no Team 5 MoE, an older or changed MoE.forward, or a #892 arm switched on
        t5rr.RouteReplay(model, "record")
        if sampler_kind == "quant":  # record the copy's routes inside its own rollout_lp forward (no extra forward)
            refresh_ = sampler.refresh

            def record_copy():
                q_ = refresh_()
                if rr_copy.get("want"):  # training rollouts only; the guard's held-out sampling is left alone
                    hidden_, rr_copy["routes"] = q_._hidden, []
                    if hidden_ is None:
                        raise ValueError("train.route_replay with sampler quant needs a split-head Team 5 policy")

                    def hidden(m, ids, mask):  # completion_logprobs' trunk forward; decoding calls _forward instead
                        with t5rr.RouteReplay(m, "record") as rec_q:
                            h_ = hidden_(m, ids, mask)
                        rr_copy["routes"].append(rec_q.last_routes())
                        return h_
                    q_._hidden = hidden  # q_ is the copy's own Policy object (Policy.with_model), not the learner's
                return q_
            sampler.refresh = record_copy
    n_experts = getattr(getattr(model, "config", None), "num_experts", None)
    # Native sampling draws on the model's device, so its generator lives there; HF/vLLM keep host-side generators.
    gen_device = device if sampler_kind in ("policy", "g5_batch", "quant") and not isinstance(policy, HFPolicy) else "cpu"
    gen = torch.Generator(device=gen_device).manual_seed(seed)
    order = list(range(len(task.train)))
    fixture_smoke = adapter is not None and adapter.status != "READY"
    metrics_path = out / ("smoke_metrics.jsonl" if fixture_smoke else "metrics.jsonl")
    if fixture_smoke:
        (out / "FIXTURE_SMOKE_NOT_A_RESULT").write_text(f"Built from a {adapter.status} adapter config "
                                                        f"(mode {adapter.mode}); not a G5 result.\n")
    gen_cohort = torch.Generator(device=gen_device).manual_seed(seed + 3)  # train-cohort evaluation stream
    gen_extra = torch.Generator(device=gen_device).manual_seed(seed + 1)  # own stream: training stays as without it
    gens = {"gen": gen, "gen_extra": gen_extra, "gen_cohort": gen_cohort}
    if quant_guard:  # own stream; only quant runs have it, so older states restore as before
        gens["gen_quant"] = torch.Generator(device=gen_device).manual_seed(seed + 5)
    evals_path = out / "evals.jsonl"
    resumed, start_step, prior_s, cohort_ids = None, 0, 0.0, None
    if state_dir is not None:
        identity = state_identity(
            cfg, trainable_named, init_state_sha256=init_state_info["sha256"] if init_state_info else None,
            keep_zero_identity=kz_identity, protocol=protocol_identity(cfg["model"], policy, tok, adapter, sampler_kind),
        )
        if exposure is not None:       # the budget declaration is part of what a resume must share; off adds no key
            identity["exposure"] = exposure.identity()
        resumed = load_state(state_dir, identity)
        if exposure is not None:       # V6-PK-007: a resume restores its checkpoint; a fresh start (no saved state) is the origin: unsaved work leaves the lineage
            exposure.restore(resumed.get("exposure") if resumed is not None else None)
    if exposure is not None and resumed is None and init_state_info is not None:   # a fresh start from a trained initializer: its parent (a resume has its own saved state)
        bind_initializer_parent(exposure, init_state_info.get("exposure_parent"))
    quant_stop = resumed.get("quant_stop") if resumed is not None else None  # a stop stays after a restart
    if check is not None:
        check.start(state_dir, int(resumed["step"]) if resumed is not None else 0)
    if resumed is not None:
        with torch.no_grad():
            for n_, p_ in trainable_named:
                p_.copy_(resumed["trainable"][n_].to(p_.device, p_.dtype))
        if kz is not None:
            kz.check("restored checkpoint")
        opt.load_state_dict(resumed["opt"])
        opt.optim_seconds, opt.steps = 0.0, 0  # the summary's share is optimizer time over this invocation's time
        random.setstate(resumed["py_random"])
        torch.set_rng_state(resumed["torch_rng"])
        for name_, g_ in gens.items():
            g_.set_state(resumed["gens"][name_])
        order, start_step, prior_s = list(resumed["order"]), int(resumed["step"]), float(resumed["elapsed_s"])
        cohort_ids = resumed["cohort_ids"]
        if dt_cfg:
            for _, m_ in dtmask.masked_layers(model):
                m_.current_step = int(resumed["dt_steps"])
        if vllm is not None:  # the sampler must hold the restored weights before anything is sampled
            vllm.sync(sync_named())
        print(json.dumps({"resumed_from": resumed["_file"], "step": start_step, "elapsed_s": round(prior_s, 1)}),
              flush=True)
    elif dt_cfg and vllm is not None:
        vllm.sync(sync_named())  # the Wanda prior already deletes a few weights: the sampler starts from them
    dt_prev = dtmask.keep_masks(model) if dt_cfg else None  # hard mask before the next update (gross flip counts)
    if resumed is not None:
        read_jsonl(metrics_path, start_step)  # drop rows of steps that will be redone
    past_evals = (read_jsonl(evals_path, start_step if resumed.get("evaluated") else start_step - 1)
                  if resumed is not None else [])
    if resumed is None and evals_path.exists():
        evals_path.unlink()
    metrics_f = open(metrics_path, "a" if resumed is not None else "w")
    start = time.time()
    heldout_curve, heldout_scores, routing_curve = [], {}, []
    cohort_scores: dict = {}
    for r_ in past_evals:  # results measured before the restart count as measured
        if r_["name"] == "heldout":
            heldout_curve.append((r_["step"], r_["pass"]))
            heldout_scores[r_["step"]] = r_["scores"]
        elif r_["name"] == "train_cohort":
            cohort_scores[r_["step"]] = r_["scores"]

    def write_state(step, evaluated=False):
        # evaluated: the step's evaluations (which draw on gen) are done and logged; a state saved before them makes
        # the resumed run drop and redo them, so the generators stay where an uninterrupted run has them
        if exposure is not None:       # the ledger checkpoint and this state are made together; the state names it
            exposure.checkpoint(f"state{step}{'e' if evaluated else ''}")
        payload = {"identity": identity, "step": step, "order": list(order), "cohort_ids": cohort_ids,
                   **({"exposure": exposure.state()} if exposure is not None else {}),
                   "evaluated": evaluated,
                   "elapsed_s": prior_s + time.time() - start,
                   "trainable": {n_: p_.detach().to("cpu", copy=True) for n_, p_ in trainable_named},
                   "dt_steps": dtmask.masked_layers(model)[0][1].current_step if dt_cfg else None,
                   "opt": opt.state_dict(), "py_random": random.getstate(), "torch_rng": torch.get_rng_state(),
                   "gens": {name_: g_.get_state() for name_, g_ in gens.items()},
                   **({"quant_stop": quant_stop} if quant_stop else {})}
        try:
            rec_ = save_state(state_dir, step, payload)
        except BaseException:
            if exposure is not None:
                exposure.abandon()      # the state did not commit: its ledger checkpoint never becomes the accepted parent (V8-PK-003)
            raise
        if exposure is not None:
            exposure.confirm()          # the state is on disk: the prepared ledger checkpoint is now the durable parent
        print(json.dumps({"state_saved": rec_}), flush=True)
        return rec_

    def export_check(step):  # the weights as they are now, and the copy a rollout would use
        t0_ = time.time()
        copy_ = quant_rollout.quantized_copy(model, sampler.scheme, sampler.router_patterns)[0]
        rollout_check.export(check.dir, step, None if check.control else model, copy_, sampler.scheme,
                             adapter.bundle.spec if adapter is not None else policy.model_spec,
                             adapter.manifest["tokenizer"]["sha256"] if adapter is not None else None)
        return round(time.time() - t0_, 3)

    def cohort_eval(step):
        c0_ = time.time()
        scores, rolls = evaluate(eval_sampler, task, task.train, cohort_k, max_new, temperature, gen_cohort, reward_workers)
        cohort_scores[step] = scores
        rec_ = {"name": "train_cohort", "step": step, "k": cohort_k, "problems": len(scores),
                "prompt_order_sha256": prompt_order_sha256(task, task.train),
                "pass": sum(scores) / len(scores), "scores": scores, **length_stats(rolls, max_new, rollout.policy_stops(policy)),
                "reasons": pop_reasons(task), "seconds": round(time.time() - c0_, 1)}
        append_jsonl(evals_path, rec_)
        print(json.dumps({k_: v for k_, v in rec_.items() if k_ != "scores"}), flush=True)
    probe: dict = {}
    eval_k = int(t.get("eval_k", 4))
    heldout_max_new = int(t.get("heldout_max_new", max_new))
    extra_max_new = int(t["extra_eval_max_new"]) if t.get("extra_eval_max_new") else None
    extra_evals: dict = {}

    def extra_eval(step):
        scores, rolls = evaluate(eval_sampler, task, task.heldout, eval_k, extra_max_new, temperature, gen_extra,
                                 reward_workers)
        extra_evals[step] = {"pass": sum(scores) / len(scores), "scores": scores,
                             **length_stats(rolls, extra_max_new, rollout.policy_stops(policy))}
        print(json.dumps({"extra_eval_step": step, "max_new": extra_max_new,
                          **{k_: v for k_, v in extra_evals[step].items() if k_ != "scores"}}), flush=True)

    def log_heldout(step):
        c0_ = time.time()
        pop_reasons(task)  # start this evaluation's reason counts from zero
        scores, rolls = evaluate(eval_sampler, task, task.heldout, eval_k, heldout_max_new, temperature, gen, reward_workers)
        r = sum(scores) / len(scores)
        heldout_curve.append((step, r))
        heldout_scores[step] = scores
        extra = dict(length_stats(rolls, heldout_max_new, rollout.policy_stops(policy)))
        append_jsonl(evals_path, {"name": "heldout", "step": step, "k": eval_k, "problems": len(scores), "pass": r,
                                  "prompt_order_sha256": prompt_order_sha256(task, task.heldout),
                                  "scores": scores, **extra, "reasons": pop_reasons(task),
                                  **({"max_new": heldout_max_new} if "heldout_max_new" in t else {}),
                                  "seconds": round(time.time() - c0_, 1)})
        if quant_guard:  # the same held-out prompts sampled by the quantized copy of the same weights
            q0_ = time.time()
            q_scores, _ = evaluate(sampler, task, task.heldout, eval_k, heldout_max_new, temperature, gens["gen_quant"],
                                   reward_workers)
            extra["heldout_reward_quant"] = sum(q_scores) / len(q_scores)
            append_jsonl(evals_path, {"name": "heldout_quant", "step": step, "k": eval_k, "problems": len(q_scores),
                                      "pass": extra["heldout_reward_quant"], "scores": q_scores,
                                      "reasons": pop_reasons(task), "seconds": round(time.time() - q0_, 1)})
        if t.get("kl_to_start"):
            extra["kl_to_start"] = float(f"{kl_to_start(policy, start_w, rolls, task.heldout):.4g}")
        if log_routing:
            n = int(t.get("routing_probe", 8))
            if not probe:  # fixed probe batch: the first n held-out prompts with their step-0 completions
                probe["items"] = [(p, r_.seq, routing.completion_positions(len(p), r_.cmask))
                                  for p, r_ in zip(task.heldout[:n], rolls[:n])]
            idx = torch.cat([routing.routing(policy, s_, m_) for _, s_, m_ in probe["items"]], 1)
            if "idx0" not in probe:  # noise floor: two identical forwards (GPU kernels need not be bitwise stable)
                again = torch.cat([routing.routing(policy, s_, m_) for _, s_, m_ in probe["items"]], 1)
                extra["flip_noise_floor"] = round(routing.flip_rate(idx, again)[0], 4)
            probe.setdefault("idx0", idx)
            ratio = routing.load_ratio(routing.expert_load(idx, n_experts))
            flip_any, flip_layers = routing.flip_rate(probe["idx0"], idx)
            extra.update({"load_ratio_max": round(float(ratio.max()), 4),
                          "load_ratio_per_layer": [round(float(x), 4) for x in ratio],
                          "flip_vs_step0": round(flip_any, 4), "flip_vs_step0_per_layer": flip_layers,
                          "top1_flip_vs_step0": round(routing.top1_flip_rate(probe["idx0"], idx), 4),
                          "mass_shift_vs_step0": float(f"{routing.mass_shift(probe['idx0'], idx):.4g}")})
        routing_curve.append({"step": step, **extra})
        return r, extra

    sync_check = None
    if vllm is not None and t.get("verify_sync", True):
        sync_check = (check_vllm_sync_dt(policy, vllm, task.train[:2], dtmask, model) if dt_cfg else
                      check_vllm_sync_lora(policy, vllm, task.train[:2], model, lora_cls) if lora_cfg else
                      check_vllm_sync(policy, vllm, task.train[:2], trainable_named))
        print(json.dumps({"vllm_sync_check": sync_check}), flush=True)
        (out / "vllm_sync_check.json").write_text(json.dumps(sync_check, indent=1))
        if sync_check.get("ok") is False:
            raise RuntimeError(f"vLLM weight sync does not work: {sync_check}")
    if isinstance(gate_cfg, dict):
        # Before the screen, so a failure costs no screen and no evaluation. Its own generator: the run's generators
        # (gen, gen_cohort, gen_extra) are untouched. Runs again on a resume (any weights are identical to themselves).
        c0 = time.time()
        g_prompts = task.train[:int(gate_cfg.get("prompts", 1))]
        g_new = min(max_new, int(gate_cfg.get("max_new", 256)))
        g_rolls = sampler.sample(g_prompts, k, g_new, temperature, torch.Generator(device=gen_device).manual_seed(seed + 4))
        gate_rec = logprob_gate(policy, model, [(r_.seq, r_.cmask, len(p_), r_.rollout_lp) for p_, r_ in zip(g_prompts, g_rolls)],
                                update_mode, float(gate_cfg.get("eps", tr_eps)), micro_rows,
                                float(gate_cfg.get("mean_abs_tol", GATE_MEAN_ABS_TOL)),
                                float(gate_cfg.get("outside_frac_tol", GATE_OUTSIDE_FRAC_TOL)))
        gate_rec.update(prompts=len(g_prompts), k=k, max_new=g_new, seconds=round(time.time() - c0, 3))
        (out / "logprob_gate.json").write_text(json.dumps(gate_rec, indent=1))
        print(json.dumps({"logprob_gate": gate_rec}), flush=True)
        if not gate_rec["ok"]:
            metrics_f.close()
            raise RuntimeError(
                f"logprob gate: at identical weights the update forward (mode {update_mode}) differs from the behaviour "
                f"log-probs by mean {gate_rec['mean_abs']} nats (max {gate_rec['max_abs']}); {gate_rec['outside_frac']:.4g} "
                f"of tokens leave the trust region (tolerances {gate_rec['mean_abs_tol']}, {gate_rec['outside_frac_tol']}). "
                f"A train-only layer such as dropout is the usual cause: set train.update_mode: eval "
                f"(rl_job_v1: --update-mode eval).")
    screen = t.get("screen")  # mixed-band selection on TRAIN prompts only; the held-out set is never filtered
    if resumed is not None and cohort_ids is not None:  # the cohort screened before the restart, in its saved order
        by_env = {env: list(key) for key, env in task._items.items()}
        task.train = [by_env[i] for i in cohort_ids]
    elif screen:
        c0 = time.time()
        n_s, k_s, need = int(screen.get("n", 64)), int(screen.get("k", k)), int(screen.get("min_mixed", 12))
        cand = task.train[:n_s]
        gen_s = torch.Generator(device=gen_device).manual_seed(seed + 2)
        s_rolls = sampler.sample(cand, k_s, max_new, temperature, gen_s)
        s_time = time.time() - c0
        s_pairs = [(p, row[m].tolist()) for p, r in zip(cand, s_rolls) for row, m in zip(r.seq[:, len(p):], r.cmask)]
        pop_reasons(task)
        flat = score_completions(task, s_pairs, reward_workers)
        if screen.get("save_completions"):  # private: the same completions re-scored for the matched timing check
            with open(screen["save_completions"], "w") as f_:
                for (p_, c_), rw_ in zip(s_pairs, flat):
                    f_.write(json.dumps({"id": task._items[tuple(p_)], "text": task.decode(c_), "reward": rw_}) + "\n")
        passes = [int(sum(flat[i * k_s:(i + 1) * k_s])) for i in range(len(cand))]
        ids = [getattr(task, "_items", {}).get(tuple(p)) for p in cand]
        mixed = [p for p, c in zip(cand, passes) if 0 < c < k_s]
        s_tok = int(sum(int(r.cmask.sum()) for r in s_rolls))
        rec_s = {"n": len(cand), "k": k_s, "min_mixed": need, "mixed": len(mixed),
                 "all_pass": sum(c == k_s for c in passes), "all_fail": sum(c == 0 for c in passes),
                 "pass_rate": round(sum(passes) / max(len(cand) * k_s, 1), 4),
                 "histogram": {str(i): passes.count(i) for i in range(k_s + 1)},
                 "per_task": [{"id": i, "passes": c} for i, c in zip(ids, passes)],
                 "mixed_ids": [i for i, c in zip(ids, passes) if 0 < c < k_s],
                 "sampled_tokens": s_tok, "rollout_s": round(s_time, 2), "score_s": round(time.time() - c0 - s_time, 2),
                 "reasons": pop_reasons(task), "reward_workers": reward_workers,
                 **length_stats(s_rolls, max_new, rollout.policy_stops(policy)), **gpu_memory(device)}
        (out / "screen.json").write_text(json.dumps(rec_s, indent=1))
        print(json.dumps({"screen": {k_: v for k_, v in rec_s.items() if k_ not in ("per_task", "mixed_ids")}}),
              flush=True)
        max_cut = screen.get("max_truncated")  # most samples at the cap: a stop-token or budget fault, not the model
        cut_fault = max_cut is not None and rec_s["truncated"] > float(max_cut)
        if cut_fault or len(mixed) < max(need, 1):  # min_mixed 0 with no mixed prompt would train on an empty list
            metrics_f.close()
            summary = {"status": "NO_GO_TRUNCATED" if cut_fault else "NO_GO_MIXED_BAND", "algo": algo, "screen": {k_: v for k_, v in rec_s.items()
                                                                              if k_ != "per_task"},
                       "seconds": round(time.time() - start, 1), "versions": versions()}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            return summary
        task.train = mixed
        order = list(range(len(task.train)))
        cohort_ids = [i for i, c in zip(ids, passes) if 0 < c < k_s]
    if state_dir is not None and resumed is None:
        write_state(0)  # a kill during the first evaluation must not repeat the screen
    if 0 in heldout_scores:
        h0 = heldout_curve[0][1]
    else:
        h0, extra0 = log_heldout(0)
        if cfg.get("verbose", True):
            print(json.dumps({"step": 0, "heldout_reward": h0, **extra0}), flush=True)
    if cohort_k and 0 not in cohort_scores:
        cohort_eval(0)
    if extra_max_new:
        extra_eval(0)
    if state_dir is not None and start_step == 0 and not (resumed or {}).get("evaluated"):
        write_state(0, evaluated=True)
    if state_dir is not None and start_step > 0 and start_step % int(t.get("eval_every", 10)) == 0:
        redo = start_step not in heldout_scores or (cohort_k and start_step not in cohort_scores)
        if start_step not in heldout_scores:  # killed during this step's evaluation: measure it now
            log_heldout(start_step)
        if cohort_k and start_step not in cohort_scores:
            cohort_eval(start_step)
        if redo and start_step < int(t["steps"]):
            write_state(start_step, evaluated=True)
    steps_done, paused, last_step_s = start_step, False, 0.0
    opt_sync = (lambda: torch.cuda.synchronize(device)) if time_sync else None  # so optim_step_s times the step itself
    exposure_stop = None
    exposure_prompt_max = max((len(p_) for p_ in task.train), default=0) if exposure is not None else 0
    for step in range(start_step + 1, int(t["steps"]) + 1):
        if quant_stop:  # restored: no further training, only the final evaluation and summary
            break
        if max_train_s is not None and step > 1 and time.time() - start > max_train_s:
            print(json.dumps({"stopped_early": f"max_train_seconds {max_train_s} reached before step {step}"}),
                  flush=True)
            break
        if (deadline is not None and time.time() + 1.5 * last_step_s > deadline) or (
                call_steps is not None and step - start_step > call_steps):
            print(json.dumps({"paused": f"deadline or max_steps_this_call reached before step {step}"}), flush=True)
            paused = True
            break
        if exposure is not None:       # hold the step's allowance before any work is dispatched (and before the shuffle draws from the generator)
            try:
                exposure.reserve(step, int(t["prompts_per_step"]) * k * (exposure_prompt_max + max_new), repeats=max(1, int(t.get("ppo_epochs", 1))))
            except exposure_guard.ExposureRefused as exc_:
                exposure_stop = str(exc_)
                break
        steps_done = step
        times = {}
        random.shuffle(order)
        batch = [task.train[i] for i in order[: int(t["prompts_per_step"])]]
        c0 = clock()
        if route_replay and sampler_kind == "quant":
            rr_copy["want"] = True
        rolls = sampler.sample(batch, k, max_new, temperature, gen)
        rl_guards.check_rollouts(rolls, batch, k)
        if rr_copy.get("want"):  # the copy's routes from its rollout_lp forwards: one per prompt, in prompt order
            rr_copy["want"] = False
            got_ = rr_copy.pop("routes", [])
            if len(got_) != len(rolls) or any(tuple(g_[0].shape[:2]) != tuple(r_.seq.shape)
                                              for g_, r_ in zip(got_, rolls)):
                raise RuntimeError(f"train.route_replay: {len(got_)} recorded copy forwards for {len(rolls)} rollouts "
                                   "(quant_rollout's log-prob pass no longer scores each rollout once)")
            for r_, g_ in zip(rolls, got_):
                if getattr(r_, "routes", None) is None:
                    r_.routes = g_
        times["rollout"] = clock() - c0
        step_ids_sha = capability_gate.sampled_ids_sha256(batch, rolls)  # the exact sampled ids of this step, before anything can touch them
        quant_rec = {}
        if quant_cfg is not None:  # of this step's training rollout (evaluations sample again later)
            quant_rec = {"quant_scheme": quant_cfg["scheme"], "quant_refresh_s": round(sampler.last["refresh_s"], 4),
                         **({"entropy": round(sampler.last["entropy"], 6)} if "entropy" in sampler.last else {})}
        optim_s0 = opt.optim_seconds
        sampled_tokens = int(sum(int(r.cmask.sum()) for r in rolls))
        lab5_rec = {"completion_length": {k_: round(v, 4) for k_, v in
                                          rollout.completion_length_stats(rolls, max_new, rollout.policy_stops(policy)).items() if k_ != "n"}}
        c0 = clock()
        groups, rewards_all, dropped, mism = [], [], 0, []
        scored = []
        sub_fn, subgroups = getattr(task, "subgroup_of", None), {}
        # observer token counts: one host sync per step (cmask lives on the sampler device), not one per group
        group_tokens = torch.stack([r.cmask.sum() for r in rolls]).tolist() if sub_fn is not None else None
        kinds = {"all_one": 0, "all_zero": 0, "tied_other": 0, "singleton": 0, "mixed": 0}
        if reward_workers > 1:
            flat = score_completions(task, [(p, row[m].tolist()) for p, r in zip(batch, rolls)
                                            for row, m in zip(r.seq[:, len(p):], r.cmask)], reward_workers)
        for gi, (p, r) in enumerate(zip(batch, rolls)):
            if reward_workers > 1:
                rewards = torch.tensor(flat[gi * k:(gi + 1) * k])
            elif retry_cap > 1:   # RL-14: an infrastructure failure is re-scored up to the cap; model failures are final
                rewards = torch.tensor(retry_ledger.score_group(
                    ledger, str(getattr(task, "_items", {}).get(tuple(p), gi)), sub_fn(p) if sub_fn is not None else "unknown",
                    getattr(task, "language_of", lambda _p: "unknown")(p),
                    [row[m].tolist() for row, m in zip(r.seq[:, len(p):], r.cmask)], lambda c, p=p: raw_reward(p, c)))
            else:
                rewards = torch.tensor([task.reward(p, row[m].tolist()) for row, m in zip(r.seq[:, len(p):], r.cmask)])
            rewards_all += rewards.tolist()
            scored.append((p, r, grpo.advantages(rewards, adv_algo, k=k)))
            if sub_fn is not None:  # input mixture vs what survives group dropping, per subgroup
                sg = subgroups.setdefault(sub_fn(p), {"groups": 0, "kept": 0, "tokens": 0, "kept_tokens": 0,
                                                      "rollouts": 0, "passes": 0})
                kept_ = scored[-1][2] is not None
                n_tok_ = int(group_tokens[gi])
                sg["groups"] += 1
                sg["kept"] += int(kept_)
                sg["tokens"] += n_tok_
                sg["kept_tokens"] += n_tok_ if kept_ else 0
                sg["rollouts"] += len(rewards)
                sg["passes"] += int((rewards == 1.0).sum())
            if v1:
                if not torch.isfinite(rewards).all():
                    raise ValueError("reward must be finite (objective_v1 contract)")
                rl_ = rewards.tolist()
                kinds["singleton" if len(rl_) < 2 else "mixed" if max(rl_) != min(rl_) else
                      "all_one" if rl_[0] == 1.0 else "all_zero" if rl_[0] == 0.0 else "tied_other"] += 1
        times["reward"] = clock() - c0
        step_reasons = pop_reasons(task)
        c0 = clock()
        if dt_cfg:
            model.eval()  # hard mask: the engine-mismatch metric compares the same policy in both engines
        if update_mode == "eval":
            update_forward_mode(model, update_mode)  # old_lp in the same mode as the update and the sampler
        elif update_mode == "train_quiet" and not dt_cfg:
            update_forward_mode(model, update_mode)  # (with dt old_lp stays on the hard eval mask set just above)
        group_routes, audit_parts = [], []
        for p, r, adv in scored:
            if adv is None:
                dropped += 1
                continue
            # route_replay with a sampler that is the learner: its routes are the old_lp forward's own (no extra forward)
            rec_ = t5rr.RouteReplay(model, "record") if route_replay and getattr(r, "routes", None) is None else None
            with torch.no_grad(), (rec_ or contextlib.nullcontext()):
                old_lp = chunked_logprobs(policy, r.seq, len(p), micro_rows)
                ref_lp = chunked_logprobs(ref, r.seq, len(p), micro_rows) if ref is not None else None
            if rec_ is not None:  # one record per old_lp row chunk, in row order
                r.routes = {i: torch.cat([c[i] for c in rec_.records]) for i in range(len(rec_.mods))}
            if route_replay:
                group_routes.append(r.routes)
            isw = None
            if r.rollout_lp is not None:
                mism.append(grpo.mismatch(old_lp, r.rollout_lp, r.cmask))
                if tis_clip and not v1:
                    isw = grpo.tis_weights(old_lp, r.rollout_lp, r.cmask, algo, tis_clip)
                if algo == grpo.OBJECTIVE_V1:  # stock objective_v1 masks on the sampler ratio: audit it every step
                    audit_parts.append((old_lp, r.rollout_lp, r.cmask))
            if decoupled:  # learner trust region on old_lp, truncated IS weight on rollout_lp (quant_objective.py)
                ratio_src = "rollout_lp" if r.rollout_lp is not None else "old_lp"
                groups.append((r.seq, r.cmask, adv.to(device), old_lp, ref_lp, len(p), r.rollout_lp))
                continue
            if v1:  # ratio denominator = the policy that sampled the tokens
                sampler_lp = r.rollout_lp if r.rollout_lp is not None else old_lp
                ratio_src = "rollout_lp" if r.rollout_lp is not None else "old_lp"
                # DT runs also carry the trainer's hard-mask log-probs (old_lp, eval mode) for the soft/hard metric
                groups.append((r.seq, r.cmask, adv.to(device), sampler_lp, old_lp if dt_cfg else None, len(p), None))
                continue
            groups.append((r.seq, r.cmask, adv.to(device), old_lp, ref_lp, len(p), isw))
        if audit_parts:  # one call (one host transfer) for the whole step; every rollout has max_new columns
            a_ = quant_objective.audit_mask_starvation(*(torch.cat([x[j] for x in audit_parts]) for j in range(3)),
                                                       tr_eps=tr_eps)
            lab5_rec["quant_mask_audit"] = {"outside_band_frac": round(a_["outside_band_frac"], 6),
                                            "lt_0.1_outside_frac": a_["buckets"]["lt_0.1"]["outside_frac"],
                                            "warned": a_["warned"]}
        route_rr, route_off, route_flips = None, [], []
        if route_replay and groups:  # one replay scope per epoch over every kept group's row chunks, in order
            chunks_ = []
            for g_, rt_ in zip(groups, group_routes):
                route_off.append(len(chunks_))
                chunks_ += route_chunks(rt_, g_[0].shape[0], micro_rows)
            route_rr = t5rr.RouteReplay(model, "replay", chunks_)

        def bind_kw(gi):  # the backward functions call bind(c) before row chunk c of group gi
            if route_rr is None:
                return {}
            off_ = route_off[gi]
            return {"bind": lambda c: route_rr.use_chunk(off_ + c)}
        times["old_logprobs"] = clock() - c0
        stats = {"clip_frac": 0.0, "ratio_mean": 1.0, "kl": 0.0}
        loss_val = 0.0
        step_flip = step_top1 = step_mass = None
        grad_norm = None
        v1_rec = {}
        n_real = 0
        if not v1:  # every ordinary algorithm: finite old/reference log-probabilities on real tokens, and a step needs real tokens
            n_real = int(sum(g_[1].sum() for g_ in groups)) if groups else 0
            for g_ in groups:
                for lp_ in (g_[3], g_[4]):
                    if lp_ is not None and not bool(torch.isfinite(torch.where(g_[1], lp_, 0.0)).all()):
                        raise ValueError("non-finite old or reference log-probability on a real action token")
        if v1:
            stats = {}
            n_tok = int(sum(g_[1].sum() for g_ in groups)) if groups else 0  # batch-global T (one host sync)
            if groups and not bool(torch.stack([torch.isfinite(torch.where(g_[1], g_[3], 0.0)).all()
                                                for g_ in groups]).all()):  # one host sync for the step
                raise ValueError("non-finite sampler log-probability on a real token (objective_v1 contract)")
            v1_rec = {"tr_epsilon": tr_eps, "group_kinds": dict(kinds), "tokens": n_tok,
                      "passes": int(sum(1 for x in rewards_all if x == 1.0)), "rollouts": len(rewards_all),
                      "ratio_source": ratio_src if groups else None, "optimizer_stepped": False}
        c0 = clock()
        if v1 and groups and n_tok > 0:
            if vllm is not None:
                vllm.sleep()
            update_forward_mode(model, update_mode)  # default "train": model.train(), as before
            epochs = []
            for _ in range(int(t.get("ppo_epochs", 1))):
                opt.zero_grad()
                ep_loss, ep = None, {}
                with route_rr if route_rr is not None else contextlib.nullcontext():
                    for gi, g_ in enumerate(groups):
                        if decoupled:
                            lv, st = backward_decoupled_v1(policy, g_, tr_eps, n_tok, micro_rows, tis_clip, tis_mode,
                                                           float(t.get("kl_coef", 0)), **bind_kw(gi))
                        else:
                            lv, st = backward_objective_v1(policy, g_, tr_eps, n_tok, micro_rows, **bind_kw(gi))
                        ep_loss = lv if ep_loss is None else ep_loss + lv
                        for key, v in st.items():
                            ep[key] = v if key not in ep else ep[key] + v
                if route_rr is not None:  # read after the scope, where this epoch already waits on its results
                    route_flips.append(route_rr.flip_stats())
                if int(ep["nonfinite"]):  # before the optimizer step; one host sync per epoch
                    raise ValueError("non-finite current log-probability or ratio on a real token (objective_v1 contract)")
                if dt_cfg and dt_info["lambda"] > 0:  # official regulariser, once per optimizer step
                    lam_t = dtmask.lambda_at(min(dt_layer0.current_step, dt_info["alpha_steps"]), dt_info["alpha_steps"],
                                             dt_info["lambda"])
                    if not math.isfinite(lam_t):
                        raise ValueError("non-finite DT regulariser weight; optimizer step refused")
                    if lam_t > 0:  # same gradient as (-lam_t * regulariser).backward(), no graph (12 B/weight, bf16 W)
                        if not math.isfinite(dtmask.regulariser_backward_(model, lam_t)):
                            raise ValueError("non-finite DT regulariser value; optimizer step refused")
                grad_norm = clip_grad_finite([p for _, p in trainable_named], float(t.get("grad_clip", 1.0)))
                probe_w.before()
                opt.step(sync_fn=opt_sync)
                if dt_cfg:
                    dtmask.step_all(model)
                share, expected = probe_w.shares()
                sh = {key: float(ep.pop(key)) for key in SOFT_HARD_KEYS if key in ep}
                dc = {key: float(ep.pop(key)) for key in ("tis_sum", "kl_sum") if key in ep}  # decoupled float sums
                ep = {key: int(v) for key, v in ep.items()}
                if decoupled:  # sampler_outside = the share stock objective_v1 would have masked; IS weight summary
                    n_ = max(ep["tokens"], 1)
                    dc = {"sampler_outside_frac": round(ep["sampler_outside"] / n_, 6),
                          "tis_clipped_frac": round(ep["tis_clipped"] / n_, 6),
                          "tis_mean": float(f"{dc['tis_sum'] / n_:.6g}"),
                          **({"kl": float(f"{dc['kl_sum'] / n_:.6g}")} if "kl_sum" in dc else {})}
                if sh:  # DT: soft-mask policy vs hard-mask policy, same engine, before this epoch's update
                    n_ = max(ep["tokens"], 1)
                    sh = {"sh_k3": float(f"{sh['sh_k3_sum'] / n_:.4g}"), "sh_abs_logratio": float(f"{sh['sh_abs_sum'] / n_:.4g}"),
                          "sh_outside_frac": round(sh["sh_outside"] / n_, 6)}
                epochs.append({"loss": float(ep_loss), "tokens_inside": ep["inside"], **sh, **dc,
                               "masked_frac": round(1 - ep["inside"] / max(ep["tokens"], 1), 6),
                               "masked_frac_pos": round(ep["masked_pos"] / max(ep["tokens_pos"], 1), 6),
                               "masked_frac_neg": round(ep["masked_neg"] / max(ep["tokens_neg"], 1), 6),
                               "grad_norm": float(f"{grad_norm:.4g}"), "stored_update_share": round(share, 6),
                               "grad_nonzero_share": round(expected, 6)})
                if expected > 0 and share < min_stored * expected:
                    msg = (f"step {step}: {share:.4g} of probed stored weights changed but {expected:.4g} had a "
                           f"nonzero gradient (lost update; bf16 storage without fp32_master?)")
                    if fail_on_lost:
                        raise RuntimeError(msg)
                    print(json.dumps({"warning": msg}), flush=True)
            loss_val = sum(e["loss"] for e in epochs)
            v1_rec.update(optimizer_stepped=True, optimizer_steps=len(epochs), **{key: epochs[-1][key] for key in epochs[-1] if key != "loss"})
            if dt_cfg:
                d_ = dtmask.deletion_stats(model)
                flips, dt_prev = dtmask.flip_counts(model, dt_prev)
                band = dtmask.band_stats(model)
                v1_rec.update(dt_alpha=dt_layer0.alpha, dt_deleted=d_["deleted"],
                              dt_deleted_frac_of_targeted=d_["deleted_frac_of_targeted"],
                              dt_newly_deleted=flips["newly_deleted"], dt_restored=flips["restored"],
                              dt_live_share=round(band["live_share"], 6), dt_band_share=round(band["band_share"], 6),
                              dt_soft_hard_gap=float(f"{band['soft_hard_gap']:.4g}"))
            if len(epochs) > 1:
                v1_rec["epochs"] = epochs
        elif v1:
            pass  # every group dropped, or kept groups without a real token: no zero_grad, no step, no state
        elif groups and n_real > 0:  # no real action token in the kept groups: no backward, no optimizer step
            if log_routing:
                g = groups[0]
                fmask = routing.completion_positions(g[5], g[1])
                idx_before = routing.routing(policy, g[0], fmask)
            if vllm is not None:
                vllm.sleep()
            update_forward_mode(model, update_mode)  # default "train": model.train(), as before
            ordinary_epochs = []   # one entry per optimizer step that returned: the work record counts what happened, not what was configured
            for _ in range(int(t.get("ppo_epochs", 1))):
                opt.zero_grad()
                gspo_ratios = [] if algo == "gspo" else None  # this epoch's sequence ratios, every kept group
                with route_rr if route_rr is not None else contextlib.nullcontext():
                    for gi, g_ in enumerate(groups):
                        lv, stats = backward_group(policy, g_, algo, float(t.get("clip_eps", 0.2)),
                                                   float(t.get("kl_coef", 0)), len(groups), micro_rows, **bind_kw(gi),
                                                   **({"seq_ratios": gspo_ratios} if gspo_ratios is not None else {}))
                        loss_val += lv
                if route_rr is not None:
                    route_flips.append(route_rr.flip_stats())
                grad_norm = clip_grad_finite([p for _, p in trainable_named], float(t.get("grad_clip", 1.0)))
                opt.step(sync_fn=opt_sync)
                ordinary_epochs.append({"grad_norm": float(grad_norm)})
            # the same work fields the objective_v1 branch emits (algorithm statistics stay in their own fields): real target tokens, steps taken
            v1_rec.update(optimizer_stepped=True, optimizer_steps=len(ordinary_epochs), tokens=n_real)
            if len(ordinary_epochs) > 1:
                v1_rec["epochs"] = ordinary_epochs
            if gspo_ratios:  # the last epoch's: the ratio the clip acts on once the policy has moved (one host transfer)
                lab5_rec["gspo_ratio"] = grpo.gspo_ratio_stats(torch.cat(gspo_ratios))
            if log_routing:
                idx_after = routing.routing(policy, g[0], fmask)
                step_flip = routing.flip_rate(idx_before, idx_after)[0]
                step_top1 = routing.top1_flip_rate(idx_before, idx_after)
                step_mass = routing.mass_shift(idx_before, idx_after)
        if kz is not None and device.startswith("cuda"):
            # Attribute pending optimizer work to training before timing the mask scans.
            torch.cuda.synchronize(device)
        times["train"] = clock() - c0
        kz_rec = {}
        if kz is not None:
            c0 = time.perf_counter()
            if kz.n_masked:
                dn = kz.deleted_nonzero()  # before any backstop: what the gradient mask alone achieved
                kz_log["max_deleted_nonzero"] = max(kz_log["max_deleted_nonzero"], dn)
                kz_rec["deleted_nonzero"] = dn
                if kz.enforce_after_step:
                    kz.enforce()
                else:
                    kz.check(f"step {step}")
            kz_rec["zero_share"] = round(kz.zero_share(), 6)
            times["keep_zero_checks"] = time.perf_counter() - c0
        c0 = clock()
        sync_bytes = 0
        lora_rec = {}
        if vllm is not None:
            vllm.wake_up()
            if groups:
                sync_bytes = vllm.sync(sync_named())
                if lora_cfg and lora_stats:  # the sync's stream measured what the bf16 sampler holds of the update
                    lr_ = lora_share(lora_stats)
                    lora_rec = {"lora_sync_retained": lr_["retained"], "lora_sync_changed": lr_["changed"]}
        times["sync"] = clock() - c0
        if lora_rec and lora_rec["lora_sync_retained"] is not None:
            share = lora_rec["lora_sync_retained"]
            lora_retained.append(share)
            lora_floor = float(lora_cfg.get("min_retained", 0.5))
            if share < lora_floor and not lora_warned:
                lora_warned = True
                print(json.dumps({"warning": f"the bf16 sampler's weights hold only {share:.0%} of the LoRA update "
                                             f"(floor {lora_floor:.0%}): most of it is below W's bf16 rounding step, "
                                             "and the trainer's bf16 forward rounds a small update too, so raise the "
                                             "lr", "step": step}), flush=True)
        if exposure is not None:       # what the update really processed: prompt and trained completion tokens of the groups that were used
            kept_ = [(p_, r_) for p_, r_, adv_ in scored if adv_ is not None]
            sup_ = sum(int(r_.cmask.sum()) for _, r_ in kept_)
            # every optimizer pass (ppo_epochs) is a learner exposure of the same groups (V4-PK-004)
            exposure.record(processed=sum(k * len(p_) for p_, _ in kept_) + sup_, supervised=sup_, repeats=max(1, int(t.get("ppo_epochs", 1))))
        rec = {"step": step, "policy_version": step - 1, "behavior_sha256": behavior_sha,
               "rollout_ids_sha256": step_ids_sha,
               "train_reward": sum(rewards_all) / len(rewards_all), "groups_used": len(groups),
               "groups_dropped": dropped, "loss": loss_val, "optimizer_steps": 0, **stats, **v1_rec, **kz_rec,
               "sampled_tokens": sampled_tokens,
               "rollout_tokens_per_s": round(sampled_tokens / max(times["rollout"], 1e-9), 1),
               "times_s": {k_: round(v, 3) for k_, v in times.items()}, "step_s": round(sum(times.values()), 3),
               "sync_mb": round(sync_bytes / 2**20, 1), **lora_rec, **gpu_memory(device),
               **({"times_synced": True} if time_sync else {}),
               "seconds": round(prior_s + time.time() - start, 1)}
        if exposure is not None:
            rec["exposure"] = exposure.summary()
        if step_reasons is not None:
            rec["reasons"] = step_reasons
        if retry_cap > 1:   # the audit by (source, language): attempts, retries, failures and capped tasks so far
            rec["retry_audit"] = {f"{s}|{l}": v for (s, l), v in sorted(ledger.audit().items())}
        if subgroups:
            rec["subgroups"] = dict(sorted(subgroups.items()))
        rec.update(quant_rec)
        if route_flips:  # share of token-layer top-k sets the learner would have chosen differently from the rollout's
            lab5_rec["route_flip_rate"] = round(route_flips[0]["overall"], 6)
            if len(route_flips) > 1:
                lab5_rec["route_flip_rate_epochs"] = [round(f_["overall"], 6) for f_ in route_flips]
        rec.update(lab5_rec)
        rec["optim_step_s"] = round(opt.optim_seconds - optim_s0, 4)
        last_step_s = rec["step_s"]
        if mism:
            rec["mismatch_k3"] = round(sum(x["k3"] for x in mism) / len(mism), 6)
            rec["mismatch_abs_logratio"] = round(sum(x["abs_logratio"] for x in mism) / len(mism), 6)
        if max_k3 is not None and rec.get("mismatch_k3", 0.0) > max_k3:
            quant_stop = {"after_step": step, "mismatch_k3": rec["mismatch_k3"], "max_k3": max_k3}
        if check is not None:  # the weights as they are after this step's update
            if check.due(step, int(t["steps"])) or quant_stop:
                if quant_stop or step == int(t["steps"]) or check.has_room():
                    rec["rollout_check_export_s"] = export_check(step)
                    last_step_s += rec["rollout_check_export_s"]  # the deadline estimate must include it
                else:
                    rec["rollout_check_skipped"] = True
            fields, worse = check.row(step)
            rec.update(fields)
            if worse and check.action == "stop" and not quant_stop:
                quant_stop = {"after_step": step, "check_step": worse["step"], "worse": worse["worse"]}
        if step_flip is not None:
            rec["step_flip"] = round(step_flip, 4)
            rec["step_top1_flip"] = round(step_top1, 4)
            rec["step_mass_shift"] = float(f"{step_mass:.4g}")
        if grad_norm is not None and "grad_norm" not in rec:
            rec["grad_norm"] = float(f"{grad_norm:.4g}")
        due = step % int(t.get("eval_every", 10)) == 0 or step == int(t["steps"])
        if state_dir is None:  # original order: the evaluation is part of the step's row
            if due:
                rec["heldout_reward"], extra = log_heldout(step)
                rec.update({k_: v for k_, v in extra.items() if not k_.endswith("per_layer")})
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
        else:  # durable order: the step's row and the state reach disk before any evaluation starts
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            os.fsync(metrics_f.fileno())
            if due or quant_stop or step % state_every == 0:
                write_state(step)
            if due:
                rec["heldout_reward"], _ = log_heldout(step)
                if cohort_k:
                    cohort_eval(step)
                if step < int(t["steps"]):
                    write_state(step, evaluated=True)
        if cfg.get("verbose", True):
            print(json.dumps(rec), flush=True)
        if quant_stop:
            print(json.dumps({"stopped_early": quant_stop}), flush=True)
            break
    metrics_f.close()
    planned_steps = int(t["steps"])
    if exposure_stop is not None:   # the budget refused the next step: stop cleanly, state on disk, nothing dispatched
        if steps_done > start_step and steps_done % state_every and steps_done % int(t.get("eval_every", 10)) and state_dir is not None:
            write_state(steps_done)
        status = {"status": "EXPOSURE_REFUSED", "steps_done": steps_done, "steps_planned": planned_steps, "reason": exposure_stop,
                  "exposure": exposure.summary()}
        (out / "status.json").write_text(json.dumps(status))
        return status
    if paused:  # out of time for this invocation: the state is on disk, the next call continues from it
        if steps_done > start_step and steps_done % state_every and steps_done % int(t.get("eval_every", 10)):
            write_state(steps_done)
        status = {"status": "PAUSED_AT_DEADLINE", "steps_done": steps_done, "steps_planned": planned_steps,
                  "seconds": round(prior_s + time.time() - start, 1)}
        (out / "status.json").write_text(json.dumps(status))
        return status
    if steps_done < planned_steps:  # stopped by max_train_seconds: evaluate where training stopped
        if state_dir is not None:
            write_state(steps_done)
        if steps_done not in heldout_scores:
            log_heldout(steps_done)
        t["steps"] = steps_done
        if check is not None and not check.exported(steps_done):
            export_check(steps_done)
    if state_dir is not None:  # finalize-only restart: a kill during the last evaluation loses nothing but it
        if steps_done not in heldout_scores:
            log_heldout(steps_done)
        if cohort_k and steps_done not in cohort_scores:
            cohort_eval(steps_done)
    if extra_max_new:
        extra_eval(int(t["steps"]))
    saved_weights = None
    if t.get("save_trainable"):
        path = Path(t["save_trainable"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_dtype = getattr(torch, t.get("save_trainable_dtype", "bfloat16"))
        torch.save({n: p_.detach().to(save_dtype).cpu() for n, p_ in trainable_named}, path)
        saved_weights = {"path": str(path), "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    checksum_after = "dense model: no router" if dense else router.router_checksum(model, patterns)
    shared_checksum_after = router.shared_expert_checksum(model, shared_patterns) if freeze_shared else None
    if freeze_shared and shared_checksum_before != shared_checksum_after:
        raise RuntimeError("frozen shared-expert parameters changed during RL training")
    router.clear_router_bias_load(model)
    bias_after = router.router_bias_checksum(model)
    # pass False also when the arm's config says a bias exists but no router_bias buffer is found (job BNP)
    bias_rec = router.router_bias_record(model, bias_before, bias_after,
                                         adapter.bundle.spec if adapter is not None else None)
    recs = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    later = recs[1:] or recs  # step 1 includes warm-up (compilation, caches); report it separately
    last = max(heldout_scores)
    summary = {"algo": algo, "steps": int(t["steps"]), "k": k, "prompts_per_step": int(t["prompts_per_step"]),
               "max_new": max_new, "sampler": sampler_kind, "trainable_params": n_trainable,
               "fp32_master_params": n_fp32, "tis_clip": tis_clip,
               "router_params_frozen": frozen, "router_checksum_before": checksum_before,
               "router_checksum_after": checksum_after, "router_unchanged": checksum_before == checksum_after,
               "router_bias_checksum": bias_after, "router_bias_unchanged": bias_rec["pass"],
               "router_bias_check": bias_rec,
               "heldout_reward_start": h0, "heldout_reward_end": heldout_curve[-1][1], "heldout_curve": heldout_curve,
               "heldout_change": heldout.paired_bootstrap(heldout_scores[0], heldout_scores[last], seed=seed),
               "groups_used_total": sum(r["groups_used"] for r in recs),
               "trainable_weight_change": {k_: float(f"{v:.4g}") for k_, v in start_w.change().items()},
               "step1_s": recs[0]["step_s"] if recs else None,
               "mean_step_s_after_step1": round(sum(r["step_s"] for r in later) / len(later), 3),
               "mean_times_s_after_step1": {k_: round(sum(r["times_s"][k_] for r in later) / len(later), 3)
                                            for k_ in later[0]["times_s"]},
               "mean_rollout_tokens_per_s": round(sum(r["rollout_tokens_per_s"] for r in later) / len(later), 1),
               "routing_curve": routing_curve, "vllm_sync_path": getattr(vllm, "sync_path", None),
               "vllm_sync_check": sync_check,
               "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "seconds": round(time.time() - start, 1),
               "seconds_per_step": round((time.time() - start) / max(int(t["steps"]), 1), 2),
               "peak_gpu_memory_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                      if device.startswith("cuda") else None),
               **{f"end_{k_}": v for k_, v in gpu_memory(device).items()}, "versions": versions()}
    if any("mismatch_k3" in r for r in recs):
        ks = [r["mismatch_k3"] for r in recs if "mismatch_k3" in r]
        summary["mean_mismatch_k3"] = round(sum(ks) / len(ks), 6)
    summary["router_trainable"] = router_trainable
    if freeze_shared:
        summary["freeze_shared_experts"] = True
        summary["shared_experts_frozen"] = shared_frozen
        summary["shared_checksum_before"] = shared_checksum_before
        summary["shared_checksum_after"] = shared_checksum_after
        summary["shared_unchanged"] = shared_checksum_before == shared_checksum_after
    if planned_steps != summary["steps"]:
        summary["steps_planned"] = planned_steps
    if v1:
        summary["objective"] = {"name": algo, "contract": "rl/objective_v1.md (lead, commit ff19ce2)" if not decoupled
                                else "quant_objective.decoupled_objective_v1_terms (#204): learner trust region on old_lp, "
                                     "truncated IS on rollout_lp, objective_v1's batch-global T",
                                **({"tis_clip": tis_clip, "tis_mode": tis_mode} if decoupled else {}),
                                "tr_epsilon": tr_eps, "reference_kl": "none (not in the contract)" if not decoupled
                                else (f"k3, kl_coef {float(t.get('kl_coef', 0)):g}" if ref is not None else "none"),
                                "steps_with_optimizer_update": sum(1 for r in recs if r.get("optimizer_stepped")),
                                "group_kinds_total": {k_: sum(r["group_kinds"][k_] for r in recs)
                                                      for k_ in recs[0]["group_kinds"]} if recs else {}}
    if gspo_clip is not None:
        summary["gspo_clip_check"] = gspo_clip
    audits = [r["quant_mask_audit"] for r in recs if "quant_mask_audit" in r]
    if audits:
        summary["quant_mask_audit"] = {"steps": len(audits), "steps_warned": sum(a["warned"] for a in audits),
                                       "max_outside_band_frac": max(a["outside_band_frac"] for a in audits)}
    if route_replay:
        flips_ = [r["route_flip_rate"] for r in recs if "route_flip_rate" in r]
        summary["route_replay"] = {"steps": len(flips_), "mean_route_flip_rate":
                                   round(sum(flips_) / len(flips_), 6) if flips_ else None}
    summary["saved_trainable_weights"] = saved_weights
    if quant_cfg is not None:
        summary["quant"] = {**sampler.summary(), "max_k3": max_k3, "guard": quant_guard, "stopped": quant_stop}
        if quant_stop:
            why = (f"mismatch_k3 {quant_stop['mismatch_k3']} above max_k3 {max_k3}" if "mismatch_k3" in quant_stop else
                   f"rollout check of step {quant_stop['check_step']} is worse ({'; '.join(quant_stop['worse'])})")
            summary.setdefault("failures", []).append(
                f"quantized rollouts stopped after step {quant_stop['after_step']}: {why}")
    if check is not None:
        summary["rollout_check"] = check.summary(steps_done)
        late = [v["step"] for v in summary["rollout_check"]["verdicts"] if v["verdict"] == "worse"]
        if late and check.action == "stop" and not quant_stop:  # arrived after the last step
            summary.setdefault("failures", []).append(f"rollout check worse at step(s) {late}")
    summary["optimizer"] = opt.summary(max(time.time() - start, 1e-6))
    if update_mode != "train":
        summary["update_mode"] = update_mode
    summary["update_mode_resolution"] = mode_rec
    if not summary["router_bias_unchanged"]:  # recorded with every output; the callers fail the run after writing them
        summary.setdefault("failures", []).append(
            f"router_bias check failed: {bias_rec['reason']}" if bias_rec["expected"] and not bias_rec["buffers"] else
            "router_bias changed during RL: something called update_router_bias(); the bias stays as delivered")
    if gate_cfg not in (None, False):
        summary["logprob_gate"] = gate_rec
    if init_state_info:
        summary["init_state"] = init_state_info
    if kz is not None:
        kz_log.update(deleted_nonzero_end=kz.deleted_nonzero() if kz.n_masked else None,
                      deleted_zero_end=kz.deleted_zero() if kz.n_masked else None,
                      zero_share_end=round(kz.zero_share(), 6))
        kz_log["persistent_mask_tensor_bytes"] = sum(
            mask.numel() * (mask.element_size() + kz.params[name].element_size())
            for name, mask in kz.keep.items()
        )
        summary["keep_zero"] = kz_log
    if dt_cfg:
        summary["deletion_tuning"] = {**dt_info, "deletion_final": dtmask.deletion_stats(model),
                                      "alpha_final": dt_layer0.alpha, "optimizer_steps": dt_layer0.current_step}
    if lora_cfg:  # adapter size at 4 bytes per trained value (fp32 lora_A and lora_B)
        summary["lora"] = {**lora_info, "adapter_bytes_fp32": int(lora_info["trainable"]) * 4}
        if lora_retained:  # vLLM sampler only: what share of the update the bf16 merge kept
            summary["lora"]["sync_retained"] = {"first": lora_retained[0], "last": lora_retained[-1],
                                                "min": min(lora_retained),
                                                "floor": float(lora_cfg.get("min_retained", 0.5))}
    if state_dir is not None:
        summary["status"] = "COMPLETE"
        summary["state"] = json.loads((state_dir / "LATEST.json").read_text())
        summary["resumed_from_step"] = start_step if resumed is not None else None
        summary["seconds_all_invocations"] = round(prior_s + time.time() - start, 1)
    if any("subgroups" in r for r in recs):  # observer: share of the input vs share of what the loss actually saw
        tot: dict = {}
        for r in recs:
            for name_, v in r.get("subgroups", {}).items():
                acc = tot.setdefault(name_, dict.fromkeys(v, 0))
                for key in v:
                    acc[key] += v[key]
        all_g, all_k = sum(v["groups"] for v in tot.values()), sum(v["kept"] for v in tot.values())
        all_kt = sum(v["kept_tokens"] for v in tot.values())
        summary["subgroups"] = {name_: {**v, "sampled_group_share": round(v["groups"] / max(all_g, 1), 4),
                                        "kept_group_share": round(v["kept"] / max(all_k, 1), 4),
                                        "kept_token_share": round(v["kept_tokens"] / max(all_kt, 1), 4)}
                                for name_, v in sorted(tot.items())}
    if cohort_scores:
        first_c, last_c = min(cohort_scores), max(cohort_scores)
        summary["train_cohort"] = {"problems": len(cohort_scores[first_c]), "k": cohort_k,
                                   "curve": [(s_, sum(v) / len(v)) for s_, v in sorted(cohort_scores.items())],
                                   "change": heldout.paired_bootstrap(cohort_scores[first_c], cohort_scores[last_c],
                                                                      seed=seed)}
    if extra_max_new:
        e0, e1 = extra_evals[0], extra_evals[int(t["steps"])]
        summary["extra_eval"] = {"max_new": extra_max_new,
                                 "start": {k_: v for k_, v in e0.items() if k_ != "scores"},
                                 "end": {k_: v for k_, v in e1.items() if k_ != "scores"},
                                 "change": heldout.paired_bootstrap(e0["scores"], e1["scores"], seed=seed)}
    if adapter is not None:
        m = adapter.manifest
        summary["team5_adapter"] = {k_: m.get(k_) for k_ in ("status", "mode", "model_hash_g5", "model_spec_sha256",
                                                            "learning_report_allowed")}
        summary["team5_adapter"].update(g5_commit=m["g5"]["commit"], checkpoint_sha256=m["checkpoint"]["sha256"],
                                        tokenizer_sha256=m["tokenizer"]["sha256"], ke2=m["ke2"],
                                        router_names=m["selection"]["router_names"],
                                        trainable_names=m["selection"]["trainable_names"])
    if fixture_smoke:  # fixture: a smoke record, never a learning report
        summary["status"] = "FIXTURE_SMOKE_NOT_A_RESULT"
        (out / "smoke_summary.json").write_text(json.dumps(summary, indent=1))
    else:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if not summary["router_unchanged"] and not router_trainable:
        raise RuntimeError("router checksum changed during RL")

    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--steps", type=int, help="override train.steps")
    ap.add_argument("--model-path", help="override model.path (a local checkpoint folder)")
    ap.add_argument("--device", help="override device (cpu, cuda, mps)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    if args.out_dir:
        cfg["out_dir"] = str(args.out_dir)
    if args.steps:
        cfg["train"]["steps"] = args.steps
    if args.model_path:
        cfg["model"]["path"] = args.model_path
    if args.device:
        cfg["device"] = args.device
    try:
        s = train(cfg)
    except Exception as e:
        if type(e).__name__ != "WaitingForArtifact":
            raise
        out = Path(cfg.get("out_dir", "out"))
        out.mkdir(parents=True, exist_ok=True)
        rec = {"status": e.result.status, "reasons": e.result.reasons, "manifest": e.result.manifest}
        (out / "status.json").write_text(json.dumps(rec, indent=1, default=str))
        print(json.dumps({"status": e.result.status, "reasons": e.result.reasons}))
        return 3
    print(json.dumps({k: v for k, v in s.items() if k != "heldout_curve"}))
    return 4 if s.get("failures") else 0


if __name__ == "__main__":
    sys.exit(main())
