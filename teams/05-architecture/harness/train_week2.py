"""G5 Week-2 trainer. Accepted Week-1 train.py is deliberately unchanged."""

from __future__ import annotations
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import copy
from contextlib import nullcontext
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import re
import signal
import sys
import time
from time import monotonic as checkpoint_clock
from uuid import uuid4
import numpy as np
import torch
from week2.artifacts import Artifacts, TOKENIZER_RELEASES, sha256
from week2.config import load, load_runtime, merge, validate
from week2.data import DocumentWindows, BatchStream
from week2.model import LanguageModel
from week2.evaluation import evaluate, token_nll
from week2.optim import Optimizers, build_optimizer, describe, lr_scale, router_on_adamw, saved_router_optimizer, set_lr_scale
from week2 import tst as tst_mod
from week2.team7_checkpoints import CheckpointProgress, restored_rollback_events, write_native_checkpoint
from week2.precommit import claim_for_start
from week2.attempt import attempt_record, new_attempt_id
from week2 import mixture_source


class JsonWriter:
    def __init__(self, out, cadence=10):
        self.file = (out / "metrics.jsonl").open("w", encoding="utf8")
        self.cadence = cadence

    def write(self, row):
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        if row.get("step", 0) % self.cadence == 0:
            self.flush()

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()


def scored_ntp_loss(model, ids, targets, segments=None, chunk=0):
    """Sum next-token NLL without materializing logits for ignored positions.

    chunk (run.head_chunk, T2 #891, 30 Nov): score the head over at most `chunk` positions at a time, recomputing each
    chunk's logits in the backward pass (activation checkpointing), so the vocabulary-wide logits of a whole row are
    never held at once. The KAS v2 head scores all 131,072 units per position: one 4,096-position row needs 2 GiB in fp32
    for that alone, which does not fit a 15 GB T4 next to dry run 2's model. The loss is the same sum (equal up to
    floating-point summation order); 0 (the default) scores the row in one piece, exactly as before.

    The KAS head's row dropout (tok_u) is drawn once, before the chunks, and the same mask is passed to every chunk: the
    same draw, from the same RNG state, as the one-piece path makes (TSAI's review of #891, 30 Nov)."""
    scored = targets != -100
    hidden = model.hidden(ids, scored) if segments is None else model.hidden(ids, scored, segments)
    h, y = hidden[scored], targets[scored]
    if not chunk or h.shape[0] <= chunk:
        return token_nll(model.head(h), y).sum()
    from torch.utils.checkpoint import checkpoint

    if hasattr(model.head, "dropped_correction"):
        correction = model.head.dropped_correction()

        def piece(a, b, c):
            return token_nll(model.head(a, c), b).sum()
    else:
        correction = None

        def piece(a, b, c):
            return token_nll(model.head(a), b).sum()

    total = None
    for i in range(0, h.shape[0], chunk):
        part = checkpoint(piece, h[i:i + chunk], y[i:i + chunk], correction, use_reentrant=False)
        total = part if total is None else total + part
    return total


HEAD_CHUNK_MULTIPLE = 64


def head_chunk_size(run, vocab, element_bytes=4):
    """Positions per head chunk (run.head_chunk): the number given, or with `auto` the largest multiple of 64 whose
    vocabulary-wide scores fit run.head_chunk_budget_mb: budget / (vocab x bytes per element), rounded down to a
    multiple of 64 (TSAI's review of #891, 30 Nov). The KAS head scores in fp32 (4 bytes) whatever the autocast.
    Raises ValueError when the budget holds fewer than 64 positions."""
    value = run.get("head_chunk") or 0
    if value != "auto":
        return value
    budget = run["head_chunk_budget_mb"] * 2**20
    chunk = int(budget // (vocab * element_bytes)) // HEAD_CHUNK_MULTIPLE * HEAD_CHUNK_MULTIPLE
    if chunk < HEAD_CHUNK_MULTIPLE:
        raise ValueError(f"run.head_chunk_budget_mb {run['head_chunk_budget_mb']} holds fewer than "
                         f"{HEAD_CHUNK_MULTIPLE} positions of {vocab:,} scores ({element_bytes} bytes each)")
    return chunk


def scored_ntp_and_z(model, ids, targets, segments=None):
    """Like scored_ntp_loss, plus z = log(sum(exp(logits))) per scored token (T4 test 1, #893).

    Returns the summed NLL, the summed z (for the mean-z log) and the summed z squared (the z-loss,
    PaLM, Chowdhery et al. 2022), all over scored tokens only."""
    scored = targets != -100
    # Packed rows (#890) pass segments, as scored_ntp_loss does.
    hidden = model.hidden(ids, scored) if segments is None else model.hidden(ids, scored, segments)
    logits = model.head(hidden[scored])
    z = torch.logsumexp(logits.float(), dim=-1)
    return token_nll(logits, targets[scored]).sum(), z.sum(), z.square().sum()


# G7 exit-note detail is capped at 500 characters. Keep the complete G5 error
# below that boundary, with 100 characters of headroom; no G7 contract change.
NONFINITE_MESSAGE_LIMIT = 400
NONFINITE_NAME_LIMIT = 64


def nonfinite_tensor_detail(model, *, gradients=False, limit=3):
    """Bounded, best-effort tensor names; called only after a numerical failure."""
    try:
        names = []
        for name, parameter in model.named_parameters():
            value = parameter.grad if gradients else parameter
            if value is not None and not bool(torch.isfinite(value.detach()).all()):
                if len(name) > NONFINITE_NAME_LIMIT:
                    name = name[:30] + "..." + name[-31:]
                names.append(name)
                if len(names) > limit:
                    break
        if not names:
            return "; no nonfinite tensors found in the inspected state"
        suffix = ", ... further tensors not listed" if len(names) > limit else ""
        return "; tensors: " + ", ".join(names[:limit]) + suffix
    except Exception as error:
        # A diagnostic (including a CUDA failure) must not replace the original cause.
        return "; tensor inspection unavailable (" + type(error).__name__[:NONFINITE_NAME_LIMIT] + ")"


def nonfinite_error_message(prefix, model, *, gradients=False):
    """Cap the complete diagnostic, including prefix and the post-clip caveat."""
    caveat = " (gradients inspected after clipping; nonfinites may have propagated)" if gradients else ""
    message = prefix + caveat + nonfinite_tensor_detail(model, gradients=gradients)
    if len(message) > NONFINITE_MESSAGE_LIMIT:
        suffix = "... [truncated]"
        return message[:NONFINITE_MESSAGE_LIMIT - len(suffix)] + suffix
    return message


def checked_step_losses(micro_losses, grad_norm, model=None):
    """Read microbatch losses and the pre-clip norm together before updating."""
    values = torch.cat((torch.stack(micro_losses).flatten(), grad_norm.reshape(1)))
    *losses, norm = values.tolist()
    if not all(map(math.isfinite, losses)):
        raise NonfiniteTrainingError("Nonfinite training objective or MTP component")
    if not math.isfinite(norm):
        message = "Nonfinite gradient norm"
        if model is not None:
            message = nonfinite_error_message(message, model, gradients=True)
        raise NonfiniteTrainingError(message)
    return tuple(sum(losses[i::3]) for i in range(3))


def model_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def apply_resolution(cfg, resolution):
    allowed = {
        "approval.status",
        "approval.reference",
        "model.rope_theta",
        "model.norm_eps",
        "model.mtp_weight",
        "model.moe.bias",
        "evaluation.approved",
        "run.micro_batch_size",
    }

    def paths(obj, prefix=""):
        out = []
        for k, v in obj.items():
            key = prefix + k
            out.extend(paths(v, key + ".")) if isinstance(v, dict) else out.append(key)
        return out

    unknown = set(paths(resolution)) - allowed
    if unknown:
        raise ValueError(
            "Resolution cannot change fixed sizes/arms: " + str(sorted(unknown))
        )
    for key, value in (
        cfg.get("provenance", {}).get("lead_explicit_choices", {}).items()
    ):
        node = resolution
        for component in key.split("."):
            if not isinstance(node, dict) or component not in node:
                break
            node = node[component]
        else:
            if node != value:
                raise ValueError(
                    "Resolution conflicts with explicit lead choice: " + key
                )
    return merge(cfg, resolution)


def resolve_run_config(cfg, resolution_path, smoke):
    """Only an explicitly supplied resolution may override the runtime baseline."""
    if resolution_path is None:
        if not smoke:
            raise ValueError(
                "Baseline choices pending: supply an agreed resolution file"
            )
        return merge(cfg, {})
    return apply_resolution(cfg, load(resolution_path))


_evaluate_orig = evaluate


def evaluate(*a, **k):  # execution-only (TSAI): release cached GPU memory before each evaluation
    torch.cuda.empty_cache()
    return _evaluate_orig(*a, **k)


class NonfiniteTrainingError(ValueError):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in [
        "config",
        "tokenizer",
        "byte-table",
        "heldout-data",
        "out",
    ]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--train-data", type=Path, help="Training JSONL (not with --mixture-config)")
    p.add_argument(
        "--mixture-config",
        type=Path,
        help="Team 6's mixture loader config (#991, dataio.mixture) as the batch source instead of --train-data; "
        "needs run.pack (its rows are #890's packed format) and --leak-check",
    )
    p.add_argument(
        "--leak-check",
        type=Path,
        help="With --mixture-config: a leak_summary.json covering the loader's shards against the --heldout-data file "
        "this run scores (lab5/heldout_guard/heldout_leak_check.py, Data A's check on that file); the run refuses to "
        "start without it (TSAI's #1006 review)",
    )
    p.add_argument(
        "--runtime",
        type=Path,
        help="Harness-only runtime contract; dimensions remain lead-owned",
    )
    p.add_argument(
        "--resolution",
        type=Path,
        help="Explicit baseline overrides; smoke without this option preserves runtime settings",
    )
    p.add_argument(
        "--heldout-sources", type=Path, help="PR191 per-document source/slice sidecar"
    )
    p.add_argument(
        "--heldout-sha256", type=Path, help="Official results/heldout_v1.sha256 file"
    )
    p.add_argument(
        "--heldout-report",
        type=Path,
        help="Data-owner JSON provenance; see HARNESS_WEEK2.md",
    )
    p.add_argument(
        "--lr",
        type=float,
        help="Explicit LR override, recorded in manifest; no optimizer default",
    )
    p.add_argument(
        "--tokenizer-release", choices=sorted(TOKENIZER_RELEASES), default="v0",
        help="Select the pinned tokenizer hash and byte-reconstruction policy",
    )
    p.add_argument("--exposure-budget", type=Path, help="V5-PK-004: JSON {ledger_path, cap, contract, stage, source, language[, stage_caps]}: every optimizer step reserves and records its input positions in the one campaign exposure ledger (registry/exposure_ledger.py)")
    p.add_argument("--paid-launch", action="store_true", help="V5-PK-004: a paid run: refuse to start without --exposure-budget (also AXIOM_PAID_LAUNCH=1)")
    p.add_argument("--growth-stage", type=Path, help="Frozen growth stage declaration; engineering smoke integration")
    p.add_argument("--growth-study", type=Path, help="Hash-sealed study manifest with input, code and budget pins")
    p.add_argument("--growth-key", help="Stage key in the frozen study")
    p.add_argument("--prepare-only", action="store_true", help="Publish an untrained native step-zero template; no evaluation or updates")
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--eval-batch-tokens",
        type=int,
        required=True,
        help="Token budget for each held-out scoring batch (no default; report the value used)",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--consolidate-step-checks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check microbatch losses and pre-clip norm together; disable for baseline A/B",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Marks output NOT a quality result and permits provisional choices",
    )
    p.add_argument("--smoke-steps", type=int, default=3)
    p.add_argument("--smoke-seq-len", type=int)
    p.add_argument("--smoke-batch-size", type=int)
    p.add_argument(
        "--logger-factory",
        help="module:function returning writer(out_dir) with write/flush/close",
    )
    p.add_argument(
        "--expert-load-every", type=int, default=0, metavar="STEPS",
        help="Record MoE routing picks every STEPS training steps (0 disables collection)",
    )
    p.add_argument(
        "--router-drift-every", type=int, default=0, metavar="STEPS",
        help="A8 (#1093): log each layer's router drift, std of x . (W_new - W_old) over the step's router inputs, "
        "every STEPS training steps (0 disables)",
    )
    p.add_argument(
        "--run-id", help="Shared job run ID (letters, digits, dots, dashes, underscores)"
    )
    p.add_argument(
        "--watchdog-s", type=float, default=os.environ.get("WATCHDOG_S", "0"),
        help="Step progress timeout in seconds (defaults to WATCHDOG_S or 0, which disables)",
    )
    p.add_argument("--stop-after", type=int)
    p.add_argument(
        "--weight-snapshots", metavar="START:END:EVERY",
        help="T4 averaging (#893): save the model weights only (no optimizer) to OUT/snapshots/step-NNNNN.pt "
        "at every EVERY-th completed step from START to END. Does not change training.",
    )
    p.add_argument(
        "--init-weights", type=Path,
        help="Smoke runs only: load a weights-only file (for example an average of snapshots) before step 0, "
        "so the step-0 held-out evaluation scores it.",
    )
    p.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Smoke checks only: omit large checkpoint output",
    )
    p.add_argument("--checkpoint-store", help="Team 7 shared checkpoint root (directory or s3:// URI)")
    p.add_argument(
        "--checkpoint-interval-s", type=float,
        help="Wall-clock interval between saves (defaults to INTERVAL_S or 600)",
    )
    p.add_argument(
        "--checkpoint-at-start", action="store_true",
        help="Claim initialization and commit step zero before training; caller must stop any previous attempt",
    )
    resume = p.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume", type=Path, help="Only load your own trusted harness checkpoint"
    )
    resume.add_argument(
        "--resume-committed", action="store_true", help="Restore from the trusted Team 7 checkpoint store"
    )
    p.add_argument(
        "--resume-allow-change", action="store_true",
        help="With --resume-committed: continue a checkpoint written under other settings or code "
        "(for example a raised time cap, or a fix that leaves the numbers unchanged). Both "
        "fingerprints are logged. Tensors still load strictly (Team 7's key, shape and dtype check). "
        "Off by default; smoke runs only.",
    )
    p.add_argument(
        "--route-window", metavar="START:STEPS",
        help="Open a sampled-routing window for STEPS optimizer updates after step START (start_route_sampling; "
        "design task 3). A resume inside the window continues the saved one and ignores this flag.",
    )
    resume.add_argument("--growth-initial", type=Path, help="Verified converted step-zero initializer for a new scientific stage")
    p.add_argument("--local-retain", type=int, default=0, help="Local single-writer checkpoint retention; 0 disables")
    p.add_argument("--reserve-gib", type=float, default=3.0)
    p.add_argument("--family-distinct", action="store_true", help="During the routing window choose distinct parent families")
    resume.add_argument("--puzzle-initial", type=Path, help="Hash-verified prepared A-D new-stage initializer")
    p.add_argument("--puzzle-arm", type=Path, help="Sealed A-D arm descriptor, retained on resume")
    p.add_argument("--from-step", type=int, help="Restore exactly this committed step; never fall back")
    args = p.parse_args()
    exposure = None
    exposure_restored = False
    if args.exposure_budget or args.paid_launch or os.environ.get("AXIOM_PAID_LAUNCH", "").strip().lower() in ("1", "true", "yes"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "10-post-training" / "rl-loop"))
        import exposure_guard
        _block = json.loads(args.exposure_budget.read_text(encoding="utf-8")) if args.exposure_budget else None
        # The guard's run id is --run-id, so every attempt of one run shares it and the next attempt frees a killed attempt's hold. Quality runs
        # always have it (the Team 7 store requires it); without it, the id is the --out folder name, which is new for every attempt.
        exposure = exposure_guard.from_config(_block, args.run_id or Path(args.out).name, paid_launch=args.paid_launch)   # refuses a paid launch without the budget
    if args.eval_batch_tokens < 1:
        p.error("--eval-batch-tokens must be at least 1; there is no default")
    rollback_requested = args.from_step is not None
    if rollback_requested:
        if args.from_step < 0:
            p.error("--from-step must be nonnegative")
        if not args.resume_committed:
            p.error("--from-step requires --resume-committed")
        if args.checkpoint_at_start:
            p.error("--from-step restores a committed checkpoint; do not combine with --checkpoint-at-start")
        if args.resume_allow_change:
            p.error("--from-step requires strict identity; do not combine with --resume-allow-change")
        if args.logger_factory:
            p.error("Draft rollback keeps --logger-factory on hold pending G8/G9 attempt-history agreement")
    if args.puzzle_initial and not args.puzzle_arm:
        p.error("Puzzle initialization requires its descriptor")
    if args.puzzle_arm and (not args.growth_stage or not args.smoke):
        p.error("Puzzle arms require a growth stage and explicit screening mode")
    if args.puzzle_arm and not (args.puzzle_initial or args.resume or args.resume_committed or args.prepare_only):
        p.error("Puzzle arms require their initializer or a saved resume; random startup is forbidden")
    if args.family_distinct and not args.puzzle_arm:
        p.error("Family protection requires a sealed puzzle arm")
    study = study_stage = None
    if bool(args.growth_study) != bool(args.growth_key):
        p.error("--growth-study and --growth-key are required together")
    if args.growth_study:
        from week2.growth_study import load_frozen, stage_record
        study = load_frozen(args.growth_study)
        study_stage = stage_record(study, args.growth_key)
        if not args.growth_stage:
            p.error("A study stage requires --growth-stage")
    if args.growth_initial and (study is None or args.smoke or args.prepare_only):
        p.error("--growth-initial requires a scientific study and a new training stage")
    if args.local_retain and (args.local_retain < 2 or not args.checkpoint_store or "://" in args.checkpoint_store):
        p.error("Retention requires a local single-writer checkpoint store and at least two commits")
    if args.reserve_gib < 0:
        p.error("Disk reserve must be nonnegative")
    if (args.train_data is None) == (args.mixture_config is None):
        p.error("Give exactly one of --train-data and --mixture-config")
    if args.resume_allow_change and (not args.resume_committed or not args.smoke):
        p.error("--resume-allow-change needs --resume-committed and --smoke")
    if args.expert_load_every < 0:
        p.error("--expert-load-every must be nonnegative")
    if args.router_drift_every < 0:
        p.error("--router-drift-every must be nonnegative")
    if not args.smoke:
        if not args.checkpoint_store and not (study is not None and args.prepare_only):
            p.error("Quality runs require --checkpoint-store and --run-id for Team 7 commits")
        if args.resume is not None:
            p.error("Quality runs resume through --resume-committed")
    if args.checkpoint_store is not None:
        if not args.checkpoint_store or not args.run_id or args.no_checkpoint:
            p.error("Team 7 checkpoints require a nonempty store and --run-id, and cannot use --no-checkpoint")
        if args.checkpoint_interval_s is None:
            try:
                args.checkpoint_interval_s = float(os.environ.get("INTERVAL_S", "600"))
            except ValueError:
                p.error("INTERVAL_S must be a finite positive number")
        if not math.isfinite(args.checkpoint_interval_s) or args.checkpoint_interval_s <= 0:
            p.error("Checkpoint interval must be a finite positive number")
    elif args.resume_committed or args.checkpoint_interval_s is not None or args.checkpoint_at_start:
        p.error("Committed resume, interval and start checkpoint options require --checkpoint-store")
    if not math.isfinite(args.watchdog_s) or args.watchdog_s < 0:
        p.error("--watchdog-s must be a finite nonnegative number")
    if args.watchdog_s:
        try:
            from week2.watchdog import StepWatchdog
        except ModuleNotFoundError as error:
            if error.name not in ("common", "common.events", "common.reasons"):
                raise
            p.error("Add teams/07-infrastructure to PYTHONPATH to use --watchdog-s")

    def heartbeat(final=False):
        """No-op unless Team 7's supervisor runs with --heartbeat-s and sets V5_HEARTBEAT_FILE."""

    if os.environ.get("V5_HEARTBEAT_FILE"):
        # Team 7's outside heartbeat (#1161): the supervisor SIGKILLs this run when no step finishes for
        # --heartbeat-s, which also catches a stopped process or native code holding the GIL
        try:
            from common.heartbeat import beat as heartbeat
        except ModuleNotFoundError as error:
            if error.name not in ("common", "common.heartbeat"):
                raise
            p.error("V5_HEARTBEAT_FILE is set: add teams/07-infrastructure to PYTHONPATH (Team 7 heartbeat)")
    started = time.perf_counter()
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Use a fresh output directory")
    cfg = load_runtime(args.config, args.runtime)
    try:
        if study is not None:
            if args.resolution is not None:
                p.error("A frozen study cannot take an additional resolution override")
            cfg = merge(cfg, {})
        else:
            cfg = resolve_run_config(cfg, args.resolution, args.smoke)
    except ValueError as error:
        p.error(str(error))
    if cfg["model"].get("track_attn_scores") and not args.smoke:
        p.error("model.track_attn_scores is a screen-only switch (it syncs the device in every layer); smoke runs only")
    if args.lr is not None:
        cfg["optim"]["lr"] = args.lr
    if args.seed is not None:
        cfg["run"]["seed"] = args.seed
    if args.smoke:
        cfg["run"]["steps"] = args.smoke_steps
        cfg["run"]["dtype"] = "fp32" if args.device == "cpu" else cfg["run"]["dtype"]
        if args.smoke_seq_len:
            cfg["model"]["block_size"] = args.smoke_seq_len
        if args.smoke_batch_size:
            cfg["run"]["batch_size"] = args.smoke_batch_size
            cfg["run"]["micro_batch_size"] = args.smoke_batch_size
    else:
        if args.device != "cuda" or cfg["run"]["dtype"] != "bf16":
            p.error("Lead plan requires GPU BF16 for quality runs")
        if (
            study is None and (cfg["approval"]["status"] != "agreed"
            or not cfg["approval"]["reference"]
            or not cfg["evaluation"]["approved"])
        ):
            p.error(
                "Baseline/head/scoring agreements are pending; use smoke mode for development"
            )
        if not args.heldout_sources or not args.heldout_sha256:
            p.error("Quality scoring requires official heldout hash and slice sources")
        if not args.heldout_report:
            p.error("Data-owner heldout zero-match provenance required")
        if args.no_checkpoint:
            p.error("Quality runs must save checkpoint state")
        if args.smoke_seq_len or args.smoke_batch_size:
            p.error("Smoke shape overrides forbidden in quality runs")
    errors = validate(cfg, external_route_window=bool(args.route_window))
    if errors:
        p.error("; ".join(errors))
    if study is not None:
        from week2.growth_study import verify_stage_arguments
        study_stage = verify_stage_arguments(study, args.growth_key, cfg, args)
    growth_stage = None
    if args.growth_stage:
        from week2.growth_native import read_stage
        growth_stage = read_stage(args.growth_stage)
        if not args.smoke and study is None:
            p.error("Growth integration is engineering-only until protocol/data quality inputs are frozen")
        if args.no_checkpoint:
            p.error("Growth integration currently requires the native file checkpoint path")
        if growth_stage["kind"] != "dense" and not args.prepare_only and not (args.resume or args.growth_initial or args.puzzle_initial or args.resume_committed):
            p.error("Non-dense growth must resume a converted native stage-zero checkpoint")
        if study_stage is not None and (growth_stage['kind'] != study_stage['kind']
                or growth_stage['stage_id'] != study_stage['key']
                or growth_stage.get('conversion', {}) != study_stage['conversion']):
            p.error("Growth declaration differs from the frozen study stage")
    if args.prepare_only and (growth_stage is None or args.resume):
        p.error("--prepare-only requires --growth-stage and cannot be combined with resume")
    if args.smoke_steps <= 0 or (args.stop_after is not None and args.stop_after <= 0):
        p.error("Step counts must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available()):
        p.error("CUDA unavailable")
    if (
        device.type == "cuda"
        and cfg["run"]["dtype"] == "bf16"
        and torch.cuda.get_device_capability()[0] < 8
    ):
        p.error("Native BF16 hardware required; no silent FP16 substitution")
    seed = cfg["run"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    artifacts = Artifacts(
        args.tokenizer, args.byte_table,
        expected_tokenizer_sha=TOKENIZER_RELEASES[args.tokenizer_release],
    )
    if len(artifacts.lengths) != cfg["model"]["vocab_size"]:
        p.error("Model/tokenizer vocabulary mismatch")
    if artifacts.pos_dim != cfg["model"]["ke_max_pos"]:
        p.error("Byte-table P differs from model config")
    mixture = None
    leak_record = None
    if args.mixture_config is not None:
        # Team 6's loader (#991) gives #890's packed rows; the trainer reads them as it reads its own packed rows.
        if not cfg["run"].get("pack", False):
            p.error("--mixture-config needs run.pack: true (the loader's rows are #890's packed format)")
        # The data path is per rank (#1119): rank r of W reads rows [r::W] of each global batch, and the loader's
        # state resumes on any world size (tests/test_mixture_ranks.py, 2 processes and a 2 -> 1 resume). The G5
        # training step itself has no gradient all-reduce, so this trainer still runs one process; the production
        # trainer (Teams 6 and 7) builds its ranks' streams with mixture_source.rank_stream.
        try:
            rank, world = mixture_source.data_parallel()
        except ValueError as error:
            p.error(str(error))
        if world != 1:
            p.error(f"--mixture-config: this trainer's step is one process (WORLD_SIZE {world}); the per-rank data "
                    "path is mixture_source.rank_stream, for a trainer that all-reduces gradients")
        try:
            mixture = mixture_source.rank_stream(
                args.mixture_config, cfg["run"]["batch_size"], cfg["model"]["block_size"], rank, world,
            )
        except (RuntimeError, ValueError) as error:
            p.error(f"--mixture-config: {error}")
        # The exposure meter counts non-padding tokens with the trainer's pad id; the loader pads with its own config's pad id. They must be equal, or the
        # count is wrong without any error (Team 5's review of #1747).
        if mixture.pad_id() is not None and mixture.pad_id() != artifacts.pad_id:
            p.error(f"--mixture-config: the loader pads rows with id {mixture.pad_id()} but the trainer's artifacts use pad id {artifacts.pad_id}; "
                    "the non-padding token count would be wrong. Make the stage config's pad_id equal to the tokenizer's")
        # Held-out guard (TSAI's review of #1006): the exact-document overlap check below reads a JSONL file and
        # cannot see shards, so a leak check that covers the loader's shards is required instead.
        if args.leak_check is None:
            p.error("--mixture-config needs --leak-check: Data A's leak_summary.json covering these shards "
                    "(teams/01-data-a/shards/leak_check.py)")
        try:
            summary = json.loads(args.leak_check.read_text(encoding="utf8"))
        except (OSError, ValueError) as error:
            p.error(f"--leak-check: {error}")
        try:
            scored_sha256 = sha256(args.heldout_data)
        except OSError as error:
            p.error(f"--heldout-data: {error}")
        problems = mixture_source.check_leak_summary(summary, mixture.shards(), mixture.shard_manifest(),
                                                     heldout_sha256=scored_sha256)
        if problems:
            p.error("--leak-check: " + "; ".join(problems))
        sets = summary.get("sets") or {}
        leak_record = {
            "path": str(args.leak_check),
            "sha256": sha256(args.leak_check),
            "train_shard_list_sha256": (sets.get("train") or {}).get("shard_list_sha256"),
            "validation_shard_list_sha256": (sets.get("validation") or {}).get("shard_list_sha256"),
            "validation_shards": (sets.get("validation") or {}).get("shards"),
            "pairs": summary["leaks"]["pairs"],
            "heldout_sha256": scored_sha256,
            "heldout_docs": next(h.get("docs") for h in summary["heldout_sets"] if h.get("sha256") == scored_sha256),
            "code_sha256": (summary.get("settings") or {}).get("code_sha256"),
        }
        train_hash = "mixture:" + str(mixture.identity()) + ":" + str(mixture.shard_manifest())
    else:
        if args.leak_check is not None:
            p.error("--leak-check applies to --mixture-config only (a JSONL training file gets the exact overlap check)")
        train_hash = sha256(args.train_data)
    heldout_hash = sha256(args.heldout_data)
    if train_hash == heldout_hash:
        p.error("Training and holdout files are identical")
    data_load_started = time.perf_counter() if artifacts.normalize_input else None
    # Packed rows end each training document with EOS as its last target (#890, D3: as Team 6's
    # loader and the shards do). Unpacked training and held-out data are unchanged.
    train_eos = None
    if cfg["run"].get("pack", False) and mixture is None:  # the mixture loader writes EOS itself
        train_eos = getattr(artifacts, "eos_id", None)
        if train_eos is None:
            p.error("run.pack needs the tokenizer's end-of-document token <|endoftext|>")
    # Mixture shards are guarded against the actual scored held-out file above.
    # Mixture shards require main's --leak-check guard; legacy frozen windows retain their own policy.
    if mixture is not None:
        train = None
    elif str(args.train_data).endswith(".shard-windows.json"):
        if cfg["run"].get("pack", False):
            p.error("Repacking legacy window caches requires a separately frozen document policy")
        from week2.shard_windows import training_windows
        train = training_windows(args.train_data, artifacts, cfg["model"]["block_size"], engineering=args.smoke, study=study)
    else:
        train = DocumentWindows(args.train_data, artifacts, cfg["model"]["block_size"], eos_id=train_eos)

    val = DocumentWindows(
        args.heldout_data,
        artifacts,
        cfg["model"]["block_size"],
        require_ids=not args.smoke,
        sources_path=args.heldout_sources,
    )
    if data_load_started is not None:
        data_load_seconds = time.perf_counter() - data_load_started
    if train is not None and train.document_hashes & val.document_hashes:
        p.error("Exact document overlap between train and holdout")
    if args.heldout_sha256:
        lines = [
            line.split()
            for line in args.heldout_sha256.read_text(encoding='utf8').splitlines()
            if line.strip()
        ]
        if len(lines) != 1 or len(lines[0]) != 2 or lines[0][0] != heldout_hash:
            p.error('Official heldout checksum mismatch')
        if Path(lines[0][1].lstrip('*')).name != args.heldout_data.name:
            p.error('Official checksum names a different heldout file')
    if not args.smoke and set(val.slice_raw_bytes) != {
        'en',
        'code',
        'math',
        'sci',
        'hi',
        'bn',
        'ta',
        'te',
        'kn',
        'ml',
        'mr',
        'gu',
        'pa',
        'or',
        'as',
    }:
        p.error('Official holdout must provide all 15 slices')
    report = None
    if args.heldout_report:
        report = json.loads(args.heldout_report.read_text(encoding="utf8"))
        if (
            report.get("heldout_sha256") != heldout_hash
            or type(report.get("matches")) is not int
            or report["matches"] != 0
            or not report.get("fingerprint_set_id")
            or report.get("scope") != "full"
            or report.get("docs_checked") != val.document_count
        ):
            p.error(
                "Heldout report must bind this file/document count to full-set zero matches"
            )
    model = LanguageModel(cfg["model"], artifacts.bytes, artifacts.lengths).to(device)
    if study_stage is not None and model.parameter_count() != study_stage['parameter_count']:
        p.error("Actual model size differs from the frozen study")
    if args.init_weights is not None:
        if growth_stage is not None:
            p.error("--init-weights cannot replace a declared growth-stage initializer")
        if not args.smoke or args.resume or args.resume_committed:
            p.error("--init-weights is for smoke runs that start fresh")
        model.load_state_dict(torch.load(args.init_weights, map_location=device, weights_only=True), strict=True)
    snapshot_steps = set()
    if args.weight_snapshots:
        s_start, s_end, s_every = (int(v) for v in args.weight_snapshots.split(":"))
        if s_every <= 0 or s_end < s_start:
            p.error("--weight-snapshots needs START <= END and EVERY > 0")
        snapshot_steps = set(range(s_start, s_end + 1, s_every))
    # Use the optimizer selected by the resolved arm configuration.
    optimizer = build_optimizer(model, cfg["optim"])
    growth_optimizer_layout = None
    if growth_stage is not None:
        from week2.growth_optimizer import audit_optimizer
        growth_optimizer_layout = audit_optimizer(model, optimizer)["layout"]
        if growth_stage["kind"] == "dense" and (
            cfg["model"]["moe"]["num_experts"], cfg["model"]["moe"]["top_k"],
            cfg["model"]["moe"]["num_shared"]
        ) != (1, 1, 0):
            p.error("Fresh dense growth source requires one expert, top-1 and no shared experts")
    stream = mixture if mixture is not None else BatchStream(
        train, cfg["run"]["batch_size"], seed,
        pack=bool(cfg["run"].get("pack", False)), pool=cfg["run"].get("pack_pool", 16),
    )

    def amp():
        return (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and cfg["run"]["dtype"] == "bf16"
            else nullcontext()
        )

    source_files = [Path(__file__), *Path(__file__).with_name("week2").glob("*.py")]
    sources = {f.name: sha256(f) for f in source_files}
    identity = {
        "config": cfg,
        "artifacts": artifacts.identity(),
        "train_sha256": train_hash,
        "heldout_sha256": heldout_hash,
        "heldout_sources_sha256": (
            sha256(args.heldout_sources) if args.heldout_sources else None
        ),
        "heldout_checksum_sha256": (
            sha256(args.heldout_sha256) if args.heldout_sha256 else None
        ),
        "sources": sources,
        "device": str(device),
        "torch": str(torch.__version__),
        "eval_batch_tokens": args.eval_batch_tokens,
        "smoke": args.smoke,
        "consolidate_step_checks": args.consolidate_step_checks,
    }
    if leak_record is not None:
        # Only loader runs carry it, so a JSONL run's identity (and its checkpoints) stay as before.
        identity["leak_check_sha256"] = leak_record["sha256"]
    if artifacts.normalize_input:
        identity["bpb_policy"] = (
            f"original UTF-8 bytes, with {args.tokenizer_release} tokenizer normalization"
        )
    if hasattr(model, "prior_identity"):
        from week2.kas_v2 import FIXTURE_SHA
        identity["kas_v2"] = {"codec_fixture_sha256": FIXTURE_SHA, "prior": model.prior_identity}
    if growth_stage is not None:
        identity["growth_stage"] = growth_stage
    if study is not None:
        identity.update(growth_study_sha256=study['sha256'], growth_study_key=args.growth_key,
                        growth_study_parent=study_stage['parent'])
    # Resume checks bind the checkpoint to the resolved inputs and source hashes.
    route_window = (0, 0)
    if args.route_window:
        route_start, route_steps = map(int, args.route_window.split(":"))
        if route_start < 0 or route_steps <= 0:
            p.error("Invalid route window")
        route_window = (route_start, route_start + route_steps)
        model.start_route_sampling(route_steps, route_start)
    if args.family_distinct and not args.route_window:
        p.error("Family protection requires an explicit routing window")
    puzzle_descriptor = None
    if args.puzzle_arm:
        identity["family_distinct"] = args.family_distinct
        identity["route_window"] = list(route_window)
        from week2.growth_arm_import import read_arm
        puzzle_descriptor = read_arm(args.puzzle_arm)
        if (puzzle_descriptor['seed'] != seed or puzzle_descriptor['budget']['steps'] != cfg['run']['steps']
                or puzzle_descriptor['lineage']['family_distinct'] != args.family_distinct
                or puzzle_descriptor['lineage']['route_window'] != list(route_window)):
            p.error("Puzzle seed, fixed budget or routing policy differs")
        identity['puzzle_arm_sha256'] = sha256(args.puzzle_arm)
    identity_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    checkpoint = None
    run_id = args.run_id
    initial_path = args.resume or args.growth_initial or args.puzzle_initial
    if initial_path:
        if args.puzzle_initial:
            from week2.growth_arm_import import import_initializer
            checkpoint = import_initializer(initial_path, puzzle_descriptor, model, optimizer, identity, identity_hash,
                                            args.run_id or f"puzzle-{puzzle_descriptor['arm']}-s{seed}", sha256)
        else:
            checkpoint = torch.load(initial_path, map_location=device, weights_only=False)
        if args.growth_initial and (checkpoint['step'] != 0 or study_stage['kind'] == 'dense'):
            p.error("Scientific growth initialization requires a converted non-dense step-zero checkpoint")
        if checkpoint["identity_sha256"] != identity_hash:
            p.error("Resume code/config/artifact/data/device/software identity changed")
        saved_run_id = checkpoint.get("run_id")
        if saved_run_id is None:
            saved_run_id = sha256(initial_path)
        if args.resume and run_id is not None and run_id != saved_run_id:
            p.error("--run-id does not match the checkpoint run ID")
        if not args.growth_initial or run_id is None:
            run_id = saved_run_id
    if run_id is None:
        run_id = uuid4().hex
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        p.error("Run ID must begin with a letter or digit and use only letters, digits, dots, dashes and underscores")

    growth_lineage = {}
    if growth_stage is not None and checkpoint is not None:
        native = checkpoint.get("growth_native", {})
        if native.get("identity") != identity or native.get("optimizer_layout") != growth_optimizer_layout:
            p.error("Growth checkpoint metadata/optimizer layout differs")
        growth_lineage = native.get("lineage", {})
        if growth_stage["kind"] != "dense" and not growth_lineage.get("conversion_sha256"):
            p.error("Non-dense growth checkpoint lacks its conversion lineage")
    try:
        head_chunk = head_chunk_size(cfg["run"], model.head.out_features)
    except ValueError as error:
        p.error(str(error))
    if cfg["run"].get("head_chunk") == "auto":
        print(f"run.head_chunk auto: {head_chunk} positions per head chunk "
              f"({cfg['run']['head_chunk_budget_mb']} MB budget, {model.head.out_features:,} scores per position)")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        **identity,
        "run_id": run_id,
        "identity_sha256": identity_hash,
        "baseline_commit": cfg["provenance"]["lead_snapshot"],
        "parameters": model.parameter_count(),
        "optimizer": describe(model, cfg["optim"]),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "status": "SMOKE_NOT_A_QUALITY_RESULT" if args.smoke else ("SCIENTIFIC_GROWTH_EXPERIMENT" if study is not None else "AGREED_BASELINE_RUN"),
        "heldout_provenance": report,
        "g8_external_writer": bool(args.logger_factory),
        "expert_load_every": args.expert_load_every,
        "router_drift_every": args.router_drift_every,
        "token_budget_note": "Input positions include right padding; scored tokens/bytes reported separately",
        "train_documents": None if train is None else train.document_count,
        "batch_source": (
            {"mixture_config": str(args.mixture_config), "config_sha256": mixture.identity(),
             "shard_manifest_sha256": mixture.shard_manifest(), "leak_check": leak_record}
            if mixture is not None else "train_data"
        ),
        "heldout_documents": val.document_count,
        "head_chunk": head_chunk,
    }
    if growth_stage is not None:
        manifest["growth_lineage"] = growth_lineage
        manifest["prepare_only"] = args.prepare_only
    if data_load_started is not None:
        manifest["data_load_seconds"] = data_load_seconds
    checkpointer = None

    def reconcile_exposure(skip=None):
        """V8-PK-003 (SHARED-FILE change): a prepared ledger checkpoint becomes the accepted parent only once its model commit is confirmed by the
        checkpointer (last_commit_step reached its step). A save that never committed stays prepared until abandon() or the failure path.
        `skip` is the reference of a snapshot that just failed: it is never confirmed here."""
        if exposure is None or checkpointer is None or checkpointer.last_commit_step is None:
            return
        done = [ck for ck in exposure.prepared() if ck != skip and int(re.search(r":step(\d+)\.a\d+$", ck).group(1)) <= checkpointer.last_commit_step]
        if done:
            exposure.confirm(done[-1])
    checkpoint_errors = (NonfiniteTrainingError,)
    if args.checkpoint_store:
        try:
            from ckpt.ckpt import CheckpointError, Checkpointer
            from common.reasons import EXIT_FATAL, EXIT_RETRY, write_exit_note
        except ModuleNotFoundError as error:
            if error.name not in ("ckpt", "ckpt.ckpt"):
                raise
            p.error("Add teams/07-infrastructure to PYTHONPATH to use Team 7 checkpoints")

        checkpoint_errors += (CheckpointError,)
        probe_x, probe_y, _ = val.batch([0], device)

        @torch.no_grad()
        def probe(probe_model):
            training = probe_model.training
            try:
                probe_model.eval()
                with amp():
                    if cfg["model"].get("head_mode") == "kas_v2":
                        from week2.kas_v2 import checkpoint_probe
                        return checkpoint_probe(probe_model)
                    return float(scored_ntp_loss(probe_model, probe_x, probe_y))
            finally:
                probe_model.train(training)

        checkpointer = Checkpointer(
            run_id, str(args.out / "checkpoint-cache"), args.checkpoint_store,
            config_path=str(args.config), seed=seed,
            **({"keep_local": args.local_retain} if args.local_retain else {}),
            frozen_keys=("embedding.rows", "embedding.lengths") + (("codec.G", "codec.Phi") if hasattr(model, "codec") else ()), code_paths=source_files,
        )
        try:
            if not args.resume_committed:
                if args.checkpoint_at_start and args.resume is None:
                    epoch = claim_for_start(checkpointer)
                    manifest["team7_initialization"] = {"epoch": epoch}
                elif checkpointer.store.exists("latest.json"):
                    p.error("Team 7 run ID already exists. Use --resume-committed or a fresh run ID")
        except CheckpointError as error:
            print(str(error), file=sys.stderr)
            write_exit_note(EXIT_FATAL, type(error).__name__, 0, str(error))
            raise SystemExit(EXIT_FATAL) from error
        optimizers = tuple(o for _, o in optimizer.named) if isinstance(optimizer, Optimizers) else optimizer
        progress = CheckpointProgress(stream, identity_hash, run_id, allow_change=args.resume_allow_change)
        manifest["team7_checkpoint"] = {
            "store": args.checkpoint_store,
            "run_id": run_id,
            "interval_s": args.checkpoint_interval_s,
        }
    if args.watchdog_s:
        manifest["watchdog_s"] = args.watchdog_s
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    external = None
    rows = []
    trace = []
    ntp_trace = []
    completed = 0
    resumed_seconds = 0.0
    committed_path = None
    restored_step = None
    last_requested_step = None
    tokens = 0
    rollback_events = []
    source_attempt = None
    rollback_attempt_id = None

    def checkpoint_exit(code, cause, detail):
        print(detail, file=sys.stderr)
        write_exit_note(code, cause, completed, detail)
        raise SystemExit(code)

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        stream.load_state_dict(checkpoint["stream"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint["cuda_rng"]])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        completed = checkpoint["step"]
        trace = checkpoint["trace"]
        ntp_trace = checkpoint["ntp_trace"]
        rows = checkpoint["rows"]
        source_attempt = checkpoint.get("attempt")
        resumed_seconds = checkpoint["wall_seconds"]
        if growth_stage is not None and tuple(checkpoint.get("route_window", (0, 0))) != route_window:
            p.error("Checkpoint protection window differs")
        rollback_events = list(checkpoint.get("rollback_events", []))
    elif args.resume_committed:
        inactive_mtp = model.mtp_head is not None and cfg["model"]["mtp_weight"] == 0
        if inactive_mtp:
            # DCP initializes state for trainable parameters when preparing a restore.
            # This head did not contribute to the objective and has no optimizer state.
            model.mtp_head.requires_grad_(False)
        # --resume-allow-change (smoke runs only) accepts a changed code/config identity and environment. It does
        # not relax the tensor load: Team 7's restore keeps its strict key, shape and dtype check, and only Muon
        # buffers its manifest records as never created may be absent (TSAI's review of #892, 30 Nov).
        # A8 (#1093): the router's optimizer state cannot carry across a move between Muon and AdamW, and Team 7's
        # strict load would only report a key mismatch. Say so plainly, before the restore.
        if cfg["optim"]["name"] == "muon":
            cands = checkpointer.candidates(None)
            if cands:
                from ckpt.ckpt import MANIFEST as T7_MANIFEST
                saved = saved_router_optimizer(checkpointer.store.get_json(f"{cands[0]['path']}/{T7_MANIFEST}")["keys"])
                now = "adamw" if router_on_adamw(cfg["optim"]) else "muon"
                if saved is not None and saved != now:
                    checkpoint_exit(
                        EXIT_FATAL, "CheckpointError",
                        f"The checkpoint has the router on {saved}; this run puts it on {now} "
                        "(optim.router_adamw_ablation). Its optimizer state cannot carry across: start a fresh run.",
                    )
        # Rollback destination identity must be chosen before restore. Finalize
        # parent/step/reason only after restore, reusing this same invocation ID.
        if rollback_requested:
            rollback_attempt_id = new_attempt_id()
        try:
            info = checkpointer.restore(
                model, optimizers, progress, probe, from_step=args.from_step, allow_env_change=args.resume_allow_change,
                **({"new_branch": f"rollback-{rollback_attempt_id}"} if rollback_requested else {}),
            )
            if info is None:
                checkpoint_exit(EXIT_FATAL, "CheckpointError", "No committed Team 7 checkpoint for this run ID")
            if progress.changed_from is not None:
                print(
                    f"RESUME ACROSS A CHANGE: checkpoint identity {progress.changed_from}, "
                    f"this run {identity_hash} (--resume-allow-change)",
                    flush=True,
                )
        except (CheckpointError, ValueError) as error:
            checkpoint_exit(EXIT_FATAL, type(error).__name__, str(error))
        finally:
            if inactive_mtp:
                model.mtp_head.requires_grad_(True)
        completed = info["step"]
        restored_step = completed
        tokens = info["tokens"]
        committed_path = info["from_path"]
        history = progress.history
        if exposure is not None:   # V7-PK-004: the accepted lineage follows the checkpoint that was loaded; spent never goes down
            exposure.restore(history.get("exposure"))
            exposure_restored = True
        if growth_stage is not None and tuple(history.get("route_window", (0, 0))) != route_window:
            p.error("Committed protection window differs")
        if completed == 0:
            optimizer.load_state_dict(history["initial_optimizer"])
        trace = history["trace"]
        ntp_trace = history["ntp_trace"]
        rows = history["rows"]
        source_attempt = history.get("attempt")
        resumed_seconds = history["wall_seconds"]
        if growth_stage is not None:
            saved_growth = history.get('growth_native')
            if (not saved_growth or saved_growth.get('study_sha256') != (study['sha256'] if study else None)
                    or saved_growth.get('study_key') != args.growth_key
                    or saved_growth.get('stage') != growth_stage
                    or saved_growth.get('optimizer_layout') != growth_optimizer_layout):
                p.error("Committed growth checkpoint metadata differs")
            growth_lineage = saved_growth['lineage']
            manifest['growth_lineage'] = growth_lineage
            (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')

        if history.get("route_window"):
            # Design task 3 (Udit, #892): a growth window opened before the save continues after an
            # ordinary resume, with the steps it had left; it is not opened again.
            start, end = history["route_window"]
            model.start_route_sampling(end - start, start)
        if len(trace) != completed or len(ntp_trace) != completed or any(row["step"] > completed for row in rows):
            checkpoint_exit(EXIT_FATAL, "CheckpointError", "G5 checkpoint history does not match its committed step")
        try:
            rollback_events = restored_rollback_events(
                history.get("rollback_events", []), info, explicit=rollback_requested,
            )
        except ValueError as error:
            checkpoint_exit(EXIT_FATAL, "CheckpointError", str(error))
        manifest["team7_checkpoint"].update({"branch": checkpointer.branch, "restore": info})
        manifest["rollback_events"] = rollback_events
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    # Resolve lineage only after restore, before opening writers or training.
    # Existing rows keep their producer IDs; new rows receive this invocation's ID.
    attempt = attempt_record(
        rows, completed,
        "rollback" if rollback_requested else "resume" if checkpoint is not None or args.resume_committed else "fresh",
        source_attempt, stage_initializer=bool(args.growth_initial or args.puzzle_initial),
        attempt_id=rollback_attempt_id,
    )
    manifest["attempt"] = attempt
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    if checkpoint is not None:
        tokens = sum(row.get("train/scored_tokens", 0) for row in rows)
    if args.route_window and getattr(model, "_route_window", None) is None:
        window_start, window_steps = (int(v) for v in args.route_window.split(":"))
        model.start_route_sampling(window_steps, window_start)
    if study is not None and not args.prepare_only:
        from week2.growth_study import expected_sampler, sampler_hash
        if sampler_hash(stream.state_dict()) != sampler_hash(expected_sampler(study,args.growth_key,completed)):
            p.error("Sampler cursor differs from the frozen study exposure")

    if rollback_events:
        if args.resume_allow_change:
            p.error("Rollback lineage requires strict identity; --resume-allow-change is not supported")
        if args.logger_factory:
            p.error("Rollback lineage keeps --logger-factory on hold pending G8/G9 attempt-history agreement")
        manifest["rollback_events"] = rollback_events
        manifest["status"] = "DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT"
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    def save_committed(reason):
        nonlocal last_requested_step
        if args.local_retain:
            import shutil
            # Staging plus local store copies may coexist while publishing.
            projected = sum(p.numel() * p.element_size() for p in model.parameters()) * 6
            if shutil.disk_usage(args.out).free < int(args.reserve_gib * 1024**3) + projected:
                checkpoint_exit(EXIT_RETRY, "disk_reserve", "Disk reserve reached; retain last committed checkpoint")
        writer.flush()
        if external is not None:
            external.flush()
        progress.history = {
            "trace": trace, "ntp_trace": ntp_trace, "rows": rows,
            "rollback_events": rollback_events,
            "attempt": dict(attempt),
            "wall_seconds": resumed_seconds + time.perf_counter() - started,
        }
        window = getattr(model, "_route_window", None)
        if window and window[1] > window[0]:
            # The growth window (start_route_sampling) rides in the history, not in the model's
            # tensors, so checkpoints without one keep the same keys.
            progress.history["route_window"] = [int(window[0]), int(window[1])]
        if growth_stage is not None:
            progress.history['growth_native'] = dict(study_sha256=study['sha256'] if study else None,study_key=args.growth_key,lineage=growth_lineage, stage=growth_stage, optimizer_layout=growth_optimizer_layout)
        initial_optimizer = copy.deepcopy(optimizer.state_dict()) if reason == "start" else None
        inactive_mtp = reason == "start" and model.mtp_head is not None and cfg["model"]["mtp_weight"] == 0
        if initial_optimizer is not None:
            # DCP materializes lazy optimizer state when taking the initial snapshot.
            # Retain the original state for the first real update, also after restore.
            progress.history["initial_optimizer"] = initial_optimizer
        if inactive_mtp:
            model.mtp_head.requires_grad_(False)
        reconcile_exposure()       # an earlier asynchronous save may have committed by now
        if exposure is not None:   # V7-PK-004: the ledger checkpoint is named in the saved state; V8-PK-003: it is only PREPARED until the commit is confirmed
            exposure.checkpoint(f"step{completed}")
            current_ref = exposure.prepared()[-1]
            progress.history["exposure"] = exposure.state()
        saved = False
        raised = True
        try:
            saved = checkpointer.save(
                completed, model, optimizers, progress, probe, tokens=tokens, reason=reason
            )
            raised = False
        finally:
            if exposure is not None and raised:
                # V10-PK-003: the save raised, so this snapshot is not the parent. An earlier upload may have committed while the save joined it:
                # that commit is confirmed now. Earlier references whose outcome is not known yet stay pending. The trainer's failure path
                # (reconcile, then fail) decides them and returns the frontier to the last confirmed model. An accounting error here is
                # attached to the error that is propagating and never replaces it.
                original = sys.exc_info()[1]
                try:
                    reconcile_exposure(skip=current_ref)
                except Exception as accounting:  # noqa: BLE001
                    if original is not None:
                        original.exposure_reconcile_error = accounting
                        if hasattr(original, "add_note"):
                            original.add_note(f"the exposure reconciliation also failed: {accounting!r}")
            # V9-PK-002: a save that RETURNED false (skipped, e.g. local disk short) does not restore the model: training continues from the updates
            # already applied. Its prepared ledger checkpoint stays in the chain, so the next successful save names a lineage that holds those
            # events; the unconfirmed one is never the durable parent. A terminal failure still abandons (final commit failed, exception path).
            if inactive_mtp:
                model.mtp_head.requires_grad_(True)
            if initial_optimizer is not None:
                optimizer.load_state_dict(initial_optimizer)
        if saved:
            last_requested_step = completed
            if args.local_retain:
                if not checkpointer.wait():
                    checkpoint_exit(EXIT_RETRY, "checkpoint", "Save did not commit; retention skipped")
                reconcile_exposure()
                from ckpt.ckpt import run_retention, run_url
                run_retention(run_url(args.checkpoint_store, run_id), keep=args.local_retain, protect_every=0)
        return saved

    def log(row):
        for key in [
            "tokens_per_second",
            "loss_ntp",
            "loss_mtp",
            "loss",
            "lr",
            "gpu_alloc_gb",
            "gradient_norm",
        ]:
            row.setdefault(key, float(cfg["optim"]["lr"]) if key == "lr" else 0.0)
        writer.write(row)
        if external is not None:
            external.write(row)

    if growth_stage is not None:
        from week2.growth_runtime import enable_growth_runtime
        for block in model.blocks:
            enable_growth_runtime(block.moe)
            block.moe._growth_parent_map = growth_lineage.get("parent_map")
            block.moe.family_distinct = args.family_distinct
            if args.family_distinct and not args.prepare_only:
                from week2.growth_family_routing import validate_family_map
                validate_family_map(block.moe._growth_parent_map, len(block.moe.experts), block.moe.topk)
    writer = JsonWriter(args.out, cfg["run"]["flush_every_steps"])
    stop_signal = None
    signal_handlers = {}

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signal.Signals(signum).name

    watchdog = StepWatchdog(args.watchdog_s) if args.watchdog_s else None
    try:
        if checkpointer is not None:
            for signum in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
                if signum is not None:
                    signal_handlers[signum] = signal.signal(signum, request_stop)
        if args.logger_factory:
            module, name = args.logger_factory.split(":", 1)
            external = getattr(importlib.import_module(module), name)(args.out)
        for row in rows:
            log(row)
        if watchdog is not None:
            watchdog.arm(completed)
        heartbeat()
        initial_evaluation = not (study is not None and growth_stage['kind'] == 'dense'
                                  and study['payload']['protocol'].get('initial_dense_evaluation') is False)
        if not rows and not args.prepare_only and initial_evaluation:
            row = dict(
                step=0,
                **evaluate(
                    model, val, 1, device, amp, max_batch_tokens=args.eval_batch_tokens
                ),
            )
            row["attempt_id"] = attempt["id"]
            rows.append(row)
            log(row)
            if device.type == "cuda":
                torch.cuda.empty_cache()  # execution-only (TSAI)
        # Team 5 review of #1767 (problem 2): the initializer's lineage is settled BEFORE the step-0 save, so step 0 chains on this run's own parent and a refused paid launch commits nothing.
        if exposure is not None and not exposure_restored:
            initial = (checkpoint or {}).get("exposure") if checkpoint is not None else None
            if checkpoint is not None:    # V8-PK-003: a loaded initializer (--resume, --growth-initial, --puzzle-initial) must say which accepted lineage it continues
                from exposure_guard import paid_launch_requested
                if initial is None and paid_launch_requested(args.paid_launch):
                    p.error("The initializer carries no exposure parent (checkpoint['exposure']): a paid launch cannot continue an unknown ancestry")
                if initial is not None and initial.get("ledger_id") == exposure.ledger.ledger_id:
                    exposure.restore(initial)           # the same ledger: the lineage of the model that was loaded
                else:
                    if initial is not None:
                        exposure.accept_foreign_parent(initial)   # another ledger (dense or previous stage): carried as data, never restored here
                    exposure.restore(None)
            else:   # V7-PK-004: no saved state was loaded: the model is the origin
                exposure.restore(None)
        if args.checkpoint_at_start and not args.resume and not args.resume_committed:
            if not save_committed("start"):
                if checkpointer.any_fenced():
                    checkpoint_exit(EXIT_FATAL, "FencedError", "Initialization lost ownership before step zero committed")
                checkpoint_exit(EXIT_RETRY, "crash", "Step-0 Team 7 checkpoint was skipped")
            committed_start = checkpointer.wait()
            if committed_start:
                reconcile_exposure()
            elif exposure is not None:
                exposure.abandon()
            if checkpointer.any_fenced():
                checkpoint_exit(EXIT_FATAL, "FencedError", "Initialization lost ownership before step zero committed")
            if not committed_start or checkpointer.last_commit_step != 0:
                checkpoint_exit(EXIT_RETRY, "crash", "Initialization did not commit step zero")
        steps = completed if args.prepare_only else cfg["run"]["steps"]
        if args.stop_after is not None:
            steps = min(steps, args.stop_after)
        timed_out = False
        checkpoint_deadline = (
            checkpoint_clock() + args.checkpoint_interval_s if checkpointer is not None else None
        )
        # T4 test 1 (#893): None = off (no z computed); 0.0 = log mean z only (the control); > 0 = add the z-loss.
        z_weight = cfg["run"].get("z_loss_weight")
        if z_weight is not None and model.mtp_head is not None:
            raise ValueError("run.z_loss_weight is wired for the next-token head only; the MTP path is not covered")
        for step in range(completed + 1, steps + 1):
            if stop_signal is not None:
                break
            if checkpointer is not None and checkpointer.fenced:
                checkpoint_exit(EXIT_FATAL, "FencedError", "A newer attempt owns the checkpoint run")
            if (
                resumed_seconds + time.perf_counter() - started
                >= cfg["run"]["max_time_min"] * 60
            ):
                timed_out = True
                break
            if watchdog is not None:
                watchdog.arm(completed)
            heartbeat()
            if device.type == "cuda":
                torch.cuda.synchronize()
            tick = time.perf_counter()
            batch_tick = time.perf_counter()
            batch = stream.next(device)
            x, y, lengths = batch[:3]
            # Packed rows add doc_ids and pos_ids; unpacked batches have none (segments stays None).
            doc_ids, pos_ids = batch[3:] if len(batch) == 5 else (None, None)
            batch_fetch_ms = (time.perf_counter() - batch_tick) * 1000
            if exposure is not None:   # V5-PK-004: hold this step's input positions in the campaign ledger before any work (a refusal ends the run here)
                exposure.reserve(step, int(x.numel()))
            optimizer.zero_grad(set_to_none=True)
            # TSAI recipe (21 Nov), unconfirmed on KE2: bag training (TST) for the first tst_frac of the steps.
            tst_on = tst_mod.active(step, cfg["run"]["steps"], cfg["run"])
            count = int((y != -100).sum())  # real scored tokens: logged, and the normal-training normaliser
            # TST normalises by scored bags instead; the logged token count stays the real one (Team 8's tokens per byte).
            bag_count = tst_mod.scored_bags(y, cfg["run"]["tst_bag"]) if tst_on else 0
            mtp_count = int((y[:, 1:] != -100).sum()) if doc_ids is None else int(
                ((y[:, 1:] != -100) & (doc_ids[:, 1:] == doc_ids[:, :-1])).sum()
            )
            total = 0.0
            ntp_value = 0.0
            mtp_value = 0.0
            z_value = 0.0
            z_loss_value = 0.0
            micro_losses = []
            sample_expert_load = args.expert_load_every and step % args.expert_load_every == 0
            if sample_expert_load:
                model.start_expert_load()
            sample_drift = args.router_drift_every and step % args.router_drift_every == 0
            drift_before = model.start_router_drift() if sample_drift else None
            micro = cfg["run"]["micro_batch_size"]
            model.clear_router_bias_load()
            # Router-balance arm A4 (#892): sampled routing while step <= moe.route_sample_steps (off by default).
            moe_cfg = cfg["model"]["moe"]
            model.set_route_sampling(model.route_sampling_active(step, moe_cfg.get("route_sample_steps") or 0))
            aux_weight = float(moe_cfg.get("aux_loss_weight") or 0.0)
            for start in range(0, len(x), micro):
                tx, ty = x[start : start + micro], y[start : start + micro]
                segments = (
                    None if doc_ids is None
                    else (doc_ids[start : start + micro], pos_ids[start : start + micro])
                )
                # Normalize each microbatch by the full batch target count.
                with amp():
                    mtp = None
                    z_penalty = None
                    if tst_on:
                        ntp = tst_mod.tst_loss(model, tx, ty, cfg["run"]["tst_bag"]) / max(bag_count, 1)
                    elif model.mtp_head is None and z_weight is not None:
                        nll_sum, z_sum, z2_sum = scored_ntp_and_z(model, tx, ty, segments)
                        ntp = nll_sum / count
                        z_value += float(z_sum.detach()) / count
                        if z_weight:
                            z_penalty = z_weight * z2_sum / count
                    elif model.mtp_head is None:
                        ntp = scored_ntp_loss(model, tx, ty, segments, head_chunk) / count
                    else:
                        logits, mtp_logits = (
                            model(tx, ty != -100, return_mtp=True) if segments is None
                            else model(tx, ty != -100, return_mtp=True, segments=segments)
                        )
                        ntp = token_nll(logits, ty).sum() / count
                        targets = torch.full_like(ty, -100)
                        targets[:, :-1] = ty[:, 1:]
                        if segments is not None:
                            # The second-next token must come from the same window in a packed row.
                            same = segments[0][:, :-1] == segments[0][:, 1:]
                            targets[:, :-1] = targets[:, :-1].masked_fill(~same, -100)
                        mtp = token_nll(mtp_logits, targets).sum() / max(mtp_count, 1)
                    loss = (
                        ntp
                        if mtp is None or cfg["model"]["mtp_weight"] == 0
                        else ntp + cfg["model"]["mtp_weight"] * mtp
                    )
                    if z_penalty is not None:
                        loss = loss + z_penalty
                        z_loss_value += float(z_penalty.detach())
                    # Router-balance arm A5 (#892): the load-balancing loss, weighted by this microbatch's share of
                    # the batch so the step's total is the batch average (off by default: no term, no change).
                    aux = model.moe_aux_loss() if aux_weight else None
                    if aux is not None:
                        loss = loss + aux_weight * aux * (len(tx) / len(x))
                if args.consolidate_step_checks:
                    mtp_log = mtp.detach() if mtp is not None else ntp.new_zeros(())
                    micro_losses.append(
                        torch.stack((loss.detach(), ntp.detach(), mtp_log))
                    )
                    loss.backward()
                else:
                    if not torch.isfinite(loss):
                        raise NonfiniteTrainingError("Nonfinite training objective")
                    if mtp is not None and not torch.isfinite(mtp):
                        raise NonfiniteTrainingError("Nonfinite MTP component")
                    loss.backward()
                    total += float(loss.detach())
                    ntp_value += float(ntp.detach())
                    if mtp is not None:
                        mtp_value += float(mtp.detach())
            model.update_router_bias(step)
            if not args.consolidate_step_checks:
                grads = [q.grad for q in model.parameters() if q.grad is not None]
                if grads and not bool(torch.isfinite(torch.stack(torch._foreach_norm(grads))).all()):
                    for name, param in model.named_parameters():
                        if param.grad is not None and not torch.isfinite(param.grad).all():
                            raise NonfiniteTrainingError("Nonfinite gradient: " + name)
                    raise NonfiniteTrainingError("Nonfinite gradient")
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["run"]["grad_clip"],
                error_if_nonfinite=not args.consolidate_step_checks,
            )
            if args.consolidate_step_checks:
                total, ntp_value, mtp_value = checked_step_losses(micro_losses, norm, model)
            # TSAI recipe (21 Nov): WSD scales both optimizers' peak rates; constant leaves them unchanged.
            scale = lr_scale(step, cfg["run"]["steps"], cfg["optim"])
            set_lr_scale(optimizer, scale)
            if growth_stage is not None and device.type == "cuda":
                torch.cuda.synchronize()
            optimizer_tick = time.perf_counter()
            optimizer.step()
            if growth_stage is not None and device.type == "cuda":
                torch.cuda.synchronize()
            optimizer_ms = (time.perf_counter() - optimizer_tick) * 1000
            if exposure is not None:   # the step ran: its positions are spent (padding counted in `processed`, scored targets in `supervised`)
                _real = int((x != artifacts.pad_id).sum())   # the unit is NON-padding processed tokens (TEN_T_LEDGER.md); padding is counted apart
                exposure.record(processed=_real, padding=int(x.numel()) - _real, supervised=int(count))
            if not bool(torch.isfinite(torch.stack(torch._foreach_norm([q.detach() for q in model.parameters()]))).all()):
                raise NonfiniteTrainingError(nonfinite_error_message("Nonfinite parameter after optimizer step", model))
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - tick) * 1000
            trace.append(total)
            ntp_trace.append(ntp_value)
            completed = step
            if step in snapshot_steps:
                snap_dir = args.out / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           snap_dir / f"step-{step:05d}.pt")
            tokens += count
            if watchdog is not None:
                watchdog.arm(completed)
            heartbeat()
            row = {
                "step": step,
                "train/ce_loss": ntp_value,
                "loss_total": total,
                "loss_ntp": ntp_value,
                "loss_mtp": mtp_value if cfg["model"]["mtp"] else 0.0,
                "mtp_weight": cfg["model"]["mtp_weight"],
                "loss": ntp_value,
                "lr": cfg["optim"]["lr"] * scale,
                "gradient_norm": float(norm),
                "gradient_clipping_applied": float(norm) > cfg["run"]["grad_clip"],
                "train/scored_tokens": count,
                "train/input_positions": x.numel(),
                "train/utf8_bytes": int(lengths.sum()),
                "perf/step_ms": ms,
                "tokens_per_second": x.numel() / (ms / 1000),
                "gpu_alloc_gb": (
                    torch.cuda.memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                ),
                # Peak since the run started (Lab 5: "measure the rate and peak memory per GPU"); gpu_alloc_gb above
                # is only the memory in use when this row is written, between steps.
                "gpu_peak_gb": (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                ),
            }
            if growth_stage is not None:
                row.update({
                    "perf/optimizer_ms": optimizer_ms,
                    "perf/optimizer_fraction": optimizer_ms / ms if ms else 0.0,
                    "perf/batch_fetch_ms": batch_fetch_ms,
                    "perf/useful_tokens_per_second": count / (ms / 1000),
                    "train/stage_scored_tokens": tokens,
                    "train/cumulative_scored_tokens": growth_lineage.get("source_cumulative_tokens", 0) + tokens,
                    "perf/peak_gpu_alloc_gb": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0,
                })
            if hasattr(train, "eos_id"):
                eos_targets = int((y == train.eos_id).sum())
                row.update({"train/eos_targets": eos_targets,
                            "train/content_tokens": count - eos_targets})
            if growth_stage is not None:
                row["route_sampling_active"] = model.route_sampling_active(step, cfg["model"]["moe"].get("route_sample_steps") or 0)
            attn_scores = model.attention_max_scores()
            if attn_scores is not None:
                # T4 QK-norm screen (#893): largest attention score per layer this step, in both arms.
                row["train/attn_max_score"] = attn_scores
            if z_weight is not None:
                # T4 test 1 (#893): mean z over scored tokens, logged in both arms; the z-loss term itself.
                row["train/z_mean"] = z_value
                row["train/z_loss"] = z_loss_value
            if sample_expert_load:
                row["expert_load"] = model.finish_expert_load()
                families=[]
                for layer, block in enumerate(model.blocks):
                    stats=getattr(block.moe, "_growth_family_stats", None)
                    if stats is not None:
                        counts, siblings, n=stats
                        families.append(dict(layer=layer,counts=counts.tolist(),covered_families=int((counts>0).sum()),sibling_tokens=int(siblings),tokens=int(n)))
                        block.moe._growth_family_stats=None
                if families:
                    row["growth/family_participation"]=families
            if sample_drift:
                row["train/router_drift"] = model.finish_router_drift(drift_before)
            if (
                step % cfg["run"]["eval_every_steps"] == 0
                or step == cfg["run"]["steps"]
            ):
                row.update(
                    evaluate(
                        model, val, 1, device, amp, max_batch_tokens=args.eval_batch_tokens
                    )
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()  # execution-only (TSAI): free the eval cache so training does not thrash
            if cfg["optim"]["name"] == "muon":
                row["muon_lr"] = cfg["optim"]["muon_lr"] * scale
            row["attempt_id"] = attempt["id"]
            rows.append(row)
            log(row)
            if stop_signal is not None:
                break
            if checkpoint_deadline is not None and step < steps and checkpoint_clock() >= checkpoint_deadline:
                save_committed("interval")
                checkpoint_deadline = checkpoint_clock() + args.checkpoint_interval_s
        if watchdog is not None:
            watchdog.disarm()
        if study is not None and not args.prepare_only:
            if sampler_hash(stream.state_dict()) != sampler_hash(expected_sampler(study,args.growth_key,completed)):
                p.error("Completed sampler cursor differs from the frozen study")
            if completed == cfg['run']['steps'] and tokens != study_stage['budget']['loss_targets']:
                p.error("Completed token exposure differs from the frozen study budget")
        if puzzle_descriptor is not None and completed == cfg['run']['steps']:
            from week2.growth_optimizer import tree_sha256
            from week2.growth_study import sampler_hash
            if (tokens != puzzle_descriptor['budget']['loss_targets']
                    or (tree_sha256(stream.state_dict()) if puzzle_descriptor['budget'].get('sampler_kind') == 'g6-mixture' else sampler_hash(stream.state_dict())) != puzzle_descriptor['budget']['final_sampler_sha256']):
                raise ValueError("Puzzle final token exposure or sampler differs from frozen budget")
        # Training is over: the final save and wait() below are not a hang (the supervisor stops watching)
        heartbeat(final=True)
        # Interrupted segments must not introduce extra validation events into resume history.
        writer.flush()
        if external is not None:
            external.flush()
        if checkpointer is not None:
            if completed and completed not in (last_requested_step, restored_step):
                requested = save_committed("signal" if stop_signal else "final")
            else:
                requested = True
            committed = checkpointer.wait()
            if committed:
                reconcile_exposure()
            elif exposure is not None:
                exposure.abandon()       # the final commit failed: nothing since the last confirmed model joins the accepted lineage
            if checkpointer.any_fenced():
                checkpoint_exit(EXIT_FATAL, "FencedError", "A newer attempt owns the checkpoint run")
            if stop_signal is not None:
                cause = "saved_and_stopped" if requested and committed else "crash"
                checkpoint_exit(EXIT_RETRY, cause, f"Stopped on {stop_signal} after step {completed}")
            if not requested or not committed or (
                completed == 0 and last_requested_step != 0 and restored_step != 0
            ):
                checkpoint_exit(EXIT_RETRY, "crash", "Final Team 7 checkpoint did not commit")
            if last_requested_step == completed:
                if checkpointer.last_commit_step != completed:
                    checkpoint_exit(EXIT_RETRY, "crash", "Final Team 7 checkpoint did not commit")
                committed_path = checkpointer.step_rel(checkpointer.branch, completed)
        wall = resumed_seconds + time.perf_counter() - started
        if not args.no_checkpoint:
            write_native_checkpoint(
                {
                    **({"route_window": list(route_window)} if growth_stage is not None else {}),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "stream": stream.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "step": completed,
                    "identity_sha256": identity_hash,
                    "run_id": run_id,
                    "rollback_events": rollback_events,
                    "attempt": dict(attempt),
                    "trace": trace,
                    "ntp_trace": ntp_trace,
                    "rows": rows,
                    "wall_seconds": wall,
                    **({"exposure": exposure.state()} if exposure is not None else {}),   # V8-PK-003: the native export names its exposure parent and authority identity
                    **({"growth_native": {
                        "schema_version": 1, "identity": identity,
                        "optimizer_layout": growth_optimizer_layout, "lineage": growth_lineage,
                    }} if growth_stage is not None else {}),
                },
                args.out / "checkpoint.pt",
            )
        (args.out / "losses.txt").write_text(
            "\n".join(v.hex() for v in ntp_trace) + "\n", encoding="utf8"
        )
        (args.out / "total_losses.txt").write_text(
            "\n".join(v.hex() for v in trace) + "\n", encoding="utf8"
        )
        full = completed == cfg["run"]["steps"] and not timed_out
        (args.out / "summary.json").write_text(
            json.dumps(
                {
                    "status": (
                        "SMOKE"
                        if args.smoke
                        else ("COMPLETED" if full else "INCOMPLETE_NOT_A_RESULT")
                    ),
                    "run_id": run_id,
                    "steps": completed,
                    "wall_seconds": wall,
                    "timed_out": timed_out,
                    **({"team7_checkpoint_path": committed_path} if committed_path else {}),
                    "first_ce": ntp_trace[0] if ntp_trace else None,
                    "last_ce": ntp_trace[-1] if ntp_trace else None,
                    "final_model_sha256": model_hash(model),
                    "rollback_events": rollback_events,
                    "eligible_for_quality_comparison": full and not args.smoke and not rollback_events,
                },
                indent=2,
            ),
            encoding="utf8",
        )
    except checkpoint_errors as error:
        if exposure is not None:
            try:
                reconcile_exposure()       # a commit that did complete counts; one that did not stays out (V8-PK-003)
            except Exception:  # noqa: BLE001
                pass
            exposure.fail_quietly(error)   # V7-PK-004: an open hold is charged, the lineage returns to the last checkpoint
        if checkpointer is None:
            raise
        checkpoint_exit(EXIT_FATAL, type(error).__name__, str(error))
    except BaseException as error:
        if exposure is not None:
            try:
                reconcile_exposure()
            except Exception:  # noqa: BLE001
                pass
            exposure.fail_quietly(error)
        raise
    finally:
        if watchdog is not None:
            watchdog.close()
        for signum, handler in signal_handlers.items():
            signal.signal(signum, handler)
        try:
            writer.close()
        finally:
            if external is not None:
                external.close()


if __name__ == "__main__":
    main()
