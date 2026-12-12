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


WORKLOAD_VERSION = "native-workload/2"
WORKLOAD_HASHES = ("checkpoint_sha256", "dictionary_sha256", "encoder_sha256", "template_sha256", "task_split_sha256", "semantic_config_sha256")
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


NONSEMANTIC_TRAIN = ("state_dir", "out_dir", "verbose", "deadline_unix", "sampler", "save_trainable")   # where outputs go and when the launch ends; the decoder (train.sampler) is bound by decoder_from_config, not hashed
# V10-PT-003: the only locations that may be left out of the semantic config, by exact position. Each is either an output location or a path whose content
# is identified by another field the identity keeps (the checkpoint, the cohort, the table, tokenizer, template, dictionary and encoder hashes).
# A key that merely ends in "path" or "dir" is NOT left out: moving it changes the work until the schema names it here.
NONSEMANTIC_RUN = (("out_dir",), ("model", "adapter_config"), ("model", "init_state"), ("model", "init_state_sha256"), ("task", "tasks"), ("task", "train_ids"),
                   ("task", "heldout_ids"), ("train", "keep_zero", "path"))
NONSEMANTIC_ADAPTER = (("g5", "root"), ("run_folder", "path"), ("ke2", "table"), ("ke2", "duplicate_rows"), ("tokenizer", "path"), ("tokenizer", "chat_template"),
                       ("native", "dictionary_dir"), ("native", "encoder"))
STOP_KEYS = ("max_new", "temperature", "top_p", "top_k", "stop", "stop_tokens", "eos")
SCHEDULE_KEYS = ("steps", "ppo_epochs", "prompts_per_step", "k", "lr", "algo", "kl_coef", "clip_eps", "grad_clip", "warmup", "weight_decay", "seed")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _scrub_known(obj, known, here=()):
    """The same config without the fields the schema names in `known` (exact key positions). Nothing is dropped by what its key looks like."""
    if isinstance(obj, dict):
        return {k: _scrub_known(v, known, here + (k,)) for k, v in obj.items() if here + (k,) not in known}
    if isinstance(obj, list):
        return [_scrub_known(v, known, here) for v in obj]
    return obj


def _scrub_adapter(obj):
    return _scrub_known(obj, NONSEMANTIC_ADAPTER)


def _load_adapter(path):
    """The adapter config as a dict: YAML (what make_adapter_config writes; JSON is YAML too), or None when there is no readable file."""
    if not path or not Path(path).is_file():
        return None
    import yaml
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return None


def decoder_from_config(cfg: dict) -> str:
    """The decoder the run's own train config selects (train.sampler, default policy)."""
    return (cfg.get("train") or {}).get("sampler", "policy")


def _checkpoint_identity(cfg: dict) -> tuple[str, dict]:
    """The admitted checkpoint's CONTENT: the init state file and the adapter's checkpoint file, each checked against the hash its config records."""
    model = cfg.get("model") or {}
    found = {}
    if model.get("init_state"):
        found["init_state"] = (Path(model["init_state"]), model.get("init_state_sha256"))
    adapter = model.get("adapter_config")
    ac = _load_adapter(adapter)
    if isinstance(ac, dict) and ac.get("checkpoint_path"):
        found["adapter_checkpoint"] = (Path(ac["checkpoint_path"]), ac.get("checkpoint_sha256"))
    elif isinstance(ac, dict) and isinstance(ac.get("run_folder"), dict) and ac["run_folder"].get("path"):   # V9-PT-002: the shape make_adapter_config really writes
        rf = ac["run_folder"]
        found["adapter_checkpoint"] = (Path(rf["path"]) / "checkpoint.pt", rf.get("checkpoint_sha256"))
    if not found:
        raise ProfileError("no checkpoint identity: the run config names neither an init_state nor an adapter checkpoint file")
    digests = {}
    for name, (path, recorded) in sorted(found.items()):
        if not path.is_file():
            raise ProfileError(f"checkpoint file for {name} is missing ({path.name}): the identity of the model that ran cannot be established")
        actual = _file_sha(path)
        if recorded is not None and recorded != actual:
            raise ProfileError(f"checkpoint {name}: the config records sha256 {recorded} but the file's content is {actual}")
        digests[name] = actual
    return _sha_bytes(_canon(digests).encode()), digests


def _cohort_identity(cfg: dict, pool) -> tuple[str, dict]:
    """The ordered train and heldout ids and the content of each task row (its whole line), so a reordered, replaced or edited task changes it."""
    task = cfg.get("task") or {}
    lines = {}
    wanted = {}
    for role in ("train", "heldout"):
        f = task.get(f"{role}_ids")
        if not f or not Path(f).is_file():
            raise ProfileError(f"the {role} id list is missing: the ordered task cohort cannot be established")
        wanted[role] = Path(f).read_text(encoding="utf-8").split()
    need = {i for ids in wanted.values() for i in ids}
    with open(pool, encoding="utf-8") as rows:
        for line in rows:
            if line.strip():
                row = json.loads(line)
                if row.get("id") in need:
                    lines[row["id"]] = _sha_bytes(line.strip().encode())
    missing = sorted(need - set(lines))
    if missing:
        raise ProfileError(f"task ids absent from the task pool, e.g. {missing[:3]}: the cohort's prompt content cannot be established")
    ordered = [[role, i, lines[i]] for role in ("train", "heldout") for i in wanted[role]]
    return _sha_bytes(_canon(ordered).encode()), {"train": len(wanted["train"]), "heldout": len(wanted["heldout"])}


def _template_identity(team_root: Path) -> str:
    h = hashlib.sha256()
    for name in ("render.py", "chat_template.jinja"):
        f = Path(team_root) / "chat-format" / name
        if f.is_file():
            h.update(f.read_bytes())
    return h.hexdigest()


def _selected_model(cfg: dict) -> dict:
    """The model the run's own adapter configuration selects, read from the run folder it names: the dimensions and the vocabularies that were trained,
    not a lab default. A missing adapter configuration, manifest or dimension refuses (V10-PT-003)."""
    adapter = (cfg.get("model") or {}).get("adapter_config")
    ac = _load_adapter(adapter)
    if not isinstance(ac, dict) or not isinstance(ac.get("run_folder"), dict) or not ac["run_folder"].get("path"):
        raise ProfileError("the run's adapter configuration is missing or names no run_folder: the selected model's dimensions cannot be established")
    rf = ac["run_folder"]
    manifest = Path(rf["path"]) / "manifest.json"
    if not manifest.is_file():
        raise ProfileError(f"the selected run folder has no manifest.json ({manifest}): the model dimensions cannot be established")
    if rf.get("manifest_sha256") is not None and rf["manifest_sha256"] != _file_sha(manifest):
        raise ProfileError("the selected run folder's manifest.json is not the one its adapter configuration recorded")
    try:
        model = json.loads(manifest.read_text(encoding="utf-8"))["config"]["model"]
    except (ValueError, KeyError, TypeError) as e:
        raise ProfileError(f"the selected run folder's manifest.json has no config.model ({type(e).__name__})") from None
    keys = ("n_layer", "n_embd", "n_head", "n_kv_head", "block_size", "ke_max_pos", "vocab_size", "moe")
    absent = [k for k in keys if k not in model]
    if absent:
        raise ProfileError(f"the selected model manifest lacks {', '.join(absent)}")
    valid = (ac.get("native") or {}).get("valid_vocab_size", (ac.get("ke2") or {}).get("vocab_size"))
    need_count("valid_vocab_size of the selected adapter configuration", valid)
    return {"model": {k: model[k] for k in keys if k != "vocab_size"}, "valid_vocab_size": valid, "head_vocab_size": model["vocab_size"],
            "context": model["block_size"]}


def _derive_core(cfg: dict, pins: dict, prompt_tokens: int, team_root: Path | None = None) -> dict:
    """The workload of ONE run from its own artifacts, without the quality thresholds (policy, added where the profile is collected): checkpoint content,
    dictionary and encoder pins, template code, the ordered task cohort with its prompt content, the verifier and stop protocol, the update schedule,
    the selected model and the full semantic config (everything except the allowlisted performance controls and the schema-known locations)."""
    team_root = Path(team_root) if team_root else Path(__file__).resolve().parents[1]
    train = dict(cfg.get("train") or {})
    task = cfg.get("task") or {}
    for k in ("dictionary_sha256", "encoder_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str((pins or {}).get(k) or "")):
            raise ProfileError(f"the run's native protocol carries no {k}: the codec identity cannot be established")
    selected = task.get("tasks")
    if not selected or not Path(selected).is_file():     # V10-PT-003: the selected pool or nothing; no fixture stands in for a missing one
        raise ProfileError(f"the selected task file is missing ({selected}): the cohort of the run cannot be established, and no other pool is substituted")
    ckpt, ckpt_parts = _checkpoint_identity(cfg)
    cohort, cohort_sizes = _cohort_identity(cfg, selected)
    chosen = _selected_model(cfg)
    sem = _scrub_known({k: v for k, v in cfg.items()}, NONSEMANTIC_RUN)
    sem["train"] = {k: v for k, v in sem.get("train", {}).items() if k not in ALLOWED_CONTROLS and k not in NONSEMANTIC_TRAIN}
    sem["model"] = {k: v for k, v in sem.get("model", {}).items() if k not in ("init_state_sha256", "init_state", "adapter_config")}
    sem["model"]["checkpoint_sha256"] = ckpt
    sem["model"]["selected"] = chosen
    ac = _load_adapter(cfg["model"]["adapter_config"])
    sem["model"]["adapter"] = _scrub_adapter(ac)
    sem["task"] = {k: v for k, v in sem.get("task", {}).items() if k not in ("tasks", "train_ids", "heldout_ids")}
    sem["task"]["cohort_sha256"] = cohort
    kind_record = {k: v for k, v in task.items() if k not in ("tasks", "train_ids", "heldout_ids")}
    core = {"version": WORKLOAD_VERSION, "checkpoint_sha256": ckpt, "dictionary_sha256": pins["dictionary_sha256"], "encoder_sha256": pins["encoder_sha256"],
            "template_sha256": _template_identity(team_root), "task_split_sha256": cohort,
            "verifier_version": f"{task.get('kind', 'unknown')}:{_sha_bytes(_canon(kind_record).encode())[:16]}",
            "stop_protocol": _canon({k: train[k] for k in STOP_KEYS if k in train}),
            "prompt_tokens": int(prompt_tokens), "action_tokens": int(train["max_new"]),
            "update_schedule": {k: train[k] for k in SCHEDULE_KEYS if k in train},
            "semantic_config_sha256": _sha_bytes(_canon(sem).encode())}
    labels = {"optimizer": f"{train.get('optimizer', 'adamw')} lr={train.get('lr')} algo={train.get('algo')} ppo_epochs={train.get('ppo_epochs', 1)}",
              "storage_dtype": str((cfg.get("model") or {}).get("dtype") or train.get("storage_dtype") or "unrecorded"),
              "verifier": f"{task.get('kind', 'unknown')} verifier ({core['verifier_version']})"}
    return {"core": core, "labels": labels, "chosen": chosen, "artifacts": {"checkpoint": ckpt_parts, "cohort": cohort_sizes}}


SEAL_SCHEMA = "native-run-identity/2"


def seal_run_identity(out, cfg: dict, pins: dict, prompt_lengths: dict, team_root: Path | None = None) -> dict:
    """V10-PT-003: write out/run_identity.json BEFORE the run is dispatched, from the same configuration and artifacts the learner will read. Sealed once:
    a second call for the same folder (a resumed job) keeps the first record when the work it describes is the same, and refuses when it is not. It refuses
    to create an identity for a folder that already holds measurements, since those would then be labelled by files that may have changed since.
    Returns {receipt_sha256, workload_core_sha256}."""
    out = Path(out)
    f = out / "run_identity.json"
    got = _derive_core(cfg, pins, max(prompt_lengths.values()), team_root)
    digest = workload_digest(got["core"])
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        if old.get("workload_core_sha256") != digest:
            raise ProfileError(f"run_identity.json of {out.name} exists with another identity: a run's identity is immutable, so this folder's "
                               "artifacts changed after it was recorded")
        return {"receipt_sha256": _sha_bytes(f.read_bytes()), "workload_core_sha256": digest}
    if (out / "rl" / "metrics.jsonl").exists():
        raise ProfileError(f"{out.name} already holds step metrics but no sealed run identity: an identity cannot be created after the measurements")
    lens = list(prompt_lengths.values())
    doc = {"schema": SEAL_SCHEMA, "sealed_before_dispatch": True, "workload_core": got["core"], "workload_core_sha256": digest, "labels": got["labels"],
           "artifacts": got["artifacts"], "decoder": decoder_from_config(cfg), "pins": {k: pins[k] for k in ("dictionary_sha256", "encoder_sha256")},
           "selected_model": got["chosen"], "prompt_tokens_min_max_mean": [min(lens), max(lens), round(sum(lens) / len(lens), 1)]}
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    tmp = f.with_name(f".{f.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(f)
    return {"receipt_sha256": _sha_bytes(text.encode()), "workload_core_sha256": digest}


def verify_run_identity(out, cfg: dict, thresholds, declaration: dict | None = None, team_root: Path | None = None) -> dict:
    """The collector's side: it VERIFIES the sealed identity and creates none. It refuses a folder with no sealed record, a record whose own digest does not
    hold, artifacts that changed since the seal, adapter pins that differ from the sealed ones, and a completion record (summary.json) that does not name
    the sealed receipt. The quality thresholds are policy and join the workload here. An operator declaration is only checked against the result."""
    out = Path(out)
    f = out / "run_identity.json"
    if not f.is_file():
        raise ProfileError(f"{out.name} has no sealed run identity: the job seals it before dispatch, and the collector does not create one afterwards")
    raw = f.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != SEAL_SCHEMA or doc.get("sealed_before_dispatch") is not True or not isinstance(doc.get("workload_core"), dict):
        raise ProfileError(f"run_identity.json of {out.name} is not a {SEAL_SCHEMA} record sealed before dispatch")
    core = doc["workload_core"]
    if workload_digest(core) != doc.get("workload_core_sha256"):
        raise ProfileError("run_identity.json does not match its own digest")
    receipt = _sha_bytes(raw)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").is_file() else {}
    if summary.get("run_identity_sha256") != receipt:
        raise ProfileError("the completion record (summary.json) does not name this run's sealed identity: the measurements are not shown to belong to it")
    pins = doc.get("pins") or {}
    ac = _load_adapter((cfg.get("model") or {}).get("adapter_config")) or {}
    native = ac.get("native") or {}
    for k in ("dictionary_sha256", "encoder_sha256"):
        if native.get(k) != pins.get(k):
            raise ProfileError(f"the adapter configuration's native {k} is not the one sealed for this run")
    again = _derive_core(cfg, pins, core["prompt_tokens"], team_root)
    if workload_digest(again["core"]) != doc["workload_core_sha256"]:
        raise ProfileError("the run's artifacts changed after its identity was sealed (" + ", ".join(_differs(core, again["core"])) + ")")
    train = cfg.get("train") or {}
    thresholds = thresholds if thresholds is not None else train.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ProfileError("thresholds are required: the quality and retention thresholds a speed comparison is held to are policy, not derivable from the run")
    workload = {**core, "thresholds": thresholds}
    source = "sealed before dispatch, verified"
    if declaration:
        wrong = sorted(k for k, v in declaration.items() if k != "thresholds" and k in workload and workload[k] != v)
        if wrong:
            raise ProfileError("the operator's declaration disagrees with the run's own artifacts in " + ", ".join(
                f"{k} (declared {declaration[k]!r}, sealed {workload[k]!r})" for k in wrong))
        if any(k != "thresholds" for k in declaration):
            source = "sealed before dispatch, verified, declaration checked"
    return {"workload": workload, "labels": doc["labels"], "workload_source": source, "decoder": doc["decoder"], "artifacts": doc["artifacts"],
            "selected_model": doc["selected_model"], "prompt_tokens_min_max_mean": doc["prompt_tokens_min_max_mean"],
            "run_identity": {"receipt_sha256": receipt, "workload_sha256": workload_digest(workload)}}


def completion_binding(out) -> dict:
    """What the job's completion record (summary.json) carries so the collector can tell the measurements belong to the sealed identity."""
    f = Path(out) / "run_identity.json"
    return {"run_identity_sha256": _sha_bytes(f.read_bytes())} if f.is_file() else {}


def controls_from_train(train: dict) -> dict:
    """The performance controls a run's train config sets, limited to the allowlist (anything else it sets changes the work and is not a control)."""
    return {k: train[k] for k in ALLOWED_CONTROLS if k in train}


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
    if raw.get("run_identity") is not None:
        ri = raw["run_identity"]
        if raw.get("workload") is None or not isinstance(ri, dict) or ri.get("workload_sha256") != extra["workload_sha256"] \
                or not re.fullmatch(r"[0-9a-f]{64}", str(ri.get("receipt_sha256") or "")):
            raise ProfileError("run_identity must carry the receipt's sha256 and the digest of this profile's own workload: the workload was not derived "
                               "from the run that produced these measurements")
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


_COMPARE_KEYS = ("valid_vocab_size", "head_vocab_size", "model", "compute_dtype", "storage_dtype", "context", "device")      # an exploratory comparison needs at least these
_MATCHED_KEYS = ("groups", "k", "verifier", "optimizer", "prompt_tokens", "action_tokens")      # a matched one also needs the work labels derived from the run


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
    elif (a.get("run_identity") is None or b.get("run_identity") is None) and not exploratory:
        raise ProfileError("a matched comparison needs the run identity receipt on both profiles (run identity): a workload attached by hand is not "
                           "shown to be the one the run executed")
    elif a.get("workload_sha256") != b.get("workload_sha256"):
        differs_in = _differs(wa, wb)
        if not exploratory:
            raise ProfileError(f"the profiles differ in workload ({', '.join(differs_in)}): a matched comparison needs one workload contract")
        notes.append(f"exploratory: unmatched work, the workload differs in {', '.join(differs_in)}")
    if not notes and (a.get("run_identity") is None or b.get("run_identity") is None):
        notes.append("exploratory: no run identity receipt on one or both profiles, the work is unmatched")
    for k in _COMPARE_KEYS + (() if exploratory else _MATCHED_KEYS):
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
