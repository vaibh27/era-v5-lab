"""Validated new-stage initialization for the existing native G5 trainer.

Ordinary --resume remains the trainer's existing path. Transitions consume a
hash-bound parent and a fresh native step-zero template; identities are not bypassed.
"""

import copy
import hashlib
import json
from pathlib import Path
import re

import torch

from .growth_optimizer import (audit_optimizer, checked_native_optimizer, migrate_optimizer_state,
                               optimizer_members, tree_sha256, validate_parameter_state)
from .growth_reference import _schema, tensor_sha256
from .model import LanguageModel
from .team7_checkpoints import write_native_checkpoint


KINDS = {"dense", "continue", "upcycle", "depth", "experts", "shared"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_stage(path):
    stage = json.loads(Path(path).read_text(encoding="utf-8"))
    if (stage.get("schema_version") != 1 or stage.get("kind") not in KINDS
            or not isinstance(stage.get("stage_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", stage["stage_id"])):
        raise ValueError("Invalid native growth-stage declaration")
    if set(stage) - {"schema_version", "kind", "stage_id", "parent", "conversion"}:
        raise ValueError("Unknown native growth-stage fields")
    if stage["kind"] == "dense":
        if stage.get("parent") or stage.get("conversion"):
            raise ValueError("Fresh dense stage cannot declare a parent conversion")
    else:
        parent = stage.get("parent", {})
        if set(parent) != {"checkpoint_sha256", "manifest_sha256"} or any(
                not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in parent.values()):
            raise ValueError("Growth stage must pin parent checkpoint and manifest SHA256")
    allowed = {"dense": set(), "continue": set(), "upcycle": {"seed", "perturbation_rms", "router_std"},
               "depth": {"layer_map"}, "experts": {"seed", "perturbation_rms"}, "shared": {"channel_map"}}[stage["kind"]]
    conversion = stage.get("conversion", {})
    if not isinstance(conversion, dict) or set(conversion) - allowed:
        raise ValueError("Unknown conversion settings for stage kind")
    if stage["kind"] in {"upcycle", "experts"} and "seed" not in conversion:
        raise ValueError("Conversion seed must be explicit")
    if stage["kind"] == "depth" and "layer_map" not in conversion:
        raise ValueError("Depth map must be explicit")
    return stage


def _pair(directory):
    directory = Path(directory)
    # Native G5 checkpoints include NumPy/Python RNG state. Only accept the
    # explicitly selected local native files, pinned by the stage declaration.
    checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    native = checkpoint.get("growth_native")
    if not isinstance(native, dict) or native.get("schema_version") != 1:
        raise ValueError("Parent/template must be emitted by the native growth-enabled trainer")
    identity = native["identity"]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (digest != checkpoint["identity_sha256"] or digest != manifest["identity_sha256"]
            or checkpoint["run_id"] != manifest["run_id"]):
        raise ValueError("Native checkpoint, identity and companion manifest disagree")
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("Companion manifest does not match the native identity")
    return checkpoint, manifest, identity


def _restore_model(checkpoint, identity, artifacts):
    model = LanguageModel(identity["config"]["model"], artifacts.bytes, artifacts.lengths)
    _schema(checkpoint["model"], model.state_dict(), "native stage source")
    for key, value in model.named_buffers():
        if not key.startswith("blocks.") and key in checkpoint["model"]:
            if not torch.equal(value.cpu(), checkpoint["model"][key].cpu()):
                raise ValueError(f"Native checkpoint static buffer differs: {key}")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer = checked_native_optimizer(model, identity["config"]["optim"])
    if audit_optimizer(model, optimizer)["layout"] != checkpoint["growth_native"]["optimizer_layout"]:
        raise ValueError("Native source optimizer layout differs")
    optimizer.load_state_dict(checkpoint["optimizer"])
    audit_optimizer(model, optimizer)
    return model, optimizer


def convert_native_stage(parent_directory, template_directory, output_directory, artifacts, require_exposure_parent=False):
    parent_directory, template_directory, output_directory = map(Path, (parent_directory, template_directory, output_directory))
    target, target_manifest, target_id = _pair(template_directory)
    stage = target_id["growth_stage"]
    if stage["kind"] == "dense" or target["step"] != 0 or target["rows"] or target["trace"] or target["ntp_trace"]:
        raise ValueError("Conversion requires a fresh non-dense native step-zero template")
    for name, filename in (("checkpoint_sha256", "checkpoint.pt"), ("manifest_sha256", "manifest.json")):
        if file_sha256(parent_directory / filename) != stage["parent"][name]:
            raise ValueError(f"Pinned parent {name} changed")
    source, source_manifest, source_id = _pair(parent_directory)
    if source["step"] < 1:
        raise ValueError("Growth source must have completed native updates")
    shared = ("artifacts", "train_sha256", "heldout_sha256", "heldout_sources_sha256",
              "heldout_checksum_sha256", "sources", "device", "torch", "smoke", "bpb_policy", "growth_study_sha256")
    if any(source_id.get(key) != target_id.get(key) for key in shared):
        raise ValueError("Source/template data, artifacts, code or environment differ")
    if target_id.get('growth_study_sha256') and source_id.get('growth_study_key') != target_id.get('growth_study_parent'):
        raise ValueError('Converted parent differs from the frozen study graph')
    if source_id["config"]["run"]["seed"] != target_id["config"]["run"]["seed"]:
        raise ValueError("Growth must retain the paired lineage seed")
    if artifacts.identity() != target_id["artifacts"]:
        raise ValueError("Conversion artifacts differ from native training inputs")
    source_model, source_optimizer = _restore_model(source, source_id, artifacts)
    target_model, target_optimizer = _restore_model(target, target_id, artifacts)
    kwargs = stage.get("conversion", {})
    if stage["kind"] == "continue":
        if source_model.spec != target_model.spec:
            raise ValueError("Continuation control must retain the entire model specification")
        target_model.load_state_dict(source_model.state_dict(), strict=True)
        src, _ = optimizer_members(source_model, source_optimizer)
        dst, _ = optimizer_members(target_model, target_optimizer)
        entries = []
        for key, (kind, inner, parameter) in dst.items():
            source_kind, source_inner, source_parameter = src[key]
            if kind != source_kind:
                raise ValueError("Continuation optimizer membership changed")
            state = copy.deepcopy(source_inner.state.get(source_parameter, {}))
            validate_parameter_state(kind, parameter, state)
            if state:
                inner.state[parameter] = state
            entries.append(dict(target_key=key, source_key=key, action="copy"))
        conversion = dict(kind="same_model_continuation", entries=entries)
        migration = dict(copied_parameters=len(entries), reset_parameters=0)
    else:
        if stage["kind"] == "shared":
            from .growth_shared import build_shared_growth as builder, load_shared_growth as loader
        elif stage["kind"] == "upcycle":
            from .growth_sparse import build_sparse_upcycle as builder, load_sparse_upcycle as loader
        elif stage["kind"] == "depth":
            from .growth_depth import build_depth_growth as builder, load_depth_growth as loader
        else:
            from .growth_experts import build_expert_growth as builder, load_expert_growth as loader
        state, conversion = builder(source_model, target_model, **kwargs)
        loader(source_model, target_model, state, conversion, **kwargs)
        migration = migrate_optimizer_state(source_model, target_model, source_optimizer, target_optimizer, conversion)
    stage_tokens = sum(row.get("train/scored_tokens", 0) for row in source["rows"])
    lineage = dict(parent=stage["parent"], parent_stage=source_id["growth_stage"]["stage_id"],
                   source_cumulative_tokens=source["growth_native"].get("lineage", {}).get("source_cumulative_tokens", 0) + stage_tokens,
                   conversion_sha256=tree_sha256(conversion), optimizer_migration=migration)
    if "parent_map" in conversion:
        lineage["parent_map"] = conversion["parent_map"]
    target["model"], target["optimizer"] = target_model.state_dict(), target_optimizer.state_dict()
    for key in ("stream", "torch_rng", "cuda_rng", "python_rng", "numpy_rng"):
        target[key] = copy.deepcopy(source[key])
    if source.get("exposure"):    # V8-PK-003 (SHARED-FILE change): the converted initializer carries the source's exposure parent and authority identity
        target["exposure"] = copy.deepcopy(source["exposure"])
        lineage["exposure_parent"] = dict(ledger_id=source["exposure"]["ledger_id"], checkpoint=source["exposure"]["checkpoint"],
                                          identity=source["exposure"]["identity"], authority=source["exposure"].get("authority"))
    elif require_exposure_parent:
        raise ValueError("Conversion requires an exposure parent: the source checkpoint carries no exposure state (checkpoint['exposure'])")
    target["growth_native"]["lineage"] = lineage
    target["wall_seconds"] = 0.0
    if output_directory.exists() and any(output_directory.iterdir()):
        raise ValueError("Converted stage output must be a fresh directory")
    output_directory.mkdir(parents=True, exist_ok=True)
    write_native_checkpoint(target, output_directory / "checkpoint.pt")
    receipt = dict(stage=stage, conversion=conversion, optimizer_migration=migration, lineage=lineage)
    (output_directory / "conversion.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    target_manifest.update(growth_lineage=lineage, prepare_only=True)
    (output_directory / "manifest.json").write_text(json.dumps(target_manifest, indent=2) + "\n", encoding="utf-8")
    complete = dict(status="PREPARED_NOT_TRAINED", checkpoint_sha256=file_sha256(output_directory / "checkpoint.pt"),
                    conversion_sha256=file_sha256(output_directory / "conversion.json"), identity_sha256=target["identity_sha256"])
    (output_directory / "conversion-complete.json").write_text(json.dumps(complete, indent=2) + "\n", encoding="utf-8")
    return complete
