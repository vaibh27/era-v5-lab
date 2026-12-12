"""The exposure reference of a final model file (V10-PT-002).

A final SFT model is not enough to trace its lineage: the next stage also needs the immutable ledger checkpoint the model was trained up to. That
reference travels in a small versioned sidecar next to the artifact and is bound to the exact digest of the artifact's bytes. The sidecar says what the
digest names (a plain safetensors file, a Team 7 final export or a kept run folder), the saved snapshot reference (the guard's state at the final save:
checkpoint, ledger id, identity), the training method and any merge or bake step, and the native identities the run used.

This module only reads and writes the sidecar and checks it. It never reads the live ledger frontier.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

FORMAT = "g10-final-exposure"
VERSION = 1
KINDS = ("plain_safetensors", "team7_final_export", "kept_run_folder")
SUFFIX = ".exposure.json"


class ExposureArtifactError(ValueError):
    pass


def sidecar_path(artifact: Path) -> Path:
    """Beside a file, `<name>.exposure.json`; inside a run folder, `exposure_ref.json`."""
    artifact = Path(artifact)
    return artifact / "exposure_ref.json" if artifact.is_dir() else artifact.with_name(artifact.name + SUFFIX)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(artifact: Path, kind: str, digest: str, snapshot: dict, *, transform: dict, native: dict | None = None, steps: int | None = None) -> Path:
    """Write the sidecar atomically. `snapshot` is the guard's state at the final save (a copy is stored); `digest` is the artifact's own digest."""
    if kind not in KINDS:
        raise ExposureArtifactError(f"unknown artifact kind {kind!r}")
    if not all(snapshot.get(k) for k in ("checkpoint", "ledger_id", "identity")):
        raise ExposureArtifactError("the snapshot reference needs checkpoint, ledger_id and identity")
    body = {"format": FORMAT, "version": VERSION, "kind": kind, "artifact_sha256": digest,
            "snapshot": {k: snapshot[k] for k in ("checkpoint", "ledger_id", "identity") if k in snapshot},
            "transform": transform, "native": native, "steps": steps}
    if snapshot.get("foreign_parent"):
        body["snapshot"]["foreign_parent"] = dict(snapshot["foreign_parent"])
    path = sidecar_path(artifact)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(body, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read(artifact: Path, digest: str) -> dict:
    """The sidecar of `artifact`, accepted only for this exact digest. Missing, malformed, another version or another digest is refused."""
    path = sidecar_path(artifact)
    if not path.is_file():
        raise ExposureArtifactError(f"{artifact} has no exposure reference ({path.name} is missing)")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ExposureArtifactError(f"{path} is not valid JSON: {exc}") from exc
    if body.get("format") != FORMAT or body.get("version") != VERSION:
        raise ExposureArtifactError(f"{path} is not a version {VERSION} {FORMAT} sidecar")
    if body.get("artifact_sha256") != digest:
        raise ExposureArtifactError(f"{path} is bound to {body.get('artifact_sha256')}, not to this artifact ({digest})")
    snap = body.get("snapshot") or {}
    if not all(snap.get(k) for k in ("checkpoint", "ledger_id", "identity")):
        raise ExposureArtifactError(f"{path} has no complete snapshot reference")
    return body
