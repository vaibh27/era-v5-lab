"""Environment identity of SWE and terminal records (acceptance check TOOL-04).

Record field `environment` = {backend_kind, source_dataset, task_id, image_digest, repo_commit, context}:
  backend_kind    recorded_transcript (a stored transcript of a past run: nothing can be re-run) or runnable_backend (a backend with a pinned image
                  and commit can run the task again). There is no default.
  source_dataset  the Hub dataset id (or folder family) the record came from.
  task_id         the source's task id: instance_id (SWE sets) or task (terminal), a closed alphabet.
  image_digest    sha256:<64 lowercase hex>. A recorded_transcript whose source has no image says "unavailable" (explicit, never empty and
                  never invented); a runnable_backend must have a digest and "unavailable" is refused.
  repo_commit     40 lowercase hex, with the same rule ("unavailable" only for a transcript).
  context         the extra identity the source has: repo (SWE), run_id, trial_name, episode (terminal).
Real schemas (parquet footers): the three Hub sets carry no image and no commit, so their records are recorded_transcript with "unavailable".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

KINDS = ("recorded_transcript", "runnable_backend")
UNAVAILABLE = "unavailable"
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
TASK_RE = re.compile(r"[A-Za-z0-9_.:@/-]{1,200}")
CONTEXT_STR_RE = re.compile(r"[^\x00-\x1f]{1,300}")
_IMAGE_DIGEST_RE = re.compile(r"@(sha256:[0-9a-f]{64})")
KEYS = ("backend_kind", "source_dataset", "task_id", "image_digest", "repo_commit", "context")
CONTEXT_KEYS = ("repo", "run_id", "trial_name", "episode")

# Per set: which column is the task id, which context columns are required, which are optional. Names are those of the real schemas.
SET_COLUMNS = {
    "sft-code-swe-rebench-openhands": {"task_id": "instance_id", "required": ("repo",), "optional": ()},
    "sft-code-swe-zero-openhands": {"task_id": "instance_id", "required": ("repo",), "optional": ()},
    "sft-code-nemotron-terminal": {"task_id": "task", "required": ("run_id", "trial_name"), "optional": ("episode",)},
}
# Optional columns a source MAY have for the image and the commit (none of the three real schemas does): first present wins.
IMAGE_COLUMNS = ("image_digest", "image_name", "docker_image", "image")
COMMIT_COLUMNS = ("base_commit", "repo_commit", "commit")


class EnvIdentityError(ValueError):
    pass


def _digest(value: object, kind: str) -> str:
    if value == UNAVAILABLE and kind == "recorded_transcript":
        return UNAVAILABLE
    if isinstance(value, str) and DIGEST_RE.fullmatch(value):
        return value
    if isinstance(value, str):
        m = _IMAGE_DIGEST_RE.search(value)
        if m and _IMAGE_DIGEST_RE.fullmatch(value[m.start():]):
            return m.group(1)
    raise EnvIdentityError("image_digest must be sha256:<64 lowercase hex>, an image reference pinned with @sha256:<64 hex>"
                           + (' or "unavailable"' if kind == "recorded_transcript" else " (a runnable backend needs a real digest)")
                           + "; a tag is not an identity")


def _commit(value: object, kind: str) -> str:
    if value == UNAVAILABLE and kind == "recorded_transcript":
        return UNAVAILABLE
    if isinstance(value, str) and COMMIT_RE.fullmatch(value):
        return value
    raise EnvIdentityError("repo_commit must be 40 lowercase hex characters"
                           + (' or "unavailable"' if kind == "recorded_transcript" else " (a runnable backend needs a real commit)"))


def make(backend_kind: str, source_dataset: str, task_id: str, image_digest: str, repo_commit: str, context: dict | None = None) -> dict:
    """backend_kind has no default."""
    if not isinstance(backend_kind, str) or backend_kind not in KINDS:
        raise EnvIdentityError(f"backend_kind must be one of {KINDS}")
    if not isinstance(source_dataset, str) or not source_dataset.strip():
        raise EnvIdentityError("source_dataset must be a non-empty string")
    if not isinstance(task_id, str) or not TASK_RE.fullmatch(task_id):
        raise EnvIdentityError("task_id must match [A-Za-z0-9_.:@/-]{1,200}")
    ctx = {}
    for k, v in (context or {}).items():
        if k not in CONTEXT_KEYS:
            raise EnvIdentityError(f"context key {k!r} is not one of {CONTEXT_KEYS}")
        if k == "episode":
            if not isinstance(v, int) or isinstance(v, bool):
                raise EnvIdentityError("context episode must be an integer")
        elif not isinstance(v, str) or not CONTEXT_STR_RE.fullmatch(v):
            raise EnvIdentityError(f"context {k} must be a non-empty string without control characters")
        ctx[k] = v
    return {"backend_kind": backend_kind, "source_dataset": source_dataset, "task_id": task_id,
            "image_digest": _digest(image_digest, backend_kind), "repo_commit": _commit(repo_commit, backend_kind), "context": ctx}


def validate(identity: object) -> dict:
    if not isinstance(identity, dict) or set(identity) != set(KEYS):
        raise EnvIdentityError(f"an environment identity is an object with exactly the keys {KEYS}")
    if not isinstance(identity["context"], dict):
        raise EnvIdentityError("context must be an object")
    return make(identity["backend_kind"], identity["source_dataset"], identity["task_id"], identity["image_digest"],
                identity["repo_commit"], identity["context"])


def from_row(row: dict, set_id: str, source_dataset: str, backend_kind: str) -> dict:
    """The identity of a source row of an environment-bound set, from the set's real columns. A missing task id or required context column
    names the column; an image or commit column that is absent gives "unavailable" for a transcript (and an error for a backend), one that
    is present but malformed is an error."""
    spec = SET_COLUMNS[set_id]
    if row.get(spec["task_id"]) is None:
        raise EnvIdentityError(f"task_id is missing (column {spec['task_id']})")
    ctx = {}
    for col in spec["required"]:
        if row.get(col) is None:
            raise EnvIdentityError(f"{col} is missing (required with the task id)")
        ctx[col] = row[col]
    for col in spec["optional"]:
        if row.get(col) is not None:
            ctx[col] = row[col]
    image = next((row[c] for c in IMAGE_COLUMNS if row.get(c) is not None), UNAVAILABLE)
    commit = next((row[c] for c in COMMIT_COLUMNS if row.get(c) is not None), UNAVAILABLE)
    return make(backend_kind, source_dataset, row[spec["task_id"]], image, commit, ctx)


def from_swe_env_dir(folder) -> dict:
    """A runnable SWE environment folder (swe-envs/<instance_id>/): env.json for the task, repo and commit, the Dockerfile's FROM line for the
    image digest. The base image must be pinned by digest; this is a runnable_backend."""
    folder = Path(folder)
    env = json.loads((folder / "env.json").read_text(encoding="utf-8"))
    digest = None
    for line in (folder / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.strip().upper().startswith("FROM "):
            m = _IMAGE_DIGEST_RE.search(line)
            digest = m.group(1) if m else None
            break
    if digest is None:
        raise EnvIdentityError("the Dockerfile's FROM line has no pinned image digest")
    return make("runnable_backend", "swe-envs", env.get("instance_id"), digest, env.get("base_commit"), {"repo": env.get("repo")})
