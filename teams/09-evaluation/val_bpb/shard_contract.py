"""One shard contract for the evaluation readers (V6-PA-002).

val_bpb.py and harness_lab/verify_bpb_scorer.py both read Team 1's shards. Both used to take every *.json under a folder that looked
like a manifest. A folder that holds a retried attempt, a stale copy or a stray manifest then scored the wrong shards, and nothing
bound the shards to the tokenizer, dictionary, encoder or end-of-text id the model was trained with. This module is the one place
that decides which manifests are scored and what each must be bound to. Both readers call it before they build any window.

Three ways to name the shard set, in this order:
  committed  the folder is a synced store (it has done/): only the outputs the done markers list, through Team 1's strict resolver.
  pinned     --manifest-list FILE: a JSON list of {"path": ..., "sha256": ...}; every file must exist and match.
  flat       any other folder. Refused unless the caller passes allow_flat (test packs); the result then says "flat".
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline"
SHA_SLOTS = slice(3, 11)  # header slots 3-10: the tokenizer or dictionary sha256 (verify_shards.SHA_SLOTS)
SHARD_MAGIC, SHARD_VERSION, SHARD_HEADER = 20261025, 2, 1024


class ShardContractError(ValueError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_manifest(name: str) -> bool:
    return name.endswith(".json") and not name.startswith("._") and not name.endswith((".quality.json", ".quality_report.json"))


def _read(p: Path):
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return j if isinstance(j, dict) and "payload_uri" in j and "shard_id" in j else None


class Catalog:
    """The manifests to score: [(path, manifest dict)], how they were chosen, and one digest of the chosen set."""

    def __init__(self, items, mode: str):
        self.items, self.mode = items, mode
        self.digest = hashlib.sha256("\n".join(f"{p.name} {_sha(p)}" for p, _ in items).encode("utf-8")).hexdigest()

    def identity(self) -> dict:
        return {"selection": self.mode, "catalog_sha256": self.digest, "manifests": len(self.items)}


def discover(folder, split: str | None = "validation", manifest_list=None, allow_flat: bool = False) -> Catalog:
    folder = Path(folder)
    if manifest_list is not None:
        listed = json.loads(Path(manifest_list).read_text(encoding="utf-8"))
        items = []
        for row in listed:
            p = Path(row["path"])
            p = p if p.is_absolute() else folder / p
            if not p.is_file():
                raise ShardContractError(f"manifest list names {row['path']}, which is not a file")
            if _sha(p) != row.get("sha256"):
                raise ShardContractError(f"{p.name} differs from the sha256 the manifest list pins")
            j = _read(p)
            if j is None:
                raise ShardContractError(f"{p.name} is not a shard manifest")
            if split is None or j.get("split") == split:
                items.append((p, j))
        if not items:
            raise ShardContractError(f"the manifest list names no {split} shard")
        return Catalog(sorted(items), "pinned")
    if (folder / "done").is_dir():
        sys.path.insert(0, str(PIPELINE))
        try:
            import store_layout
            paths = store_layout.committed_manifests(folder, _is_manifest)
        except store_layout.StoreLayoutError as e:
            raise ShardContractError(f"the committed store is not consistent: {e}") from e
        finally:
            sys.path.remove(str(PIPELINE))
        items = [(p, j) for p in paths if (j := _read(p)) is not None and (split is None or j.get("split") == split)]
        if not items:
            raise ShardContractError(f"the committed store lists no {split} shard")
        return Catalog(items, "committed")
    if not allow_flat:
        raise ShardContractError(f"{folder} is a flat folder: give a synced store (with done/) or --manifest-list, "
                                 f"or --allow-flat-shards for a test pack")
    items = []
    for p in sorted(folder.rglob("*.json")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        j = _read(p)
        if j is not None and (split is None or j.get("split") == split):
            items.append((p, j))
    return Catalog(items, "flat")


def check_binding(name: str, j: dict, head, *, tokenizer_sha, eos_id=None, vocab=None, dictionary_sha=None,
                  encoder_sha=None, strict: bool = True) -> None:
    """Raise ShardContractError unless the manifest and the .bin header are bound to what the run was trained with.
    head: the first three int32 header slots and the sha slots as a numpy int32 array (the whole 256-slot header is fine).
    strict: the header stamp must be present (committed and pinned sets); a flat test pack may leave it zero."""
    import numpy as np
    if (int(head[0]), int(head[1]), int(head[2])) != (SHARD_MAGIC, SHARD_VERSION, j["token_count"]):
        raise ShardContractError(f"{name}: unexpected .bin header {[int(x) for x in head[:3]]}")
    if j.get("tokenizer_sha256") != tokenizer_sha:
        raise ShardContractError(f"{name}: tokenizer {str(j.get('tokenizer_sha256'))[:12]} is not the one loaded "
                                 f"({str(tokenizer_sha)[:12]})")
    has_dict = "dictionary_sha256" in j
    if has_dict and dictionary_sha is None:
        raise ShardContractError(f"{name}: the shard was written with a dictionary; give the run's dictionary sha256")
    if dictionary_sha is not None and j.get("dictionary_sha256") != dictionary_sha:
        raise ShardContractError(f"{name}: dictionary {str(j.get('dictionary_sha256'))[:12]} is not the run's "
                                 f"{dictionary_sha[:12]}")
    if encoder_sha is not None and j.get("encoder_sha256") != encoder_sha:
        raise ShardContractError(f"{name}: encoder {str(j.get('encoder_sha256'))[:12]} is not the run's {encoder_sha[:12]}")
    stamp = np.asarray(head[SHA_SLOTS], dtype="<i4")
    stamped = stamp.tobytes().hex() if stamp.any() else None
    want = j.get("dictionary_sha256") or j.get("tokenizer_sha256")
    if stamped is None and strict:
        raise ShardContractError(f"{name}: the .bin header carries no tokenizer or dictionary stamp")
    if stamped is not None and stamped != want:
        raise ShardContractError(f"{name}: the .bin header stamp {stamped[:12]} differs from the manifest's {str(want)[:12]}")
    eos = j.get("eos_token_id")
    if eos_id is not None and eos != eos_id:
        raise ShardContractError(f"{name}: EOS id {eos} is not the run's {eos_id}")
    if vocab is not None and not (isinstance(eos, int) and 0 <= eos < vocab):
        raise ShardContractError(f"{name}: EOS id {eos} is outside the vocabulary of {vocab:,} ids")
