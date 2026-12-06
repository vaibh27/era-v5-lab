"""Shared pieces of the D6 proxy-run code: the frozen tokenizer, shard discovery, hashes, the git commit.

Everything here is standard library + numpy (+ pyarrow only where a docs.parquet is read), so the sampler and the
analysis import without torch.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]  # <repo>/teams/01-data-a/mix/proxy -> <repo>
TEAMS = REPO / "teams"

P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
# The frozen p1536 tokenizer.json: set PROXY_TOKENIZER (Modal containers do), or pass --tokenizer. No machine-specific default.
_tok_env = os.environ.get("PROXY_TOKENIZER")
DEFAULT_TOKENIZER = Path(_tok_env).expanduser() if _tok_env else None
EOS_TOKEN, BOS_TOKEN = "<|endoftext|>", "<|begin_of_text|>"
LANES = ("code", "code-adjacent", "english", "indic", "math", "science")
HEADER_BYTES, MAGIC, VERSION = 1024, 20261025, 2


def doc_weights_arm(mix_name, path, sha256) -> str:
    """Arm of a run with a per-document weight file: `<mix>+<file stem>-<first 8 hex of the file's sha256>`. The hash is in the name, so a
    changed file under the same name is a different arm (never pooled with, or mistaken for finished as, the old one). modal_app.py builds
    the same label (tests/test_modal_app.py checks they agree)."""
    return f"{mix_name}+{Path(path).stem}-{sha256[:8]}"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


OTHER_TEAM_CODE = ("05-architecture/harness/week2/__init__.py", "05-architecture/harness/week2/optim.py")  # the optimizer train_proxy imports
OTHER_TEAM_CODE_GLOBS = ("06-performance/dataio/*.py",)  # the shard reader and tokenizer helpers (Team 6)


def other_team_code_files():
    """Files of other teams the proxy code imports (week2.optim and its package, every dataio/*.py), as paths under TEAMS."""
    files = [TEAMS / rel for rel in OTHER_TEAM_CODE]
    for g in OTHER_TEAM_CODE_GLOBS:
        files += sorted(TEAMS.glob(g))
    return files


def code_provenance(weights_path=None) -> dict:
    """sha256 of every proxy/*.py (the code is uncommitted), of the other-team files it imports (keyed 'teams/<path>'; 'missing' if
    a file is not there) and of the weights yaml used, keyed by file name. Goes into every run manifest, so a result can be tied to the
    exact code that produced it. Works the same locally and in the Modal container (repo at /root/repo)."""
    code = {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    for f in other_team_code_files():
        code[f"teams/{f.relative_to(TEAMS).as_posix()}"] = sha256_file(f) if f.is_file() else "missing"
    out = {"code_files_sha256": code}
    if weights_path:
        out["weights_file_sha256"] = {Path(weights_path).name: sha256_file(weights_path)}
    return out


def git_info(repo=None) -> dict:
    """Commit and dirtiness of the checkout the code runs from; never raises (Modal images have no .git)."""
    repo = str(repo or REPO)
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=20, check=True).stdout.strip())
        # `dirty` ignores untracked files; the mix code can be wholly untracked, so also ask about its own folders (untracked included)
        mix_dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", str(HERE), str(HERE.parent / "weights")],
                                        capture_output=True, text=True, timeout=20, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty, "mix_code_uncommitted": mix_dirty}
    except Exception:  # noqa: BLE001 - provenance is best effort, the run must not die on it
        return {"commit": os.environ.get("PROXY_GIT_COMMIT", "unknown"), "dirty": None}


@dataclass(frozen=True)
class TokenizerInfo:
    path: Path
    sha256: str
    vocab_size: int
    bos_id: int
    eos_id: int


def load_tokenizer_info(path=None, *, expect_sha=P1536_SHA256) -> TokenizerInfo:
    """Read vocab size, BOS and EOS ids from tokenizer.json, after checking its sha256 against the frozen p1536."""
    if not (path or DEFAULT_TOKENIZER):
        raise ValueError("no tokenizer.json: pass --tokenizer <path> or set PROXY_TOKENIZER (the frozen p1536, sha256 e6b93a93...)")
    path = Path(path or DEFAULT_TOKENIZER).expanduser()
    sha = sha256_file(path)
    if expect_sha and sha != expect_sha:
        raise ValueError(f"{path}: sha256 {sha} is not the frozen p1536 tokenizer ({expect_sha})")
    spec = json.loads(path.read_text(encoding="utf8"))
    ids = list(spec["model"]["vocab"].values()) + [t["id"] for t in spec.get("added_tokens", [])]
    added = {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
    if BOS_TOKEN not in added or EOS_TOKEN not in added:
        raise ValueError(f"{path}: {BOS_TOKEN} / {EOS_TOKEN} not among the added tokens")
    return TokenizerInfo(path, sha, max(ids) + 1, added[BOS_TOKEN], added[EOS_TOKEN])


# ----------------------------------------------------------------------------------------------- shards (shard-v1)
def open_shard(path):
    """Read-only memmap of one shard's tokens. Uses Team 6's reader (teams/06-performance/dataio/loader.py), the one
    shard_format_v1.md names; if it cannot be imported (a Modal image without that folder) the same checks run here."""
    try:
        sys.path.insert(0, str(TEAMS / "06-performance"))
        from dataio.loader import open_shard as team6_open_shard  # noqa: PLC0415
        return team6_open_shard(Path(path))
    except ImportError:
        return _open_shard_local(Path(path))
    finally:
        if sys.path and sys.path[0] == str(TEAMS / "06-performance"):
            sys.path.pop(0)


def _open_shard_local(path: Path) -> np.memmap:
    header = np.fromfile(path, dtype="<i4", count=256)
    if len(header) != 256 or header[0] != MAGIC or header[1] != VERSION or header[2] <= 0:
        raise ValueError(f"{path}: not a Brahmic uint32 shard")
    if path.stat().st_size != HEADER_BYTES + int(header[2]) * 4:
        raise ValueError(f"{path}: truncated or oversized shard")
    return np.memmap(path, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(int(header[2]),))


@dataclass(frozen=True)
class ShardInfo:
    shard_id: str
    pack_id: str
    lane: str
    split: str
    bin_path: Path
    idx_path: Path
    docs_path: Path
    manifest_path: Path
    manifest_sha256: str
    token_count: int
    doc_count: int


def pack_table_lanes() -> dict:
    p = TEAMS / "01-data-a" / "shards" / "pack_table.json"
    return {k: v["lane"] for k, v in json.loads(p.read_text(encoding="utf8"))["packs"].items()}


def discover_shards(root, split="train", *, tokenizer_sha=P1536_SHA256, pack_lanes=None) -> list:
    """Every shard-v1 manifest under `root` whose split is `split`, as ShardInfo, sorted by shard_id.

    The shard files are looked up beside the manifest (<shard_id>.bin / .idx.npy / .docs.parquet): `payload_uri` is a
    store path that is not local. The lane is the manifest's capability_lane, else pack_table.json's; if both exist
    and differ the shard is refused. The tokenizer sha256 must be p1536's.
    """
    root = Path(root)
    out = []
    for mpath in sorted(root.rglob("*.json")):
        try:
            m = json.loads(mpath.read_text(encoding="utf8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(m, dict) or m.get("schema_version") != "shard-v1" or "shard_id" not in m:
            continue
        if m.get("split") != split:
            continue
        if tokenizer_sha and m.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError(f"{mpath}: tokenizer_sha256 {m.get('tokenizer_sha256')} is not p1536")
        lane = m.get("capability_lane")
        if pack_lanes is None:
            pack_lanes = pack_table_lanes()
        table_lane = pack_lanes.get(m["pack_id"])
        if lane and table_lane and lane != table_lane:
            raise ValueError(f"{mpath}: capability_lane {lane} differs from pack_table.json ({table_lane})")
        lane = lane or table_lane
        if lane not in LANES:
            raise ValueError(f"{mpath}: pack {m['pack_id']} has no known lane (got {lane!r})")
        base = mpath.parent / m["shard_id"]
        info = ShardInfo(m["shard_id"], m["pack_id"], lane, split, base.with_suffix(".bin"),
                         mpath.parent / f"{m['shard_id']}.idx.npy", mpath.parent / f"{m['shard_id']}.docs.parquet",
                         mpath, sha256_file(mpath), int(m["token_count"]), int(m["doc_count"]))
        if not info.bin_path.exists() or not info.idx_path.exists():
            raise FileNotFoundError(f"{mpath}: {info.bin_path.name} / {info.idx_path.name} not beside the manifest")
        out.append(info)
    ids = [s.shard_id for s in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate shard ids under {root}")
    return sorted(out, key=lambda s: s.shard_id)


def shard_set_sha256(shards) -> str:
    """One hash for a set of shards: sha256 of the sorted '<shard_id> <manifest sha256>' lines."""
    lines = "".join(f"{s.shard_id} {s.manifest_sha256}\n" for s in sorted(shards, key=lambda s: s.shard_id))
    return hashlib.sha256(lines.encode()).hexdigest()
