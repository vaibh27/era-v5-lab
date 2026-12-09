"""Write a team5_adapter run_folder config for a folder Team 5's train_week2.py wrote (day-one and rehearsal use).

    python capstone/make_adapter_config.py --g5-root <lab checkout or bundle/lab> --run-folder <dir> \
        --tokenizer tokenizer.json --byte-table raw_table_P32.npz --origin g10_rehearsal --out adapter.yaml

With a git checkout the G5 commit is pinned and verified; without one (`--no-git`) every harness file is pinned by
hash instead. Trainable set: everything except the MoE routers (frozen for RL; SFT overrides per method).
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import yaml

SPECIAL = {"pad": {"token": "<|pad|>", "id": 130726}, "end_of_turn": {"token": "<|im_end|>", "id": 130816},
           "end_of_sequence": {"token": "<|endoftext|>", "id": 130822}, "im_start": {"token": "<|im_start|>", "id": 129994},
           "stop": ["end_of_turn", "end_of_sequence"]}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_probe(path: Path) -> dict:
    """Team 5's probe for a delivered checkpoint: {"ids": [token ids], "expected_mean_nll": float, "atol": optional}.
    team5_adapter refuses an origin g5_delivery run folder without it (real mode needs probe.ids and probe.expected_mean_nll)."""
    import json  # noqa: PLC0415
    import math  # noqa: PLC0415
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    ids, nll = p.get("ids"), p.get("expected_mean_nll")
    if not (isinstance(ids, list) and len(ids) >= 2 and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)):
        raise ValueError(f"probe file {path}: 'ids' must be a list of at least 2 token ids")
    if isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(nll):
        raise ValueError(f"probe file {path}: 'expected_mean_nll' must be a finite number")
    return {"ids": ids, "expected_mean_nll": float(nll), **({"atol": float(p["atol"])} if p.get("atol") is not None else {})}


NATIVE_PATH_KEYS = ("dictionary_dir", "encoder")


def load_native(path: Path) -> dict:
    """The `native` block (PT-002) from a json/yaml file: {dictionary_dir, encoder, dictionary_sha256, encoder_sha256,
    valid_vocab_size}. A relative dictionary_dir or encoder is relative to the file itself; both are written back absolute, because
    team5_adapter resolves the block against the folder of the adapter config it is copied into (native_protocol.from_config)."""
    path = Path(path)
    block = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(block, dict):
        raise ValueError("--native-config must hold a mapping")
    for key in NATIVE_PATH_KEYS:
        if isinstance(block.get(key), str):
            block[key] = str((path.resolve().parent / block[key]).resolve())
    return block


def _ke2_block(g5_root: Path, tokenizer: Path, table: Path, duplicate_rows, pos_dim) -> dict:
    """The adapter config's ke2 block, from the verified table (G5's Artifacts checks tokenizer identity, rows and hashes)."""
    import sys  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    harness = str(g5_root / "teams" / "05-architecture" / "harness")
    if harness not in sys.path:
        sys.path.append(harness)    # after rl-loop: G5's harness has its own train.py, which must not shadow rl-loop/train.py (the job imports it by name)
    from week2.artifacts import Artifacts  # noqa: PLC0415
    if table.is_dir():
        if duplicate_rows is None or pos_dim is None:
            raise ValueError("a plain byte table folder needs duplicate_rows (its duplicate_rows.tsv) and pos_dim (the head's bytes per row)")
        rows = (table / "byte_table_lengths.u8").stat().st_size
        art = Artifacts(tokenizer, table, expected_tokenizer_sha=sha(tokenizer), expected_vocab=rows, duplicate_rows=duplicate_rows, pos_dim=pos_dim)
        return {"table": str(table.resolve()), "table_file_sha256": art.table_file_sha, "table_content_sha256": art.table_content_sha,
                "vocab_size": rows, "pos_dim": int(art.pos_dim), "duplicate_rows": str(Path(duplicate_rows).resolve())}
    if duplicate_rows is not None or pos_dim is not None:
        raise ValueError("duplicate_rows and pos_dim belong to a plain byte table folder; a .npz table records its own")
    with np.load(table, allow_pickle=False) as z:
        content, rows, width = str(z["table_sha256"]), len(z["lengths"]), int(z["pos_dim"])
    Artifacts(tokenizer, table, expected_tokenizer_sha=sha(tokenizer), expected_vocab=rows)   # the verified load, as the adapter will do it
    return {"table": str(table.resolve()), "table_file_sha256": sha(table), "table_content_sha256": content, "vocab_size": rows, "pos_dim": width}


def build_config(g5_root: Path, run_folder: Path, tokenizer: Path, table: Path, team10: Path,
                 origin: str = "g10_rehearsal", require_git: bool = True, source_commit: str | None = None,
                 probe: dict | None = None, native: dict | None = None, duplicate_rows: Path | None = None,
                 pos_dim: int | None = None) -> dict:
    """table: a .npz raw table, or a plain byte table folder (the final dictionary's form; then duplicate_rows and pos_dim are required).
    The ke2 block (vocab_size, pos_dim, hashes) is read from the table after Team 5's own Artifacts loader has verified it against the
    tokenizer, never written from a constant; native.valid_vocab_size must be that verified row count."""
    team5 = Path(g5_root) / "teams" / "05-architecture"
    files = {f"harness/week2/{p.name}": sha(p) for p in sorted((team5 / "harness" / "week2").glob("*.py"))}
    files["harness/train_week2.py"] = sha(team5 / "harness" / "train_week2.py")
    g5 = {"root": str(Path(g5_root).resolve()), "files_sha256": files}
    if require_git:
        g5["commit"] = subprocess.check_output(["git", "-C", str(g5_root), "rev-parse", "HEAD"], text=True).strip()
    else:
        g5.update(commit=None, pin="file_hashes", source_commit=source_commit)
    ke2 = _ke2_block(Path(g5_root), Path(tokenizer), Path(table), duplicate_rows, pos_dim)
    if native is not None and int(native.get("valid_vocab_size", -1)) != ke2["vocab_size"]:
        raise ValueError(f"native.valid_vocab_size {native.get('valid_vocab_size')} is not the verified table's row count {ke2['vocab_size']}: "
                         "the valid vocabulary is the dictionary's size, the padded head width is separate")
    template = Path(team10) / "chat-format" / "chat_template.jinja"
    cfg = {"mode": "run_folder", "g5": g5,
           "run_folder": {"path": str(Path(run_folder).resolve()), "origin": origin,
                          "manifest_sha256": sha(Path(run_folder) / "manifest.json"),
                          "checkpoint_sha256": sha(Path(run_folder) / "checkpoint.pt")},
           "ke2": ke2,
           "tokenizer": {"path": str(Path(tokenizer).resolve()), "sha256": sha(tokenizer),
                         "chat_template": str(template.resolve()), "chat_template_sha256": sha(template)},
           "special_tokens": SPECIAL,
           "trainable": {"router_patterns": [r"(^|\.)moe\.router\.weight$"],
                         "trainable_patterns": [r"^(?!.*\.moe\.router\.).*"]}}
    if probe is not None:
        cfg["probe"] = probe
    if native is not None:  # PT-002: final dictionary + encoder + pins + valid vocabulary; the adapter loads the SFT codec from it
        cfg["native"] = native
    return cfg


def save_config(out: Path, cfg: dict) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def write_config(out: Path, g5_root: Path, run_folder: Path, tokenizer: Path, table: Path, team10: Path,
                 origin: str = "g10_rehearsal", require_git: bool = True, source_commit: str | None = None,
                 probe: dict | None = None, native: dict | None = None, duplicate_rows: Path | None = None,
                 pos_dim: int | None = None) -> Path:
    cfg = build_config(g5_root, run_folder, tokenizer, table, team10, origin, require_git, source_commit,
                       probe=probe, native=native, duplicate_rows=duplicate_rows, pos_dim=pos_dim)
    return save_config(out, cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--g5-root", type=Path, required=True)
    ap.add_argument("--run-folder", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--byte-table", type=Path, required=True)
    ap.add_argument("--origin", choices=("g10_rehearsal", "g5_delivery"), default="g10_rehearsal")
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--source-commit")
    ap.add_argument("--probe-file", type=Path, help="json {ids, expected_mean_nll[, atol]} from Team 5; needed for --origin g5_delivery")
    ap.add_argument("--native-config", type=Path, help="json/yaml {dictionary_dir, encoder, dictionary_sha256, encoder_sha256, valid_vocab_size} "
                    "(PT-002); relative paths are relative to this file. team5_adapter refuses a --origin g5_delivery config without it")
    ap.add_argument("--duplicate-rows", type=Path, help="plain byte table folder: its duplicate_rows.tsv")
    ap.add_argument("--pos-dim", type=int, help="plain byte table folder: the head's bytes per row")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    write_config(a.out, a.g5_root, a.run_folder, a.tokenizer, a.byte_table, Path(__file__).resolve().parents[1],
                 a.origin, not a.no_git, a.source_commit, load_probe(a.probe_file) if a.probe_file else None,
                 native=load_native(a.native_config) if a.native_config else None,
                 duplicate_rows=a.duplicate_rows, pos_dim=a.pos_dim)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
