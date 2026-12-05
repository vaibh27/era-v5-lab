"""Leave the RL math problems that SFT has already shown the model out of the RL pool.

Team 1 found that 8,504 of the 108,638 problems in the RL math pool `rl-math-omr-aops-v1` are also problems in
`nvidia/Nemotron-SFT-Math-v4` (theschoolofai/era-v5-lab#914, section 1.3 of Team 1's reply: an exact match of the
question after lowercasing and collapsing whitespace, so a lower bound). RL on a problem the model saw in SFT teaches
less, so when SFT trains on that set these rows are dropped from RL. When SFT does not train on it, nothing is dropped.

The list is Team 1's file, read in place and pinned by sha256. A missing or changed file stops the run (fail closed),
also when the rule would not apply, so a broken checkout is seen at once. The caller always names the SFT sets: there
is no default, because a silent "not applied" is the failure this rule is here to prevent.

    python teams/10-post-training/rl-data/sft_overlap_drop.py <pool.parquet or pool.jsonl> \
        --sft-set sft-math-nemotron-sft-math-v4 --sft-set sft-oasst2 --out out/rl_math_pool_kept.jsonl

The output goes to out/, which is never committed. The summary line has counts and hashes only, no problem text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

TEAM = Path(__file__).resolve().parent.parent
TEAM1_POST_TRAINING = TEAM.parent / "01-data-a" / "post_training"
TRIGGER_SFT_SET = "sft-math-nemotron-sft-math-v4"  # the licence-table id of nvidia/Nemotron-SFT-Math-v4
DROP_REASON = "RL math problem also in Nemotron-SFT-Math-v4 (Team 1's overlap list, #914)"
PIN: Mapping[str, object] = {
    "file": "rl_math_pool_v1_sft_math_v4_overlap.json",
    "sha256": "2ae9b359c1622deb8ea2de6a97a9a6a7515c94e658aef27be39d6e7336df14bd",
    "ids": 8504,
    "id_prefix": "omr_rl:",
    "pack_id": "rl-math-omr-aops-v1",
    "parquet_sha256": "43a7fc0e304ca105ef9486ea8f3ab36a4d349063244a1778de3c7d6464481c88",
}


def overlap_ids(path: Path | None = None, pin: Mapping[str, object] = PIN) -> frozenset[str]:
    """The doc_ids on Team 1's list. Refuses a file that is missing, is not the pinned version, is for another pool,
    or does not hold the pinned number of distinct ids."""
    path = path or TEAM1_POST_TRAINING / str(pin["file"])
    if not path.is_file():
        raise RuntimeError(f"Team 1's overlap list {path} is missing (fail closed)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise RuntimeError(f"{path.name} is not the pinned version (sha256 {str(pin['sha256'])[:12]}...); "
                           "re-pin after review")
    record = json.loads(data)
    pool = record.get("pool", {})
    for field in ("pack_id", "parquet_sha256"):
        if pool.get(field) != pin[field]:
            raise RuntimeError(f"{path.name}: pool {field} is {pool.get(field)!r}, not the pinned {pin[field]!r}")
    ids = record.get("doc_ids", [])
    count, prefix = int(str(pin["ids"])), str(pin["id_prefix"])
    if len(ids) != count or len(set(ids)) != count or not all(str(i).startswith(prefix) for i in ids):
        raise RuntimeError(f"{path.name} does not hold {count} distinct '{prefix}' ids")
    return frozenset(ids)


def ids_to_drop(sft_sets: Iterable[str], path: Path | None = None, pin: Mapping[str, object] = PIN) -> frozenset[str]:
    """The ids to leave out of RL for this SFT mix: the whole list when SFT trains on the trigger set, else none.
    The list is checked in both cases."""
    ids = overlap_ids(path, pin)
    return ids if TRIGGER_SFT_SET in set(sft_sets) else frozenset()


def split_rows(rows: Sequence[Mapping[str, object]], sft_sets: Iterable[str], id_field: str = "doc_id",
               path: Path | None = None, pin: Mapping[str, object] = PIN) -> tuple[list[Mapping[str, object]], dict]:
    """(rows kept in their order, summary). The input is not changed. A row without `id_field` stops the run."""
    sft_sets = sorted(set(sft_sets))
    drop = ids_to_drop(sft_sets, path, pin)
    kept = []
    for number, row in enumerate(rows):
        if id_field not in row:
            raise RuntimeError(f"row {number} has no '{id_field}' field (fail closed)")
        if str(row[id_field]) not in drop:
            kept.append(row)
    summary = {"rule": "rl-math-sft-overlap", "trigger_sft_set": TRIGGER_SFT_SET, "sft_sets": sft_sets,
               "applied": TRIGGER_SFT_SET in sft_sets, "rows_in": len(rows), "rows_dropped": len(rows) - len(kept),
               "rows_kept": len(kept), "list_ids": pin["ids"], "list_sha256": pin["sha256"], "reason": DROP_REASON}
    return kept, summary


def read_rows(path: Path) -> Iterator[dict]:
    """Rows of a Parquet file or of a JSONL file (one object per line)."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist()
        return
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("pool", type=Path, help="the RL math pool: .parquet, or .jsonl with one row per line")
    ap.add_argument("--sft-set", action="append", required=True,
                    help="a set the SFT stage trains on (licence-table id); repeat for every set")
    ap.add_argument("--id-field", default="doc_id")
    ap.add_argument("--out", type=Path, required=True, help="JSONL of the kept rows, under out/ (never committed)")
    args = ap.parse_args(argv)
    kept, summary = split_rows(list(read_rows(args.pool)), args.sft_set, args.id_field)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    summary = {**summary, "pool_sha256": hashlib.sha256(args.pool.read_bytes()).hexdigest(),
               "out": str(args.out), "out_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
