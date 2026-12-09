"""Count long documents in Team 5's held-out set with a tokenizer.

Used for the long-context counts in results/lab5_benchmark_plan.md (#891, #931).
Each document's text is encoded without added special tokens. The slice of each
document comes from the source index (heldout_v1_sources.jsonl), joined by id.

Example (the lengths of results/lab5_benchmark_plan.md; --lengths has no default: give the sequence lengths to count for):
    python teams/09-evaluation/harness_lab/heldout_lengths.py \
        --tokenizer ./inputs/tokenizer.json \
        --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
        --lengths 2048 4096 8192 16384
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[3]
HELDOUT = REPO / "teams/05-architecture/heldout_v1/data/heldout_v1.jsonl"
SOURCES = REPO / "teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl"
HELDOUT_SHA256 = "21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--heldout", type=Path, default=HELDOUT)
    ap.add_argument("--sources", type=Path, default=SOURCES)
    ap.add_argument("--lengths", type=int, nargs="+", required=True, metavar="N",
                    help="count the documents of at least N tokens, for each N (sequence lengths; no default)")
    args = ap.parse_args(argv)
    if any(n < 1 for n in args.lengths):
        ap.error("--lengths must be positive")

    tok_sha = sha256(args.tokenizer)
    if tok_sha != args.tokenizer_sha256:
        raise SystemExit(f"tokenizer sha256 {tok_sha} != {args.tokenizer_sha256}")
    held_sha = sha256(args.heldout)
    if held_sha != HELDOUT_SHA256:
        raise SystemExit(f"held-out sha256 {held_sha} != {HELDOUT_SHA256}")

    tok = Tokenizer.from_file(str(args.tokenizer))
    docs = read_jsonl(args.heldout)
    slices = {row["id"]: row["slice"] for row in read_jsonl(args.sources)}
    missing = [d["id"] for d in docs if d["id"] not in slices]
    if missing:
        raise SystemExit(f"{len(missing)} documents have no slice in {args.sources.name}")

    lengths = {d["id"]: len(tok.encode(d["text"], add_special_tokens=False).ids) for d in docs}

    try:
        shown = args.heldout.resolve().relative_to(REPO).as_posix()
    except ValueError:
        shown = args.heldout.name
    print(f"held-out   {shown}  sha256 {held_sha}")
    print(f"tokenizer  {args.tokenizer.name}  sha256 {tok_sha}")
    print(f"documents  {len(docs)}")
    print(f"longest    {max(lengths.values())} tokens")
    print(f"lengths    {' '.join(str(n) for n in sorted(set(args.lengths)))}")
    for t in sorted(set(args.lengths)):
        ids = [i for i, n in lengths.items() if n >= t]
        by_slice = Counter(slices[i] for i in ids)
        detail = ", ".join(f"{s} {c}" for s, c in sorted(by_slice.items()))
        print(f">= {t:>6}  {len(ids):>4}" + (f"  ({detail})" if detail else ""))


if __name__ == "__main__":
    main()
