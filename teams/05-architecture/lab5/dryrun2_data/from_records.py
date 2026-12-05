"""T11: what dry run 2 (dryrun2-1234) trained on, from the run's own records in this repo (TSAI's data request, G5 3 Dec).

Reads teams/05-architecture/results/dryrun2-1234/{manifest.json, metrics.jsonl, README.md}; no data file is needed.
With --train <train.jsonl>, also checks that file's sha256 against the manifest (the per-language count of the file
itself follows in a later commit, once TSAI shares it).

    python teams/05-architecture/lab5/dryrun2_data/from_records.py [--train <train.jsonl>]
"""
import argparse
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[2] / "results" / "dryrun2-1234"


def records(run=RUN):
    """The numbers the run's files give: train file, documents, steps, fed positions, real tokens, bytes."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    steps = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
    train = [s for s in steps if "train/input_positions" in s]
    cfg = manifest["config"]["run"]
    readme = (run / "README.md").read_text(encoding="utf8")
    return {
        "train_sha256": manifest["train_sha256"],
        "train_documents": manifest["train_documents"],
        "tokenizer_sha256": manifest["artifacts"]["tokenizer_sha256"],
        "steps": len(train),
        "rows_per_step": cfg["batch_size"],
        "input_positions": sum(s["train/input_positions"] for s in train),
        "scored_tokens": sum(s["train/scored_tokens"] for s in train),
        "utf8_bytes": sum(s["train/utf8_bytes"] for s in train),
        "readme_says_english_shard": "one English web shard of 25M tokens" in readme,
    }


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", help="train.jsonl, if shared: its sha256 is checked against the manifest")
    a = ap.parse_args()
    r = records()
    for k, v in r.items():
        print(f"{k:28s} {v:,}" if isinstance(v, int) and not isinstance(v, bool) else f"{k:28s} {v}")
    print(f"{'padding_share':28s} {1 - r['scored_tokens'] / r['input_positions']:.1%}")
    if a.train:
        got = file_sha256(a.train)
        print(f"{'train file sha256':28s} {got} ({'matches' if got == r['train_sha256'] else 'DIFFERS from'} the manifest)")
        raise SystemExit(0 if got == r["train_sha256"] else 1)


if __name__ == "__main__":
    main()
