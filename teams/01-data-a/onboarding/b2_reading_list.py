"""The targeted reading list for a B2 pack: the documents its route changes in a sample, mixed with unchanged controls.

  python3 -I -B teams/01-data-a/onboarding/b2_reading_list.py --pack PACK --sample DIR_OR_PARQUET --out LIST.csv \
      [--cap 50] [--controls 20] [--seed SEED] [--cleaner PATH --cleaner-sha256 SHA]

The route is built as b2_harm.py builds it (item 3's routes, pinned cleaner in memory). It runs once over every
document of the sample. The list holds up to --cap documents it changes or drops and --controls it keeps unchanged,
each drawn with --seed, then shuffled with the same seed, so readers cannot tell a changed document from a control.
The CSV has one column, doc_id: no text, and no mark of which documents the route changed. Two readers then label every
listed document blind (Data A's label format), b2_gold.py builds gold from the labels, and b2_harm.py runs the route on
that gold: a gold document the route changes is a harmful change.
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import b2_harm  # noqa: E402

load_cleaner, CLEAN, PIN, ht = b2_harm.load_cleaner, b2_harm.CLEAN, b2_harm.PIN, b2_harm.ht


def documents(sample, pack):
    import pyarrow.parquet as pq
    files = [sample] if sample.is_file() else sorted(sample.rglob("*.parquet"))
    if not files:
        raise ht.Fatal("no Parquet file in the sample")
    docs = {}
    for path in files:
        names = pq.read_schema(path).names
        table = pq.read_table(path, columns=["doc_id", "text"] + [c for c in ("pack_id", "lang_label") if c in names])
        for row in table.to_pylist():
            if row.setdefault("pack_id", pack) != pack or row["doc_id"] in docs or not isinstance(row["text"], str):
                raise ht.Fatal(f"{path.name}: doc_id {row['doc_id']} is from another pack, repeated or not text")
            docs[row["doc_id"]] = row
    return docs


def reading_list(pack, docs, cleaner, cap=50, controls=20, seed=0):
    """(list of doc IDs to read, counts) for the pack's route over the given documents."""
    _, _, whole = b2_harm.route(pack, cleaner)
    changed, kept = [], []
    for doc_id in sorted(docs):
        action, out = whole(docs[doc_id])
        (changed if action == "drop" or out != docs[doc_id]["text"] else kept).append(doc_id)
    rng = random.Random(seed)
    picked = rng.sample(changed, min(cap, len(changed))) + rng.sample(kept, min(controls, len(kept)))
    rng.shuffle(picked)
    return picked, {"documents": len(docs), "changed": len(changed), "listed_changed": min(cap, len(changed)),
                    "listed_controls": min(controls, len(kept)), "listed": len(picked)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, default=50)
    p.add_argument("--controls", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cleaner", type=Path, default=CLEAN)
    p.add_argument("--cleaner-sha256", default=PIN)
    args = p.parse_args(argv)
    try:
        cleaner = load_cleaner(args.cleaner, args.cleaner_sha256)
        ids, counts = reading_list(args.pack, documents(args.sample, args.pack), cleaner,
                                   args.cap, args.controls, args.seed)
    except ht.Fatal as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["doc_id"])
        writer.writerows([i] for i in ids)
    print(json.dumps(dict(pack_id=args.pack, seed=args.seed, **counts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
