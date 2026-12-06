"""Build B2 gold sets from two-reader labels, with Data A's gold rules (tools/build_gold.py, imported unchanged).

  python3 -I -B teams/01-data-a/onboarding/b2_gold.py [--labels DIR] [--out DIR] [--target N] [--pack PACK ...]

Labels: <labels>/<pack_id>/<handle>.csv, one file per reader and pack, with at least the columns doc_id, read, verdict
and diseases (read: full or partial; verdict: clean, fix or drop). The committed files hold only those four columns:
evidence, hex and note can quote document text, so they stay local, and when they are missing they are filled in
blank before build_gold.parse_labels reads the file. Gold is decided by build_gold.build_gold, unchanged: a document
is gold when two different readers each read it in full and marked it clean with no disease label but D3, and no
reader marked it fix or drop. pr-guard accepts diagnosis/submissions/ only for its in-mix pack IDs, which is why B2
labels live under onboarding/gold/labels/ instead.
Output: <out>/<pack_id>_gold.csv (doc_id,reader_1,reader_2) and <out>/gold_coverage.csv.
"""
import sys
sys.dont_write_bytecode = True  # importing build_gold must not leave a __pycache__ in tools/

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "tools"))
import build_gold as bg  # noqa: E402

LABELS = ROOT / "gold/labels"
OUT = ROOT / "gold"
COMMITTED_COLUMNS = ("doc_id", "read", "verdict", "diseases")


def label_text(path, warnings):
    """The label file as CSV text with build_gold's seven columns; missing local-only columns are blank."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = [(f or "").strip().lower() for f in reader.fieldnames or []]
        rows = list(reader)
    missing = [c for c in COMMITTED_COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=bg.REQUIRED_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for number, row in enumerate(rows, start=2):
        if None in row:  # extra, unquoted commas
            warnings.append(f"{path.parent.name}/{path.name}, row {number}: extra CSV fields; skipping row")
            continue
        row = {(k or "").strip().lower(): v for k, v in row.items()}
        writer.writerow({c: row.get(c) or "" for c in bg.REQUIRED_COLUMNS})
    return out.getvalue()


def submissions(labels, packs, warnings):
    found = []
    for pack_dir in sorted(p for p in labels.iterdir() if p.is_dir()):
        if packs and pack_dir.name not in packs:
            continue
        for path in sorted(pack_dir.glob("*.csv")):
            found.append(bg.Submission(pack_id=pack_dir.name, handle=path.stem,
                                       source=f"{pack_dir.name}/{path.name}",
                                       csv_text=label_text(path, warnings), priority=("local", 0)))
    return found


def build(labels=LABELS, out=OUT, target=200, packs=()):
    warnings = []
    subs = submissions(Path(labels), set(packs), warnings)
    summary = bg.build_gold(subs, Path(out), expected_packs=set(packs) or None, target=target, all_packs=True,
                            warnings=warnings)
    return summary, warnings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--target", type=int, default=200)
    p.add_argument("--pack", action="append", default=[])
    args = p.parse_args(argv)
    summary, warnings = build(args.labels, args.out, args.target, args.pack)
    print(json.dumps({"packs": summary, "warnings": warnings}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
