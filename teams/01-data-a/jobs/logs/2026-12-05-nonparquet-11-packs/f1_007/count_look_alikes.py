"""E-mail addresses at the registered look-alikes test.com, domain.com and email.com (and names under them) in a set of input
documents: the addresses option A as counted on #1449 kept as placeholders, and the narrowed DA-F1-007 masks.

  python3 -I count_look_alikes.py <name>=<dir> [<name>=<dir> ...] --out <look_alikes.json>

Each <dir> is read for every Parquet file under it (the 38 sample packs, or the 86 parts of tokenizer sample v0). The
addresses are found with the card's own EMAIL pattern, read from spec_v1_4/clean.py. This reads the input documents, before
any rule: a rule that runs before the card can mask or drop some of them first. Counts only, per pack: the documents, the
addresses, and the addresses per name. A pyarrow regex picks the documents that can hold such an address; the loop runs only
over those.
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("compare_f1_007", HERE / "compare_f1_007.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
EMAIL = compare.EMAIL
LOOK_ALIKE = re.compile(r"(?i)(?:^|\.)(test|domain|email)\.com$")
SUPERSET = r"(?i)@[^\s@]*(?:test|domain|email)\.com"  # every document with such an address matches this (RE2, no lookbehind)


def count_file(path):
    """pack -> Counter of documents, addresses and addresses per name, for one Parquet file."""
    table = pq.read_table(path, columns=["pack_id", "text"])
    hits = table.filter(pc.match_substring_regex(table["text"], SUPERSET))
    out = {}
    for pack, text in zip(hits["pack_id"].to_pylist(), hits["text"].to_pylist()):
        found = [LOOK_ALIKE.search(m.group(2)) for m in EMAIL.finditer(text)]
        names = [f.group(1).lower() + ".com" for f in found if f]
        if names:
            c = out.setdefault(pack, Counter())
            c.update({"documents": 1, "addresses": len(names)})
            c.update(names)
    return table.num_rows, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="<name>=<dir>")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    report = {"look_alike": LOOK_ALIKE.pattern, "superset": SUPERSET, "sets": {}}
    for item in args.sets:
        name, _, folder = item.partition("=")
        files = sorted(Path(folder).resolve().rglob("*.parquet"))
        rows, packs = 0, {}
        for path in files:
            n, got = count_file(path)
            rows += n
            for pack, c in got.items():
                packs.setdefault(pack, Counter()).update(c)
        total = sum(packs.values(), Counter())
        report["sets"][name] = {"files": len(files), "documents_read": rows, "total": dict(total),
                                "packs": {p: dict(c) for p, c in sorted(packs.items())}}
        print(f"{name}: {len(files)} files, {rows} documents read; at a look-alike: {total.get('documents', 0)} documents, "
              f"{total.get('addresses', 0)} addresses", {k: v for k, v in sorted(total.items()) if k.endswith(".com")})
        for pack, c in sorted(packs.items()):
            print(f"  {pack}: {c['documents']} documents, {c['addresses']} addresses")
    report["seconds"] = round(time.perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"seconds {report['seconds']}")


if __name__ == "__main__":
    sys.exit(main())
