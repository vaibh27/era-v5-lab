"""PRD-3 item 3, part B: Indian address counts on the rows the real-data pass saved. Counts only; nothing is masked.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_indian_addresses.py \
      --rows out/prd3-real-rows-gated out/prd3-real-rows-jupyter-all

The pattern is TEJASKUMAR-REDDY-J's (patilvijay23/era-v5-lab#98, 3 Dec): a six-digit Indian PIN code,
[1-9]\\d{2}\\s?\\d{3} (no leading zero; "560 001" allowed), here not inside a longer run of digits. Two counts per pack,
on the same prose count_real_rows.py counts (code, math and tag spans of each pack's route syntax, the route's login
spans and upstream placeholders blanked; in notebook packs, markdown cells only, then every script comment line as an
upper bound):
  pin                  every PIN-shaped match
  pin_with_place_word  the matches with a place word or an Indian city on the same line
The gap between them shows what the place word filters out. The words are matched case-sensitively, as written below,
so that "cross" in "cross-validation" or "layout" in a UI document does not count.

The rows are read from an earlier count_real_rows.py read (its read_evidence.json and saved rows, checked by hash); no
network read. Committed: indian_address_counts.csv, counts per pack, no text.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import count_real_rows as crr  # noqa: E402  (puts B2 on sys.path; its saved-row loader and prose blanking are reused)

OUT = HERE / "indian_address_counts.csv"
PIN = re.compile(r"(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)")
PLACE_WORDS = ("Nagar", "Layout", "Cross", "Main Road", "Sector", "Colony", "Marg")
CITIES = ("Mumbai", "Delhi", "New Delhi", "Bengaluru", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Secunderabad",
          "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Kanpur", "Nagpur", "Indore", "Bhopal", "Patna", "Surat", "Vadodara",
          "Coimbatore", "Kochi", "Cochin", "Thiruvananthapuram", "Trivandrum", "Visakhapatnam", "Vijayawada", "Mysuru",
          "Mysore", "Mangaluru", "Mangalore", "Madurai", "Chandigarh", "Gurugram", "Gurgaon", "Noida", "Ghaziabad",
          "Bhubaneswar", "Guwahati", "Nashik", "Ludhiana", "Agra", "Varanasi", "Ranchi", "Raipur", "Dehradun",
          "Thane", "Navi Mumbai")
PLACE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in PLACE_WORDS + CITIES) + r")\b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, nargs="+", required=True,
                        help="earlier read folders (count_real_rows.py or read_jupyter_languages.py --out)")
    args = parser.parse_args()
    counts = []
    for pack_id, (source_dir, e) in crr.saved_evidence(args.rows).items():
        if not e["read"]:
            continue
        rows = crr.load_saved(source_dir, e)
        modes = (crr.STRICT, crr.LOOSE) if pack_id in crr.NOTEBOOK_PACKS else ("prose",)
        for mode in modes:
            c = Counter(rows=0, rows_with_pin=0, pin=0, pin_with_place_word=0)
            for key, text in rows:
                c["rows"] += 1
                masked = crr.protect(text, crr.fixed_spans(text, e["group"], pack_id, mode))
                hits = list(PIN.finditer(masked))
                c["pin"] += len(hits)
                c["rows_with_pin"] += bool(hits)
                c["pin_with_place_word"] += sum(bool(PLACE.search(crr.line_of(masked, m.start(), m.end())))
                                                for m in hits)
            counts.append({"group": e["group"], "pack_id": pack_id, "prose": mode, **c})
    keys = ["group", "pack_id", "prose", "rows", "rows_with_pin", "pin", "pin_with_place_word"]
    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    totals = {k: sum(r[k] for r in counts if r["prose"] != crr.LOOSE) for k in keys[3:]}  # markdown cells only
    print(json.dumps({"packs": len({r["pack_id"] for r in counts}), "count_rows": len(counts), "totals": totals, "place_words": PLACE_WORDS, "cities": len(CITIES),
                      "per_pack": {f"{r['pack_id']} ({r['prose']})": [r["pin"], r["pin_with_place_word"]]
                                   for r in counts}}, indent=1))


if __name__ == "__main__":
    main()
