"""Task 8 (Tamil), version 3: counts and script share for the IndicAlign parts (wide cells may be lists).

Run (Python 3.11, where `datasets` is installed):
    python ta_counts_purity_v3.py                 # all IndicAlign parts
    python ta_counts_purity_v3.py Anudesh Wiki_Conv Wiki_Chat   # only some

Three layouts exist in IndicAlign, and this script handles each:
  wide      one row per document, one column per language (has tam_Taml and tam_Latn)
  language  a 'language' column; counted by its value, and the values seen are printed
  nested    no language column; rows counted by script (Tamil letters >= 50%)
Only counts and shares are written (ta_counts_purity_v3.csv). No document text.
"""
import csv
import random
import sys
import unicodedata
from collections import Counter

MAX_SCAN = 300000
SAMPLE = 1000
SEED = 4
# Pinned Hub revision of ai4bharat/indic-align (from the Data B review of 2 Dec 2026).
INDIC_ALIGN_REV = "032b6a9070e7f85f1a38e0506419f4590a20455a"


def script_share(text):
    n = tamil = latin = 0
    for ch in text:
        if unicodedata.category(ch)[0] in "LM":
            n += 1
            if "\u0B80" <= ch <= "\u0BFF":
                tamil += 1
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                latin += 1
    if n == 0:
        return 0.0, 0.0, 0
    return tamil / n, latin / n, n


def flatten(x):
    """All strings inside a nested value (lists, dicts, strings)."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [s for v in x.values() for s in flatten(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in flatten(v)]
    return []


def is_tamil_label(v):
    v = str(v).strip().lower()
    return v in {"tam", "ta", "tamil", "tam_taml", "ta_in"} or v.startswith("tam")


def count_rows(rows, name, max_scan=MAX_SCAN, sample=SAMPLE):
    rng = random.Random(SEED)
    first = None
    layout = None
    scanned = tamil = romanised = 0
    shares = []
    langs = Counter()
    seen_type = []

    def keep(text, count_seen):
        s = script_share(text)
        if len(shares) < sample:
            shares.append(s)
        elif rng.random() < sample / (count_seen + 1):
            shares[rng.randrange(sample)] = s

    for row in rows:
        scanned += 1
        if first is None:
            first = row
            cols = list(row.keys())
            print("  columns:", cols)
            if "tam_Taml" in cols:
                layout = "wide"
            elif "language" in cols:
                layout = "language"
            else:
                layout = "nested"
            print("  layout:", layout)
        if layout == "wide":
            if not seen_type:
                seen_type.append(type(row.get("tam_Taml")).__name__)
                print("  type of the tam_Taml cell:", seen_type[0])
            t = " ".join(flatten(row.get("tam_Taml"))).strip()
            if t:
                tamil += 1
                keep(t, tamil)
            r = " ".join(flatten(row.get("tam_Latn"))).strip()
            if r:
                romanised += 1
        elif layout == "language":
            langs[str(row.get("language"))] += 1
            if is_tamil_label(row.get("language")):
                tamil += 1
                keep(" ".join(flatten(row.get("interactions", row))), tamil)
        else:
            text = " ".join(flatten(row))
            s = script_share(text)
            if s[2] >= 20 and s[0] >= 0.5:
                tamil += 1
                keep(text, tamil)
        if scanned >= max_scan:
            break
    lower = scanned >= max_scan
    n = len(shares)
    ok = sum(1 for t, l, k in shares if k >= 20 and t >= 0.9)
    latin = sum(1 for t, l, k in shares if k >= 20 and l >= 0.25)
    short = sum(1 for t, l, k in shares if k < 20)
    if langs:
        print("  language values seen (top 25):", langs.most_common(25))
    print(f"  scanned {scanned} rows; Tamil rows {tamil}{' (lower bound)' if lower else ''}"
          + (f"; romanised Tamil rows {romanised}" if layout == "wide" else ""))
    print(f"  sample {n}: tamil-script share >= 90%: {ok}; latin >= 25%: {latin}; too short: {short}")
    return dict(source=name, layout=layout, scanned=scanned, tamil_rows=tamil,
                romanised_rows=romanised if layout == "wide" else "",
                lower_bound=lower, sample=n, tamil_script_ge90=ok,
                latin_ge25=latin, too_short=short)


def main():
    from datasets import get_dataset_config_names, load_dataset

    wanted = sys.argv[1:]
    configs = wanted or get_dataset_config_names("ai4bharat/indic-align", revision=INDIC_ALIGN_REV)
    print("configs:", configs)
    out = []
    for cfg in configs:
        print(f"\n=== indic-align {cfg}")
        try:
            ds = load_dataset("ai4bharat/indic-align", cfg, split="train", streaming=True,
                              revision=INDIC_ALIGN_REV)
            out.append(count_rows(ds, cfg))
        except Exception as exc:
            print("  could not process:", repr(exc)[:300])
    if out:
        with open("ta_counts_purity_v3.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print("\nwrote ta_counts_purity_v3.csv (counts only)")


if __name__ == "__main__":
    main()
