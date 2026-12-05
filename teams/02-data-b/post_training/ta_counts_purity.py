"""Task 8 (Tamil): count Tamil rows and check script share per instruction source.

Run on your own computer (needs internet):
    pip install datasets
    python ta_counts_purity.py

What it does, per source:
  1. prints the columns, so you can see which column holds the language
  2. counts the rows whose language column says Tamil
  3. for up to SAMPLE Tamil rows, measures the script share of the text
It writes ta_counts_purity.csv (counts and shares only, no document text).
Paste the command and the printed output into the PR description.
Counts are marked "lower bound" when the scan stopped at MAX_SCAN rows.
"""
import csv
import random
import re
import sys
import unicodedata

from datasets import get_dataset_config_names, load_dataset

MAX_SCAN = 300000      # rows scanned per config (streaming), per source
SAMPLE = 1000          # Tamil rows used for the script-share check
SEED = 4
# Pinned Hub revisions (from the Data B review of 2 Dec 2026).
AYA_REV = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"   # full id of f9ea04583f, checked on the Hub
INDIC_ALIGN_REV = "032b6a9070e7f85f1a38e0506419f4590a20455a"
TAMIL_VALUES = {"tam", "ta", "tamil", "tam_taml", "ta_in"}
LANG_COLUMNS = ["language_code", "language", "lang", "lang_code"]

def script_share(text):
    """Return (tamil_share, latin_share, n_letters) over letters and marks of a text."""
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


def text_of(row):
    parts = []
    for key in ("inputs", "targets", "instruction", "input", "output",
                "question", "answer", "text", "response", "context"):
        v = row.get(key)
        if isinstance(v, str):
            parts.append(v)
    if not parts:
        for v in row.values():
            if isinstance(v, str):
                parts.append(v)
    return " ".join(parts)


def scan(name, path, config=None, split=None, revision=None):
    print(f"\n=== {name}: {path} {config or ''} {split or ''}")
    try:
        ds = load_dataset(path, config, split=split, streaming=True, revision=revision)
    except Exception as exc:  # report and go on
        print("  could not load:", repr(exc)[:200])
        return None
    if hasattr(ds, "keys"):  # a dict of splits
        results = []
        for sp in ds.keys():
            results.append(scan(name, path, config, sp, revision))
        return results
    first = None
    count = scanned = 0
    shares = []
    lang_col = None
    rng = random.Random(SEED)
    for row in ds:
        scanned += 1
        if first is None:
            first = row
            print("  columns:", list(row.keys()))
            for c in LANG_COLUMNS:
                if c in row:
                    lang_col = c
                    break
            print("  language column:", lang_col)
            if lang_col is None:
                print("  no language column: check the columns above and edit LANG_COLUMNS")
                break
        val = str(row.get(lang_col, "")).strip().lower()
        if val in TAMIL_VALUES:
            count += 1
            if len(shares) < SAMPLE:
                shares.append(script_share(text_of(row)))
            elif rng.random() < SAMPLE / (count + 1):
                shares[rng.randrange(SAMPLE)] = script_share(text_of(row))
        if scanned >= MAX_SCAN:
            break
    lower = scanned >= MAX_SCAN
    n = len(shares)
    ok = sum(1 for t, l, k in shares if k >= 20 and t >= 0.9)
    latin = sum(1 for t, l, k in shares if k >= 20 and l >= 0.25)
    short = sum(1 for t, l, k in shares if k < 20)
    print(f"  scanned {scanned} rows; Tamil rows {count}{' (lower bound)' if lower else ''}")
    print(f"  sample {n}: tamil-script share >= 90%: {ok}; latin >= 25%: {latin}; too short: {short}")
    return dict(source=name, config=config or "", split=split or "", scanned=scanned,
                tamil_rows=count, lower_bound=lower, sample=n,
                tamil_script_ge90=ok, latin_ge25=latin, too_short=short)


def main():
    rows = []

    # Aya Dataset (human written)
    r = scan("aya_dataset", "CohereLabs/aya_dataset", revision=AYA_REV)
    rows += r if isinstance(r, list) else [r]

    # IndicAlign instruct components
    try:
        configs = get_dataset_config_names("ai4bharat/indic-align", revision=INDIC_ALIGN_REV)
    except Exception as exc:
        print("could not list indic-align configs:", repr(exc)[:200])
        configs = []
    print("\nindic-align configs:", configs)
    for cfg in configs:
        r = scan("indic-align", "ai4bharat/indic-align", cfg, revision=INDIC_ALIGN_REV)
        rows += r if isinstance(r, list) else [r]

    # Aya Collection is very large: scan only the Tamil-named configs if you want it
    #   scan("aya_collection", "CohereLabs/aya_collection_language_split", "tamil")

    rows = [r for r in rows if r]
    if rows:
        with open("ta_counts_purity.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nwrote ta_counts_purity.csv (counts only)")


if __name__ == "__main__":
    sys.exit(main())
