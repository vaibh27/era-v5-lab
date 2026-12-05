"""Which packs does the cleaner bring to Unicode NFC? A read of clean.py's SCOPE plus a run of clean() on made-up strings.

Two questions per pack of shards/pack_table.json:
  1. static: which rules in the pack's scope call unicodedata.normalize, and with which form;
  2. behaviour: for each made-up probe string that is not NFC, is the text NFC after the A5 stage, and after clean()?

No corpus text is read: the probes below are written by hand, as escapes, and are the only input.
Run from the repository root:

    python3 -I teams/01-data-a/jobs/logs/2026-12-03-nfc-scope/nfc_scope_check.py            # writes the two CSVs and summary.json
    python3 -I teams/01-data-a/jobs/logs/2026-12-03-nfc-scope/nfc_scope_check.py --check    # recomputes, fails if they differ
"""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2]  # teams/01-data-a
DEFAULT_CLEAN = TEAM / "spec_v1_1" / "clean.py"
DEFAULT_PACK_TABLE = TEAM / "shards" / "pack_table.json"
BY_PACK_CSV, PROBES_CSV, SUMMARY_JSON = "nfc_scope_by_pack.csv", "nfc_probe_results.csv", "summary.json"

NORMALIZE_CALL = re.compile(r"""normalize\(\s*['"](NFK?[CD])['"]""")

# Made-up strings, none of them NFC. "splits": NFC replaces one character by two (composition exclusions);
# "joins": NFC replaces two characters by one.
PROBES = {
    "deva_nukta_single": "\u0958\u093e\u0928\u0942\u0928 \u095b\u0930\u0942\u0930 \u092c\u095c\u093e \u092a\u095d\u093e\u0908",  # splits
    "deva_rra_two_chars": "\u0926\u0930\u093c\u094d\u092f\u093e",  # joins: U+0930 U+093C -> U+0931
    "beng_nukta_single": "\u09ac\u09dc \u09aa\u09dc\u09be",  # splits: U+09DC
    "orya_vowel_two_chars": "\u0b15\u0b47\u0b3e",  # joins -> U+0B4B
    "taml_vowel_two_chars": "\u0b95\u0bc6\u0bbe",  # joins -> U+0BCA
    "telu_vowel_two_chars": "\u0c15\u0c46\u0c56",  # joins -> U+0C48
    "knda_vowel_two_chars": "\u0c95\u0cc6\u0cd5",  # joins -> U+0CC7
    "mlym_vowel_two_chars": "\u0d15\u0d46\u0d3e",  # joins -> U+0D4A
    "latn_accent_two_chars": "cafe\u0301 re\u0301sume\u0301",  # joins
}
RESULTS = ("nfc", "unchanged", "changed_not_nfc", "dropped")


def is_nfc(text):
    return unicodedata.is_normalized("NFC", text)


def classify(before, action, after):
    """One of RESULTS: what a stage did to a probe that was not NFC."""
    if action == "drop":
        return "dropped"
    if is_nfc(after):
        return "nfc"
    return "unchanged" if after == before else "changed_not_nfc"


def load_cleaner(path):
    spec = importlib.util.spec_from_file_location("clean_under_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_rules(cleaner):
    """{rule_id: sorted forms} for every rule whose source calls normalize('NF..')."""
    found = {}
    for rule_id, factory in cleaner._RULE.items():
        forms = sorted(set(NORMALIZE_CALL.findall(inspect.getsource(inspect.unwrap(factory)))))
        if forms:
            found[rule_id] = forms
    return found


def rules_in_scope(cleaner, pack_id):
    return sorted(rule_id for rule_id, packs in cleaner.SCOPE.items() if pack_id in packs)


def probe_pack(cleaner, pack_id, lang_label):
    rows = []
    for name, text in PROBES.items():
        doc = {"doc_id": f"probe-{name}", "text": text, "url": "", "lang_label": lang_label, "pack_id": pack_id}
        a5_action, a5_text = cleaner.RULES["A5"](dict(doc))
        clean_action, clean_text = cleaner.clean(dict(doc))
        rows.append({"pack_id": pack_id, "probe": name, "after_a5": classify(text, a5_action, a5_text),
                     "after_clean": classify(text, clean_action, clean_text)})
    return rows


def build(clean_path, pack_table_path):
    cleaner = load_cleaner(clean_path)
    packs = json.loads(Path(pack_table_path).read_text(encoding="utf-8"))["packs"]
    norm = normalize_rules(cleaner)
    by_pack, probe_rows = [], []
    for pack_id in sorted(packs):
        lang_label = packs[pack_id]["language"]
        in_scope = rules_in_scope(cleaner, pack_id)
        rows = probe_pack(cleaner, pack_id, lang_label)
        probe_rows += rows
        count = {r: sum(row["after_clean"] == r for row in rows) for r in RESULTS}
        nfc_after_a5 = sum(row["after_a5"] == "nfc" for row in rows)
        by_pack.append({
            "pack_id": pack_id, "lane": packs[pack_id]["lane"], "lang_label": lang_label,
            "family": cleaner._FAMILY.get(pack_id, ""), "rules_in_scope": len(in_scope),
            "a5_rules_in_scope": " ".join(r for r in in_scope if "-A5-" in r),
            "normalize_rules_in_scope": " ".join(f"{r}:{'+'.join(norm[r])}" for r in in_scope if r in norm),
            "probes_nfc_after_a5": nfc_after_a5,
            **{f"probes_{r}_after_clean": count[r] for r in RESULTS}})
    full = [p["pack_id"] for p in by_pack if p["probes_nfc_after_clean"] == len(PROBES)]
    summary = {
        "clean_py_sha256": hashlib.sha256(Path(clean_path).read_bytes()).hexdigest(),
        "pack_table_sha256": hashlib.sha256(Path(pack_table_path).read_bytes()).hexdigest(),
        "packs": len(by_pack), "probes": len(PROBES),
        "normalize_rules": norm,
        "deferred_rules_with_a5": sorted(r for r in getattr(cleaner, "DEFERRED_RULES", {}) if "-A5-" in r),
        "packs_with_an_nfc_rule": sorted(p["pack_id"] for p in by_pack if ":NFC" in p["normalize_rules_in_scope"]),
        "packs_all_probes_nfc_after_clean": full,
        "packs_any_probe_dropped": sorted(p["pack_id"] for p in by_pack if p["probes_dropped_after_clean"]),
        "packs_all_probes_nfc_after_a5": sorted(p["pack_id"] for p in by_pack if p["probes_nfc_after_a5"] == len(PROBES)),
        "packs_some_probe_kept_not_nfc": sorted(
            p["pack_id"] for p in by_pack if p["probes_unchanged_after_clean"] + p["probes_changed_not_nfc_after_clean"]),
        "packs_with_no_rule_in_scope": sorted(p["pack_id"] for p in by_pack if p["rules_in_scope"] == 0),
    }
    return by_pack, probe_rows, summary


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def outputs(by_pack, probe_rows, summary):
    return {BY_PACK_CSV: as_csv(by_pack), PROBES_CSV: as_csv(probe_rows),
            SUMMARY_JSON: json.dumps(summary, indent=2, sort_keys=True) + "\n"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--pack-table", type=Path, default=DEFAULT_PACK_TABLE)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true", help="recompute and compare with the files in --out; write nothing")
    args = parser.parse_args(argv)
    not_nfc = [name for name, text in PROBES.items() if is_nfc(text)]
    if not_nfc:
        sys.exit(f"probe already NFC, so it tests nothing: {not_nfc}")
    files = outputs(*build(args.clean, args.pack_table))
    if args.check:
        differ = [name for name, text in files.items()
                  if not (args.out / name).exists() or (args.out / name).read_text(encoding="utf-8") != text]
        if differ:
            sys.exit(f"differs from the committed file: {differ}")
        print(f"check: {len(files)} files equal")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
        print(f"wrote {args.out / name}")


if __name__ == "__main__":
    main()
