#!/usr/bin/env python3
"""Put back the ZWNJ (U+200C) and ZWJ (U+200D) that the Wikidata query service dropped from ke2_names_hi_sa_mr_v1.csv (#1225).

The names came from the Wikidata Query Service, which drops U+200C and U+200D. The items' own labels (wbgetentities) keep
them. Data B keeps both joiners (no NFKC).

  fetch    Reads the label of every (Q-id, lang) of the names CSV with wbgetentities (props=labels, 50 ids per call) and
           writes LABELS.tsv: qid, lang, label (empty when the item has no label in that language). Needs the network.
  restore  Offline, from LABELS.tsv. A row's label is cleaned as the names were: a trailing "(...)" removed, then
           ke2_validate.clean_deva (NFC, spaces). Then:
           - the cleaned label equals name_deva once its joiners are taken out: name_deva takes the label (restored);
           - name_deva is the first words of the cleaned label (a constituency label cut to the place name): name_deva
             takes the joiners inside those words (restored_cut);
           - anything else (Wikidata edited since 29 Nov, a reader fix, a variant row) is left as it is.
           No other character changes: every new name equals the old one once joiners are removed (checked).

Usage (standard library only; from teams/02-data-b/mix):
  python3 ke2_hi_sa_mr_joiners.py fetch ke2_names_hi_sa_mr_v1.csv ke2_hi_sa_mr_wd_label.tsv
  python3 -I ke2_hi_sa_mr_joiners.py restore ke2_names_hi_sa_mr_v1.csv ke2_hi_sa_mr_wd_label.tsv ke2_names_hi_sa_mr_v1.csv
"""
import collections
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ke2_validate import clean_deva  # noqa: E402

ZWNJ, ZWJ = "\u200c", "\u200d"
PAREN = re.compile(r"\s*\([^()]*\)\s*$")
API = "https://www.wikidata.org/w/api.php"
UA = "era-v5-lab-label-check/0.1 (https://github.com/theschoolofai/era-v5-lab)"


def bare(s):
    return s.replace(ZWNJ, "").replace(ZWJ, "")


def has_joiner(s):
    return ZWNJ in s or ZWJ in s


def restore_one(name, label):
    """(new name, outcome) for one row. Outcomes: restored, restored_cut, same, no_label, has_joiner, differs."""
    if has_joiner(name):
        return name, "has_joiner"
    if not label:
        return name, "no_label"
    lab = clean_deva(PAREN.sub("", label))
    plain = bare(lab)
    if plain == name:
        return (lab, "restored") if lab != name else (name, "same")
    words = name.split(" ")
    if plain.split(" ")[:len(words)] == words:   # the first words of the label: a constituency label cut to the place
        keep = []                                  # label characters up to the end of the last kept word
        seen = 0
        for ch in lab:
            if seen == len(name):
                break
            keep.append(ch)
            if ch not in (ZWNJ, ZWJ):
                seen += 1
        cut = "".join(keep)
        return (cut, "restored_cut") if cut != name else (name, "same")
    return name, "differs"


def restore(names_path, labels_path, out_path):
    labels = {}
    with open(labels_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            labels[(r["qid"], r["lang"])] = r["label"]
    with open(names_path, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    out = collections.Counter()
    changed = []
    for i, r in enumerate(rows):
        key = (r["source_id"], r["lang"])
        if key not in labels:
            raise SystemExit(f"{labels_path}: no label row for {key} (rerun fetch)")
        new, how = restore_one(r["name_deva"], labels[key])
        if bare(new) != r["name_deva"]:
            raise SystemExit(f"line {i + 2}: {how} would change more than joiners")
        out[(r["lang"], how)] += 1
        if new != r["name_deva"]:
            changed.append((i + 2, r["lang"], r["source_id"], how, new.count(ZWNJ), new.count(ZWJ)))
            r["name_deva"] = new
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return out, changed


def fetch(names_path, out_path, pause=2.0):
    with open(names_path, encoding="utf-8", newline="") as f:
        pairs = sorted({(r["source_id"], r["lang"]) for r in csv.DictReader(f)}, key=lambda p: (int(p[0][1:]), p[1]))
    ids = sorted({q for q, _ in pairs}, key=lambda q: int(q[1:]))
    got = {}
    for k in range(0, len(ids), 50):
        q = urllib.parse.urlencode({"action": "wbgetentities", "ids": "|".join(ids[k:k + 50]), "props": "labels",
                                    "languages": "hi|sa|mr", "format": "json"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA}), timeout=60) as r:
                    d = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 502, 503, 504):
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 0) or 15 * (attempt + 1))
        else:
            raise SystemExit(f"ids {k} to {k + 49}: no answer after 8 tries")
        for qid, e in d.get("entities", {}).items():
            for lang, v in (e.get("labels") or {}).items():
                got[(qid, lang)] = v["value"]
        print(f"{min(k + 50, len(ids))} of {len(ids)} ids", file=sys.stderr, flush=True)
        time.sleep(pause)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "lang", "label"])
        for qid, lang in pairs:
            w.writerow([qid, lang, got.get((qid, lang), "")])
    return len(pairs), sum(1 for p in pairs if got.get(p))


def main(argv):
    if len(argv) == 3 and argv[0] == "fetch":
        n, have = fetch(argv[1], argv[2])
        print(f"{n} (Q-id, lang) pairs, {have} with a label; written {argv[2]}")
    elif len(argv) == 4 and argv[0] == "restore":
        out, changed = restore(*argv[1:])
        for (lang, how), n in sorted(out.items()):
            print(f"{lang} {how} {n}")
        for line, lang, qid, how, nj, zj in changed:
            print(f"  line {line} {lang} {qid} {how}: {nj} ZWNJ, {zj} ZWJ")
        print(f"rows changed {len(changed)}; written {argv[3]}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
