"""PRD-3 item 2: generator terms and attribution for every B2 source, as B2, B1 and G10 record them. Writes one CSV.

  python3 -I teams/01-data-a/onboarding/results/prd3-terms-v1/build_terms.py

One row per B2 source and (generator claim, licence) group of its packs, from
onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv (167 packs, 24 sources), and one row per source of
the seven additions (onboarding/results/new-source-prep-v1/metadata.json). For each row: the licence and its source (B2),
B1's attribution, commercial-use, generator and g10_rule_check cells (supply/new_sources_preliminary.csv, the rows that
match the packs by hub ID and subset), the generator claim B2 recorded, and every decision G10's licence table records
for the same hub ID, with its set ID (the set may be another subset or a post-training set).

Two columns are read off the recorded text, not decided:
  licence_family    which kind of licence the text names (CC BY, CC BY-SA, ODC-By, Apache-2.0, MIT, per file, NVIDIA,
                    not stated), as a guide to the attribution it asks for
  generator_named   "not model-made" (the claim starts with "none"), "not named" (the claim says so), "named" (a
                    model is named) or "no claim"
Status is PENDING for every row: a decision recorded for another use or subset is quoted, never applied.
"""
import sys
sys.dont_write_bytecode = True  # importing the item-1 builder must not leave a __pycache__ in the results folder

import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prd3-metadata-v1"))
import build_reconciliation as rec  # noqa: E402  (its B1 and G10 readers)

OUT = HERE / "terms_attribution.csv"
COLUMNS = ("source", "packs", "pack_ids", "b2_license", "b2_license_source", "licence_family", "b1_attribution",
           "b1_commercial_use", "generator_b2", "generator_b1", "generator_named", "card_terms", "b1_g10_rule_check",
           "g10_table_decisions", "status", "decides", "note")
CLOSED_OR_LLAMA = re.compile(r"\bllama\b|\bgpt-|\bopenai\b|\bclaude\b|\bgemini\b|\bclosed\b", re.I)


def licence_family(text):
    t = text.lower()
    found = [name for key, name in (("cc-by-sa", "CC BY-SA"), ("cc by-sa", "CC BY-SA"), ("odc-by", "ODC-By"),
                                    ("odc_by", "ODC-By"), ("apache", "Apache-2.0"), ("mit", "MIT"),
                                    ("nvidia", "NVIDIA licence"), ("per-file", "per file"), ("per file", "per file"),
                                    ("keeps its licence", "per source item"), ("keep its licence", "per source item"),
                                    ("original repository licences", "per repository"), ("not stated", "not stated"))
             if key in t]
    if re.search(r"cc-by-4\.0|cc-by 4\.0|\bcc by\b(?!-sa)", t):
        found.insert(0, "CC BY")
    return "; ".join(OrderedDict.fromkeys(found)) or "other (see the licence text)"


def generator_named(claim):
    c = claim.strip().lower()
    if not c:
        return "no claim"
    if c.startswith("none"):
        return "not model-made"
    if "not named" in c:
        return "not named"
    return "named"


def join(values):
    return " | ".join(OrderedDict.fromkeys(v for v in values if v))


def b1_cell(b1, key):
    """B1's value for the matched rows: 'blank in B1' if the rows leave it empty, 'not listed' if no row matches."""
    return join(b[key] for b in b1) or ("blank in B1" if b1 else "not listed")


def main():
    decisions = rec.read_csv(rec.B2 / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv")
    additions = json.loads((rec.B2 / "results/new-source-prep-v1/metadata.json").read_text(encoding="utf-8"))
    ns = rec.read_csv(rec.DATA_A / "supply/new_sources_preliminary.csv")
    g10 = rec.g10_decisions(rec.G10_TABLE.read_text(encoding="utf-8"))

    groups = OrderedDict()
    for r in decisions:
        groups.setdefault((r["hub_id"], r["intake_generator_claim"], r["license"], r["license_source"]), []).append(r)
    rows = []
    for (hub, claim, licence, licence_source), packs in groups.items():
        b1 = []
        for p in packs:
            for b in rec.for_pack(rec.b1_rows(ns, hub), p["pack_id"]):
                if b not in b1:
                    b1.append(b)
        rows.append(dict(source=hub, packs=len(packs), pack_ids=" ".join(p["pack_id"] for p in packs),
                         b2_license=licence, b2_license_source=licence_source, claim=claim, b1=b1,
                         terms="not read by B2 (terms_review_status: " + packs[0]["terms_review_status"] + ")"))
    for source in additions["sources"]:
        b1 = []
        for p in source["packs"]:
            for b in rec.for_pack(rec.b1_rows(ns, source["hub_id"]), p["pack_id"]):
                if b not in b1:
                    b1.append(b)
        rows.append(dict(source=source["hub_id"], packs=len(source["packs"]),
                         pack_ids=" ".join(p["pack_id"] for p in source["packs"]),
                         b2_license=join(p["metadata"]["license"] for p in source["packs"]),
                         b2_license_source=join(p["metadata"]["license_source"] for p in source["packs"]),
                         claim=str(source.get("generator", "")), b1=b1,
                         terms=source["terms"] if isinstance(source.get("terms"), str) else json.dumps(source.get("terms"))))

    out = []
    for r in rows:
        claim, b1 = r["claim"], r["b1"]
        gen_b1 = join(b["generator"] for b in b1)
        named = generator_named(claim)
        check = join(b["g10_rule_check"] for b in b1)
        recorded = "; ".join(g10.get(r["source"].lower(), []))
        notes = []
        if CLOSED_OR_LLAMA.search(claim + " " + gen_b1):
            notes.append("the generator text mentions a closed or Llama model, or the word 'closed'")
        if named == "not named":
            notes.append("generator not named on the card")
        if "TSAI decides" in check or "TSAI reserves" in check:
            notes.append("B1 marks it for TSAI")
        if "research purposes only" in r["terms"].lower():
            notes.append("the card says research purposes only")
        model_made = named in ("named", "not named")
        out.append(dict(source=r["source"], packs=r["packs"], pack_ids=r["pack_ids"], b2_license=r["b2_license"],
                        b2_license_source=r["b2_license_source"], licence_family=licence_family(r["b2_license"]),
                        b1_attribution=b1_cell(b1, "attribution"), b1_commercial_use=b1_cell(b1, "commercial_use"),
                        generator_b2=claim, generator_b1=b1_cell(b1, "generator"), generator_named=named,
                        card_terms=r["terms"], b1_g10_rule_check=b1_cell(b1, "g10_rule_check"),
                        g10_table_decisions=recorded or "no G10 table row for this hub ID",
                        status="PENDING",
                        decides=("G10 (generator rule) and TSAI; attribution text: G10" if model_made
                                 else "attribution text: G10"),
                        note="; ".join(notes)))

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    count = lambda key: dict(sorted({v: sum(1 for o in out if o[key] == v) for v in {o[key] for o in out}}.items()))
    print(json.dumps({"rows": len(out), "packs": sum(o["packs"] for o in out), "generator_named": count("generator_named"),
                      "with_g10_table_row": sum(1 for o in out if not o["g10_table_decisions"].startswith("no G10"))}))


if __name__ == "__main__":
    main()
