"""PRD-3 item 3, part B, markup test: DA-F1-005 on the markup route's prose spans, in place of the prose F1.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/probe_markup_da_f1_005.py

TEJASKUMAR-REDDY-J asked for this test on patilvijay23/era-v5-lab#98 (3 Dec): run DA-F1-005 on the prose spans the
markup route already separates, keep code and math spans as they are, and go through candidate_privacy only, not the
production cleaner. The route below calls candidate_privacy's own markup splitter (_b2_markup_clean) with DA-F1-005 as
its prose rule; code and math spans keep the code parser or email-only treatment, as on today's markup route. No file is
changed.

Three routes, each on all nine markup packs (eight starcoderdata markup syntaxes and the OPC web-code pack):
  markup prose F1     today's markup-prose-login-v1 experiment (candidate_privacy.ExperimentalProfile)
  markup DA-F1-005    the same, with DA-F1-005 on the prose spans
  english-shared-v1   DA-F1-005 as it runs on the English packs, on b2-fineweb, for reference

The values are those of probe_phone_address.py, plus eleven that are not contact data and are common in prose about
code: six version strings, four host or port forms, and a list of sizes. Seven contexts are added to its five:
  prose-about-code  a markdown section: a heading, a sentence with the value, then a fenced shell block
  fenced-code       the value inside a fenced block with no parser
  math-span         the value inside a \\[ ... \\] display formula, which every markup syntax reads as math
  near-code-word    the contact card two lines below "Merge the branch once the test suite passes."; DA-F1-005 keeps
                    any contact within six lines of an organisation word, and its list includes branch and suite
  markup-list       the labelled value as a markdown or reStructuredText bullet
  markup-table      the labelled value as a row of a pipe table
  html-inline       the name and value inside a paragraph, split by a line-break tag

Code and math spans are also compared byte for byte: for each case, the code, math and tag spans that
candidate_privacy finds in the DA-F1-005 output must equal those in today's output. The mask placeholders (<PHONE>,
<EMAIL>, <ADDRESS>) read as tags in HTML, so they are left out of the comparison.

Every value is synthetic. The output CSV holds case IDs and outcomes only, never text.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
import unicodedata  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe_phone_address import DECISIONS, FILLER, VALUES, build, contexts, run  # noqa: E402  (puts B2 on sys.path)
from candidate_privacy import (ExperimentalProfile, _b2_markup_clean, _b2_markup_spans,  # noqa: E402
                               _b2_url_credentials)
from cleaning_trial import PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402

OUT = HERE / "probe_markup_results.csv"
MARKUP_PACKS = {pack: syntax for pack, syntax in EXPERIMENT_PACKS.items() if syntax in MARKUP_SYNTAXES}
TODAY, TEST = "markup prose F1", "markup DA-F1-005"
EXTRA_VALUES = (  # (kind, variant, value, plain label, private label)
    ("not-contact", "version-windows-build", "10.0.19045.3693", "Version", "Version"),
    ("not-contact", "version-semver", "v2.31.0", "Version", "Version"),
    ("not-contact", "version-debian", "1.1.1f-1ubuntu2.20", "Version", "Version"),
    ("not-contact", "version-java", "17.0.9+9", "Version", "Version"),
    ("not-contact", "version-kernel", "4.15.0-213-generic", "Version", "Version"),
    ("not-contact", "version-calver", "2024.10.1", "Version", "Version"),
    ("not-contact", "host-port", "localhost:8080", "Port", "Port"),
    ("not-contact", "port-word", "port 5432", "Port", "Port"),
    ("not-contact", "ip-port", "127.0.0.1:6379", "Port", "Port"),
    ("not-contact", "docker-port", "-p 8080:80", "Port", "Port"),
    ("not-contact", "number-list", "1024 2048 4096", "Sizes", "Sizes"),
)
CODE_PROSE = {
    "email": "For questions about the install script, reach Jane Roe at {v}.",
    "phone": "For questions about the install script, reach Jane Roe at {v}.",
    "address": "For questions about the install script, write to Jane Roe at {v}.",
    "not-contact": "After the install script finishes, the log shows {v} on the first line.",
}
CODE_WORDS = "Merge the branch once the test suite passes."


class MarkupDaF1:
    """candidate_privacy's markup_prose route with DA-F1-005 as the prose rule; everything else as ExperimentalProfile."""

    def __init__(self, syntax, cleaner):
        self.syntax, self.cleaner = syntax, cleaner
        rule = cleaner._english_f1_005()
        # DA-F1-005 runs only on its pinned English packs; the adapter names one, as english-shared-v1 does
        self.prose = lambda value: rule({"doc_id": "probe", "pack_id": "en-dclm", "text": value, "lang_label": "en"})

    def clean(self, doc, *, count=False):
        initial = doc["text"]
        text = unicodedata.normalize("NFC", initial)
        if not text.strip():
            return "drop", text
        text = _b2_url_credentials(text)
        action, out = _b2_markup_clean(dict(doc, text=text), self.prose, self.cleaner._f1_emails_only,
                                       self.cleaner._shared_f1, self.syntax)
        return ("drop", out) if action == "drop" else ("fix" if out != initial else "keep", out)


def all_contexts(kind, value, plain, private):
    out = contexts(kind, value, plain, private)
    out["prose-about-code"] = (f"# Install notes\n\n{FILLER}\n\n{CODE_PROSE[kind].format(v=value)}\n\n"
                               "```bash\nmake install\n```\n")
    out["fenced-code"] = f"{FILLER}\n\n```text\nJane Roe\n{value}\n```\n\n{FILLER}"
    out["math-span"] = f"{FILLER}\n\n\\[ \\text{{Jane Roe}} \\quad {value} \\]\n\n{FILLER}"
    out["near-code-word"] = f"{FILLER}\n\n{CODE_WORDS}\n\nJane Roe\n{value}\n\n{FILLER}"
    out["markup-list"] = f"{FILLER}\n\n- Name: Jane Roe\n- {plain}: {value}\n\n{FILLER}"
    out["markup-table"] = f"{FILLER}\n\n| Field | Value |\n|---|---|\n| Name | Jane Roe |\n| {plain} | {value} |\n\n{FILLER}"
    out["html-inline"] = f"<p>{FILLER}</p>\n<p>Jane Roe<br>{value}</p>\n<p>{FILLER}</p>"
    return out


MASKS = {"<PHONE>", "<EMAIL>", "<ADDRESS>"}  # the F1 placeholders; in HTML they read as tags, so they are left out


def fixed_spans(text, syntax):
    """The code, math and tag spans candidate_privacy finds in text, as (kind, text) pairs, without mask placeholders."""
    return [(kind, text[a:b]) for a, b, kind, *_ in _b2_markup_spans(text, syntax)
            if kind in ("code", "math", "tag") and not (kind == "tag" and text[a:b] in MASKS)]


def main():
    cleaner = load_cleaner(CLEAN, PIN)
    with open(DECISIONS, encoding="utf-8", newline="") as stream:
        decisions = {r["pack_id"]: r for r in csv.DictReader(stream)}
    routes = [(route, pack, syntax, make(syntax)) for pack, syntax in MARKUP_PACKS.items()
              for route, make in ((TODAY, lambda s: ExperimentalProfile({"mode": "markup_prose", "syntax": s}, cleaner)),
                                  (TEST, lambda s: MarkupDaF1(s, cleaner)))]
    routes.append(("english-shared-v1", "b2-fineweb", "", build("b2-fineweb", cleaner, decisions)))
    rows, outputs = [], {}
    for route, pack, syntax, profile in routes:
        control = run(profile, {"doc_id": "probe-control", "pack_id": pack, "text": FILLER, "lang_label": "en"})
        rows.append(dict(route=route, pack_id=pack, syntax=syntax, kind="control", variant="filler only",
                         context="prose", action=control[0], outcome="dropped" if control[0] == "drop" else
                         "kept" if control[1] == FILLER else "changed", dropped_by=control[2], fixed_spans=""))
        for kind, variant, value, plain, private in VALUES + EXTRA_VALUES:
            for context, text in all_contexts(kind, value, plain, private).items():
                doc = {"doc_id": f"probe-{kind}-{variant}-{context}", "pack_id": pack, "text": text, "lang_label": "en"}
                try:
                    action, out, dropped_by = run(profile, doc)
                    outcome = "dropped" if action == "drop" else "kept" if value in out else "masked"
                    outputs[(route, pack, kind, variant, context)] = out
                except ValueError as exc:  # candidate_privacy suppresses text when its span markers do not survive
                    action, outcome, dropped_by = "error", "error", type(exc).__name__
                rows.append(dict(route=route, pack_id=pack, syntax=syntax, kind=kind, variant=variant,
                                 context=context, action=action, outcome=outcome, dropped_by=dropped_by,
                                 fixed_spans=""))

    # Byte-for-byte check: the test route must leave every code, math and tag span as today's route leaves it.
    for r in rows:
        if r["route"] != TEST or r["kind"] == "control":
            continue
        key = (r["pack_id"], r["kind"], r["variant"], r["context"])
        today, test = outputs.get((TODAY, *key)), outputs.get((TEST, *key))
        if today is None or test is None:
            r["fixed_spans"] = "not compared"
            continue
        a, b = fixed_spans(today, r["syntax"]), fixed_spans(test, r["syntax"])
        r["fixed_spans"] = "none" if not a and not b else "same as today" if a == b else "differs"

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Each markup route should give the same outcome on all nine packs for these strings; list any case that differs.
    by_case = {}
    for r in rows:
        by_case.setdefault((r["route"], r["kind"], r["variant"], r["context"]), set()).add(r["outcome"])
    differs = sorted(" ".join(k) for k, v in by_case.items() if len(v) > 1)
    summary = {}  # route -> kind -> context -> "masked/cases"
    for route in dict.fromkeys(r["route"] for r in rows):
        summary[route] = {}
        for kind in ("control", "email", "phone", "address", "not-contact"):
            cases = [r for r in rows if r["route"] == route and r["kind"] == kind]
            per = {}
            for context in dict.fromkeys(r["context"] for r in cases):
                c = Counter(r["outcome"] for r in cases if r["context"] == context)
                per[context] = f"{c['masked']}/{sum(c.values())}" + "".join(
                    f", {c[k]} {k}" for k in ("dropped", "changed", "error") if c[k])
            summary[route][kind] = per
    masked_not_contact = sorted({f"{r['route']} {r['variant']} {r['context']}" for r in rows
                                 if r["kind"] == "not-contact" and r["outcome"] != "kept"})
    spans = Counter(r["fixed_spans"] for r in rows if r["route"] == TEST and r["kind"] != "control")
    span_differs = sorted(f"{r['syntax']} {r['kind']} {r['variant']} {r['context']}" for r in rows
                          if r["fixed_spans"] == "differs")
    print(json.dumps({"cases": len(rows), "cleaner_sha256": PIN, "markup_packs": len(MARKUP_PACKS),
                      "outcome_differs_across_packs": differs, "not_contact_not_kept": masked_not_contact,
                      "fixed_spans_test_vs_today": dict(spans), "fixed_spans_differ": span_differs,
                      "masked_per_context": summary}, indent=1))


if __name__ == "__main__":
    main()
