"""PRD-3 item 3, part B: what each B2 cleaning route does to phone numbers, street addresses and emails.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/probe_phone_address.py

Every value below is synthetic: the email is built at run time at a made-up domain (reserved domains such as
`.invalid` and `example.*` are exempt in the F1 rules by design, so they cannot show masking), the US and UK phone
numbers come from ranges reserved for fiction (555-01xx; 020 7946 0xxx), and the addresses are made up. Each value is
placed in five contexts inside neutral filler, because F1 masks only what reads as a private person's detail:
  private-label   "Home phone: ...", "Personal email: ...", "Home address: ..."
  contact-card    a name line, then the value alone on the next line
  first-person    "My mobile number is ...", "I live at ..."
  plain-label     "Phone: ...", "Email: ...", "Address: ..."
  code-comment    "# Jane Roe, ..." inside a small function
Each case runs through one representative pack of each route, built exactly as B2 builds it: source_profiles.Profile
for the v2 profiles and the Nemotron profile, candidate_privacy.ExperimentalProfile for the two opt-in experiments. A
fourth group of values is not contact data (an IP address, a part number, a timestamp, coordinates), to show false
positives.

The cleaner is spec_v1_1/clean.py, loaded in memory after its sha256 pin check; nothing is written to it. The output
CSV holds case IDs and outcomes only (masked, kept or dropped, and the dropping rule), never text.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import csv  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B2 = HERE.parents[1]
sys.path.insert(0, str(B2))
from candidate_privacy import ExperimentalProfile  # noqa: E402
from cleaning_trial import PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402
from source_profiles import Profile  # noqa: E402

OUT = HERE / "probe_results.csv"
DECISIONS = B2 / "results/cleaning-decisions-v2/pack_cleaning_decisions.csv"
ROUTES = (  # (route, representative pack)
    ("preserve-f1-v2, email-only (cadj-commits)", "b2-starcoderdata-other-languages-ada"),
    ("preserve-f1-v2, code parser (code-python)", "b2-opc-annealing-corpus-algorithmic-python"),
    ("preserve-f1-v2, science (sci-finepdfs)", "b2-pes2o"),
    ("english-shared-v1", "b2-fineweb"),
    ("math-shared-v1", "b2-open-web-math"),
    ("nemotron-sft-math-v4-v1", "b2-nemotron-sft-math-v4"),
    ("email-login-safe-v1 (experiment)", "b2-starcoderdata-other-languages-shell"),
    ("markup-prose-login-v1 (experiment)", "b2-starcoderdata-other-languages-markdown"),
)
VALUES = (  # (kind, variant, value, plain label, private label)
    ("email", "made-up-domain", "@".join(("jane.roe.84", "b2-probe-mail.net")), "Email", "Personal email"),
    ("phone", "us", "(415) 555-0132", "Phone", "Home phone"),
    ("phone", "us-international", "+1 415 555 0132", "Phone", "Home phone"),
    ("phone", "uk", "020 7946 0018", "Phone", "Home phone"),
    ("phone", "india-mobile", "+91 98765 43210", "Phone", "Mobile"),
    ("address", "us", "1234 Maple Street, Springfield, IL 62704", "Address", "Home address"),
    ("address", "uk", "14 Station Road, Exampleton AB1 2CD", "Address", "Home address"),
    ("address", "india", "Flat 12, 3rd Cross Road, Indiranagar, Bengaluru 560038", "Address", "Home address"),
    ("not-contact", "ip-address", "192.168.10.24", "Server", "Server"),
    ("not-contact", "part-number", "PN 4155-5501-32", "Part", "Part"),
    ("not-contact", "timestamp", "2024-11-03 10:15:00", "Logged", "Logged"),
    ("not-contact", "coordinates", "40.7128, -74.0060", "Location", "Location"),
)
FIRST_PERSON = {
    "email": "Hi, I am Jane Roe. My personal email is {v}, if you need to reach me.",
    "phone": "Hi, I am Jane Roe. My mobile number is {v}, if you need to reach me.",
    "address": "Hi, I am Jane Roe. I live at {v}, if you need to send the forms.",
    "not-contact": "Hi, I am Jane Roe. The build log I kept shows {v} at the end of the run.",
}
# Neutral filler with no organisation word from either F1 rule (DA-F1-005 keeps every contact detail within six lines of
# one, such as "solutions" or "services"; the prose F1 checks the value's own block).
FILLER = ("The notes cover sorting algorithms, recursion and basic complexity analysis. Each exercise is worked "
          "through step by step, and the answers are compared at the end. A short summary lists common mistakes and "
          "how to avoid them.")


def contexts(kind, value, plain, private):
    block = lambda middle: f"{FILLER}\n\n{middle}\n\n{FILLER}"  # noqa: E731
    return {
        "private-label": block(f"Name: Jane Roe\n{private}: {value}"),
        "contact-card": block(f"Jane Roe\n{value}"),
        "first-person": block(FIRST_PERSON[kind].format(v=value)),
        "plain-label": block(f"Name: Jane Roe\n{plain}: {value}"),
        "code-comment": f"def area(r):\n    # Jane Roe, {value}\n    return 3.14159 * r * r\n",
    }


def build(pack, cleaner, decisions):
    if pack in EXPERIMENT_PACKS:
        syntax = EXPERIMENT_PACKS[pack]
        mode = "markup_prose" if syntax in MARKUP_SYNTAXES else "email_login_safe"
        return ExperimentalProfile({"mode": mode, "syntax": syntax}, cleaner)
    if pack == "b2-nemotron-sft-math-v4":
        return Profile("nemotron-sft-math-v4-v1", cleaner)
    row = decisions[pack]
    privacy = json.loads(row["privacy_reference"]) if row["privacy_reference"] else None
    return Profile(row["proposed_profile"], cleaner, privacy=privacy)


def run(profile, doc):
    """(action, output, dropping rule or '')."""
    counts = getattr(profile, "counts", None)
    if counts is None:
        action, out = profile.clean(doc, count=False)
        return action, out, ("experiment route" if action == "drop" else "")
    before = {rid: c["drop"] for rid, c in counts.items()}
    action, out = profile.clean(doc)
    dropped_by = [rid for rid, c in counts.items() if c["drop"] > before[rid]]
    return action, out, " ".join(dropped_by)


def main():
    cleaner = load_cleaner(CLEAN, PIN)
    with open(DECISIONS, encoding="utf-8", newline="") as stream:
        decisions = {r["pack_id"]: r for r in csv.DictReader(stream)}
    rows = []
    for route, pack in ROUTES:
        profile = build(pack, cleaner, decisions)
        control = run(profile, {"doc_id": "probe-control", "pack_id": pack, "text": FILLER, "lang_label": "en"})
        rows.append(dict(route=route, pack_id=pack, kind="control", variant="filler only", context="prose",
                         action=control[0], outcome="dropped" if control[0] == "drop" else
                         "kept" if control[1] == FILLER else "changed", dropped_by=control[2]))
        for kind, variant, value, plain, private in VALUES:
            for context, text in contexts(kind, value, plain, private).items():
                doc = {"doc_id": f"probe-{kind}-{variant}-{context}", "pack_id": pack, "text": text, "lang_label": "en"}
                action, out, dropped_by = run(profile, doc)
                outcome = "dropped" if action == "drop" else "kept" if value in out else "masked"
                rows.append(dict(route=route, pack_id=pack, kind=kind, variant=variant, context=context,
                                 action=action, outcome=outcome, dropped_by=dropped_by))

    with open(OUT, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}  # route -> kind -> "masked/cases" per context (drops shown separately)
    for route, _ in ROUTES:
        summary[route] = {}
        for kind in ("control", "email", "phone", "address", "not-contact"):
            cases = [r for r in rows if r["route"] == route and r["kind"] == kind]
            per = {}
            for context in dict.fromkeys(r["context"] for r in cases):
                c = Counter(r["outcome"] for r in cases if r["context"] == context)
                per[context] = f"{c['masked']}/{sum(c.values())}" + (f", {c['dropped']} dropped" if c["dropped"] else "") \
                    + (f", {c['changed']} changed" if c["changed"] else "")
            summary[route][kind] = per
    print(json.dumps({"cases": len(rows), "cleaner_sha256": PIN, "masked_per_context": summary}, indent=1))


if __name__ == "__main__":
    main()
