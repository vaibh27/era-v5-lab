"""PRD-3 item 3, part D: which rule changes an OpenWebMath document on the second pass, and why.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-owm-idempotence-v1/diagnose_second_pass.py \
      --pilot out/b2-openwebmath-pilot --local-excerpts out/b2-owm-idempotence/excerpts.json

The pilot is the 1,000-row OpenWebMath sample of results/openwebmath-pilot (manifest 143a2cb3...), read with
cleaning_trial.read_verified, which checks the manifest pin and every part hash. The three profiles are
cleaning_trial.profiles (shared, megamath, finemath), run rule by rule exactly as cleaning_trial.run_rules runs them,
with the pinned cleaner loaded in memory. For every retained document whose second pass is not a plain keep:
  rule_pass2         the first rule that acts on the second pass, and its action
  fired_pass1        that rule's action on the first pass
  self_idempotent    whether the rule, applied to its own first-pass output, acts again
  created_by         if it is idempotent on its own: the first later rule whose first-pass output it acts on
  stable_pass3       whether a third pass keeps the second pass's output
  length_delta, char_class_delta   what the second pass changed, as counts per character class
The committed JSON holds rule IDs, document IDs and counts, never text. --local-excerpts, which must be under out/,
writes 80 characters around each second-pass change for reading on this machine only.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import json  # noqa: E402
import unicodedata as ud  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B2 = HERE.parents[1]
sys.path.insert(0, str(B2))
from cleaning_trial import MANIFEST_PIN, PIN, load_cleaner, profiles, read_verified  # noqa: E402

CLEAN = B2.parent / "spec_v1_1/clean.py"
OUT = HERE / "second_pass.json"


def trace(cleaner, rules, reference, doc, text):
    """[(rule ID, action, text after the rule)] and the final (action, text), as run_rules runs them."""
    d, steps = dict(doc, pack_id=reference, text=text), []
    for factory in rules:
        action, out = factory()(dict(d))
        if action == "drop":
            steps.append((cleaner._ID[factory], "drop", d["text"]))
            return steps, ("drop", text)
        steps.append((cleaner._ID[factory], action, out))
        d["text"] = out
    return steps, ("fix" if d["text"] != text else "keep", d["text"])


def act(cleaner, factory, reference, doc, text):
    action, out = factory()(dict(doc, pack_id=reference, text=text))
    return action if action == "drop" or out != text else "keep"


def char_class(c):
    if c == "\n":
        return "newline"
    cat = ud.category(c)
    return {"Z": "space", "L": "letter", "N": "digit", "P": "punctuation", "S": "symbol"}.get(cat[0],
                                                                                         "tab" if c == "\t" else "other")


def first_difference(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--local-excerpts", type=Path)
    args = p.parse_args()
    if args.local_excerpts and not args.local_excerpts.resolve().is_relative_to((Path.cwd() / "out").resolve()):
        raise SystemExit("--local-excerpts must be under out/")

    cleaner = load_cleaner(CLEAN, PIN)
    variants = profiles(cleaner)
    docs = list(read_verified(args.pilot, MANIFEST_PIN))
    report, excerpts = {}, []
    for name, (reference, rules) in variants.items():
        by_id = {cleaner._ID[f]: f for f in rules}
        order = [cleaner._ID[f] for f in rules]
        cases = []
        for doc in docs:
            steps1, (action1, out1) = trace(cleaner, rules, reference, doc, doc["text"])
            if action1 == "drop":
                continue
            steps2, (action2, out2) = trace(cleaner, rules, reference, doc, out1)
            if (action2, out2) == ("keep", out1):
                continue
            rid, act2, _ = next(s for s in steps2 if s[1] != "keep")
            i = order.index(rid)
            before_x = doc["text"] if i == 0 else steps1[i - 1][2]
            x_out = steps1[i][2]
            fired1 = steps1[i][1]
            self_ok = act(cleaner, by_id[rid], reference, doc, x_out) == "keep"
            created_by = None
            if self_ok:
                for later in steps1[i + 1:]:
                    if act(cleaner, by_id[rid], reference, doc, later[2]) != "keep":
                        created_by = later[0]
                        break
            stable3 = True
            if action2 != "drop":
                _, (action3, out3) = trace(cleaner, rules, reference, doc, out2)
                stable3 = (action3, out3) == ("keep", out2)
            delta = Counter(char_class(c) for c in out2)
            delta.subtract(Counter(char_class(c) for c in out1))
            cases.append({
                "doc_id": doc["doc_id"], "rule_pass2": rid, "action_pass2": act2, "fired_pass1": fired1,
                "self_idempotent": self_ok, "created_by": created_by, "stable_pass3": stable3,
                "length_delta": (len(out2) - len(out1)) if action2 != "drop" else None,
                "char_class_delta": {k: v for k, v in sorted(delta.items()) if v} if action2 != "drop" else None,
                "rules_fixing_pass1": [s[0] for s in steps1 if s[1] == "fix"],
            })
            if args.local_excerpts:
                at = first_difference(out1, out2)
                excerpts.append({"profile": name, "doc_id": doc["doc_id"], "rule_pass2": rid,
                                 "pass1_output": out1[max(0, at - 80):at + 80],
                                 "pass2_output": out2[max(0, at - 80):at + 80] if action2 != "drop" else "(dropped)",
                                 "before_rule_pass1": before_x[max(0, at - 80):at + 80]})
        report[name] = {"reference_pack": reference, "second_pass_changes": len(cases), "cases": cases}

    result = {"cleaner_sha256": PIN, "manifest_sha256": MANIFEST_PIN, "documents": len(docs), "profiles": report}
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.local_excerpts:
        args.local_excerpts.parent.mkdir(parents=True, exist_ok=True)
        args.local_excerpts.write_text(json.dumps(excerpts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({n: {"second_pass_changes": r["second_pass_changes"],
                          "rules": [(c["rule_pass2"], c["action_pass2"], c["created_by"], c["self_idempotent"])
                                    for c in r["cases"]]} for n, r in report.items()}, indent=1))


if __name__ == "__main__":
    main()
