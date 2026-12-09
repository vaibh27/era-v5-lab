"""Final v1.4 check of #1463's fixtures (fixtures_team1.json): for each row, cleaner v1.4's output on the row's document
against the reviewed output, the row's rule and then cleaner v1.3 (what the readers labelled).

The C1 cards in v1.4 carry TSAI's still broken rule (#1557, commit 4939ffa6, from row R021): if the C1 repair leaves a
C1 control, or U+00C3 or U+00C2 followed by a C1 control or U+00A0, the card repairs nothing in that document. The
reviewed C1R is run here with the same rule.

Each document is compared whole, by sha256, as the text kept or as a drop. A row is in one of four classes:
  same          v1.4's output equals the reviewed output.
  still broken  the still broken rule stops the C1 repair in the document, so the row's change does not happen, and
                v1.4's output equals v1.3's output on the document as it came in (after the U+202F card, if the
                document holds a U+202F).
  other card    v1.4 runs another of #1463's cards on the document too (a U+202F and a C1 control in one English or
                math document: DA-A3-003 with DA-A1-007, DA-A3-004 with DA-A1-008), and v1.4's output equals v1.3's
                output after all of the document's reviewed rules, run in v1.4's order. The other cards are named.
  v1.4 change   v1.4's output differs from that too: after #1463's cards, the rest of v1.4 differs from v1.3 on the
                text. The rules are named whose v1.4 version, put in place of v1.3's one at a time in run order, makes
                v1.3's run give v1.4's output (for example DA-F1-007, option A).
Every row, whatever its class, must also pass:
  cards        #1463's cards in v1.4, run alone in v1.4's order, give the same text as the reviewed rules run in that
               order (C1R with the still broken rule for DA-A3-003 and DA-A3-004, NNBSP for DA-A1-007, DA-A1-008 and
               DA-A1-009). The cards must run first on their packs and must not be in v1.3;
  span         the row's change is in that text: its span, followed through each card, gets the reviewed after text
               (sha256) from the row's own rule, and every other card leaves it as it is; where the still broken rule
               stops the repair, the span stays as it came in (not for action rows);
  explained    an other card row names the other cards; for a v1.4 change row, the named rules account for the whole
               difference (a rule only one cleaner runs counts as doing nothing in the other; a rule replaced by
               another fails).
Rows where v1.4 keeps a document the reviewed output drops, or the other way round, are listed with their class.
The C1R2 rows (option 2, not read) are checked as C1R rows, the rule TSAI chose (C1RP gives C1R's output): their span
must come through v1.4's cards unchanged, as C1R leaves it.
First the fixtures rows are checked against sample v0 under v1.3 (fixtures_team1.py check). The rules are run here
the way each cleaner's _run runs them, and clean() must give the same result on every document.
The output (JSON) holds row ids, classes, rule ids, actions and sha256 values: no text.

The newer cleaner may also be v1.5: v1.4 with a DISABLED_RULES set that its _run skips. The rules in a cleaner's
DISABLED_RULES (none if it has no such set) are not run here either, so a rule v1.5 switches off counts as a rule only
v1.3 runs; a row whose output it changes is a "v1.5 change" that names it. The v14_ fields of the output hold the newer
cleaner's results, whichever version it is.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v14_check.py \
      teams/01-data-a/spec_v1_3/clean.py <v1.4 or v1.5 clean.py> <sample v0> \
      teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.json \
      teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/v14_check.json

clean() and the rules work on one document at a time, as they run in the pipeline; documents are selected with pyarrow.
"""
import argparse
import collections
import difflib
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_controls as cc  # noqa: E402
import candidate_rules as cr  # noqa: E402
import fixtures_team1 as ft  # noqa: E402

CARDS = {"DA-A3-003": "C1R", "DA-A3-004": "C1R", "DA-A1-007": "NNBSP", "DA-A1-008": "NNBSP", "DA-A1-009": "NNBSP"}
CHECKED_AS = {"C1R": "C1R", "C1R2": "C1R", "NNBSP": "NNBSP"}   # the rule each row's document is checked under
SAME, STILL, OTHER, CHANGE = "same", "still broken", "other card", "v1.4 change"
# TSAI's still broken rule (#1557, 4939ffa6): what a C1 repair may not leave behind
STILL_BROKEN = re.compile("[" + chr(0x80) + "-" + chr(0x9F) + "]|[" + chr(0xC3) + chr(0xC2) + "][" + chr(0x80) + "-"
                          + chr(0x9F) + chr(0xA0) + "]")


def reviewed_card(rule, text):
    """(text, stopped): the reviewed rule on text as v1.4's card runs it. A C1 repair that leaves the text still broken
    repairs nothing (stopped True)."""
    out = cr.RULES[rule](text)[1]
    if rule == "C1R" and out != text and STILL_BROKEN.search(out):
        return text, True
    return out, False


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def disabled(mod):
    """The rule ids the cleaner switches off (v1.5's DISABLED_RULES; none in v1.3 and v1.4)."""
    return frozenset(getattr(mod, "DISABLED_RULES", ()))


def steps(mod, pack):
    """[(rule id, factory)] that clean() runs on the pack, in order: those SCOPE gives it, less those switched off."""
    makes, off = (*mod._PIPELINES[mod._FAMILY[pack]], mod._shared_f1_rule, *mod._SHARED), disabled(mod)
    return [(mod._ID[m], m) for m in makes if pack in mod.SCOPE[mod._ID[m]] and mod._ID[m] not in off]


def run(doc, todo):
    """(outcome, trace) of the rules on doc, as _run runs them. The outcome is ("drop", None) or ("kept", text); the
    trace has the sha256 of the text after each rule, or "drop"."""
    d, trace = dict(doc), []
    for _, make in todo:
        action, text = make()(d)
        if action == "drop":
            trace.append("drop")
            return ("drop", None), trace
        d["text"] = text
        trace.append(cc.sha(text))
    return ("kept", d["text"]), trace


def outcome(result):
    action, text = result
    return ("drop", None) if action == "drop" else ("kept", text)


def out_sha(out):
    return "drop" if out[0] == "drop" else cc.sha(out[1])


def cards(v13, v14, pack):
    """#1463's cards that v1.4 runs on the pack, in order, as [(rule id, factory)]. They must run first, and v1.3 must
    have none of them."""
    got = [(rid, m) for rid, m in steps(v14, pack) if rid in CARDS]
    if [rid for rid, _ in steps(v14, pack)[:len(got)]] != [rid for rid, _ in got]:
        raise ValueError(f"{pack}: #1463's cards do not run first in v1.4")
    if any(rid in CARDS for rid, _ in steps(v13, pack)):
        raise ValueError(f"{pack}: v1.3 runs one of #1463's cards")
    return got


def through(row, text, ids):
    """(texts, span ok, stopped): the text after each reviewed rule, run in v1.4's card order; whether the row's span
    gets its after text from the row's own rule and stays as it is under every other card, or stays as it came in where
    the still broken rule stops the repair (None for an action row); and whether that rule stopped a repair."""
    own, texts, stopped = CHECKED_AS[row["rule"]], [text], False
    s, e, ok, done = row["start"], row["end"], row["start"] is not None, False
    for rid in ids:
        rule = CARDS[rid]
        new, stop = reviewed_card(rule, text)
        stopped |= stop
        if ok and stop:                         # the card leaves the text as it is
            done = done or rule == own
        elif ok:
            got = ft.span(rule, text, s, e)
            if got is None:
                ok = False
            else:
                s2, e2, out = got
                if rule == own and not done:
                    done = True
                    ok = out == text[s:e] if row["rule"] == "C1R2" else cc.sha(out) == row["after_sha256"]
                else:
                    ok = out == text[s:e]
                s, e = s2, e2
        text = new
        texts.append(text)
    return texts, (ok and done) if row["start"] is not None else None, stopped


def _nothing():
    return lambda d: ("keep", d["text"])


def explain(v13, v14, pack, doc):
    """(rule ids, v1.3 only, v1.4 only): the rules whose v1.4 version, put in place of v1.3's one at a time in run
    order, makes v1.3's run on doc give the run of v1.4's other rules. A rule only one of them runs is matched with
    doing nothing in the other. Rule ids None if the two runs cannot be lined up (a rule replaced by another)."""
    have = steps(v13, pack)
    want = [(rid, m) for rid, m in steps(v14, pack) if rid not in CARDS]
    a, b = [rid for rid, _ in have], [rid for rid, _ in want]
    only13, only14 = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    h, w = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace":
            return None, only13, only14
        if tag == "equal":                      # the same rules, one for one
            h += have[i1:i2]
            w += want[j1:j2]
            continue
        h += have[i1:i2] + [(rid, _nothing) for rid, _ in want[j1:j2]]     # delete or insert: one side does nothing
        w += [(rid, _nothing) for rid, _ in have[i1:i2]] + want[j1:j2]
    have, want = h, w
    goal, goal_trace = run(doc, want)
    named = []
    while True:
        got, trace = run(doc, have)
        if got == goal:
            return named, only13, only14
        i = next(k for k, (x, y) in enumerate(zip(trace, goal_trace)) if x != y)
        if have[i][1] is want[i][1]:
            return None, [], []
        have[i] = want[i]
        named.append(want[i][0])


def check_row(v13, v14, row, doc):
    """The row's result (no text)."""
    text, pack, own = doc["text"], row["pack"], CHECKED_AS[row["rule"]]
    todo = cards(v13, v14, pack)
    ids = [rid for rid, _ in todo]
    texts, span_ok, stopped = through(row, text, ids)
    card = next((rid for rid in ids if CARDS[rid] == own), None)
    other = [rid for rid, a, b in zip(ids, texts, texts[1:]) if a != b and CARDS[rid] != own]
    cards_ok = run(doc, todo)[0] == ("kept", texts[-1])
    reviewed = outcome(v13.clean(dict(doc, text=cr.RULES[own](text)[1])))   # what the readers saw
    got = outcome(v14.clean(doc))
    res = {"row": row["row"], "rule": row["rule"], "checked_as": own, "pack": pack, "card": card,
           "label": row.get("label"), "cards_run": ids, "other_cards": other, "still_broken": stopped,
           "v14_rules": [], "reviewed_action": reviewed[0], "v14_action": got[0],
           "reviewed_sha256": out_sha(reviewed), "v14_sha256": out_sha(got), "cards_ok": cards_ok, "span_ok": span_ok}
    problems = []
    if got == reviewed:
        res["class"] = SAME
    elif got == outcome(v13.clean(dict(doc, text=texts[-1]))):
        res["class"] = STILL if stopped else OTHER
        if not stopped and not other:
            problems.append("differs with no other card")
    else:
        res["class"] = CHANGE
        named, only13, only14 = explain(v13, v14, pack, dict(doc, text=texts[-1]))
        res["v14_rules"] = named or []
        if named is None or not named:
            problems.append(f"not explained (v1.3 only {only13}, v1.4 only {only14})")
    if card is None:
        problems.append("no card for the row's rule")
    if not cards_ok:
        problems.append("cards differ from the reviewed rules")
    if span_ok is False:
        problems.append("span")
    res["action_differs"] = got[0] != reviewed[0]  # then the class says why
    res["problems"], res["ok"] = problems, not problems
    return res


def runner_matches(mod, doc):
    """Whether the rules run here give clean()'s result on doc."""
    return run(doc, steps(mod, doc["pack_id"]))[0] == outcome(mod.clean(doc))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(results, change=CHANGE):
    by_class = collections.Counter(r["class"] for r in results)
    by_card = collections.defaultdict(lambda: [0, 0])
    for r in results:
        if r["rule"] != "C1R2":
            by_card[r["card"]][0] += 1
            by_card[r["card"]][1] += r["ok"]
    c1r2 = [r for r in results if r["rule"] == "C1R2"]
    return {"rows": len(results), "ok": sum(r["ok"] for r in results), "by_class": dict(by_class),
            "by_card": {k: {"rows": n, "ok": ok} for k, (n, ok) in sorted(by_card.items(), key=lambda x: str(x[0]))},
            "c1r2_rows": {"rows": len(c1r2), "ok": sum(r["ok"] for r in c1r2)},
            "still_broken_rows": {r["row"]: r["class"] for r in results if r["still_broken"]},
            "other_card_rows": {r["row"]: r["other_cards"] for r in results if r["class"] == OTHER},
            "v14_change_rows": {r["row"]: r["v14_rules"] for r in results if r["class"] == change},
            "action_differs_rows": {r["row"]: f"{r['reviewed_action']} -> {r['v14_action']}, {r['class']}"
                                    for r in results if r["action_differs"]},
            "failed": {r["row"]: r["problems"] for r in results if not r["ok"]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("v13_clean_py")
    ap.add_argument("v14_clean_py")
    ap.add_argument("sample_v0")
    ap.add_argument("fixtures")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    v13, v14 = load(a.v13_clean_py, "clean_v13_for_check"), load(a.v14_clean_py, "clean_v14_for_check")
    if v13.CLEANER_VERSION != "1.3" or v14.CLEANER_VERSION not in ("1.4", "1.5"):
        raise SystemExit(f"cleaner versions {v13.CLEANER_VERSION}, {v14.CLEANER_VERSION}: want 1.3, 1.4 or 1.5")
    new, off = f"v{v14.CLEANER_VERSION}", sorted(disabled(v14))      # the newer cleaner; the rules it switches off
    change = CHANGE if new == "v1.4" else f"{new} change"
    spec = json.loads(Path(a.fixtures).read_text(encoding="utf-8"))
    t1 = time.monotonic()
    fixtures = ft.check(v13, a.sample_v0, spec)
    bad_fixtures = [row for row, ok, _ in fixtures if not ok]
    if bad_fixtures:
        print(f"fixtures check under v1.3: {len(bad_fixtures)} rows do not match sample v0: {', '.join(bad_fixtures)}")
        return 1
    t2 = time.monotonic()
    want = collections.defaultdict(set)
    for r in spec["rows"]:
        want[r["pack"]].add(r["doc_id"])
    docs = {(pack, split, d["doc_id"]): d for pack, ids in sorted(want.items())
            for split, d in cc.docs(a.sample_v0, pack, ids=ids)}
    t3 = time.monotonic()
    for d in docs.values():                     # one document at a time, as clean() works
        if not runner_matches(v14, d):
            raise SystemExit(f"{d['pack_id']}/{d['doc_id']}: the rules run here do not give {new} clean()'s result")
    results = []
    for r in spec["rows"]:
        d = docs[(r["pack"], r["split_folder"], r["doc_id"])]
        reviewed_doc = dict(d, text=cr.RULES[CHECKED_AS[r["rule"]]](d["text"])[1])
        if not runner_matches(v13, reviewed_doc):
            raise SystemExit(f"{r['row']}: the rules run here do not give v1.3 clean()'s result")
        res = check_row(v13, v14, r, d)
        if res["class"] == CHANGE:
            res["class"] = change
        results.append(res)
    t4 = time.monotonic()
    s = summary(results, change)
    out = {"meta": {"v13_clean_sha256": file_sha256(a.v13_clean_py), "v14_clean_sha256": file_sha256(a.v14_clean_py),
                    "v14_cleaner_version": v14.CLEANER_VERSION, "fixtures_sha256": file_sha256(a.fixtures),
                    "fixtures_rows_sha256": ft.rows_sha256(spec), "fixtures_check_ok": len(fixtures),
                    "documents": len(docs)},
           "summary": s, "rows": results}
    if off:
        out["meta"]["v14_disabled_rules"] = off
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    t5 = time.monotonic()
    m = out["meta"]
    print(f"v1.3 clean.py sha256 {m['v13_clean_sha256']}")
    print(f"{new} clean.py sha256 {m['v14_clean_sha256']} (CLEANER_VERSION {m['v14_cleaner_version']})")
    if off:
        print(f"{new} switches off: {', '.join(off)} (not run here either)")
    print(f"fixtures sha256 {m['fixtures_sha256']}, rows sha256 {m['fixtures_rows_sha256']}")
    print(f"fixtures check under v1.3: {m['fixtures_check_ok']}/{len(fixtures)} rows match sample v0")
    print(f"documents: {len(docs)}; clean() gives the result of the rules run here: {new} on every document, "
          "v1.3 on every reviewed text")
    print("classes: " + ", ".join(f"{k} {v}" for k, v in sorted(s["by_class"].items())))
    for row, cls in s["still_broken_rows"].items():
        print(f"  still broken rule stops the C1 repair: {row} ({cls})")
    for row, ids in s["other_card_rows"].items():
        print(f"  other card: {row} also {', '.join(ids)}")
    for row, ids in s["v14_change_rows"].items():
        print(f"  {change}: {row} {', '.join(ids) or 'not explained'}")
    for row, what in s["action_differs_rows"].items():
        print(f"  action reviewed -> {new}: {row} {what}")
    for card, c in s["by_card"].items():
        print(f"card {card}: {c['ok']}/{c['rows']} rows pass")
    print(f"C1R2 rows (not read, checked as C1R): {s['c1r2_rows']['ok']}/{s['c1r2_rows']['rows']} pass")
    for row, problems in s["failed"].items():
        print(f"  FAIL {row}: {'; '.join(problems)}")
    ok = not s["failed"]
    print(f"{new} check: {'PASS' if ok else 'FAIL'} {s['ok']}/{s['rows']} rows")
    print(f"stages: load {t1 - t0:.2f} s, fixtures check {t2 - t1:.2f} s, read documents {t3 - t2:.2f} s, "
          f"check rows {t4 - t3:.2f} s, write {t5 - t4:.2f} s, total {t5 - t0:.2f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
