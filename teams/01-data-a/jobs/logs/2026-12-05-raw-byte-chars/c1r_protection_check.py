"""Checks of the C1 repair TSAI chose for #1463 (option 1, comment 7459798936): that C1RP (c1_repair_option1.py) keeps
each repaired sequence from C1R's later passes and changes nothing else, and what cleaner v1.3's rules do to the
repaired characters after it. IDs, counts and code points only; no document text is printed or written.

On every sample-v0 document that holds a C1 control, in the six English and math packs C1R would run on:
1. C1R's later passes. C1R (candidate_rules.py) is run pass by pass as c1_repair_steps runs it, keeping which
   characters each repair made; its output is checked equal to C1R's. Counted: the sequences with a C1 control a later
   pass finds that hold a character an earlier repair made, and of those the ones it changes.
2. C1RP against C1R: documents whose outputs differ, and C1RP's repairs found in its output as they were repaired.
3. Cleaner v1.3 after C1RP. clean() is run rule by rule on C1RP's output, and checked equal to clean() itself. Each
   repaired character is followed through each rule that changes the text, by aligning the text before and after the
   rule with difflib (lines, then words, then characters): kept, removed, or replaced and by what code points.
   Documents v1.3 drops are counted apart, with v1.3's action on the raw text. The repairs that give U+200D (ZWJ) are
   counted on their own.
4. The 42 C1R rows of fixtures_team1.json: C1RP gives each row's repair at the row's offsets (by sha256), the action
   row gives v1.3's actions and output as recorded, and what v1.3 does to each row's repair.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1r_protection_check.py \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> c1r_protection_check.json [--fixtures fixtures_team1.json]

<sample v0> holds <pack>/<split folder>/*.parquet. The rules and clean() run one document at a time, as they work;
documents are selected with pyarrow. The run prints FAILED and exits 1 if a check of the method itself fails.
"""
import argparse
import collections
import difflib
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_repair_option1 as op1  # noqa: E402
import candidate_rules as cr  # noqa: E402

PACKS = ["en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth", "math-finemath", "math-megamath"]
C1_RE = r"[\x{80}-\x{9F}]"
ZWJ = chr(0x200D)
WORDS = re.compile(r"\s+|\S+")
SPLIT = (lambda s: s.splitlines(keepends=True), WORDS.findall)       # lines, then words; then characters


class CheckError(RuntimeError):
    """A check of the method itself failed."""


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def cp(s):
    return " ".join(f"U+{ord(c):04X}" for c in s)


def docs(root, pack):
    """[(split folder, row)] of the pack's sample-v0 documents that hold a C1 control."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet"))):
        t = pq.read_table(f)
        out.extend((Path(f).parent.name, r) for r in t.filter(pc.match_substring_regex(t.column("text"), C1_RE))
                   .to_pylist())
    return out


def c1r_reread(text):
    """C1R pass by pass: (output, [(earlier reading, later reading, changed)] for each sequence with a C1 control a
    later pass finds that holds a character an earlier repair made)."""
    owner, n, reread = [None] * len(text), 0, []           # owner: the repair that made each character, or None
    made_by = []
    for reading in cr.READINGS:
        pieces, new_owner, pos = [], [], 0
        for m in cr.SEQUENCES[reading].finditer(text):      # the matches SEQUENCES[reading].sub finds in C1R
            seq = m.group()
            if not cr.C1.search(seq):
                continue
            out = cr.repair(seq, reading)
            for k in sorted({owner[i] for i in range(m.start(), m.end())} - {None}):
                reread.append((made_by[k], reading, out is not None))
            if out is None:
                continue
            pieces.append(text[pos:m.start()])
            new_owner.extend(owner[pos:m.start()])
            pieces.append(out)
            new_owner.extend([n] * len(out))
            made_by.append(reading)
            n += 1
            pos = m.end()
        pieces.append(text[pos:])
        new_owner.extend(owner[pos:])
        text, owner = "".join(pieces), new_owner
    return text, reread


def repairs_of(parts):
    """[(input start, input end, output start, output end, reading, sequence, repaired)] of C1RP's parts."""
    out, i, o = [], 0, 0
    for piece, src in parts:
        n_in = len(piece) if src is None else len(src[1])
        if src is not None:
            out.append((i, i + n_in, o, o + len(piece), src[0], src[1], piece))
        i, o = i + n_in, o + len(piece)
    return out


def move_chars(before, after, pos, base_b=0, base_a=0):
    """{offset: new offset, or ("removed",), or ("replaced", what the block became, block length)} by difflib on
    characters, offsets relative to the block and moved by base_b and base_a."""
    out, want, k = {}, sorted(pos), 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        while k < len(want) and want[k] < i2:
            p = want[k]
            if tag == "equal":
                out[p + base_b] = base_a + j1 + p - i1
            elif tag == "delete":
                out[p + base_b] = ("removed",)
            else:
                new = after[j1:j2]
                out[p + base_b] = ("replaced", cp(new) if len(new) <= 4 else f"{len(new)} characters", i2 - i1)
            k += 1
    return out


def move(before, after, pos, level=0, base_b=0, base_a=0):
    """Where the characters at pos (offsets in before) are in after. Units (lines, then words) are aligned by difflib;
    a changed block with as many units on both sides is aligned unit by unit at the next level, any other changed
    block as one at the next level, and characters last; a removed unit removes its characters."""
    if level == len(SPLIT):
        return move_chars(before, after, pos, base_b, base_a)
    ub, ua = SPLIT[level](before), SPLIT[level](after)
    ob, oa = [0], [0]
    for x in ub:
        ob.append(ob[-1] + len(x))
    for x in ua:
        oa.append(oa[-1] + len(x))
    out, want, k = {}, sorted(pos), 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ub, ua, autojunk=False).get_opcodes():
        lo, hi = ob[i1], ob[i2]
        mine = []
        while k < len(want) and want[k] < hi:
            mine.append(want[k])
            k += 1
        if not mine:
            continue
        if tag == "equal":
            out.update({p + base_b: base_a + oa[j1] + p - lo for p in mine})
        elif tag == "delete":
            out.update({p + base_b: ("removed",) for p in mine})
        elif i2 - i1 == j2 - j1:
            for n in range(i2 - i1):
                s, e = ob[i1 + n], ob[i1 + n + 1]
                here = [p - s for p in mine if s <= p < e]
                if here:
                    out.update(move(ub[i1 + n], ua[j1 + n], here, level + 1, base_b + s, base_a + oa[j1 + n]))
        else:
            out.update(move(before[lo:hi], after[oa[j1]:oa[j2]], [p - lo for p in mine], level + 1, base_b + lo,
                            base_a + oa[j1]))
    return out


def through_clean(clean, row, text, pos):
    """clean() rule by rule on row with text, following the characters at pos: (action, rule that dropped it or
    None, {position: (rule id, fate)} for each character a rule removes or replaces)."""
    d = dict(row, text=text)
    live, fate = {p: p for p in pos}, {}
    dropped = None
    for make in (*clean._PIPELINES[clean._FAMILY[row["pack_id"]]], clean._shared_f1_rule, *clean._SHARED):
        rid = clean._ID[make]
        if row.get("pack_id") not in clean.SCOPE[rid]:
            continue
        a, t = make()(d)
        if a == "drop":
            dropped = rid
            break
        if t != d["text"] and live:
            moved, nxt = move(d["text"], t, set(live.values())), {}
            for p, now in live.items():
                m = moved[now]
                if isinstance(m, int):
                    nxt[p] = m
                else:
                    fate[p] = (rid, "removed" if m[0] == "removed" else f"replaced by {m[1]} (block of {m[2]})")
            live = nxt
        d["text"] = t
    got = ("drop", text) if dropped else ("fix" if d["text"] != text else "keep", d["text"])
    if got != clean.clean(dict(row, text=text)):
        raise CheckError(f"{row['pack_id']}/{row['doc_id']}: clean() rule by rule is not clean()")
    if not dropped and any(d["text"][now] != text[p] for p, now in live.items()):
        raise CheckError(f"{row['pack_id']}/{row['doc_id']}: a kept character is not where the alignment put it")
    return got[0], dropped, fate


def pack_part(clean, rows):
    """The counts of checks 1 to 3 for one pack, and {(split, doc_id): (row, C1RP repairs, fates)}."""
    a, reread_by, fates, fate_docs = collections.Counter(), collections.Counter(), collections.Counter(), {}
    drops, zwj, keep = [], collections.Counter(), {}
    for split, row in rows:                     # the rules and the cleaner work on one document at a time
        text = row["text"]
        out1, reread = c1r_reread(text)
        if out1 != cr.RULES["C1R"](text)[1]:
            raise CheckError(f"{row['pack_id']}/{row['doc_id']}: C1R pass by pass is not C1R")
        parts = op1.c1_repair_protected_parts(text)[0]
        outp = "".join(p for p, _ in parts)
        if outp != op1.RULES["C1RP"](text)[1]:
            raise CheckError(f"{row['pack_id']}/{row['doc_id']}: C1RP's parts are not C1RP")
        reps = repairs_of(parts)
        a["docs_with_c1"] += 1
        a["c1r_sequences_reread"] += len(reread)
        a["c1r_sequences_reread_changed"] += sum(ch for _, _, ch in reread)
        reread_by.update(f"{e} -> {later}, {'changed' if ch else 'left'}" for e, later, ch in reread)
        a["docs_c1rp_differs_from_c1r"] += outp != out1
        if not reps:
            continue
        a["docs_changed"] += 1
        a["repairs"] += len(reps)
        a["repairs_in_output_as_repaired"] += sum(outp[os_:oe] == new and text[s:e] == seq
                                                  for s, e, os_, oe, _, seq, new in reps)
        pos = [p for _, _, os_, oe, *_ in reps for p in range(os_, oe)]
        action, dropped, fate = through_clean(clean, row, outp, pos)
        z = [(os_, oe) for _, _, os_, oe, _, _, new in reps if ZWJ in new]
        if z:
            zwj["repairs"] += len(z)
            zwj["docs"] += 1
            zwj["kept_after_v13"] += 0 if dropped else sum(all(p not in fate for p in range(s, e)) for s, e in z)
        if dropped:
            drops.append({"doc_id": row["doc_id"], "by": dropped, "v13_on_raw_text": clean.clean(row)[0]})
        else:
            a["repaired_chars_in_docs_v13_keeps"] += len(pos)
            a["repaired_chars_v13_keeps"] += len(pos) - len(fate)
            for p, (rid, f) in fate.items():
                fates[f"{rid}: {cp(outp[p])} {f}"] += 1
                fate_docs.setdefault(rid, set()).add(row["doc_id"])
        keep[(split, row["doc_id"])] = (row, reps, fate, action)
    return {**a, "c1r_reread_by_reading": dict(reread_by), "zwj_repairs": dict(zwj), "v13_drops": drops,
            "v13_changes_repaired_chars": dict(fates.most_common()),
            "v13_changes_repaired_chars_docs": {k: sorted(v) for k, v in sorted(fate_docs.items())}}, keep


def fixtures_part(clean, spec, keep):
    """[(row, ok, detail, what v1.3 does to the row's repair)] for the C1R rows of fixtures_team1.json."""
    out = []
    for r in (x for x in spec["rows"] if x["rule"] == "C1R"):
        got = keep.get((r["pack"], r["split_folder"], r["doc_id"]))
        if got is None:
            out.append({"row": r["row"], "ok": False, "detail": "document not found or not changed"})
            continue
        row, reps, fate, action = got
        if r["start"] is None:                  # an action row: v1.3's actions and output as recorded
            new = op1.RULES["C1RP"](row["text"])[1]
            a0, (a1, t1) = clean.clean(row)[0], clean.clean(dict(row, text=new))
            bad = [k for k, v in (("v13_action", a0), ("rule_then_v13_action", a1)) if r[k] != v]
            if sha("" if a1 == "drop" else t1) != r["after_sha256"]:
                bad.append("output after v1.3")
            out.append({"row": r["row"], "ok": not bad, "detail": ", ".join(bad), "action": [a0, a1]})
            continue
        hit = [x for x in reps if (x[0], x[1], x[2], x[3]) == (r["start"], r["end"], r["out_start"], r["out_end"])]
        ok = len(hit) == 1 and sha(hit[0][5]) == r["before_sha256"] and sha(hit[0][6]) == r["after_sha256"]
        out.append({"row": r["row"], "ok": ok, "detail": "" if ok else "no C1RP repair at the row's offsets",
                    "repaired": cp(hit[0][6]) if ok else None,
                    "v13": sorted({fate[p] for p in range(r["out_start"], r["out_end"]) if p in fate}) or "kept"
                    if action != "drop" else "document dropped"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clean_py")
    ap.add_argument("sample_v0")
    ap.add_argument("out")
    ap.add_argument("--fixtures", default=str(HERE / "fixtures_team1.json"))
    a = ap.parse_args(argv)
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("clean_v13_copy", a.clean_py)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    meta = {"clean_py_sha256": hashlib.sha256(Path(a.clean_py).read_bytes()).hexdigest()}
    for f in (HERE / "candidate_rules.py", HERE / "c1_repair_option1.py", Path(a.fixtures)):
        meta[f.name.replace(".", "_") + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    try:
        packs, keep = {}, {}
        for pack in PACKS:
            rows = docs(a.sample_v0, pack)
            packs[pack], kept = pack_part(clean, rows)
            keep.update({(pack,) + k: v for k, v in kept.items()})     # (pack, split folder, doc_id)
            p = packs[pack]
            print(f"{pack}: {p.get('docs_with_c1', 0)} docs with a C1 control, {p.get('docs_changed', 0)} changed, "
                  f"{p.get('repairs', 0)} repairs ({p.get('repairs_in_output_as_repaired', 0)} in C1RP's output as "
                  f"repaired); C1R's later passes re-read {p.get('c1r_sequences_reread', 0)} "
                  f"(changed {p.get('c1r_sequences_reread_changed', 0)}); C1RP differs from C1R in "
                  f"{p.get('docs_c1rp_differs_from_c1r', 0)} docs; v1.3 keeps {p.get('repaired_chars_v13_keeps', 0)} "
                  f"of {p.get('repaired_chars_in_docs_v13_keeps', 0)} repaired characters in the docs it keeps, "
                  f"changes {p['v13_changes_repaired_chars']}; drops {len(p['v13_drops'])} docs "
                  f"({collections.Counter(d['v13_on_raw_text'] for d in p['v13_drops'])} on the raw text); "
                  f"ZWJ {p['zwj_repairs']}")
        spec_fx = json.loads(Path(a.fixtures).read_text(encoding="utf-8"))
        fx = fixtures_part(clean, spec_fx, keep)
    except CheckError as e:
        print(f"FAILED: {e}")
        return 1
    bad = [f["row"] for f in fx if not f["ok"]]
    for f in fx:
        print(f"fixture {f['row']}: {'PASS' if f['ok'] else 'FAIL ' + f['detail']}"
              + (f"; v1.3: {f['v13']}" if "v13" in f else f"; actions {f.get('action')}"))
    print(f"fixtures: {len(fx)} C1R rows, {len(fx) - len(bad)} pass")
    meta["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "packs": packs, "fixtures_c1r": fx}, fh, indent=1)
    print(json.dumps(meta))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
