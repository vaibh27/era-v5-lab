"""Write ../clean.py from ../sheets/specv1_3.md: one function per disease code, each rule's code unchanged, and one
scope table at the top that says which packs each rule applies to.

  python -I build_clean.py [--sheet ../sheets/specv1_3.md] [--out ../clean.py]

The default sheet is the spec v1.3 sheet. spec v1.1 (../../spec_v1_1/sheets/specv1_1.md) and spec v1 are frozen: build from them with --sheet
and their own builders (spec_v1_1/build/, spec_v1/build/), not this copy, which has the v1.3 changes below.

Spec v1.3 (T01 R6) differs from the v1.1 builder in three ways. A card whose family is `shared` belongs to no family: it runs last on
every pack it names, after the family's rules and the shared F1, and the family-overlap check skips it. The packs the v1.1 cleaner did
not know are registered (NO_MEDICINE_PACKS). clean() raises UnknownPackError on a missing or unknown pack_id, and check_packs() says
the same about a list of packs, so a runner can refuse a run before it starts.
The build stamps CLEANER_VERSION (a constant below) into clean.py; the pin that decides what runs is clean.py's sha256.

DA- and DB- rule IDs are accepted. DEFERRED cards use non-executable `python deferred` fences and are inventoried
in DEFERRED_RULES, not emitted as active rules. Indic _PACKS guards are intersected with SPEC_PACKS as well.

While the sheet is frozen, a TSAI ruling is applied here instead, as the DA-B4-009 tag fix is: DEFER_AT_BUILD defers a
rule (DA-A5-002, 28 Nov: NFC only, never NFKC), and DA-B4-001's `{[ ]}` form gets the spaces its `{{ }}` form has.

The sheet has one "## Medicine N — <family> / <code> / `<ID>`" section per rule, each with one python block. A block names
its packs in SPEC_PACKS, and a math block checks its ORIGIN packs too (PACKS); the scope is what both allow. The build
moves those pack IDs into SCOPE and points SPEC_PACKS and PACKS at it, so pack IDs are written once. A document goes to the
family of its pack_id and runs that family's rules in sheet order; a missing or unknown pack_id passes unchanged.

Each rule block goes into its own closure, so helpers with the same name in two blocks do not clash. Prints any string
that indenting a block changed: only a multi-line string can change, and a docstring or a verbose regex does not care.
"""
import argparse, ast, re, sys, textwrap

# The build prints rule IDs and string fragments, which can hold Indic letters. A Windows console is cp1252, so print
# would raise UnicodeEncodeError and stop the build. Write UTF-8, and escape anything the console cannot show.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent
SECTION = re.compile(r"^## Medicine (\d+) — (\w+) / (\w+) / `(D[AB]-[A-H]\d-\d{3})`\n(.*?)(?=^## Medicine \d+ — |\Z)", re.S | re.M)
BLOCK = re.compile(r"^```python(?: deferred)?\n(.*?)^```", re.S | re.M)  # deferred fences are inventory, not harm-runner inputs
CODE_ORDER = ["A1", "A2", "A6", "A4", "A5", "A3", "B1", "B2", "B5", "B3", "E1", "E2", "C3", "C4", "C5", "D4", "E4", "C1", "C2", "D1", "D3", "B4", "E3", "F1"]  # RULES order; each family runs in its own sheet order
SHARED_F1 = "f1_rule.py"  # the shared F1 (TSAI ruling of 31 Oct), in SCOPE under this name: it runs last on the packs of these families
SHARED_F1_FAMILIES = ("code", "math", "sci", "indic")  # code with tree-sitter, math and sci with the prose path (TSAI, 1 Nov), indic with the Indic path. English keeps DA-F1-005
SHARED_F1_ONLY = ("cadj-commits",)  # code-adjacent packs: no medicine of their own; the shared F1 masks e-mail addresses only (24 Nov 2026). cadj-notebooks, cadj-stackexchange: deferred, see f1_rule.py
SHARED_CARD_FAMILY = "shared"  # a card with this family belongs to no family: it runs last on every pack it names (DA-E3-005, keys)
# Packs the v1.1 cleaner did not know. They have no medicine of their own yet, so only the shared cards run on them (T01 R6, 4 Dec 2026).
EVERY_PACK = frozenset({"<every pack of the table>"})  # what rules() gives a shared card that says SPEC_PACKS = EVERY_PACK; build() replaces it
NO_MEDICINE_PACKS = {"cadj-notebooks": "code-adjacent", "cadj-stackexchange": "code-adjacent", "ind-ml-fw2": "indic", "ind-or-fw2": "indic",
                     "ind-ta-fw2": "indic", "ind-ta-sangraha-s": "indic"}
SHARED_F1_ONLY_FAMILY = "code-adjacent"  # their family: an empty pipeline in _PIPELINES, so every _FAMILY value is a _PIPELINES key
CLEANER_VERSION = "1.3"  # spec v1.3 = spec v1.2 (sheet v1.1 + TSAI 3 Dec ruling, shared F1 option B) + keys on every pack, unknown packs refused (T01 R6). What runs is decided by the sha256 pin
MUST_KEEP = {"DA-F1-005": "english"}  # the instructor's F1 rule: on every pack of its family, never left out
# TSAI rulings that defer a rule while the sheet is frozen: the card stays as it is, and the build inventories the rule in
# DEFERRED_RULES instead of emitting it. Move each one to its card's STATUS and DEFER_REASON when the sheet is unfrozen.
DEFER_AT_BUILD = {
    "DA-A5-002": "TSAI 28 Nov 2026 (lab rule 2, #915): Unicode NFC only, never NFKC; its ligature and fullwidth-to-ASCII "
                 "folds are NFKC folds",
}


def literal(b, name, rid):
    """The value of the one-line assignment name = <literal> in a block."""
    lines = re.findall(rf"^{name} = (.*?)(?:\s+#.*)?$", b, re.M)
    assert len(lines) == 1, f"{rid}: {len(lines)} lines set {name}"
    return ast.literal_eval(lines[0])


def rules(sheet, include_deferred=False):
    out = []
    source = sheet.read_text(encoding="utf-8")
    sections = SECTION.findall(source)
    assert len(sections) == len(re.findall(r"^## Medicine ", source, re.M)), "unsupported medicine heading"
    for n, family, code, rid, body in sections:
        blocks = BLOCK.findall(body)
        assert len(blocks) == 1, f"medicine {n} ({rid}): {len(blocks)} python blocks"
        b = textwrap.dedent(blocks[0])
        assert re.search(rf'^RULE_ID = "{rid}"$', b, re.M) and re.search(rf'^CODE = "{code}"$', b, re.M), f"medicine {n}: block does not match its heading {code} {rid}"
        if re.search(r"^SPEC_PACKS = EVERY_PACK$", b, re.M):  # a shared card: every pack of the table, which build() knows
            assert family == SHARED_CARD_FAMILY, f"{rid}: only a shared card may say SPEC_PACKS = EVERY_PACK"
            packs = EVERY_PACK
        else:
            packs = set(literal(b, "SPEC_PACKS", rid))
        b = re.sub(r"^SPEC_PACKS = .*$", f'SPEC_PACKS = SCOPE["{rid}"]', b, flags=re.M)
        if re.search(r"^PACKS = ", b, re.M):  # a math block: its own ORIGIN packs, inside the SPEC_PACKS guard
            assert re.search(r'^PACKS = set\(ORIGIN\.split\(", "\)\)', b, re.M), f"{rid}: PACKS is not set(ORIGIN.split(...))"
            packs &= set(literal(b, "ORIGIN", rid).split(", "))
            b = re.sub(r"^PACKS = .*$", f'PACKS = SCOPE["{rid}"]  # the math packs share the "en" tag, so the pack is checked too', b, flags=re.M)
        if re.search(r"^_PACKS = ", b, re.M):
            assert re.search(r'^_PACKS = frozenset\(ORIGIN\.split\(", "\)\)', b, re.M), f"{rid}: unsupported Indic pack guard"
            packs &= set(literal(b, "ORIGIN", rid).split(", "))
            b = re.sub(r"^_PACKS = .*$", f'_PACKS = SCOPE["{rid}"]', b, flags=re.M)
        assert packs, f"{rid}: applies to no pack"
        for line in b.split("\n"):  # pack IDs come only from SCOPE
            assert "pack_id" not in line or re.search(r'doc\.get\("pack_id"\) not in (SPEC_PACKS|PACKS|_PACKS)\b', line), f"{rid}: reads pack_id outside the guard: {line.strip()}"
        if family == "code" and rid == "DA-B4-009":  # <EMAIL> is the tag TSAI asks for, so B4 must not rewrite it. Move this to the sheet when the team agrees.
            assert b.count('"<EMAIL>": "user@example.com", ') == 1
            b = b.replace('"<EMAIL>": "user@example.com", ', "")
        if family == "math" and rid == "DA-B4-001":  # TSAI 28 Nov (#911): the {[ ]} form needs spaces inside, as the {{ }} form does, so LaTeX groups such as i^{[j]} are kept. Move this to the sheet when it is unfrozen.
            assert b.count(r"\{\[\s*\w+\s*\]\}") == 1
            b = b.replace(r"\{\[\s*\w+\s*\]\}", r"\{\[\s+\w+\s+\]\}")
        b = re.sub(r"^AUTHOR = .*\n", "", b, flags=re.M)  # the sheet keeps it for medicine_conflicts.py; the cleaner has no use for it
        status = literal(b, "STATUS", rid) if re.search(r"^STATUS = ", b, re.M) else "CANDIDATE"
        assert status in {"CANDIDATE", "APPROVED", "DEFERRED"}, f"{rid}: unsupported status {status}"
        assert ('```python deferred\n' in body) == (status == "DEFERRED"), f"{rid}: status and executable fence disagree"
        reason = literal(b, "DEFER_REASON", rid) if status == "DEFERRED" else None
        assert status != "DEFERRED" or reason, f"{rid}: deferred rule needs a reason"
        if rid in DEFER_AT_BUILD:  # a TSAI ruling while the sheet is frozen (DEFER_AT_BUILD)
            assert status != "DEFERRED", f"{rid}: deferred in the sheet already; drop it from DEFER_AT_BUILD"
            status, reason = "DEFERRED", DEFER_AT_BUILD[rid]
        suffix = rid[3:] if rid.startswith("DA-") else rid.lower()
        out.append(dict(n=int(n), id=rid, code=code, family=family, packs=packs, status=status, reason=reason,
                        name=f"_{family}_{suffix.lower().replace('-', '_')}", src=b.rstrip()))
    assert [r["n"] for r in out] == list(range(1, len(out) + 1)), "medicine sections are not numbered 1, 2, 3, ..."
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids)), "two medicines share an ID"
    return out if include_deferred else [r for r in out if r["status"] != "DEFERRED"]


def strings(node): return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def factory(r, sheet):
    body = textwrap.indent(r["src"], "    ")
    text = f'@cache\ndef {r["name"]}():\n    # {r["id"]}, {sheet}, medicine {r["n"]} ({r["family"]})\n{body}\n    return medicine\n'
    a, b = strings(ast.parse(r["src"])), strings(ast.parse(text))
    changed = [x for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or changed:
        print(r["id"], r["family"], "strings changed:", len(changed), [x[:40] for x in changed])
    return text


def scope_line(key, packs, note):
    return f'    "{key}": frozenset({{{", ".join(f"{chr(34)}{p}{chr(34)}" for p in sorted(packs))}}}),  # {note}\n'


SHARED = """
_shared_f1 = f1


@cache
def _shared_f1_rule():
    # the shared F1, spec_v1/tools/f1_rule.py: the TSAI F1 ruling of 31 Oct. It has no pack guard of its own, so _run applies SCOPE
    return _shared_f1
"""
RUN = """

def _run(doc, *factories):
    \"\"\"Run the rules in order: a drop ends the document, a fix passes its text on. A rule runs only on the packs SCOPE gives it.\"\"\"
    d = dict(doc)
    for make in factories:
        if doc.get("pack_id") not in SCOPE[_ID[make]]:
            continue
        action, text = make()(d)
        if action == "drop":
            return ("drop", doc["text"])
        d["text"] = text
    return ("fix" if d["text"] != doc["text"] else "keep", d["text"])
"""
CLEAN = """

class UnknownPackError(ValueError):
    \"\"\"A document's pack_id, or a pack in a list, is not in the cleaner's table (_FAMILY).\"\"\"


def check_packs(packs):
    \"\"\"Raise UnknownPackError if any pack is missing from the cleaner's table; a runner calls this before it starts.\"\"\"
    unknown = sorted({p for p in packs if p not in _FAMILY}, key=str)
    if unknown:
        raise UnknownPackError(f"{len(unknown)} pack(s) not in the cleaner's table: {', '.join(map(str, unknown))}")


def clean(doc):
    \"\"\"The whole pipeline for one document: its pack's family in sheet order, then the shared F1 (code, math, sci and Indic packs;
    e-mail addresses only on cadj-commits), then the shared cards (keys, every pack).
    A missing or unknown pack_id raises UnknownPackError: nothing passes through uncleaned.\"\"\"
    check_packs([doc.get("pack_id")])
    return _run(doc, *_PIPELINES[_FAMILY[doc["pack_id"]]], _shared_f1_rule, *_SHARED)
"""


def build(sheet, dest):
    inventory = rules(sheet, include_deferred=True)
    rs = [r for r in inventory if r["status"] != "DEFERRED"]
    shared_cards = [r for r in rs if r["family"] == SHARED_CARD_FAMILY]  # DA-E3-005: no family, runs last on every pack it names
    families = {}
    for r in rs:
        if r["family"] != SHARED_CARD_FAMILY:
            families.setdefault(r["family"], []).append(r)
    family_packs = {f: set().union(*(r["packs"] for r in x)) for f, x in families.items()}
    for f, packs in family_packs.items():
        others = set().union(*(p for g, p in family_packs.items() if g != f))
        assert not packs & others, f"{sorted(packs & others)} in two families"
    for rid, fam in MUST_KEEP.items():
        r = next((r for r in rs if r["id"] == rid), None)
        assert r and r["code"] == "F1" and r["packs"] == family_packs[fam], f"{rid} must be in the sheet, under F1, on every {fam} pack"
    assert not set(SHARED_F1_FAMILIES) & set(MUST_KEEP.values()), "a family with its own required F1 must not get the shared F1"
    assert not set(SHARED_F1_ONLY) & set().union(*family_packs.values()), "a code-adjacent pack also has medicines"
    f1_packs = set().union(*(family_packs[f] for f in SHARED_F1_FAMILIES)) | set(SHARED_F1_ONLY)
    ruled = set().union(*family_packs.values()) | set(SHARED_F1_ONLY)
    assert not ruled & set(NO_MEDICINE_PACKS), f"{sorted(ruled & set(NO_MEDICINE_PACKS))} listed in NO_MEDICINE_PACKS but a rule runs on them"
    assert set(NO_MEDICINE_PACKS.values()) <= set(families) | {SHARED_F1_ONLY_FAMILY}, "a NO_MEDICINE_PACKS family has no pipeline"
    table = ruled | set(NO_MEDICINE_PACKS)  # every pack clean() knows
    assert shared_cards, "the sheet has no shared card: keys would not be masked"
    for r in shared_cards:
        if r["packs"] is EVERY_PACK:
            r["packs"] = table
        assert r["packs"] == table, f"{r['id']}: a shared card must cover every pack of the table; missing {sorted(table - r['packs'])}, extra {sorted(r['packs'] - table)}"
    codes = [c for c in CODE_ORDER if c != "F1" and any(r["code"] == c for r in rs)]
    codes += sorted({r["code"] for r in rs} - set(CODE_ORDER))
    if any(r["code"] == "F1" for r in rs):
        codes.append("F1")
    assert codes[-1] == "F1", "F1 must be the last disease code"
    out = ['"""Spec v1 cleaning: one function per disease code, and clean(doc) to run them in order. GENERATED by spec_v1/tools/build_clean.py from\n'
           f"spec_v1/sheets/{sheet.name}: change the sheet, not this file.\n\n"
           "doc is {doc_id, text, url, lang_label, pack_id}. Each function returns (action, text), action being keep, fix or drop.\n"
           "SCOPE says which packs each rule applies to; on any other pack, or without a pack_id, a rule does nothing.\n"
           f"Families: {', '.join(f'{f} ({len(p)} packs, {len(families[f])} rules)' for f, p in family_packs.items())}.\n"
           f"Shared cards (no family, last on every pack): {', '.join(r['id'] for r in shared_cards)}.\n"
           '"""\n'
           "import re\nfrom functools import cache\n\n"
           f'CLEANER_VERSION = "{CLEANER_VERSION}"  # the cleaner version; the pin that decides what runs is its sha256 in pipeline/clean.json\n\n'
           "# The packs each rule applies to: SPEC_PACKS in the sheet (and a math rule's own ORIGIN packs). Each rule reads its entry.\n"
           "SCOPE = {\n"]
    out += [scope_line(r["id"], r["packs"], f'{r["family"]} {r["code"]}, medicine {r["n"]}') for r in rs]
    out.append(scope_line(SHARED_F1, f1_packs, f"the shared F1, spec_v1/tools/f1_rule.py: {', '.join(SHARED_F1_FAMILIES)} packs, "
                                               f"and e-mail addresses only on {', '.join(SHARED_F1_ONLY)}, last"))
    out.append("}\n\n\n")
    deferred = {r["id"]: r["reason"] for r in inventory if r["status"] == "DEFERRED"}
    out.append(f"DEFERRED_RULES = {deferred!r}  # documented candidates excluded from execution\n\n")
    out += [factory(r, sheet.name) + "\n" for r in rs]
    out.append((HERE / "f1_rule.py").read_text(encoding="utf-8").rstrip() + "\n\n")
    out.append(SHARED)
    out.append('\n\n_RULE = {  # rule ID -> its factory, in sheet order\n' + "".join(f'    "{r["id"]}": {r["name"]},\n' for r in rs)
               + f'    "{SHARED_F1}": _shared_f1_rule,\n}}\n_ID = {{make: rid for rid, make in _RULE.items()}}\n')
    out.append(RUN)
    for code in codes:
        # the family rules of this code, then the shared F1, then the shared cards of this code: the order clean() runs them in
        names = ([r["name"] for r in rs if r["code"] == code and r["family"] != SHARED_CARD_FAMILY] + (["_shared_f1_rule"] if code == "F1" else [])
                 + [r["name"] for r in shared_cards if r["code"] == code])
        out.append(f'\n\ndef {code.lower()}(doc):\n    return _run(doc, {", ".join(names)})\n')
    out.append("\n\nRULES = {" + ", ".join(f'"{c}": {c.lower()}' for c in codes) + "}  # disease code -> function, the form harm_test.py reads\n")
    out.append("# each family's rules in sheet order; clean() runs the shared F1, then the shared cards, after them\n_PIPELINES = {\n")
    out += [f'    "{f}": ({", ".join(r["name"] for r in x)},),\n' for f, x in families.items()]
    out.append(f'    "{SHARED_F1_ONLY_FAMILY}": (),  # no rules of their own: clean() runs only the shared F1\n')
    out.append("}\n_FAMILY = {pack: family for family, rules in _PIPELINES.items() for make in rules for pack in SCOPE[_ID[make]]}  # pack_id -> family\n")
    out.append(f"_FAMILY.update({dict.fromkeys(SHARED_F1_ONLY, SHARED_F1_ONLY_FAMILY)!r})  # no rules of their own: only the shared F1 (e-mail addresses)\n")
    out.append(f"_FAMILY.update({NO_MEDICINE_PACKS!r})  # registered, no medicine of their own: only the shared cards run on them\n")
    out.append(f"_SHARED = ({', '.join(r['name'] for r in shared_cards)},)  # the shared cards, after the shared F1\n")
    out.append(CLEAN)
    dest.write_text("".join(out), encoding="utf-8", newline="\n")
    print(f"{dest.name}: rules {len(rs)} ({len(shared_cards)} shared) + shared F1 |", ", ".join(f"{f} {len(x)} rules on {len(family_packs[f])} packs" for f, x in families.items()),
          "| functions:", len(codes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=SPEC / "sheets" / "specv1_3.md")
    ap.add_argument("--out", type=Path, default=SPEC / "clean.py")
    args = ap.parse_args()
    build(args.sheet, args.out)
