"""Tests of cleaner v1.4 (spec_v1_4/clean.py): cleaner v1.3 with the 11 non-parquet packs of the source list registered, and
the v1.4 cards: the e-mail card DA-F1-007 narrowed with TSAI's option A (#1449), U+202F to a plain space on the English,
math and science packs (#1463), and broken UTF-8 with a C1 control repaired on the English and math packs (#1463, option 1,
protected).

Keys and addresses are built at run time from pieces, so none sits in the repository.
Run: python -m pytest teams/01-data-a/spec_v1_4/tests -q
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[2]
REPO = TEAM.parents[1]
V14 = TEAM / "spec_v1_4"
V13 = TEAM / "spec_v1_3"
V13_PIN = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"  # pipeline/clean.json and the run of record
V14_PIN = "5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9"  # cleaner v1.4 as pinned by #1558; frozen since the move to v1.5
NON_PARQUET = REPO / "teams" / "02-data-b" / "supply" / "non_parquet_v1.csv"
ELEVEN = {
    "ind-pa-indiccorp": "indic", "ind-as-indiccorp": "indic", "ind-ne-indiccorp": "indic", "ind-mai-indiccorp": "indic",
    "ind-gom-indiccorp": "indic", "ind-doi-indiccorp": "indic", "ind-brx-indiccorp": "indic",
    "code-swallow-code-v2": "code", "code-opc-annealing": "code", "math-swallow-math-v2": "math", "sci-pes2o": "sci",
}
REGISTERED = {  # the 27 packs of the registration PR (7 Dec 2026): the new Indic languages' FineWeb-2 and Sangraha packs, and five more
    **{f"ind-{lang}-fw2": "indic" for lang in ("as", "brx", "doi", "gom", "mai", "mni", "ne", "pa")},
    **{f"ind-{lang}-sangraha-{kind}": "indic" for lang, kind in (
        ("as", "s"), ("as", "u"), ("as", "v"), ("brx", "v"), ("doi", "v"), ("gom", "v"), ("mai", "v"), ("mni", "v"),
        ("ne", "s"), ("ne", "u"), ("ne", "v"), ("pa", "s"), ("pa", "u"), ("pa", "v"))},
    "code-ling-coder-sqa": "code", "code-stack-v3": "code", "en-finephrase": "english", "en-smollm-cosmopedia-v2": "english",
    "math-open-web-math": "math",
}
ADDED = {**ELEVEN, **REGISTERED}  # every pack v1.4 knows and v1.3 does not
SHARED_CARDS = ("DA-E3-005", "DA-F1-007")  # keys, e-mail addresses: every pack of the table
NNBSP_CARDS = {"DA-A1-007": "english", "DA-A1-008": "math", "DA-A1-009": "sci"}  # U+202F to a plain space, and their family
C1_CARDS = {"DA-A3-003": "english", "DA-A3-004": "math"}  # the C1 repair (#1463, option 1, protected), and their family
CARDS = {**C1_CARDS, **NNBSP_CARDS}  # the v1.4 cards added
REPLACED = {"DA-F1-007": "_shared_f1_007"}  # the v1.4 card that replaces v1.3's card of the same ID, and its function
FACTORY = re.compile(r"^@cache\ndef (\w+)\(\):\n(.*?)(?=^\S)", re.S | re.M)  # a rule's function, to the next line in column 0


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def doc(pack, text, lang="en"):
    return {"doc_id": "d", "text": text, "url": "", "lang_label": lang, "pack_id": pack}


@pytest.fixture(scope="module")
def c():
    return load(V14 / "clean.py", "clean_v14")


@pytest.fixture(scope="module")
def old():
    return load(V13 / "clean.py", "clean_v13")


# --- the file -----------------------------------------------------------------------------------------------------------
def test_clean_py_is_what_the_builder_makes_from_the_v1_3_sheet_and_the_v1_4_cards(tmp_path):
    builder = load(V14 / "build" / "build_clean.py", "build_clean_v14").builder()
    out = tmp_path / "clean.py"
    with contextlib.redirect_stdout(io.StringIO()):
        builder.build(V13 / "sheets" / "specv1_3.md", out)
    assert out.read_bytes() == (V14 / "clean.py").read_bytes(), "spec_v1_4/clean.py is out of date: rebuild it"


def test_spec_v1_3_and_its_cleaner_are_untouched():
    assert sha256(V13 / "clean.py") == V13_PIN


def test_spec_v1_4_cleaner_is_frozen():
    # pipeline/clean.json pins cleaner v1.5 since #1590/#1605; cleaner v1.4 is checked by its own frozen sha256, as v1.3 by V13_PIN
    assert sha256(V14 / "clean.py") == V14_PIN != V13_PIN


def test_the_pipeline_settings_and_the_stream_pin_agree():
    """pipeline/clean.json and cleaner_sha256 in teams/02-data-b/pipeline/pins_v1.json name the same cleaner by its sha256."""
    settings = json.loads((TEAM / "pipeline" / "clean.json").read_text(encoding="utf-8"))
    assert settings["clean_sha256"] == sha256(REPO / settings["clean"])
    pins = json.loads((REPO / "teams" / "02-data-b" / "pipeline" / "pins_v1.json").read_text(encoding="utf-8"))["pins"]
    assert pins["cleaner_sha256"] == settings["clean_sha256"]


def test_the_eleven_are_in_the_shards_pack_table_with_their_family_as_domain():
    packs = json.loads((TEAM / "shards" / "pack_table.json").read_text(encoding="utf-8"))["packs"]
    assert {p: packs[p]["domain"] for p in ADDED} == ADDED


def test_the_version_is_1_4(c):
    assert c.CLEANER_VERSION == "1.4"


def test_every_rule_function_of_v1_3_but_the_e_mail_card_is_in_v1_4_byte_for_byte_and_only_the_cards_are_added():
    a = dict(FACTORY.findall((V13 / "clean.py").read_text(encoding="utf-8")))
    b = dict(FACTORY.findall((V14 / "clean.py").read_text(encoding="utf-8")))
    replaced = set(REPLACED.values())
    assert {name: b.get(name) for name in a if name not in replaced} == {name: x for name, x in a.items() if name not in replaced}
    assert all(name in b and b[name] != a[name] for name in replaced)
    added = sorted(set(b) - set(a))
    assert added == ["_english_a1_007", "_english_a3_003", "_math_a1_008", "_math_a3_004", "_sci_a1_009"]
    assert all("specv1_4_cards.md" in b[name].split("\n")[0] for name in added + sorted(replaced))


def test_outside_its_rule_functions_clean_py_differs_from_v1_3_only_in_these_lines():
    a = FACTORY.sub("", (V13 / "clean.py").read_text(encoding="utf-8")).split("\n")
    b = FACTORY.sub("", (V14 / "clean.py").read_text(encoding="utf-8")).split("\n")
    cards = [x for x in b if x.startswith(tuple(f'    "{rid}": ' for rid in CARDS))]  # their SCOPE and _RULE lines
    b = [x for x in b if x not in cards]
    assert len(cards) == 2 * len(CARDS) and len(a) == len(b)
    starts = ("Families: ", "CLEANER_VERSION = ", '    "DA-E3-005": ', '    "DA-F1-007": ', "_FAMILY.update({'cadj-notebooks'",
              '    "english": (', '    "math": (', '    "sci": (', "    return _run(doc, _code_a1_001, ",
              "    return _run(doc, _english_a3_00")
    changed = [next((s for s in starts if x.startswith(s) and y.startswith(s)), x[:60]) for x, y in zip(a, b) if x != y]
    assert sorted(changed) == sorted(starts), changed  # one line each, and no other line


# --- the table ----------------------------------------------------------------------------------------------------------
def test_the_eleven_are_the_non_parquet_rows_that_v1_3_does_not_know(old):
    with NON_PARQUET.open(encoding="utf-8", newline="") as f:
        non_parquet = [r["pack_id"] for r in csv.DictReader(f)]
    assert [p for p in non_parquet if p not in old._FAMILY] == list(ELEVEN)


def test_the_table_is_v1_3s_38_packs_the_eleven_and_the_registered(c, old):
    assert set(c._FAMILY) == set(old._FAMILY) | set(ADDED) and len(c._FAMILY) == 76 and not set(ADDED) & set(old._FAMILY)
    assert len(ADDED) == 38 and not set(ELEVEN) & set(REGISTERED)
    assert all(c._FAMILY[p] == old._FAMILY[p] for p in old._FAMILY)  # no pack changed family
    assert {p: c._FAMILY[p] for p in ADDED} == ADDED


def test_only_the_shared_cards_run_on_the_added_packs(c):
    for rid, packs in c.SCOPE.items():
        if rid in SHARED_CARDS:
            assert packs == frozenset(c._FAMILY), rid
        else:
            assert not set(ADDED) & packs, rid


def test_every_rule_and_pipeline_is_as_in_v1_3_apart_from_the_eleven_and_the_cards(c, old):
    assert [rid for rid in c.SCOPE if rid not in CARDS] == list(old.SCOPE)
    assert {rid: packs - set(ADDED) for rid, packs in c.SCOPE.items() if rid not in CARDS} == old.SCOPE
    names = lambda m: {f: [r.__name__ for r in rules if m._ID[r] not in CARDS] for f, rules in m._PIPELINES.items()}  # noqa: E731
    assert names(c) == names(old)
    assert [f.__name__ for f in c._SHARED] == [f.__name__ for f in old._SHARED] == ["_shared_e3_005", "_shared_f1_007"]
    assert c.DEFERRED_RULES == old.DEFERRED_RULES and list(c.RULES) == list(old.RULES)


# --- the eleven are cleaned, not refused --------------------------------------------------------------------------------
@pytest.mark.parametrize("pack", sorted(ADDED))
def test_v1_3_refuses_the_pack_and_v1_4_cleans_it(c, old, pack):
    with pytest.raises(old.UnknownPackError):
        old.clean(doc(pack, "Some text."))
    c.check_packs([pack])
    assert c.clean(doc(pack, "Some text.")) == ("keep", "Some text.")


@pytest.mark.parametrize("pack", sorted(ADDED))
def test_a_key_and_an_address_are_masked_on_each_added_pack(c, pack):
    key = "AK" + "IA" + "A1B2C3D4E5F6G7H8"
    address = "info" + "@" + "acme-corp.com"
    action, out = c.clean(doc(pack, f"Some text here.\n{key}\nWrite to {address} today.\nEnd of the document."))
    assert action == "fix" and key not in out and address not in out, out
    assert "<SECRET>" in out and "<EMAIL>" in out, out


def test_an_unknown_pack_is_still_refused(c):
    with pytest.raises(c.UnknownPackError, match="not in the cleaner's table"):
        c.clean(doc("ind-xx-indiccorp", "Some text."))
    c.check_packs(sorted(c._FAMILY))


def test_text_is_cleaned_as_in_v1_3_on_every_pack_v1_3_knew(c, old):
    texts = ["Call us on 020 7946 0958 about the 12 Baker Street office.", "Dr. A. Kumar, 14 MG Road, Bengaluru 560001, phone 98450 12345.",
             "Subscribe to our newsletter\n", "x = 1\nprint(x)  # a comment\n",
             "Some text here.\n" + "AK" + "IA" + "A1B2C3D4E5F6G7H8" + "\nWrite to " + "info" + "@" + "acme-corp.com today."]
    for pack in sorted(old._FAMILY):
        for text in texts:
            assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), (pack, text)




# --- the v1.4 cards: U+202F becomes a plain space on the English, math and science packs (#1463) -----------------------
NNBSP, ZWNJ, ZWJ = chr(0x202F), chr(0x200C), chr(0x200D)
KSSA = chr(0x0915) + chr(0x094D) + ZWJ + chr(0x0937)  # ka, virama, ZWJ, ssa
NNBSP_TEXTS = [
    f"The fee was 10{NNBSP}000 rupees, paid on 5{NNBSP}May.\nThe school sent a note{NNBSP}: the term starts in June, and the"
    " fee covers books and meals.\nParents can pay in two parts.\nThe office is open from Monday to Friday, and letters can"
    " be sent to the school at any time of the year.\n",
    f"Each student reads one chapter a week.{NNBSP}\nThe teacher{NNBSP}checks the notes on Friday, and the class talks about"
    f" them on Monday.\nThe reading list is on the board, {ZWJ} and {ZWNJ} are kept.\nThe office is open from Monday to"
    " Friday, and letters can be sent to the school at any time of the year.\n",
]


def test_the_c1_card_then_the_u202f_card_run_first_in_their_family_on_the_packs_of_that_family_v1_3_knew(c, old):
    first = {family: [c._RULE[rid] for rid in (*C1_CARDS, *NNBSP_CARDS) if CARDS[rid] == family] for family in NNBSP_CARDS.values()}
    assert [len(rules) for rules in first.values()] == [2, 2, 1]  # english, math: the C1 card, then U+202F; sci: U+202F
    for family, rules in first.items():
        assert list(c._PIPELINES[family][:len(rules)]) == rules, family
    for rid, family in CARDS.items():
        assert c.SCOPE[rid] == frozenset(p for p, f in old._FAMILY.items() if f == family), rid
        assert rid not in old.SCOPE and rid not in c.DEFERRED_RULES, rid


def test_a_card_changes_only_u202f_keeps_the_joiners_and_is_idempotent(c):
    text = f"a{NNBSP}b {KSSA} {chr(0x0930)}{ZWNJ}{chr(0x0941)} c{NNBSP}{NNBSP}d 10{NNBSP}000"
    for rid in NNBSP_CARDS:
        rule = c._RULE[rid]()
        pack = sorted(c.SCOPE[rid])[0]
        action, out = rule(doc(pack, text))
        assert (action, out) == ("fix", text.replace(NNBSP, " ")), rid
        assert (out.count(ZWNJ), out.count(ZWJ)) == (text.count(ZWNJ), text.count(ZWJ)) == (1, 1), rid
        assert rule(doc(pack, out)) == ("keep", out), rid
        assert rule(doc("code-python", text)) == ("keep", text), rid


@pytest.mark.parametrize("text", NNBSP_TEXTS)
def test_u202f_becomes_a_space_on_english_math_and_science_and_every_other_pack_is_as_in_v1_3(c, old, text):
    kept = set()
    for pack, family in sorted(old._FAMILY.items()):
        got = c.clean(doc(pack, text))
        if family in NNBSP_CARDS.values():  # v1.3's result on the mapped text; a drop returns the text as it came in
            action, out = old.clean(doc(pack, text.replace(NNBSP, " ")))
            assert got == (("drop", text) if action == "drop" else ("fix", out)), pack
            if action != "drop":
                assert NNBSP not in got[1], pack
                kept.add(family)
        else:
            assert got == old.clean(doc(pack, text)), pack
    assert kept == set(NNBSP_CARDS.values())


# --- the v1.4 cards: broken UTF-8 with a C1 control is repaired on the English and math packs (#1463, option 1) ----------
def broken(s, reading):
    """s as its UTF-8 bytes read through a one-byte code page; a byte the code page leaves undefined is its own code point."""
    out = []
    for b in s.encode("utf-8"):
        try:
            out.append(bytes([b]).decode(reading))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


RIGHT, LEFT, MATH_X, MATH_H = chr(0x201D), chr(0x201C), chr(0x1D465), chr(0x1D421)  # quotes, math italic x, math bold h
REPAIRED = [  # (text read through a code page, the repair)
    (broken(f"{LEFT}yes{RIGHT}", "latin-1"), f"{LEFT}yes{RIGHT}"),  # Latin-1: each quote gives U+00E2 and two C1 controls
    (broken(RIGHT, "cp1252"), RIGHT),  # cp1252 leaves 0x9D undefined: a C1 control
    (broken(MATH_X, "iso8859_7"), MATH_X),  # Greek: pi, two C1 controls, the drachma sign
    (broken(MATH_H, "cp874"), MATH_H),  # Thai
    (broken(NNBSP, "latin-1"), NNBSP),  # the U+202F card then makes it a space
    (broken(ZWJ, "latin-1"), ZWJ),  # a broken joiner is restored (open with TSAI on #1463)
]
LEFT_AS_IT_IS = [
    broken(chr(0x2019), "cp1252"),  # no C1 control: not repaired (option 2 would)
    "don" + chr(0x92) + "t",  # a C1 control with no lead byte: no sequence; DA-A2-008 deletes it, as in v1.3
    chr(0xC2) + chr(0x85),  # decodes to U+0085, a control character
    chr(0xED) + chr(0xA0) + chr(0x80),  # a surrogate: not strict UTF-8
]


def test_a_c1_card_repairs_each_broken_sequence_as_a_whole_and_leaves_the_rest(c):
    for rid in C1_CARDS:
        rule = c._RULE[rid]()
        pack = sorted(c.SCOPE[rid])[0]
        for text, want in REPAIRED:
            assert rule(doc(pack, f"a {text} b")) == ("fix", f"a {want} b"), (rid, ascii(text))
        for text in LEFT_AS_IT_IS:
            assert rule(doc(pack, f"a {text} b")) == ("keep", f"a {text} b"), (rid, ascii(text))
        mixed = f"{REPAIRED[0][0]} {LEFT_AS_IT_IS[0]} {KSSA} {chr(0x0930)}{ZWNJ}{chr(0x0941)} {REPAIRED[2][0]}"
        action, out = rule(doc(pack, mixed))
        assert out == f"{REPAIRED[0][1]} {LEFT_AS_IT_IS[0]} {KSSA} {chr(0x0930)}{ZWNJ}{chr(0x0941)} {REPAIRED[2][1]}", rid
        assert (out.count(ZWNJ), out.count(ZWJ)) == (mixed.count(ZWNJ), mixed.count(ZWJ)) == (1, 1), rid
        assert rule(doc(pack, out)) == ("keep", out), rid
        for other in ("code-python", "sci-finepdfs", "math-swallow-math-v2", "cadj-commits"):
            assert rule(doc(other, mixed)) == ("keep", mixed), (rid, other)


# R021 of #1463's fixtures (sample v0, en-dclm, document fb9ef791d9f8f1ae): a text garbled more than once. The repair reads the first
# layer only and leaves a lead pair behind, so the document is not repaired and v1.3's action (drop) stands.
R021 = (chr(0xC3) + chr(0x83) + chr(0xE2) + chr(0x80) + chr(0x9A) + chr(0xC3) + chr(0x82) + chr(0xC2) + chr(0xA0) + "...")


def test_a_document_still_broken_after_the_repair_keeps_v1_3s_action_r021(c, old):
    """TSAI's ruling on #1463 (R021): a C1 control or a mojibake lead pair (U+00C3 or U+00C2 and then a C1 control or U+00A0) left
    after the repair: the card repairs nothing in that document. A document v1.3 drops is dropped, as in v1.3."""
    for rid in C1_CARDS:
        rule = c._RULE[rid]()
        pack = sorted(c.SCOPE[rid])[0]
        for text in (R021, R021 + " " + REPAIRED[0][0],  # a repairable sequence next to the leftover: still not repaired
                     chr(0xC3) + chr(0x9D) + chr(0x81),  # the repair leaves U+0081 (#1463's second-run example)
                     REPAIRED[0][0] + " don" + chr(0x92) + "t"):  # a C1 control with no lead byte elsewhere in the text
            assert rule(doc(pack, text)) == ("keep", text), (rid, ascii(text))
    # the whole cleaner: v1.4 gives the answer v1.3 gives on the text as it came in, for the fixture's document and for a
    # longer one in which v1.3 drops it
    filler = " The school sent a note and the fee covers books and meals, and parents can pay in two parts. " * 3
    for pack in sorted(c.SCOPE["DA-A3-003"]) + sorted(c.SCOPE["DA-A3-004"]):
        for text in (R021 + filler, REPAIRED[0][0] + R021 + filler):
            assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), (pack, ascii(text))


def test_a_single_layer_garble_is_repaired_and_kept(c, old):
    for rid in C1_CARDS:
        rule = c._RULE[rid]()
        pack = sorted(c.SCOPE[rid])[0]
        text = "word " + broken(RIGHT, "cp1252") + " and " + broken(MATH_X, "iso8859_7") + " end"
        assert rule(doc(pack, text)) == ("fix", f"word {RIGHT} and {MATH_X} end"), rid


C1_TEXT = ("The school sent a note: " + broken(f"{LEFT}the term starts in June{RIGHT}", "latin-1") + ", and the fee covers"
           " books and meals.\nParents can pay in two parts, of 10" + broken(NNBSP, "latin-1") + "000 rupees each.\nThe"
           " office is open from Monday to Friday, and letters can be sent to the school at any time of the year.\nThe"
           " teacher checks the notes on Friday, and the class talks about them on Monday.\n")


def test_c1_repair_then_v1_3_on_english_and_math_and_every_other_pack_is_as_in_v1_3(c, old):
    repaired = C1_TEXT.replace(broken(LEFT, "latin-1"), LEFT).replace(broken(RIGHT, "latin-1"), RIGHT)
    repaired = repaired.replace(broken(NNBSP, "latin-1"), " ")  # the repair restores U+202F; the U+202F card maps it
    assert repaired != C1_TEXT and not any(0x80 <= ord(ch) <= 0x9F for ch in repaired)
    kept = set()
    for pack, family in sorted(old._FAMILY.items()):
        got = c.clean(doc(pack, C1_TEXT))
        if family in C1_CARDS.values():  # v1.3's result on the repaired text; a drop returns the text as it came in
            action, out = old.clean(doc(pack, repaired))
            assert got == (("drop", C1_TEXT) if action == "drop" else ("fix", out)), pack
            if action != "drop":
                kept.add(family)
        else:
            assert got == old.clean(doc(pack, C1_TEXT)), pack
    assert kept == set(C1_CARDS.values())


# --- DA-F1-007 narrowed with TSAI's option A (#1449): an address at a reserved example name is kept ----------------------
AT = "@"
KEPT = ["email" + AT + "example.com", "firstname.lastname" + AT + "example.org", "info" + AT + "example.com",
        "admin" + AT + "sub.example.net", "jane" + AT + "EXAMPLE.COM", "user" + AT + "host.example", "dev" + AT + "users.test",
        "x" + AT + "site.invalid", "root" + AT + "box.localhost", "12345+octocat" + AT + "users.noreply.github.com"]
MASKED = ["info" + AT + "acme-corp.com", "help" + AT + "uidai.gov.in", "cdr" + AT + "navy.mil", "jane.roe" + AT + "email.com",
          "me" + AT + "test.com", "you" + AT + "domain.com", "a" + AT + "notexample.com", "b" + AT + "example.com.evil.org",
          "c" + AT + "example.co", "d" + AT + "noreply.github.com", "e" + AT + "testing.com"]


def card_parts(module):
    """The e-mail card's pattern and file endings, read from its closures."""
    import inspect
    outer = inspect.getclosurevars(module._shared_f1_007()).nonlocals
    inner = inspect.getclosurevars(outer["medicine_f1"]).nonlocals
    return inner["EMAIL"], inspect.getclosurevars(inner["_mask"]).nonlocals["FILE_END"]


def test_the_e_mail_card_keeps_v1_3s_pattern_file_endings_scope_and_place(c, old):
    assert [(r.pattern, r.flags) for r in card_parts(c)] == [(r.pattern, r.flags) for r in card_parts(old)]
    assert c.SCOPE["DA-F1-007"] == frozenset(c._FAMILY) and c._SHARED[-1] is c._RULE["DA-F1-007"]
    assert "DA-F1-007" not in c.DEFERRED_RULES


@pytest.mark.parametrize("address", KEPT)
def test_an_address_at_a_reserved_example_name_is_kept_by_the_card_on_every_pack(c, address):
    text = f"Write to {address} today, or to {MASKED[0]}."
    for pack in sorted(c._FAMILY):
        action, out = c._RULE["DA-F1-007"]()(doc(pack, text))
        assert (action, out) == ("fix", text.replace(MASKED[0], "<EMAIL>")), (pack, out)


@pytest.mark.parametrize("address", MASKED)
def test_any_other_address_is_masked_by_the_card_on_every_pack(c, address):
    text = f"Write to {address} today."
    for pack in sorted(c._FAMILY):
        assert c._RULE["DA-F1-007"]()(doc(pack, text)) == ("fix", "Write to <EMAIL> today."), pack


def test_the_card_is_idempotent_and_leaves_file_names(c):
    card = c._RULE["DA-F1-007"]()
    text = " ".join(KEPT + MASKED) + " logo" + AT + "2x.png"
    action, out = card(doc("en-dclm", text))
    assert action == "fix" and out.count("<EMAIL>") == len(MASKED) and all(a in out for a in KEPT)
    assert "logo" + AT + "2x.png" in out and card(doc("en-dclm", out)) == ("keep", out)


@pytest.mark.parametrize("address", KEPT)
def test_on_every_pack_v1_3_knew_a_kept_address_changes_only_the_card_s_mask(c, old, address):
    """clean() gives v1.3's output, or v1.3's output with the card's <EMAIL> put back to the address. The second is the
    card's own change; the first is where an older rule decides first (it masks the address, or drops the document)."""
    text = f"Some text here.\nWrite to {address} today.\nEnd of the document."
    kept = set()
    for pack in sorted(old._FAMILY):
        got, ref = c.clean(doc(pack, text)), old.clean(doc(pack, text))
        if got != ref:
            out = ref[1].replace("<EMAIL>", address)
            assert ref[0] != "drop" and ref[1].count("<EMAIL>") == 1 and got == ("fix" if out != text else "keep", out), pack
            kept.add(old._FAMILY[pack])
    assert {"code", "code-adjacent"} <= kept, kept  # no older rule masks an address in prose on these packs
    if address.lower().endswith(("example.com", "example.org", "example.net")):  # FineWeb's placeholders are at these
        assert {"english", "indic"} <= kept, kept


@pytest.mark.parametrize("address", MASKED)
def test_on_every_pack_v1_3_knew_any_other_address_is_cleaned_as_in_v1_3(c, old, address):
    text = f"Some text here.\nWrite to {address} today.\nEnd of the document."
    for pack in sorted(old._FAMILY):
        assert c.clean(doc(pack, text)) == old.clean(doc(pack, text)), pack


@pytest.mark.parametrize("pack", sorted(ADDED))
def test_on_each_of_the_eleven_a_kept_address_stays_and_any_other_is_masked(c, pack):
    text = f"Some text here.\nWrite to {KEPT[0]} or {MASKED[3]} today.\nEnd of the document."
    assert c.clean(doc(pack, text)) == ("fix", text.replace(MASKED[3], "<EMAIL>")), pack
