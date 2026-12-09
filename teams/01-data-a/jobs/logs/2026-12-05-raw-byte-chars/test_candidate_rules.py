"""CPU tests for candidate_rules.py (C1R, C1R2, NNBSP).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_candidate_rules.py
"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[4] / "teams" / "01-data-a" / "harmtest"))
import candidate_rules as cr  # noqa: E402
import harm_test as ht  # noqa: E402


@pytest.mark.parametrize("text, fixed", [
    ("a \u00e2\u0080\u009d b", "a \u201d b"),                    # E2 80 9D read as Latin-1: the right double quote
    ("a \u00e2\u20ac\u009d b", "a \u201d b"),                    # the same read as cp1252, 0x9D let through
    ("\u00c3\u0089cole", "\u00c9cole"),                          # C3 89: E acute
    ("x \u00f0\u009f\u0098\u0080 y", "x \U0001F600 y"),          # a four-byte sequence
    ("\u00e2\u0080\u0093 and \u00e2\u0080\u0099", "\u2013 and \u2019"),   # each sequence on its own
])
def test_c1_sequences_are_repaired_whole(text, fixed):
    assert cr.c1_repair(text) == ("fix", fixed)
    assert cr.c1_repair_document(text) == ("fix", fixed)


@pytest.mark.parametrize("text", [
    "\u00e2\u20ac\u2122",            # no C1 control: DA-A3-001's case, not this rule's
    "don\u0092t",                    # a lone C1 control: not a sequence
    "\u00e2\u0080x",                 # a lead without the continuation bytes it needs
    "\u00e0\u0080\u0080",            # E0 80 80: an overlong form, not UTF-8
    "\u00c2\u0085",                  # C2 85 decodes to U+0085, a C1 control again
    "caf\u00e9 \u00e0 la carte",     # Latin-1 letters, no C1 control
    "plain text",
])
def test_c1_left_as_it_is(text):
    assert cr.c1_repair(text) == ("keep", text)
    assert cr.c1_repair_document(text) == ("keep", text)


def test_only_the_broken_sequence_changes():
    text = "na\u00efve \u00e2\u0080\u009cquote\u00e2\u0080\u009d \u00d7 2"
    assert cr.c1_repair(text) == ("fix", "na\u00efve \u201cquote\u201d \u00d7 2")


def shown_as(s, reading):
    """s as UTF-8 bytes, each byte as `reading` shows it (a byte it leaves undefined: the code point of that number)."""
    out = []
    for b in s.encode("utf-8"):
        try:
            out.append(bytes([b]).decode(reading))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


@pytest.mark.parametrize("char, reading", [
    (chr(0x1D465), "iso8859_7"),     # mathematical italic x, F0 9D 91 A5: starts with U+03C0 read as Greek
    (chr(0x2212), "iso8859_7"),      # minus sign, E2 88 92: starts with U+03B2
    (chr(0x1D44E), "cp874"),         # mathematical italic a, read as Thai
    (chr(0x2019), "cp874"),          # right single quote, E2 80 99: U+0E42, U+20AC, U+0099
])
def test_greek_and_thai_readings_are_repaired(char, reading):
    text = "let " + shown_as(char, reading) + " = 2"
    assert cr.C1.search(text)
    assert cr.c1_repair(text) == ("fix", "let " + char + " = 2")
    assert cr.c1_repair_document(text) == ("fix", "let " + char + " = 2")


def test_each_pass_is_counted_by_its_reading():
    text = shown_as(chr(0x201D), "latin-1") + shown_as(chr(0x1D465), "iso8859_7") + shown_as(chr(0x2019), "cp874")
    new, met = cr.c1_repair_steps(text)
    assert new == chr(0x201D) + chr(0x1D465) + chr(0x2019)
    assert [(r, out) for r, _, out in met] == [("cp1252", chr(0x201D)), ("iso8859_7", chr(0x1D465)),
                                               ("cp874", chr(0x2019))]


@pytest.mark.parametrize("text", [
    chr(0xE0080).encode("utf-8").decode("latin-1"),   # decodes to an unassigned code point
    shown_as(chr(0x2014), "cp874"),                  # em dash read as Thai holds no C1 control
    "".join(map(chr, (0x3B1, 0x3B2, 0x3B3, 0x20, 0xE42, 0xE01))),    # Greek and Thai letters, no C1 control
])
def test_other_readings_left_as_they_are(text):
    assert cr.c1_repair(text) == ("keep", text)
    assert cr.c1_repair_document(text) == ("keep", text)


LE, THETA, DEGREE = chr(0x2264), chr(0x3B8), chr(0xB0)
THAI_WORD = "".join(map(chr, (0xE2A, 0xE01, 0xE25)))          # a real Thai word: so ko lo


def test_c1r2_finishes_a_document_c1r_found_broken():
    s = "0" + LE + THETA + LE + "90" + DEGREE                 # only the two signs hold a C1 control as Thai shows them
    text = shown_as(s, "cp874")
    half = "0" + LE + shown_as(THETA, "cp874") + LE + "90" + shown_as(DEGREE, "cp874")
    assert cr.c1_repair(text) == ("fix", half)
    assert cr.c1_repair_document(text) == ("fix", s)
    parts, failed = cr.c1_repair_document_parts(text)
    assert [(r, c1) for _, (r, _, c1) in (p for p in parts if p[1])] == [("cp874", True), ("cp874", False),
                                                                        ("cp874", True), ("cp874", False)]
    assert failed == []


@pytest.mark.parametrize("text", [shown_as(THETA + DEGREE, "cp874"), THAI_WORD, "x " + THAI_WORD])
def test_c1r2_needs_a_c1_repair_in_the_document(text):
    assert cr.c1_repair_document(text) == ("keep", text)


def test_c1r2_changes_real_thai_in_a_mixed_document():
    # the risk of option 2: SO SUEA and KO KAI are the bytes CA A1 in cp874, a UTF-8 lead and continuation (U+02A1), so
    # a real Thai word in a document that also holds a broken sign is changed
    text = shown_as(LE, "cp874") + " " + THAI_WORD
    assert cr.c1_repair(text) == ("fix", LE + " " + THAI_WORD)
    assert cr.c1_repair_document(text) == ("fix", LE + " " + chr(0x2A1) + chr(0xE25))


def test_c1r2_does_not_read_a_repair_again():
    rquote = chr(0x2019)
    text = chr(0xE23) + shown_as(rquote, "latin-1") + shown_as(LE, "cp874")
    assert cr.decode(chr(0xE23) + rquote, "cp874") == chr(0xD2)   # what reading the repaired quote again would give
    assert cr.c1_repair(text) == ("fix", chr(0xE23) + rquote + LE)
    assert cr.c1_repair_document(text) == ("fix", chr(0xE23) + rquote + LE)


def test_nnbsp_becomes_a_space_and_nothing_else():
    assert cr.nnbsp_to_space("10\u202fkm, \u00ab\u202foui\u202f\u00bb\u00a0!") == ("fix", "10 km, \u00ab oui \u00bb\u00a0!")
    assert cr.nnbsp_to_space("no narrow space\u00a0here") == ("keep", "no narrow space\u00a0here")


def test_harm_test_finds_and_runs_the_rules():
    ns = {"RULES": cr.RULES}
    assert ht.find_rule(ns, "C1R") is cr.c1_repair and ht.find_rule(ns, "NNBSP") is cr.nnbsp_to_space
    assert ht.find_rule(ns, "C1R2") is cr.c1_repair_document
    changed, dropped, errors = ht.run_rule(cr.c1_repair, {"a": "x \u00e2\u0080\u009d", "b": "plain"}, 5.0)
    assert (changed, dropped, errors) == (["a"], [], [])
