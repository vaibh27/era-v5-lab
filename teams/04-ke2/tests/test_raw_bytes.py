"""T04 task 3: words that fall into raw bytes (teams/04-ke2/raw_bytes/). CPU, no network, no tokenizer file.

The classification is checked on hand-made byte strings and on the KE2 raw byte table in the repo; the word and character counting is
checked with a stand-in tokenizer whose tokens and offsets are written out by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "raw_bytes"))

import partial_ids as pi
import words_in_bytes as wb

pytestmark = pytest.mark.no_kronecker

KA = "क".encode()  # e0 a4 95
GA = "ग".encode()  # e0 a4 97


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (b"ab", "whole"),
        (KA, "whole"),
        (b"\xe0", "lone_lead"),
        (b"\xa4", "lone_cont"),
        (b"\xff", "lone_never"),
        (KA[:2], "fragment"),
        (KA[1:], "fragment"),
        (b" " + GA[:2], "cut_tail"),
        (KA + GA[:2], "cut_tail"),
        (GA[2:] + KA, "cut_head"),
        (GA[1:] + KA + GA[:1], "cut_both"),
    ],
)
def test_classify(raw, kind):
    assert pi.classify(raw) == kind


def test_split_partial_returns_the_cut_bytes_and_the_whole_characters():
    assert pi.split_partial(GA[1:] + KA + GA[:2]) == (2, "क", 2)
    assert pi.split_partial(b" " + GA[:2]) == (0, " ", 2)
    with pytest.raises(UnicodeDecodeError):
        pi.split_partial(KA + b"\xff" + KA)  # a never-valid byte inside: not a cut


def test_the_raw_table_in_the_repo():
    """Step 1's counts on the p1536 raw table and Team 3's counts (both in the repo)."""
    rep = {}

    def capture(argv):
        import json

        out = Path(argv[-1])
        assert pi.main(argv) == 0
        rep.update(json.loads(out.read_text(encoding="utf-8")))

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        capture(["--json", str(Path(d) / "p.json")])
    assert rep["vocab"] == 131072 and rep["partial_ids"] == 1135
    assert sum(rep["by_kind"].values()) == 1135
    assert rep["by_kind"]["lone_lead"] + rep["by_kind"]["lone_cont"] + rep["by_kind"]["lone_never"] == 128
    assert rep["decode_table_effect"]["partial_ids_with_ufffd"] == 1135  # decode([id]) turns every one into U+FFFD
    assert rep["decode_table_effect"]["partial_ids_colliding"] == 864
    assert rep["decode_table"]["file_sha256"].startswith("b61e511f") and rep["raw_table"]["file_sha256"].startswith("e19a6cae")
    assert rep["raw_table_unique_rows"] == 131072  # the raw table keeps all of them apart
    assert rep["train_text"]["all_tokens"] == 144239593
    assert sum(rep["by_points_at"].values()) == 1135  # every partial id has a script hint (README table)
    never = [d for d in rep["ids"] if d["train_count"] == 0]
    assert rep["train_text"]["partial_ids_never_used"] == len(never) == 210  # TSAI's #1444 check
    assert all(d["train_count"] == 0 for d in rep["ids"] if d["kind"] == "lone_never")  # never-valid bytes cannot occur in text


def test_token_causes_on_the_raw_table():
    causes = wb.token_causes(pi.TABLES / "raw_table_P32.npz")
    assert len(causes) == 1135
    by = {c: sum(1 for k, cc in causes.values() if cc == c) for c in wb.CAUSES}
    assert by["bytes"] == 128 + 493  # lone bytes and fragments
    assert by["space"] + by["chars"] == 420 + 92 + 2
    rows, lens, _ = pi.load_table(pi.TABLES / "raw_table_P32.npz")
    space_lead = next(i for i in causes if pi.row(rows, lens, i) == b" \xe0\xa4")  # a space glued to a Devanagari lead
    assert causes[space_lead] == ("cut_tail", "space")


def test_split_positions():
    assert wb.split_positions("lone_cont", 4, 5) == [4]
    assert wb.split_positions("fragment", 2, 4) == [2, 3]
    assert wb.split_positions("cut_tail", 0, 3) == [2]
    assert wb.split_positions("cut_head", 5, 7) == [5]
    assert wb.split_positions("cut_both", 5, 9) == [5, 8]


class FakeTok:
    """encode_batch returns the ids and character offsets given for each line."""

    def __init__(self, table):
        self.table = table

    def encode_batch(self, lines, add_special_tokens=False):
        return [SimpleNamespace(ids=[t for t, _ in self.table[ln]], offsets=[o for _, o in self.table[ln]]) for ln in lines]


def test_measure_lines_counts_each_cause():
    # ids: 1, 2 whole; 10 lone byte; 11 a space glued to the start of the next character; 12 whole letters plus the start of the
    # next one. Line "ab cd ef": "b" written as raw bytes (10, 10); "c" started by the space token (11) and ended by a lone byte;
    # "f" started inside the letter token 12 (holding "e") and ended by a lone byte.
    causes = {10: ("lone_cont", "bytes"), 11: ("cut_tail", "space"), 12: ("cut_tail", "chars")}
    line = "ab cd ef"
    tok = FakeTok({line: [(1, (0, 1)), (10, (1, 2)), (10, (1, 2)), (11, (2, 4)), (10, (3, 4)), (2, (4, 5)),
                          (12, (5, 8)), (10, (7, 8))]})
    m = wb.measure_lines([line], tok, causes, top=5)
    assert m["words"] == 3 and m["split_words"] == 3
    assert m["words_with_cause"] == {"bytes": 1, "space": 1, "chars": 1}
    assert m["split_chars_by_cause"] == {"bytes": 1, "space": 1, "chars": 1}
    assert m["top_words_by_cause"]["bytes"] == [("ab", 1)]
    assert m["top_words_by_cause"]["space"] == [("cd", 1)]
    assert m["top_words_by_cause"]["chars"] == [("ef", 1)]
    assert [c["char"] for c in m["top_chars_by_cause"]["chars"]] == ["f"]
    assert m["partial_tokens"] == 6 and m["tokens"] == 8


def test_trim_to_lines_and_the_cut_flags():
    text = "पहला\nदूसरा\nतीसरा".encode()
    # a range that starts inside a character, as IndicCorpV2's hi-3.txt does at byte 0, and ends inside a character
    data = text[2:-1]
    lines, edge = wb.trim_to_lines(data, at_file_start=True)
    assert lines == ["दूसरा"]
    assert edge["start_mid_char"] and edge["end_mid_char"] and edge["end_mid_line"]
    lines, edge = wb.trim_to_lines(text + b"\n", at_file_start=True)
    assert lines == ["पहला", "दूसरा", "तीसरा"] and not any(edge.values())
    lines, edge = wb.trim_to_lines(text[5:] + b"\n", at_file_start=False)  # a middle range: its first line is a fragment
    assert lines == ["दूसरा", "तीसरा"] and edge["start_mid_line"]
