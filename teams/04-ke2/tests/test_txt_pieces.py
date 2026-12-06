"""T04: checks for the .txt converter's byte-range pieces (teams/04-ke2/txt_pieces/). CPU, no network, no data file.

The files here are made in the test with the shapes T04 task 3 (#1444) found in IndicCorpV2: Devanagari, Gurmukhi and
4-byte characters, a blank line after every line, a file that starts inside a character, and a pack cut into files by byte
count (hi-1/hi-2/hi-3).
"""

from __future__ import annotations

import hashlib
import sys
from itertools import pairwise
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "txt_pieces"))

import txt_pieces as tp

pytestmark = pytest.mark.no_kronecker

LINES = [
    "भारत एक विशाल देश है।",
    "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੀ ਜਾਂਦੀ ਹੈ।",
    "Mixed text 123 with an emoji 🙂 and ह at the end ह",
    "   ",  # spaces only: not empty, so a document (kept, as TSAI ruled on #1462)
    "सम्झौता अनुगुळ సాంఘిక",
    "x",
    "ह" * 40,
]
TEXT = "".join(line + "\n\n" for line in LINES).encode()  # IndicCorpV2's layout: every line followed by one blank line


def texts(docs):
    return [d["text"] for d in docs]


def whole(data: bytes) -> list[dict]:
    return tp.expected_documents({"f.txt": data}, piece_bytes=len(data))


def split(data: bytes, cuts: list[int], first: int = 1) -> dict[str, bytes]:
    """One file cut into hi-<first>, hi-<first + 1>, ... at the given byte offsets, as IndicCorpV2's hi files are."""
    bounds = [0, *cuts, len(data)]
    return {f"hi-{first + k}.txt": data[a:b] for k, (a, b) in enumerate(pairwise(bounds))}


def test_a_document_is_one_non_empty_line():
    assert texts(whole(TEXT)) == LINES  # blank lines dropped, nothing else
    assert texts(whole(b"a\n\n\n\nb")) == ["a", "b"]
    assert texts(whole(b"last line without a newline")) == ["last line without a newline"]
    assert whole(b"\n\n\n") == []


def test_doc_id_is_the_week1_rule():
    for d in whole(TEXT):
        assert d["doc_id"] == hashlib.sha256(d["text"].encode("utf-8")).hexdigest()[:16]  # as hub_to_part_v1.py


def test_every_piece_size_gives_the_same_documents():
    ref = whole(TEXT)
    for size in [*range(1, 70), 97, 128, 255, len(TEXT) - 1]:
        docs = tp.expected_documents({"f.txt": TEXT}, piece_bytes=size)
        assert texts(docs) == texts(ref), size  # every line once, in order, whatever the cuts
        assert [(d["stream_offset"], d["file"], d["offset"]) for d in docs] == [
            (d["stream_offset"], d["file"], d["offset"]) for d in ref]
        assert all("�" not in t for t in texts(docs))


def test_the_place_meta_points_at_the_line():
    files = split(TEXT, [100, 333])  # both cuts inside a line
    names, joined = list(files), b"".join(files.values())
    start = {name: sum(len(files[n]) for n in names[:k]) for k, name in enumerate(names)}
    for d in tp.expected_documents(files, piece_bytes=50):
        raw, at = d["text"].encode(), start[d["file"]] + d["offset"]
        assert d["stream_offset"] == at  # the line key and the (file, offset) meta say the same place
        assert joined[at:at + len(raw)] == raw  # a line that runs over a joint is placed where it starts
        assert at == 0 or joined[at - 1:at] == b"\n"
        assert d["piece"].startswith(d["file"] + ":")
    places = [(d["file"], d["offset"]) for d in tp.expected_documents(files, piece_bytes=7)]
    assert len(places) == len(set(places)) == len(LINES)


def test_the_line_key_is_the_byte_offset_in_the_whole_stream():
    """TSAI ruling on #1462: a line's key is where it starts in the pack's whole stream (hi-1, hi-2, hi-3 end to end). An
    offset inside one file repeats from file to file; the stream offset does not."""
    files = split(TEXT, [100, 333])  # three files, both cuts inside a line
    ref = [d["stream_offset"] for d in whole(b"".join(files.values()))]
    for size in (1, 7, 50, len(TEXT)):
        keys = [d["stream_offset"] for d in tp.expected_documents(files, piece_bytes=size)]
        assert keys == ref, size  # the same key for each line, whatever the piece size and wherever the files were cut
        assert keys == sorted(set(keys))  # unique and in stream order
    docs = tp.expected_documents({"hi-1.txt": b"aa\n\nbb\n\n", "hi-2.txt": b"cc\n\ndd\n\n"}, piece_bytes=3)
    assert [(d["file"], d["offset"]) for d in docs] == [("hi-1.txt", 0), ("hi-1.txt", 4), ("hi-2.txt", 0), ("hi-2.txt", 4)]
    assert [d["stream_offset"] for d in docs] == [0, 4, 8, 12]


def test_a_pack_cut_into_files_at_any_byte_reads_back_whole_when_joined():
    """Every cut position, including inside a character and inside a line: the joined files give the uncut documents."""
    ref = texts(whole(TEXT))
    for cut in range(1, len(TEXT)):
        for size in (5, 64, len(TEXT)):
            assert texts(tp.expected_documents(split(TEXT, [cut]), piece_bytes=size)) == ref, (cut, size)


def test_the_hi1_hi2_joint_shape_reading_files_apart_splits_one_line_silently():
    """hi-1/hi-2: the joint is inside a word. Apart, both halves are valid UTF-8, so nothing fails and one line becomes
    two documents."""
    line = "भारत एक विशाल देश है।".encode()
    data = b"pehli\n\n" + line + b"\n\nakhiri\n\n"
    cut = data.index(line) + line.index("विशाल".encode()) + 6  # after वि, a character boundary inside the word
    files = split(data, [cut])
    joined = tp.expected_documents(files, piece_bytes=8)
    apart = tp.expected_documents(files, piece_bytes=8, join=False)
    assert texts(joined) == ["pehli", line.decode(), "akhiri"]
    assert len(apart) == 4 and apart[1]["text"] + apart[2]["text"] == line.decode()
    assert apart[2]["file"] == "hi-2.txt" and apart[2]["offset"] == 0
    assert apart[2]["stream_offset"] == cut  # read apart, the key is still the place in the whole stream


def test_the_hi2_hi3_joint_shape_reading_files_apart_stops_on_the_cut_character():
    """hi-2/hi-3: the joint cuts ह (e0 a4 | b9). Apart, hi-2's last line ends in e0 a4 and hi-3 starts with b9: the piece
    stops and names the place. Joined, the line reads back with its ह."""
    line = "नमस्ते ह दुनिया".encode()
    data = b"pehli\n\n" + line + b"\n\n"
    cut = data.index("ह".encode()) + 2
    files = split(data, [cut], first=2)
    assert files["hi-2.txt"].endswith(b"\xe0\xa4") and files["hi-3.txt"].startswith(b"\xb9")
    assert texts(tp.expected_documents(files, piece_bytes=4)) == ["pehli", line.decode()]
    stream = tp.Stream.from_bytes(files, join=False)
    owner = next(p for p in tp.plan(stream, 4) if p.file == "hi-2.txt" and p.start <= 7 < p.end)  # the line starts at 7
    with pytest.raises(tp.PieceError, match=r"hi-2\.txt: the line at byte 7 is not valid UTF-8 \(unexpected end of data"):
        tp.documents(stream, owner)
    with pytest.raises(tp.PieceError, match=r"hi-3\.txt: the line at byte 0 is not valid UTF-8 \(invalid start byte"):
        tp.documents(stream, tp.Piece("hi-3.txt", 0, 0, 4))


def test_a_piece_cut_inside_a_character_starts_at_the_next_line():
    data = "पहला\n\nदूसरा\n\nतीसरा\n\n".encode()
    stream = tp.Stream.from_bytes({"f.txt": data})
    mid = data.index("दूसरा".encode()) + 1  # inside द
    assert texts(tp.documents(stream, tp.Piece("f.txt", 1, mid, len(data)))) == ["तीसरा"]  # दूसरा belongs to the piece before
    assert texts(tp.documents(stream, tp.Piece("f.txt", 0, 0, mid))) == ["पहला", "दूसरा"]  # read past the cut to finish it


def test_invalid_utf8_inside_a_line_stops_the_piece():
    with pytest.raises(tp.PieceError, match=r"f\.txt: the line at byte 4 is not valid UTF-8 \(invalid start byte at byte 8"):
        whole(b"ok\n\nbad \xff line\n\n")


def test_a_line_longer_than_the_limit_stops_the_piece():
    stream = tp.Stream.from_bytes({"f.txt": b"short\n" + b"y" * 200 + b"\n"})
    with pytest.raises(tp.PieceError, match=r"the line at byte 6 is longer than 100 bytes"):
        tp.documents(stream, tp.Piece("f.txt", 0, 0, 206), max_line=100)


def test_the_plan_covers_each_file_with_pieces_of_at_most_128_mb():
    assert tp.PIECE_BYTES <= 128 * 10**6 and tp.PIECE_BYTES <= 128 * 2**20
    stream = tp.Stream([("a.txt", 26_661_096_882, None), ("b.txt", 1_417_459, None)])  # hi-1.txt and dg.txt sizes
    pieces = tp.plan(stream)
    a = [p for p in pieces if p.file == "a.txt"]
    assert len(a) == 209 and a[0].start == 0 and a[-1].end == 26_661_096_882
    assert all(p.end - p.start <= tp.PIECE_BYTES for p in pieces)
    assert all(x.end == y.start for x, y in pairwise(a))
    assert [p.id for p in pieces if p.file == "b.txt"] == ["b.txt:00000"]


def test_line_around_finds_the_line_that_holds_a_byte():
    data = b"one\n\ntwo three\n\nfour\n"
    stream = tp.Stream.from_bytes({"f.txt": data})
    pos = data.index(b"three")
    start, nl = tp.line_around(stream, pos, 0, len(data))
    assert data[start:nl] == b"two three"
