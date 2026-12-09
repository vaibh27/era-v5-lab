"""pipeline/byte_table.py: the pinned plain byte table, its numpy decode, and the three-way round-trip check, on the stand-in dictionary.

  python -m pytest teams/01-data-a/shards/tests/test_byte_table.py -q
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import byte_table as bt  # noqa: E402
import dictionary_stand_in as si  # noqa: E402

DATA = HERE / "data"


@pytest.fixture
def dic(tmp_path):
    return si.make(tmp_path, n_words=20, dup_rows=3)


def table(dic):
    return bt.ByteTable.load(dic.byte_table, dic.pin, len(dic.rows))


@pytest.mark.parametrize("n_words, dups", [(0, 0), (5, 2), (400, 30)])
def test_the_byte_table_gives_every_id_its_bytes_repeated_rows_included(tmp_path, n_words, dups):
    dic = si.make(tmp_path, n_words=n_words, dup_rows=dups)
    t = table(dic)
    assert t.rows == len(dic.rows) and all(t.row(i) == dic.rows[i] for i in range(t.rows))
    repeated = [i for i, r in enumerate(dic.rows) if dic.rows.index(r) != i]
    assert len(repeated) >= dups and all(t.row(i) == t.row(dic.rows.index(dic.rows[i])) for i in repeated)


def test_decode_is_the_bytes_of_the_rows_back_to_back(dic):
    t, rng = table(dic), np.random.default_rng(7)
    for n in (1, 2, 17, 500):
        ids = rng.integers(0, t.rows, n).astype(np.uint32)
        assert t.decode(ids) == b"".join(dic.rows[i] for i in ids)
    assert t.decode([]) == b"" and t.decode(np.array([], dtype=np.uint32)) == b""
    last = [t.rows - 1, 0, t.rows - 1]
    assert t.decode(last) == b"".join(dic.rows[i] for i in last)


@pytest.mark.parametrize("ids", [[-1], [10 ** 6], [0, 1, 10 ** 6, 2]])
def test_an_id_that_is_no_row_is_an_error_not_skipped(dic, ids):
    with pytest.raises(bt.ByteTableError, match="is not a row of the byte table"):
        table(dic).decode(ids)


def test_the_pin_is_the_sha256_of_the_record_and_is_kept(dic):
    for pin in ("0" * 64, "x", ""):
        with pytest.raises(bt.ByteTableError):
            bt.ByteTable.load(dic.byte_table, pin, len(dic.rows))
    with pytest.raises(bt.ByteTableError, match="is not the pin"):
        bt.ByteTable.load(dic.byte_table, "0" * 64, len(dic.rows))
    assert table(dic).pin == dic.pin


def test_the_table_must_have_the_dictionarys_rows(dic):
    with pytest.raises(bt.ByteTableError, match="names .* rows, the dictionary has"):
        bt.ByteTable.load(dic.byte_table, dic.pin, len(dic.rows) + 1)


def test_a_changed_file_is_refused(dic):
    path = dic.byte_table / "byte_table_bytes.bin"
    data = bytearray(path.read_bytes())
    data[3] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(bt.ByteTableError, match="byte_table_bytes.bin: its sha256 is not the one"):
        table(dic)


def test_a_missing_file_or_record_is_refused(dic):
    (dic.byte_table / "byte_table_offsets.u32").unlink()
    with pytest.raises(bt.ByteTableError, match="byte_table_offsets.u32: not in"):
        table(dic)
    (dic.byte_table / "byte_table.sha256").unlink()
    with pytest.raises(bt.ByteTableError, match="no byte_table.sha256"):
        table(dic)


def test_files_that_do_not_agree_with_each_other_are_refused_though_their_hashes_are_right(dic):
    names = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
    data = {n: (dic.byte_table / n).read_bytes() for n in names}
    offsets = np.frombuffer(data["byte_table_offsets.u32"], dtype="<u4").copy()
    offsets[5] += 1
    data["byte_table_offsets.u32"] = offsets.tobytes()
    for n, b in data.items():
        (dic.byte_table / n).write_bytes(b)
    pin = si.write_record(dic.byte_table, len(dic.rows), data)
    with pytest.raises(bt.ByteTableError, match="do not agree with each other"):
        bt.ByteTable.load(dic.byte_table, pin, len(dic.rows))


def test_a_table_with_an_empty_row_is_refused(tmp_path):
    folder = tmp_path / "bt"
    pin = si.write_byte_table(folder, [b"a", b"", b"c"])
    with pytest.raises(bt.ByteTableError, match="a row of the byte table is empty"):
        bt.ByteTable.load(folder, pin, 3)


@pytest.mark.parametrize("line, message", [("rows", "is not 'rows N'"), ("rows twelve", "is not 'rows N'"), ("abc  byte_table_bytes.bin", "is not 'rows N'")])
def test_a_record_line_that_is_not_rows_or_a_hash_is_refused_not_a_traceback(dic, line, message):
    record = dic.byte_table / "byte_table.sha256"
    record.write_text(record.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    pin = bt.sha256_file(record)
    with pytest.raises(bt.ByteTableError, match=message):
        bt.ByteTable.load(dic.byte_table, pin, len(dic.rows))


def test_the_real_dictionarys_record_is_the_one_in_tests_data():
    """tests/data/byte_table_1510_indic3.sha256 is #1510's docs/byte_table.sha256: 1,287,967 rows and the three files' hashes."""
    lines = (DATA / "byte_table_1510_indic3.sha256").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "rows 1287967" and [l.split()[1] for l in lines[1:]] == list(bt.TABLE_FILES)


# --- the check on a document ------------------------------------------------------------------------------------------------------
def test_the_ids_are_the_text_when_the_table_the_count_and_the_flag_agree(dic):
    t = table(dic)
    ids, text = [dic.rows.index(b" w1"), dic.rows.index(b" w2")], b" w1 w2"
    assert bt.roundtrip_problem(t, ids, text) is None
    assert bt.roundtrip_problem(t, ids, text, len(text)) is None
    assert bt.roundtrip_problem(t, ids, text, len(text), True) is None


def test_each_opinion_alone_can_fail_the_document(dic):
    t = table(dic)
    ids, text = [dic.rows.index(b" w1"), dic.rows.index(b" w2")], b" w1 w2"
    assert "round-trip check failed" in bt.roundtrip_problem(t, ids, text, len(text), False)
    assert "counts 7 bytes" in bt.roundtrip_problem(t, ids, text, 7, True)
    assert "not the normalized text" in bt.roundtrip_problem(t, ids, b" w1 w3", len(text), True)   # flag and count right, the table says no
    assert "not the normalized text" in bt.roundtrip_problem(t, ids, b"", None, None)


def test_the_flag_is_only_asked_when_it_is_given(dic):
    """None is 'not asked' (no --rt-check); False is the encoder saying no."""
    t = table(dic)
    ids = [dic.rows.index(b" w1")]
    assert bt.roundtrip_problem(t, ids, b" w1", None, None) is None
    assert bt.roundtrip_problem(t, ids, b" w1", None, False) is not None


# --- the arguments ----------------------------------------------------------------------------------------------------------------
def args(**kw):
    return argparse.Namespace(**{"dictionary": None, "byte_table": None, "byte_table_sha256": None, **kw})


def test_a_dictionary_needs_both_arguments_and_a_tokenizer_takes_neither():
    assert bt.arguments_problem(args()) is None
    assert bt.arguments_problem(args(dictionary=Path("d"), byte_table=Path("t"), byte_table_sha256="0" * 64)) is None
    assert "needs --byte-table, --byte-table-sha256 too" in bt.arguments_problem(args(dictionary=Path("d")))
    assert "needs --byte-table-sha256 too" in bt.arguments_problem(args(dictionary=Path("d"), byte_table=Path("t")))
    assert "belong to --dictionary" in bt.arguments_problem(args(byte_table=Path("t")))


def test_the_words_are_what_the_arguments_read_back():
    ap = argparse.ArgumentParser()
    bt.add_arguments(ap)
    a = ap.parse_args(bt.argv(args(byte_table=Path("t"), byte_table_sha256="0" * 64)))
    assert a.byte_table == Path("t") and a.byte_table_sha256 == "0" * 64


def test_chunked_decode_and_matches_equal_the_plain_decode_for_every_chunk_size(dic):
    """V2-PA-005: the working memory is bounded by the chunk, the answer is not changed."""
    t, rng = table(dic), np.random.default_rng(3)
    ids = rng.integers(0, t.rows, 5000).astype(np.uint32)
    want = b"".join(dic.rows[i] for i in ids)
    for chunk in (1, 7, 255, 4096, 1 << 20):
        assert t.decode(ids, chunk_bytes=chunk) == want
        assert t.matches(ids, want, chunk_bytes=chunk)
    bad = bytearray(want)
    bad[-1] ^= 1
    assert not t.matches(ids, bytes(bad), chunk_bytes=64)
    bad = bytearray(want)
    bad[len(want) // 2] ^= 1
    assert not t.matches(ids, bytes(bad), chunk_bytes=64)
    assert not t.matches(ids, want + b"x") and not t.matches(ids, want[:-1])
    assert t.matches([], b"") and not t.matches([], b"x")
    with pytest.raises(bt.ByteTableError):
        t.matches([0, t.rows], b"x")


def test_matches_does_not_allocate_the_per_output_byte_index_arrays_of_the_whole_document(dic):
    import tracemalloc
    t = table(dic)
    ids = np.full(300_000, int(np.argmax(t.lengths)), dtype=np.uint32)   # a long document of the longest row
    text = b"".join([t.row(int(ids[0]))] * len(ids))
    tracemalloc.start()
    assert t.matches(ids, text, chunk_bytes=1 << 16)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20 * len(ids) + 8 * (1 << 16) * 8 + (1 << 20), (peak, len(text))   # the old path held 8 bytes x 2 arrays per output byte
    assert peak < 8 * len(text) / 2 or len(text) < 1 << 20


def _synthetic_one_byte_table(rows=256):
    """A table of 256 one-byte rows (id i is the byte i): a document of n ids is n bytes, so memory grows with n alone."""
    lengths = np.ones(rows, dtype=np.uint8)
    offsets = np.arange(rows + 1, dtype=np.int64)
    data = np.arange(rows, dtype=np.uint8)
    return bt.ByteTable(lengths, offsets, data, "0" * 64)


def _peak_extra(t, ids, text, chunk):
    import tracemalloc
    tracemalloc.start()
    try:
        assert t.matches(ids, text, chunk_bytes=chunk)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_v3_pa003_the_extra_memory_of_matches_does_not_grow_with_the_document():
    """V3-PA-003: the reviewer measured about 18 MiB for 1 MiB of ids and 66 MiB for 4 MiB (int64 lengths and sums of the whole document)."""
    t, chunk = _synthetic_one_byte_table(), 1 << 16
    peaks = {}
    for mib in (1, 4, 16):
        ids = (np.arange(mib << 20) % 256).astype(np.uint32)
        peaks[mib] = _peak_extra(t, ids, ids.astype(np.uint8).tobytes(), chunk)
        del ids
    assert peaks[16] < 8 * chunk * 12                               # a small multiple of the chunk, not of the document
    assert peaks[16] < 1.5 * peaks[1] + chunk, peaks                # 16 times the document, about the same extra memory


def test_v3_pa003_matches_still_says_no_for_a_different_byte_or_length_or_unknown_id():
    t = _synthetic_one_byte_table()
    ids = (np.arange(3000) % 256).astype(np.uint32)
    good = ids.astype(np.uint8).tobytes()
    for chunk in (1 << 8, 1 << 12, 1 << 20):
        assert t.matches(ids, good, chunk_bytes=chunk)
        bad = bytearray(good)
        bad[-1] ^= 1
        assert not t.matches(ids, bytes(bad), chunk_bytes=chunk)                       # last byte of the last slice
        bad = bytearray(good)
        bad[1500] ^= 1
        assert not t.matches(ids, bytes(bad), chunk_bytes=chunk)                       # a byte in the middle
        assert not t.matches(ids, good[:-1], chunk_bytes=chunk) and not t.matches(ids, good + b"x", chunk_bytes=chunk)
    with pytest.raises(bt.ByteTableError):
        t.matches(np.array([1, 999], dtype=np.uint32), b"ab")


def test_v3_pa003_matches_on_the_real_stand_in_table_across_slice_sizes(dic):
    t, rng = table(dic), np.random.default_rng(3)
    ids = rng.integers(0, t.rows, 5000).astype(np.uint32)
    text = b"".join(dic.rows[i] for i in ids)
    assert all(t.matches(ids, text, chunk_bytes=c) for c in (256, 1000, 1 << 20)) and not t.matches(ids, text[:-1] + b"\xff")
