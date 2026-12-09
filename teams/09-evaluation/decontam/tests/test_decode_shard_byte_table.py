"""Tests for final-dictionary shards in decode_shard.py and check_shards.py (G9, task 7.5): --byte-table,
--byte-table-sha256 and --dictionary-sha256.

    pytest teams/09-evaluation/decontam/tests/test_decode_shard_byte_table.py -q

The CPU tests build a toy plain byte table (Team 1's pipeline/byte_table.py format) with more rows than the toy
tokenizer of test_decode_shard.py has ids, and toy shards written as Team 1's shard_writer.py does in dictionary mode:
the manifest names the tokenizer and the dictionary, and the .bin header carries the dictionary sha256 in slots 3-10.
They need numpy, pyarrow and tokenizers, no real files.

The real-table tests run when ERA_BYTE_TABLE (the byte_table folder of the indic3 package), ERA_BYTE_TABLE_SHA256 (its
pin), ERA_DICTIONARY_SHA256 and ERA_TOKENIZER (the package's tokenizer_p1536.json) are set. They write no document
text anywhere but pytest's temporary folder.
"""

import hashlib
import importlib.util
import json
import os
import random
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("tokenizers")

import canary_scan  # noqa: E402
import check_shards as cs  # noqa: E402
import decode_shard as ds  # noqa: E402
from decontam_check import read_docs  # noqa: E402
from test_check_shards import make_shards, result, run_main  # noqa: E402
from test_decode_shard import EOS, SPECIAL, _sha, _toy  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
DICT_SHA = "d" * 64
ENC_SHA = "e" * 64
# Rows 0-9 are the toy tokenizer's ids (9 is the EOS); 10-15 lie above its vocab, as the learned ids of a dictionary do.
ROWS = [b"?", b"hello", b" world", b"foo", b" bar", b" baz", b"qux", b"quux", b"<x>", b"<eos>",
        " नमस्ते".encode(), b"hello",  # 10: Devanagari; 11: the bytes of row 1 again (a duplicate row)
        b"\xc3", b"\xa9",  # 12 + 13: one character (U+00E9) split over two ids
        b"x" * 32, " दुनिया".encode()]  # 14: a 32-byte row; 15: Devanagari
V = len(ROWS)
DOCS = {"d1": [1, 10, 15], "d2": [11, 2, 12, 13], "d3": [14], "d4": [3, 4, 5]}  # ids without the final EOS
TEXTS = ["hello नमस्ते दुनिया", "hello worldé", "x" * 32, "foo bar baz"]
# The real indic3 table: its byte_table.sha256 (copy on main from #1510) hashes to this pin.
INDIC3_RECORD = REPO / "teams" / "04-ke2" / "tests" / "data" / "byte_table_1510_indic3.sha256"
INDIC3_PIN = "5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb"
INDIC3_ROWS = 1_287_967


def write_table(folder, rows=ROWS, record=None):
    """Write a plain byte table (three files and byte_table.sha256) into folder; return its pin."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype("<u4")
    (folder / "byte_table_lengths.u8").write_bytes(lengths.tobytes())
    (folder / "byte_table_bytes.bin").write_bytes(b"".join(rows))
    (folder / "byte_table_offsets.u32").write_bytes(offsets.tobytes())
    if record is None:
        record = f"rows {len(rows)}\n" + "".join(f"{_sha(folder / n)}  {n}\n" for n in ds.TABLE_FILES)
    (folder / ds.TABLE_RECORD).write_text(record, encoding="utf-8", newline="\n")
    return _sha(folder / ds.TABLE_RECORD)


def write_dict_shard(folder, tok_path, docs=DOCS, shard_id="toy-train-000000", eos=EOS, dictionary=DICT_SHA,
                     stamp=None, n_bytes=None, tamper=None):
    """A shard as shard_writer.py writes one in dictionary mode: ids given directly (each doc gets the EOS), the
    manifest with tokenizer_sha256, dictionary_sha256 (left out when dictionary is None) and encoder_sha256, the
    header stamp (default: the dictionary sha256; "" for none). n_bytes: a docs.parquet n_bytes column."""
    seqs = [list(ids) + [eos] for ids in docs.values()]
    tokens = np.array([t for s in seqs for t in s], dtype="<u4")
    starts = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {"bin": folder / f"{shard_id}.bin", "idx": folder / f"{shard_id}.idx.npy",
             "docs": folder / f"{shard_id}.docs.parquet", "manifest": folder / f"{shard_id}.json"}
    header = np.zeros(256, dtype="<i4")
    header[:3] = [ds.MAGIC, ds.VERSION, len(tokens)]
    stamp = dictionary if stamp is None else stamp
    if stamp:
        header[ds.SHA_SLOTS] = np.frombuffer(bytes.fromhex(stamp), dtype="<i4")
    files["bin"].write_bytes(header.tobytes() + tokens.tobytes())
    np.save(files["idx"], starts)
    cols = {"doc_id": list(docs), "n_tokens": np.diff(starts)}
    if n_bytes is not None:
        cols["n_bytes"] = n_bytes
    pq.write_table(pa.table(cols), files["docs"])
    if tamper:
        tamper(files)
    manifest = {"schema_version": "shard-v1", "token_dtype": "uint32", "shard_id": shard_id,
                "payload_uri": files["bin"].name, "index_uri": files["idx"].name,
                "sample_metadata_uri": files["docs"].name, "payload_bytes": files["bin"].stat().st_size,
                "payload_sha256": _sha(files["bin"]), "index_sha256": _sha(files["idx"]),
                "sample_metadata_sha256": _sha(files["docs"]), "doc_count": len(starts) - 1,
                "token_count": int(starts[-1]), "eos_token_id": eos, "tokenizer_sha256": _sha(tok_path),
                "encoder_sha256": ENC_SHA}
    if dictionary is not None:
        manifest["dictionary_sha256"] = dictionary
    files["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    return files


@pytest.fixture
def toy(tmp_path):
    """(tokenizer path, byte table folder, its pin)."""
    tok = _toy(tmp_path)
    pin = write_table(tmp_path / "table")
    return tok, tmp_path / "table", pin


def _decode(files, tok_path, folder, pin, dictionary=DICT_SHA):
    tok, sha = ds.load_tokenizer(tok_path, any_tokenizer=True)
    return ds.decode_shard(files["bin"], tok, sha, eos_id=EOS, special_from=SPECIAL,
                           table=ds.load_byte_table(folder, pin), dictionary_sha=dictionary)


def _cli(argv, monkeypatch):
    monkeypatch.setattr(ds, "EOS_ID", EOS)
    monkeypatch.setattr(ds, "SPECIAL_FROM", SPECIAL)
    return ds.main(argv)


def _flags(folder, pin, dictionary=DICT_SHA):
    return ["--byte-table", str(folder), "--byte-table-sha256", pin, "--dictionary-sha256", dictionary]


# --- decoding --------------------------------------------------------------------------------------------------------

def test_ids_above_the_tokenizer_vocab_decode_through_the_table(tmp_path, toy):
    tok, folder, pin = toy
    table = _decode(write_dict_shard(tmp_path / "s", tok), tok, folder, pin)
    assert table.column("doc_id").to_pylist() == list(DOCS)
    assert table.column("text").to_pylist() == TEXTS  # the duplicate row and the split character included
    assert table.column("n_tokens").to_pylist() == [len(ids) + 1 for ids in DOCS.values()]  # with the final EOS


def test_n_bytes_column_must_match(tmp_path, toy):
    tok, folder, pin = toy
    good = [len(t.encode("utf-8")) for t in TEXTS]
    files = write_dict_shard(tmp_path / "ok", tok, n_bytes=good)
    assert _decode(files, tok, folder, pin).column("text").to_pylist() == TEXTS
    files = write_dict_shard(tmp_path / "bad", tok, n_bytes=[good[0], good[1] + 1, good[2], good[3]])
    with pytest.raises(ds.ShardError, match="document d2 decodes to 13 bytes, docs.parquet n_bytes says 14"):
        _decode(files, tok, folder, pin)


def test_many_documents_and_small_gather_steps(tmp_path, toy, monkeypatch):
    """More documents than one batch, and gather steps of 3 ids: the same text as one step."""
    tok, folder, pin = toy
    docs = {f"d{i}": DOCS[k] for i, k in enumerate(list(DOCS) * 100)}
    files = write_dict_shard(tmp_path / "s", tok, docs=docs)
    want = TEXTS * 100
    assert _decode(files, tok, folder, pin).column("text").to_pylist() == want
    monkeypatch.setattr(ds, "GATHER_IDS", 3)
    assert _decode(files, tok, folder, pin).column("text").to_pylist() == want


def test_cli_writes_the_text_and_names_the_pins(tmp_path, toy, capsys, monkeypatch):
    tok, folder, pin = toy
    write_dict_shard(tmp_path / "s", tok)
    out = tmp_path / "out"
    rc = _cli([str(tmp_path / "s"), "--tokenizer", str(tok), "--out", str(out), "--any-tokenizer",
               *_flags(folder, pin)], monkeypatch)
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (summary["dictionary_sha256"], summary["byte_table_sha256"], summary["vocab"]) == (DICT_SHA, pin, V)
    assert (summary["docs"], summary["tokens"]) == (len(DOCS), sum(len(ids) + 1 for ids in DOCS.values()))
    path = out / "toy-train-000000.text.parquet"
    assert list(read_docs([path], "doc_id", "text")) == list(zip(DOCS, TEXTS))
    assert list(canary_scan.read_file(path, path.name, "doc_id", "text")) == list(zip(DOCS, TEXTS))


# --- the byte table ----------------------------------------------------------------------------------------------------

def _change_file(name, data):
    def change(folder):
        (folder / name).write_bytes(data)
    return change


def _rewrite_record(record):
    def change(folder):
        (folder / ds.TABLE_RECORD).write_text(record(folder), encoding="utf-8", newline="\n")
    return change


def _listing(folder, rows=V, skip=()):
    return f"rows {rows}\n" + "".join(f"{_sha(folder / n)}  {n}\n" for n in ds.TABLE_FILES if n not in skip)


@pytest.mark.parametrize("change, message", [
    (_change_file("byte_table_bytes.bin", b"changed"), "byte_table_bytes.bin: its sha256 is not the one"),
    (_rewrite_record(lambda f: _listing(f, rows=V + 1)), "do not agree with each other and with rows 17"),
    (_rewrite_record(lambda f: _listing(f, skip=("byte_table_offsets.u32",))), "does not list byte_table_offsets.u32"),
    (_rewrite_record(lambda f: _listing(f).replace(f"rows {V}\n", "")), "no 'rows N' line"),
    (_rewrite_record(lambda f: _listing(f) + "something else\n"), "is not 'rows N' or '<sha256>  <name>'"),
    (_rewrite_record(lambda f: _listing(f) + f"rows {V}\n"), "is not 'rows N' or '<sha256>  <name>'"),
    (lambda f: (f / "byte_table_lengths.u8").unlink(), "no byte_table_lengths.u8"),
    (lambda f: (f / ds.TABLE_RECORD).unlink(), "no byte_table.sha256"),
])
def test_a_bad_table_is_refused(tmp_path, change, message):
    folder = tmp_path / "table"
    write_table(folder)
    change(folder)
    pin = _sha(folder / ds.TABLE_RECORD) if (folder / ds.TABLE_RECORD).exists() else "0" * 64
    with pytest.raises(ds.ShardError, match=message.replace("(", r"\(").replace(")", r"\)")):
        ds.load_byte_table(folder, pin)


def test_table_files_that_disagree_are_refused(tmp_path):
    """Offsets whose steps are not the lengths, with a record that lists them as they are."""
    folder = tmp_path / "table"
    write_table(folder)
    offsets = np.frombuffer((folder / "byte_table_offsets.u32").read_bytes(), dtype="<u4").copy()
    offsets[3] += 1
    (folder / "byte_table_offsets.u32").write_bytes(offsets.tobytes())
    _rewrite_record(_listing)(folder)
    with pytest.raises(ds.ShardError, match="do not agree with each other"):
        ds.load_byte_table(folder, _sha(folder / ds.TABLE_RECORD))


def test_an_empty_row_is_refused(tmp_path):
    folder = tmp_path / "table"
    with pytest.raises(ds.ShardError, match="empty row"):
        ds.load_byte_table(folder, write_table(folder, rows=ROWS[:3] + [b""] + ROWS[4:]))


@pytest.mark.parametrize("pin, message", [("f" * 64, "not the pin"), ("F" * 64, "not 64 lowercase hex"),
                                          ("abc", "not 64 lowercase hex"), (None, "not 64 lowercase hex")])
def test_the_pin_must_be_the_records_sha256(tmp_path, pin, message):
    write_table(tmp_path / "table")
    with pytest.raises(ds.ShardError, match=message):
        ds.load_byte_table(tmp_path / "table", pin)


def test_the_real_indic3_record_is_the_published_pin(tmp_path):
    """The indic3 byte_table.sha256 (on main from #1510) hashes to the pin Team 6 and the RUNBOOK use and names
    1,287,967 rows. Without the three big files, loading stops at the first missing file, after the pin check."""
    if not INDIC3_RECORD.is_file():
        pytest.skip(f"{INDIC3_RECORD} not in this checkout")
    folder = tmp_path / "indic3"
    folder.mkdir()
    shutil.copyfile(INDIC3_RECORD, folder / ds.TABLE_RECORD)
    assert _sha(folder / ds.TABLE_RECORD) == INDIC3_PIN
    assert f"rows {INDIC3_ROWS}" in (folder / ds.TABLE_RECORD).read_text(encoding="utf-8").splitlines()
    with pytest.raises(ds.ShardError, match="no byte_table_lengths.u8"):
        ds.load_byte_table(folder, INDIC3_PIN)


def _team1_byte_table():
    """Team 1's reader (teams/01-data-a/pipeline/byte_table.py), loaded from its file under its own name: nothing is
    added to sys.path, so no module of that folder can shadow one of ours."""
    path = REPO / "teams" / "01-data-a" / "pipeline" / "byte_table.py"
    if not path.is_file():
        pytest.skip(f"{path} not in this checkout")
    spec = importlib.util.spec_from_file_location("team1_byte_table_for_g9_tests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_same_bytes_as_team1s_reader(tmp_path, monkeypatch):
    bt = _team1_byte_table()
    rng = random.Random(7)
    rows = [bytes(rng.randrange(256) for _ in range(rng.randint(1, 32))) for _ in range(500)]
    pin = write_table(tmp_path / "table", rows=rows)
    ours, theirs = ds.load_byte_table(tmp_path / "table", pin), bt.ByteTable.load(tmp_path / "table", pin, len(rows))
    ids = np.array([rng.randrange(len(rows)) for _ in range(5000)])
    assert ours.rows == theirs.rows == len(rows)
    assert ours.ids_bytes(ids) == theirs.decode(ids) == b"".join(rows[i] for i in ids)
    monkeypatch.setattr(ds, "GATHER_IDS", 7)
    assert ours.ids_bytes(ids) == theirs.decode(ids)
    # The same refusals of a changed file and a wrong pin.
    (tmp_path / "table" / "byte_table_bytes.bin").write_bytes(b"x")
    with pytest.raises(bt.ByteTableError):
        bt.ByteTable.load(tmp_path / "table", pin, len(rows))
    with pytest.raises(ds.ShardError):
        ds.load_byte_table(tmp_path / "table", pin)


# --- the shard ---------------------------------------------------------------------------------------------------------

def _set_header_slot(index, value):
    def tamper(files):
        raw = bytearray(files["bin"].read_bytes())
        raw[4 * index:4 * index + 4] = int(value).to_bytes(4, "little", signed=True)
        files["bin"].write_bytes(bytes(raw))
    return tamper


@pytest.mark.parametrize("kwargs, message", [
    ({"docs": {"d1": [1, V]}}, f"token id {V} at position 1 is not below the vocab size {V}"),
    ({"docs": {"d1": [1, 2], "d2": [3, EOS, 4]}}, f"special id {EOS} inside document d2"),
    ({"docs": {"d1": [1, 12]}}, "document d1 is not valid UTF-8 at byte 5"),
    ({"dictionary": "c" * 64}, "dictionary_sha256 is 'cccc"),
    ({"dictionary": None, "stamp": DICT_SHA}, "dictionary_sha256 is None"),
    ({"stamp": "c" * 64}, "header stamp .* is cccc"),
    ({"stamp": ""}, "header stamp .* is empty"),
    ({"tamper": _set_header_slot(5, 1)}, "header stamp .* not the dictionary sha256"),
])
def test_a_bad_dictionary_shard_is_refused(tmp_path, toy, kwargs, message):
    tok, folder, pin = toy
    files = write_dict_shard(tmp_path / "s", tok, **kwargs)
    with pytest.raises(ds.ShardError, match=message):
        _decode(files, tok, folder, pin)


def test_specials_are_the_tokenizers_not_the_tables(tmp_path, toy):
    """The reserved block of the tokenizer (here from 8) stays special; ids above the tokenizer's vocab are ordinary."""
    tok_path, folder, pin = toy
    files = write_dict_shard(tmp_path / "s", tok_path, docs={"d1": [1, 8, 2]})
    tok, sha = ds.load_tokenizer(tok_path, any_tokenizer=True)
    with pytest.raises(ds.ShardError, match="special id 8 inside document d1"):
        ds.decode_shard(files["bin"], tok, sha, eos_id=EOS, special_from=8, table=ds.load_byte_table(folder, pin),
                        dictionary_sha=DICT_SHA)
    files = write_dict_shard(tmp_path / "t", tok_path, docs={"d1": [1, 10, 11, 14, 15]})
    assert ds.decode_shard(files["bin"], tok, sha, eos_id=EOS, special_from=8, table=ds.load_byte_table(folder, pin),
                           dictionary_sha=DICT_SHA).num_rows == 1


def test_a_dictionary_shard_without_the_flags_is_refused(tmp_path, toy, capsys, monkeypatch):
    tok, _, _ = toy
    write_dict_shard(tmp_path / "s", tok, docs={"d1": [1, 2]})  # ids the tokenizer could decode
    assert _cli([str(tmp_path / "s"), "--tokenizer", str(tok), "--out", str(tmp_path / "out"), "--any-tokenizer"],
                monkeypatch) == 1
    err = capsys.readouterr().err
    assert "written with the dictionary dddddddddddd" in err and "--byte-table, --byte-table-sha256" in err
    assert not (tmp_path / "out" / "toy-train-000000.text.parquet").exists()


def test_both_or_neither_of_table_and_dictionary(tmp_path, toy):
    tok_path, folder, pin = toy
    files = write_dict_shard(tmp_path / "s", tok_path)
    tok, sha = ds.load_tokenizer(tok_path, any_tokenizer=True)
    with pytest.raises(ds.ShardError, match="needs both"):
        ds.decode_shard(files["bin"], tok, sha, eos_id=EOS, table=ds.load_byte_table(folder, pin))


@pytest.mark.parametrize("keep", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_the_three_flags_go_together(tmp_path, toy, capsys, monkeypatch, keep):
    tok, folder, pin = toy
    write_dict_shard(tmp_path / "s", tok)
    flags = _flags(folder, pin)
    given = [w for k in keep for w in flags[2 * k:2 * k + 2]]
    assert _cli([str(tmp_path / "s"), "--tokenizer", str(tok), "--out", str(tmp_path / "out"), "--any-tokenizer",
                 *given], monkeypatch) == 1
    assert "together (no default); missing" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["wrong_pin", "bad_dictionary_sha"])
def test_bad_flag_values_give_a_message_not_a_traceback(tmp_path, toy, capsys, monkeypatch, bad):
    tok, folder, pin = toy
    write_dict_shard(tmp_path / "s", tok)
    flags = _flags(folder, "0" * 64 if bad == "wrong_pin" else pin, DICT_SHA if bad == "wrong_pin" else "xyz")
    assert _cli([str(tmp_path / "s"), "--tokenizer", str(tok), "--out", str(tmp_path / "out"), "--any-tokenizer",
                 *flags], monkeypatch) == 1
    err = capsys.readouterr().err
    assert ("not the pin" if bad == "wrong_pin" else "is not 64 lowercase hex digits") in err
    assert "Traceback" not in err


def test_a_tokenizer_shard_with_the_flags_is_refused(tmp_path, toy, capsys, monkeypatch):
    tok, folder, pin = toy
    write_dict_shard(tmp_path / "s", tok, dictionary=None, stamp="")  # a p1536-style shard: no dictionary
    assert _cli([str(tmp_path / "s"), "--tokenizer", str(tok), "--out", str(tmp_path / "out"), "--any-tokenizer",
                 *_flags(folder, pin)], monkeypatch) == 1
    assert "dictionary_sha256 is None" in capsys.readouterr().err


# --- check_shards.py -------------------------------------------------------------------------------------------------

def test_check_shards_passes_the_flags_and_records_the_pins(tmp_path, toy, monkeypatch):
    _, folder, pin = toy
    shards, tok = make_shards(tmp_path, {"a-train-000000": 1})
    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        return 1, "", "decode_shard: stop here"

    monkeypatch.setattr(cs, "run", fake_run)
    assert run_main(tmp_path, shards, tok, "w", *_flags(folder, pin)) == 1
    decode = [c for c in commands if c[1].endswith("decode_shard.py")]
    assert len(decode) == 1 and decode[0][-6:] == _flags(folder, pin)

    def fake(shard_id, a, tok_sha, pool):
        r = result(shard_id)
        r.update(tokenizer_sha256=tok_sha, dictionary_sha256=a.dictionary_sha256, byte_table_sha256=a.byte_table_sha256)
        return r

    monkeypatch.setattr(cs, "check_one", fake)
    assert run_main(tmp_path, shards, tok, "w2", *_flags(folder, pin)) == 0
    saved = json.loads((tmp_path / "w2" / "results" / "a-train-000000.json").read_text())
    assert (saved["dictionary_sha256"], saved["byte_table_sha256"]) == (DICT_SHA, pin)


def test_check_one_records_the_pins_from_the_run(tmp_path, toy, monkeypatch):
    """check_one itself (with stubbed steps) writes the run's dictionary and table pin into the result."""
    _, folder, pin = toy
    shards, tok = make_shards(tmp_path, {"a-train-000000": 1})

    def fake_run(cmd):
        if cmd[1].endswith("decode_shard.py"):
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"doc_id": ["d1"], "text": ["t"], "n_tokens": [2]}),
                           out / "a-train-000000.text.parquet")
            return 0, json.dumps({"out": str(out / "a-train-000000.text.parquet"), "payload_sha256": "a" * 64,
                                  "docs": 1, "tokens": 2, "dataset_version": "v0", "split": "train"}), ""
        if cmd[1].endswith("decontam_check.py"):
            return 0, "", f"fingerprints v2 set_sha256 {'5' * 64} (full set)\ndocs 1 flagged 0 of 1\n"
        return 0, "", "canaries 4 from lab\ndocs 1 with_canary 0 hits 0\n"

    monkeypatch.setattr(cs, "run", fake_run)
    assert run_main(tmp_path, shards, tok, "w", *_flags(folder, pin)) == 0
    saved = json.loads((tmp_path / "w" / "results" / "a-train-000000.json").read_text())
    assert (saved["dictionary_sha256"], saved["byte_table_sha256"]) == (DICT_SHA, pin)
    assert not list((tmp_path / "w" / "text").iterdir())


def test_check_shards_resume_checks_again_for_another_dictionary_or_table(tmp_path, toy, monkeypatch):
    _, folder, pin = toy
    pin2 = write_table(tmp_path / "table2", rows=ROWS + [b"!"])
    shards, tok = make_shards(tmp_path, {"a-train-000000": 1})
    calls = []

    def fake(shard_id, a, tok_sha, pool):
        calls.append((a.dictionary_sha256, a.byte_table_sha256))
        r = result(shard_id)
        r.update(tokenizer_sha256=tok_sha, dictionary_sha256=a.dictionary_sha256, byte_table_sha256=a.byte_table_sha256)
        return r

    monkeypatch.setattr(cs, "check_one", fake)
    assert run_main(tmp_path, shards, tok, "w") == 0  # a tokenizer run
    assert run_main(tmp_path, shards, tok, "w", *_flags(folder, pin)) == 0  # the same shard on a dictionary
    assert run_main(tmp_path, shards, tok, "w", *_flags(folder, pin)) == 0  # kept
    assert run_main(tmp_path, shards, tok, "w", *_flags(folder, pin, "c" * 64)) == 0  # another dictionary
    assert run_main(tmp_path, shards, tok, "w", *_flags(tmp_path / "table2", pin2, "c" * 64)) == 0  # another table
    assert run_main(tmp_path, shards, tok, "w") == 0  # back to the tokenizer run
    assert calls == [(None, None), (DICT_SHA, pin), ("c" * 64, pin), ("c" * 64, pin2), (None, None)]


@pytest.mark.parametrize("case", ["one_flag", "two_flags", "wrong_pin", "bad_dictionary_sha"])
def test_check_shards_flag_problems_are_usage_errors(tmp_path, toy, capsys, case):
    _, folder, pin = toy
    shards, tok = make_shards(tmp_path, {"a-train-000000": 1})
    flags = {"one_flag": ["--byte-table", str(folder)],
             "two_flags": _flags(folder, pin)[:4],
             "wrong_pin": _flags(folder, "0" * 64),
             "bad_dictionary_sha": _flags(folder, pin, "D" * 64)}[case]
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, shards, tok, "w", *flags)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert {"one_flag": "missing --byte-table-sha256, --dictionary-sha256", "two_flags": "missing --dictionary-sha256",
            "wrong_pin": "not the pin", "bad_dictionary_sha": "not 64 lowercase hex digits"}[case] in err


# --- the real indic3 table (optional) ----------------------------------------------------------------------------------

REAL = {k: os.environ.get(k) for k in ("ERA_BYTE_TABLE", "ERA_BYTE_TABLE_SHA256", "ERA_DICTIONARY_SHA256",
                                       "ERA_TOKENIZER")}
real = pytest.mark.skipif(not all(REAL.values()), reason="set ERA_BYTE_TABLE, ERA_BYTE_TABLE_SHA256, "
                                                         "ERA_DICTIONARY_SHA256 and ERA_TOKENIZER for the real table")
P1536_END = 131_072
SAMPLES = ["The monsoon reached Kerala on 1 June.", "नमस्ते दुनिया, यह एक परीक्षण है।",
           "ভারত একটি বিশাল দেশ।", "தமிழ் ஒரு பழமையான மொழி.", "def f(x):\n    return x * 2  # double\n",
           "Ünïcödé façade — naïve café, 12,345.67 ₹", "ಕನ್ನಡ ಭಾಷೆ ಸುಂದರವಾಗಿದೆ", "മലയാളം ഭാഷ‍"]


@pytest.fixture(scope="module")
def real_table():
    return ds.load_byte_table(REAL["ERA_BYTE_TABLE"], REAL["ERA_BYTE_TABLE_SHA256"])


def _byte_decoder():
    """GPT-2's byte-to-character map, inverted: a ByteLevel vocab string to its bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs_ = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs_.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs_)}


@real
def test_real_table_loads_with_its_pin(real_table):
    assert real_table.rows == INDIC3_ROWS
    assert ds.sha256(Path(REAL["ERA_TOKENIZER"])) == ds.P1536_SHA256


@real
def test_real_table_p1536_rows_are_the_tokenizers_bytes(real_table):
    """Ids 0 to 131,071 of the dictionary are p1536's: each row is the bytes of its ByteLevel vocab string. The
    added (special) tokens are only reported: a shard never holds one inside a document."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(REAL["ERA_TOKENIZER"])
    dec = _byte_decoder()
    added = set(tok.get_added_tokens_decoder())
    bad, bad_added = [], []
    for piece, i in tok.get_vocab(with_added_tokens=True).items():
        if i >= P1536_END:
            continue
        want = bytes(dec[c] for c in piece) if all(c in dec for c in piece) else piece.encode("utf-8")
        if real_table.ids_bytes([i]) != want:
            (bad_added if i in added else bad).append(i)
    print(f"p1536 ids checked {P1536_END:,}; differ: {len(bad)} ordinary, {len(bad_added)} added (special)")
    assert bad == []


@real
def test_real_table_round_trips_p1536_text(real_table):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(REAL["ERA_TOKENIZER"])
    for text in SAMPLES:
        ids = tok.encode(text, add_special_tokens=False).ids
        assert real_table.ids_bytes(ids).decode("utf-8") == tok.normalizer.normalize_str(text)


def _real_dictionary_shard(folder, table, tok_path):
    """A shard with real ids from every range of the dictionary (p1536, learned, forced, extra Indic, rows that repeat a
    lower row), stamped and named as the writer does. Return (files, expected texts)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    rng = random.Random(20261210)

    def whole(lo, hi, k):
        """k ids in [lo, hi) whose row is valid UTF-8 alone (so a document of them is too)."""
        out = []
        for i in rng.sample(range(lo, hi), min(hi - lo, 40 * k)):
            try:
                table.ids_bytes([i]).decode("utf-8")
            except UnicodeDecodeError:
                continue
            out.append(i)
            if len(out) == k:
                break
        return out

    seen, dup = {}, []
    for i in range(table.rows):
        row = table.data[table.offsets[i]:table.offsets[i + 1]].tobytes()
        if row in seen and i >= P1536_END:
            try:
                row.decode("utf-8")
                dup.append(i)
            except UnicodeDecodeError:
                pass
        seen.setdefault(row, i)
    docs = {"p1536": tok.encode(SAMPLES[1], add_special_tokens=False).ids,
            "learned": whole(P1536_END, 1_131_072, 30), "forced": list(range(1_131_072, 1_131_084)),
            "indic": whole(1_131_084, table.rows, 30), "duplicate": dup[:: max(1, len(dup) // 30)][:30],
            "mixed": tok.encode(SAMPLES[0], add_special_tokens=False).ids + whole(P1536_END, table.rows, 20)}
    texts = [table.ids_bytes(ids).decode("utf-8") for ids in docs.values()]
    files = write_dict_shard(folder, tok_path, docs=docs, shard_id="indic3-check-train-000000", eos=ds.EOS_ID,
                             dictionary=REAL["ERA_DICTIONARY_SHA256"],
                             n_bytes=[len(t.encode("utf-8")) for t in texts])
    return files, texts, docs


@real
def test_real_dictionary_shard_decodes_through_the_cli(tmp_path, real_table, capsys):
    """No patched constant: the frozen p1536 tokenizer, EOS 130,822, specials 130,725 to 131,071 and the real table."""
    files, texts, docs = _real_dictionary_shard(tmp_path / "s", real_table, REAL["ERA_TOKENIZER"])
    assert docs["duplicate"] and len(docs["learned"]) == len(docs["indic"]) == 30
    rc = ds.main([str(tmp_path / "s"), "--tokenizer", REAL["ERA_TOKENIZER"], "--out", str(tmp_path / "out"),
                  "--byte-table", REAL["ERA_BYTE_TABLE"], "--byte-table-sha256", REAL["ERA_BYTE_TABLE_SHA256"],
                  "--dictionary-sha256", REAL["ERA_DICTIONARY_SHA256"]])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["vocab"] == INDIC3_ROWS and summary["docs"] == len(docs)
    print(json.dumps({k: v for k, v in summary.items() if k != "out"}))
    got = pq.read_table(tmp_path / "out" / "indic3-check-train-000000.text.parquet").column("text").to_pylist()
    assert got == texts
    print("ids per range: " + ", ".join(f"{k} {len(v)}" for k, v in docs.items())
          + f"; max id {max(max(v) for v in docs.values()):,}")


@real
def test_real_dictionary_shard_through_check_shards(tmp_path, real_table, capsys):
    """The whole chain (decode_shard.py, decontam_check.py, canary_scan.py) with the pinned v3.2 fingerprint set."""
    fingerprints = REPO / "teams" / "09-evaluation" / "fingerprints" / "v32"
    if not (fingerprints / "MANIFEST.json").is_file():
        pytest.skip("fingerprint set v32 not in this checkout")
    _real_dictionary_shard(tmp_path / "s", real_table, REAL["ERA_TOKENIZER"])
    from fpset import PINS
    rc = cs.main([str(tmp_path / "s"), "--tokenizer", REAL["ERA_TOKENIZER"], "--work", str(tmp_path / "w"),
                  "--fingerprints", str(fingerprints), "--expect-set-sha256", PINS["v32"], "--jobs", "2",
                  "--byte-table", REAL["ERA_BYTE_TABLE"], "--byte-table-sha256", REAL["ERA_BYTE_TABLE_SHA256"],
                  "--dictionary-sha256", REAL["ERA_DICTIONARY_SHA256"]])
    out = capsys.readouterr().out
    print(out)
    assert rc == 0
    saved = json.loads((tmp_path / "w" / "results" / "indic3-check-train-000000.json").read_text())
    assert (saved["dictionary_sha256"], saved["byte_table_sha256"]) == (REAL["ERA_DICTIONARY_SHA256"],
                                                                        REAL["ERA_BYTE_TABLE_SHA256"])
    assert saved["flagged"] == 0 and saved["canary_hits"] == 0 and saved["set_sha256"] == PINS["v32"]
