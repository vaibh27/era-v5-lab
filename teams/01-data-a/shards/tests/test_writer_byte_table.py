"""The shard writer's dictionary mode (KE2's #1540: shard_writer.py --dictionary) decoding through the pinned plain byte table.

What it checks: a document is written only when the ids' bytes in the byte table are the normalized text, the encoder's own byte count is
ours, and (with --rt-check) its flag is 1; the table is the pinned one; the byte table's arguments have no default. The dictionary, byte
table and encoder are the stand-ins of dictionary_stand_in.py (the real ones are not public yet; the encoder is a program that runs the fake
encoder, so these tests are skipped on Windows); the streamed part is laid out as test_streaming_provenance.py lays it out.

  python -m pytest teams/01-data-a/shards/tests/test_writer_byte_table.py -q
"""
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402,F401  (puts shards/ and pipeline/ on the path)
import byte_table as bt  # noqa: E402
import dictionary_stand_in as si  # noqa: E402
import shard_writer as sw  # noqa: E402
from dataio.loader import open_shard  # noqa: E402  (shard_writer put G6's folder on sys.path)
from test_streaming_provenance import cfg, run, stream_part, table  # noqa: E402,F401  (the streamed part and its fixtures)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
PART = "pk-a/part-00000.parquet"
PACK = ["--language", "go", "--script", "Latn", "--lane", "code", "--domain", "code"]  # pk-a's row of the streaming tests' pack table


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FAKE_ENC", raising=False)
    monkeypatch.delenv("SUPERTOK_ENC", raising=False)


@pytest.fixture
def dic(tmp_path):
    stand_in = si.make(tmp_path / "dictionary", n_words=20, dup_rows=3)
    stand_in.program = si.executable_encoder(tmp_path)
    return stand_in


def doc(doc_id, text):
    return {"doc_id": doc_id, "text": text, "url": "", "lang_label": "en", "pack_id": "pk-a"}


GOOD = [doc("g1", " w1 w2 w5"), doc("g2", "<EMAIL> w3 <PHONE>"), doc("g3", "The tide rises twice a day.\nSecond line, with café."),
        doc("g4", "café w4"), doc("g5", " w1")]  # g4: NFD input, NFC output


def argv(dic, work, cfg, out, *, rt_check=False, drop=(), extra=()):
    words = ["--input", str(work / "01-f2" / "train" / PART), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
             "--dictionary", str(dic.package), "--encoder", str(dic.program), "--threads", "2",
             "--byte-table", str(dic.byte_table), "--byte-table-sha256", dic.pin,
             "--vocab-size", str(len(dic.rows)), "--eos-id", str(dic.eos_id), "--tokenizer-sha256", dic.dictionary_sha256,
             "--special-start", str(dic.eos_id), "--special-end", str(dic.eos_id + 1),
             "--forced-rows", str(len(dic.forced)), "--forced-start", str(dic.forced_start), "--forced-placeholders", str(dic.package / "MANIFEST.json"),
             *PACK, "--dataset-version", "corpus-v1", "--out", str(out), *(["--rt-check"] if rt_check else []), *extra]
    for name in drop:   # an argument and its value
        i = words.index(name)
        words = words[:i] + words[i + 2:]
    return words


def part(tmp_path, cfg, docs=GOOD):
    work = tmp_path / "work"
    stream_part(work, cfg, "train", PART, docs)
    return work


def read_shard(out, manifest):
    tokens, idx = open_shard(out / manifest["payload_uri"]), np.load(out / manifest["index_uri"])
    return [tokens[idx[k]:idx[k + 1]] for k in range(len(idx) - 1)]


def run_with(tmp_path, cfg, dic, docs, monkeypatch, mode=None, **kw):
    if mode:
        monkeypatch.setenv("FAKE_ENC", json.dumps(mode))
    out = tmp_path / "out"
    manifests = sw.main(argv(dic, part(tmp_path, cfg, docs), cfg, out, **kw))
    report = json.loads((out / manifests[0]["quality_report_uri"]).read_text(encoding="utf-8"))
    return manifests[0], report["left_out_docs"]


# --- what goes into a shard ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rt_check", [False, True])
def test_the_shard_holds_the_ids_whose_bytes_in_the_table_are_the_normalized_text(tmp_path, cfg, dic, rt_check):
    out = tmp_path / "out"
    (m,) = sw.main(argv(dic, part(tmp_path, cfg), cfg, out, rt_check=rt_check))
    docs = read_shard(out, m)
    assert m["doc_count"] == len(GOOD) == len(docs)
    t = bt.ByteTable.load(dic.byte_table, dic.pin, len(dic.rows))
    for want, ids in zip(GOOD, docs):
        assert int(ids[-1]) == dic.eos_id
        assert t.decode(ids[:-1]) == unicodedata.normalize("NFC", want["text"]).encode("utf-8")


def test_the_encoder_writes_the_last_id_of_a_repeated_row_and_the_table_decodes_it(tmp_path, cfg, dic):
    """#1519's finding through the writer: ' w1' repeats an earlier row; a tokenizer.json cannot decode the id the encoder writes."""
    first, last = dic.rows.index(b" w1"), len(dic.rows) - 1 - dic.rows[::-1].index(b" w1")
    assert first != last
    out = tmp_path / "out"
    (m,) = sw.main(argv(dic, part(tmp_path, cfg), cfg, out))
    assert read_shard(out, m)[4].tolist() == [last, dic.eos_id]
    assert len(m["tokenizer_sha256"]) == 64


# --- what is left out, and why ------------------------------------------------------------------------------------------------
def test_the_encoders_flag_leaves_a_document_out_with_rt_check_and_is_not_asked_without_it(tmp_path, cfg, dic, monkeypatch):
    docs = [doc("ok", " w1 w2"), doc("flag", " w1 BADFLAG")]
    m, left = run_with(tmp_path, cfg, dic, docs, monkeypatch, mode={"flag0": "BADFLAG"}, rt_check=True)
    assert m["doc_count"] == 1 and left["roundtrip"] == ["flag"]
    m, left = run_with(tmp_path / "again", cfg, dic, docs, monkeypatch, mode={"flag0": "BADFLAG"}, rt_check=False)
    assert m["doc_count"] == 2 and left["roundtrip"] == []   # no flag without `check`: the byte table and the count are the opinions


@pytest.mark.parametrize("rt_check", [False, True])
def test_an_encoder_that_lies_about_itself_is_caught_by_the_byte_table(tmp_path, cfg, dic, monkeypatch, rt_check):
    """Its flag says 1 and its counts are right, but the ids are another row's: only the separate byte table sees it."""
    docs = [doc("ok", " w1 w2"), doc("lie", " w5 LIE")]
    m, left = run_with(tmp_path, cfg, dic, docs, monkeypatch, mode={"lie": "LIE"}, rt_check=rt_check)
    assert m["doc_count"] == 1 and left["roundtrip"] == ["lie"]


def test_a_byte_count_that_is_not_ours_leaves_every_document_out(tmp_path, cfg, dic, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"nfc": 1}))
    with pytest.raises(sw.NoShard) as stop:
        sw.main(argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out"))
    assert sorted(stop.value.left_out["roundtrip"]) == ["g1", "g2", "g3", "g4", "g5"]


def test_the_pickle_is_not_what_decodes_the_ids(tmp_path, cfg, dic, monkeypatch):
    """KE2's Dictionary.rows would unpickle tables/units_bytes.pkl; the writer never asks for it."""
    import tokenize_stage as ts
    monkeypatch.setattr(ts.Dictionary, "rows", property(lambda self: pytest.fail("the writer read Dictionary.rows (the pickle)")))
    (m,) = sw.main(argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out"))
    assert m["doc_count"] == len(GOOD)


# --- the table and its arguments ----------------------------------------------------------------------------------------------
def test_the_byte_tables_pin_must_be_right_and_nothing_is_written(tmp_path, cfg, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    args = argv(dic, work, cfg, out)
    args[args.index("--byte-table-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit, match="is not the pin"):
        sw.main(args)
    assert not list(out.glob("*.bin"))


def test_a_changed_byte_table_is_refused(tmp_path, cfg, dic):
    path = dic.byte_table / "byte_table_bytes.bin"
    data = bytearray(path.read_bytes())
    data[300] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="byte_table_bytes.bin: its sha256 is not the one"):
        sw.main(argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out"))


def test_a_table_of_another_dictionary_is_refused(tmp_path, cfg, dic):
    other = si.make(tmp_path / "other", n_words=21, dup_rows=3)
    args = argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out")
    args[args.index("--byte-table") + 1], args[args.index("--byte-table-sha256") + 1] = str(other.byte_table), other.pin
    with pytest.raises(SystemExit, match="names .* rows, the dictionary has"):
        sw.main(args)


@pytest.mark.parametrize("drop, message", [("--byte-table", "needs --byte-table too"), ("--byte-table-sha256", "needs --byte-table-sha256 too")])
def test_the_byte_table_arguments_have_no_default(tmp_path, cfg, dic, drop, message):
    with pytest.raises(SystemExit, match=message):
        sw.main(argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out", drop=[drop]))


def test_a_tokenizer_json_takes_no_byte_table(tmp_path, cfg, dic):
    args = argv(dic, part(tmp_path, cfg), cfg, tmp_path / "out", drop=["--dictionary", "--encoder", "--threads"], extra=["--tokenizer", str(dic.package / "tokenizer_p1536.json")])
    with pytest.raises(SystemExit, match="belong to --dictionary"):
        sw.main(args)
