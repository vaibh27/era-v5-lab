"""verify_shards.py on a dictionary (KE2's #1540 mode) decoding through the pinned plain byte table: the first and the last document of every
shard are encoded again by the encoder and decoded through the table (not the pickle, not the encoder's word), the forced rows are read from
the table, and the table's arguments have no default.

The shards are written by shard_writer.py in dictionary mode (test_writer_byte_table.py has the stand-ins and the streamed part).

  python -m pytest teams/01-data-a/shards/tests/test_verifier_byte_table.py -q
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402,F401  (puts shards/ and pipeline/ on the path)
import byte_table as bt  # noqa: E402
import dictionary_stand_in as si  # noqa: E402
import provenance  # noqa: E402
import shard_writer as sw  # noqa: E402
import tokenize_stage as ts  # noqa: E402
import verify_shards as vs  # noqa: E402
from test_streaming_provenance import cfg, run, table  # noqa: E402,F401
from test_writer_byte_table import GOOD, argv, clean_env, dic, doc, part  # noqa: E402,F401  (the stand-ins and the streamed part)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")


def spec_of(dic, start=None, **change):
    """The ShardSpec the writer was given (argv() of test_writer_byte_table), with some values changed."""
    values = {"vocab_size": len(dic.rows), "eos_id": dic.eos_id, "tokenizer_sha256": dic.dictionary_sha256, "special_start": dic.eos_id,
              "special_end": dic.eos_id + 1, "forced_rows": len(dic.forced), "forced_start": dic.forced_start if start is None else start,
              "forced_file": str(dic.package / "MANIFEST.json")}
    values.update(change)
    return vs.make_spec(*(values[k] for k in ("vocab_size", "eos_id", "tokenizer_sha256", "special_start", "special_end", "forced_rows", "forced_start", "forced_file")))


def written(tmp_path, cfg, dic, docs=GOOD):
    work, out = part(tmp_path, cfg, docs), tmp_path / "out"
    sw.main(argv(dic, work, cfg, out))
    return work, out


def verified(work, out, table, dic, *, spec=None, folder=None, pin=None, env=None, monkeypatch=None):
    """verify_shards.verify() in dictionary mode; env: FAKE_ENC for the encoder it starts."""
    if env:
        monkeypatch.setenv("FAKE_ENC", json.dumps(env))
    return vs.verify(out, None, None, table, None, spec=spec or spec_of(dic), final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=dic.package,
                     encoder=dic.program, threads=2, byte_table_folder=folder or dic.byte_table, byte_table_sha256=pin or dic.pin)[0]


def test_shards_written_on_the_dictionary_verify_clean(tmp_path, cfg, table, dic):
    work, out = written(tmp_path, cfg, dic)
    assert verified(work, out, table, dic) == []


def test_the_first_document_is_encoded_again_and_must_be_the_shards(tmp_path, cfg, table, dic, monkeypatch):
    work, out = written(tmp_path, cfg, dic, [doc("first", " w1 w5 LIE"), doc("middle", " w2"), doc("last", " w3")])
    found = verified(work, out, table, dic, env={"lie": "LIE"}, monkeypatch=monkeypatch)   # an encoder that now writes another id for it
    assert any("document 0 (first) is not the tokens of its text" in p for p in found), found


def test_the_last_document_is_encoded_again_too(tmp_path, cfg, table, dic, monkeypatch):
    work, out = written(tmp_path, cfg, dic, [doc("first", " w2"), doc("middle", " w3"), doc("last", " w1 w5 LIE")])
    found = verified(work, out, table, dic, env={"lie": "LIE"}, monkeypatch=monkeypatch)
    assert any("document 2 (last) is not the tokens of its text" in p for p in found), found


def test_the_middle_documents_are_not_encoded_again(tmp_path, cfg, table, dic, monkeypatch):
    """Only the first and the last are re-encoded (the others are checked by their bytes and counts): a lie in the middle is not this check's."""
    work, out = written(tmp_path, cfg, dic, [doc("first", " w2"), doc("middle", " w1 w5 LIE"), doc("last", " w3")])
    assert verified(work, out, table, dic, env={"lie": "LIE"}, monkeypatch=monkeypatch) == []


def test_ids_are_decoded_through_the_byte_table_not_the_encoder(tmp_path, cfg, table, dic):
    """The encoder agrees with the shard (the same ids) but the table the verifier is given says those ids are other bytes: it sees it.
    The table is another one with the right pin: its record and files are consistent, only the row of the id the encoder writes differs."""
    work, out = written(tmp_path, cfg, dic)
    last = len(dic.rows) - 1 - dic.rows[::-1].index(b" w1")   # the id the encoder writes for " w1"
    rows = list(dic.rows)
    rows[last] = b" wX"   # the same length, other bytes
    pin = si.write_byte_table(tmp_path / "bad_table", rows)
    found = verified(work, out, table, dic, folder=tmp_path / "bad_table", pin=pin)
    assert any("document 0 (g1) does not decode to its normalized text" in p for p in found), found


def test_the_verifier_never_reads_the_pickle(tmp_path, cfg, table, dic, monkeypatch):
    work, out = written(tmp_path, cfg, dic)
    monkeypatch.setattr(ts.Dictionary, "rows", property(lambda self: pytest.fail("the verifier read Dictionary.rows (the pickle)")))
    assert verified(work, out, table, dic) == []


def test_the_forced_rows_are_read_from_the_table(tmp_path, cfg, table, dic):
    work, out = written(tmp_path, cfg, dic)
    found = verified(work, out, table, dic, spec=spec_of(dic, start=dic.forced_start + 1))
    assert any(re.search("forced row .* has the bytes .* in the dictionary", p) for p in found), found


def test_a_wrong_pin_or_no_table_is_refused_before_a_shard_is_read(tmp_path, cfg, table, dic):
    work, out = written(tmp_path, cfg, dic)
    with pytest.raises(bt.ByteTableError, match="is not the pin"):
        verified(work, out, table, dic, pin="0" * 64)
    with pytest.raises(ValueError, match="needs byte_table_folder and byte_table_sha256"):
        vs.verify(out, None, None, table, None, spec=spec_of(dic), final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=dic.package, encoder=dic.program, threads=2)


def cli(dic, out, *extra, manifest="unused.json"):
    return ["--out", str(out), "--manifest", manifest, "--pack-table", "unused.json", "--vocab-size", str(len(dic.rows)), "--eos-id", str(dic.eos_id),
            "--tokenizer-sha256", dic.dictionary_sha256, *extra]


def test_the_command_line_has_no_default_for_the_byte_table(tmp_path, dic):
    base = ["--dictionary", str(dic.package), "--encoder", str(dic.program), "--threads", "2"]
    with pytest.raises(SystemExit, match="--dictionary needs --byte-table, --byte-table-sha256 too"):
        vs.main(cli(dic, tmp_path, *base))
    with pytest.raises(SystemExit, match="--dictionary needs --byte-table-sha256 too"):
        vs.main(cli(dic, tmp_path, *base, "--byte-table", str(dic.byte_table)))
    with pytest.raises(SystemExit, match="belong to --dictionary"):
        vs.main(cli(dic, tmp_path, "--tokenizer", "t.json", "--byte-table", str(dic.byte_table)))


def test_the_command_line_refuses_a_wrong_pin_without_a_traceback(tmp_path, cfg, dic):
    wrong = ["--dictionary", str(dic.package), "--encoder", str(dic.program), "--threads", "2", "--byte-table", str(dic.byte_table),
             "--byte-table-sha256", "0" * 64, "--forced-rows", str(len(dic.forced)), "--forced-start", str(dic.forced_start),
             "--forced-placeholders", str(dic.package / "MANIFEST.json"), "--special-start", str(dic.eos_id), "--special-end", str(dic.eos_id + 1)]
    with pytest.raises(SystemExit, match="verify_shards: .*is not the pin"):
        vs.main(cli(dic, tmp_path, *wrong, manifest=str(cfg.parent.parent / "pipeline_manifest.json")))   # a real one: verify() reads it before the dictionary
