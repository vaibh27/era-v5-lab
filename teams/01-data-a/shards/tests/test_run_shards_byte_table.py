"""run_shards.py in dictionary mode (KE2's #1540) and the pinned plain byte table: its two arguments reach every writer and the verifier, the
pin is checked once before anything is written, and they have no default. (That the runner records the table's pin and the encoder's sha256 in
its settings, and compares them on a rerun, is the provenance step.)

The dictionary, byte table and encoder are the stand-ins of dictionary_stand_in.py (the encoder a program that runs the fake: skipped on
Windows); the streamed part is test_streaming_provenance.py's.

  python -m pytest teams/01-data-a/shards/tests/test_run_shards_byte_table.py -q
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402,F401  (puts shards/ and pipeline/ on the path)
import run_shards as rs  # noqa: E402
import shard_writer as sw  # noqa: E402
from test_streaming_provenance import cfg, run, table  # noqa: E402,F401
from test_writer_byte_table import GOOD, clean_env, dic, part  # noqa: E402,F401  (the stand-ins and the streamed part)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
PART = "train/pk-a/part-00000.parquet"


def argv(dic, work, cfg, table, out, *, pin=None, drop=(), extra=("--in-process",)):
    words = ["--input", str(work / "01-f2"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
             "--dictionary", str(dic.package), "--encoder", str(dic.program), "--threads", "2",
             "--byte-table", str(dic.byte_table), "--byte-table-sha256", pin or dic.pin,
             "--vocab-size", str(len(dic.rows)), "--eos-id", str(dic.eos_id), "--tokenizer-sha256", dic.dictionary_sha256,
             "--special-start", str(dic.eos_id), "--special-end", str(dic.eos_id + 1),
             "--forced-rows", str(len(dic.forced)), "--forced-start", str(dic.forced_start), "--forced-placeholders", str(dic.package / "MANIFEST.json"),
             "--dataset-version", "corpus-v1", "--pack-table", str(table), "--out", str(out), *extra]
    for name in drop:
        i = words.index(name)
        words = words[:i] + words[i + 2:]
    return words


def summary_of(out):
    return json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))


def test_the_runner_writes_a_part_through_the_byte_table_and_the_verifier_accepts_it(tmp_path, cfg, table, dic):
    """The runner's own verification is off here (see the next test); verify_shards.verify() is run by hand on what it wrote."""
    import provenance
    import verify_shards as vs
    from test_verifier_byte_table import spec_of
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out, extra=("--in-process", "--no-verify"))) == 0
    s = summary_of(out)
    assert s["parts"][PART]["status"] == "written" and s["parts"][PART]["docs"] == len(GOOD)
    problems, _ = vs.verify(out, None, None, table, None, spec=spec_of(dic), final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=dic.package,
                            encoder=dic.program, threads=2, byte_table_folder=dic.byte_table, byte_table_sha256=dic.pin)
    assert problems == []


def test_the_runner_verifies_its_own_summary_in_dictionary_mode(tmp_path, cfg, table, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out)) == 0
    assert summary_of(out)["verified"] is True


def test_each_writer_process_gets_the_byte_table_arguments(tmp_path, cfg, table, dic):
    """With a process per part (no --in-process) the part is written by a shard_writer of its own; it can only do so with the table's arguments."""
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out, extra=("--no-verify",))) == 0
    assert summary_of(out)["parts"][PART]["status"] == "written"


def test_the_writers_command_line_carries_the_pin(tmp_path, cfg, table, dic, monkeypatch):
    seen = []
    real = rs.write_one
    monkeypatch.setattr(rs, "write_one", lambda path, a, row, index: (seen.append((a.byte_table, a.byte_table_sha256)), real(path, a, row, index))[1])
    rs.main(argv(dic, part(tmp_path, cfg), cfg, table, tmp_path / "out", extra=("--in-process", "--no-verify")))
    assert seen == [(dic.byte_table, dic.pin)]


def nothing_written(out):
    return not out.exists() or not any(out.iterdir())


def test_a_wrong_pin_is_refused_before_any_part_is_written(tmp_path, cfg, table, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    with pytest.raises(SystemExit, match="run_shards: .*is not the pin.*Nothing was written"):
        rs.main(argv(dic, work, cfg, table, out, pin="0" * 64))
    assert nothing_written(out)


def test_a_changed_table_is_refused_before_any_part_is_written(tmp_path, cfg, table, dic):
    path = dic.byte_table / "byte_table_bytes.bin"
    data = bytearray(path.read_bytes())
    data[300] ^= 1
    path.write_bytes(bytes(data))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="its sha256 is not the one in byte_table.sha256.*Nothing was written"):
        rs.main(argv(dic, part(tmp_path, cfg), cfg, table, out))
    assert nothing_written(out)


@pytest.mark.parametrize("drop, message", [("--byte-table", "needs --byte-table too"), ("--byte-table-sha256", "needs --byte-table-sha256 too")])
def test_the_byte_table_arguments_have_no_default(tmp_path, cfg, table, dic, drop, message):
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=message):
        rs.main(argv(dic, part(tmp_path, cfg), cfg, table, out, drop=[drop]))
    assert nothing_written(out)


def test_a_tokenizer_json_takes_no_byte_table(tmp_path, cfg, table, dic):
    words = argv(dic, part(tmp_path, cfg), cfg, table, tmp_path / "out", drop=["--dictionary", "--encoder", "--threads"])
    with pytest.raises(SystemExit, match="belong to --dictionary"):
        rs.main(words + ["--tokenizer", str(dic.package / "tokenizer_p1536.json")])
