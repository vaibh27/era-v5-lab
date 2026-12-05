"""CPU tests for eval/r1_production_run.py (G10-4): the checks refuse a wrong config, tokenizer, table or work folder,
and --dry-run prints the chain. A fake run folder stands in for a G5 delivery; the release tokenizer and the KE2 table
come from this checkout (skipped when they are absent).

    python -m pytest teams/10-post-training/eval/test_r1_production_run.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r1_production_run as rp  # noqa: E402

TABLE = rp.TABLES / "p1536-s0" / "raw_table_P32.npz"
needs_inputs = pytest.mark.skipif(not (rp.TOKENIZER.is_file() and TABLE.is_file()),
                                  reason="release tokenizer or KE2 table not in this checkout")


def _run_folder(tmp_path: Path, block_size=2048, tok_sha=None, table_sha=None) -> Path:
    rf = tmp_path / "run"
    rf.mkdir()
    (rf / "checkpoint.pt").write_bytes(b"stand-in")
    man = {"run_id": "fake-1", "config": {"model": {"block_size": block_size}},
           "artifacts": {"tokenizer_sha256": tok_sha or rp.sha256_file(rp.TOKENIZER),
                         "table_file_sha256": table_sha or rp.sha256_file(TABLE)}}
    (rf / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return rf


def _config(tmp_path: Path, context=2048) -> Path:
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"name": "prod-like", "context": context}), encoding="utf-8")
    return p


@needs_inputs
def test_checks_pass_and_find_the_table_by_sha(tmp_path):
    c = rp.checks(_run_folder(tmp_path), _config(tmp_path))
    assert c["block_size"] == 2048 and rp.sha256_file(c["table"]) == rp.sha256_file(TABLE)


@needs_inputs
def test_a_config_whose_context_is_not_the_block_size_is_refused(tmp_path):
    with pytest.raises(rp.RunError, match="block_size 2048"):
        rp.checks(_run_folder(tmp_path), _config(tmp_path, context=4096))


@needs_inputs
def test_a_run_trained_with_another_tokenizer_is_refused(tmp_path):
    with pytest.raises(rp.RunError, match="not the run's tokenizer"):
        rp.checks(_run_folder(tmp_path, tok_sha="0" * 64), _config(tmp_path))


@needs_inputs
def test_a_table_sha_with_no_file_is_refused(tmp_path):
    with pytest.raises(rp.RunError, match="no KE2 table"):
        rp.checks(_run_folder(tmp_path, table_sha="f" * 64), _config(tmp_path))


@needs_inputs
def test_dry_run_prints_the_six_steps_and_writes_nothing(tmp_path, capsys):
    work = tmp_path / "work"
    rc = rp.main(["--run-folder", str(_run_folder(tmp_path)), "--config", str(_config(tmp_path)), "--work", str(work),
                  "--source-dir", "qasc=/data/qasc", "--dry-run"])
    out = capsys.readouterr().out.splitlines()
    assert rc == 0 and not work.exists()
    assert [line.split("]")[0].lstrip("[") for line in out[1:]] == ["g5_root", "probe", "adapter", "stage_B", "stage_C",
                                                                   "report"]
    assert "--backend team5" in out[4] and f"--categories {rp.STAGE_B}" in out[4]
    assert "--execute-code" in out[5] and f"--categories {rp.STAGE_C}" in out[5] and "qasc=/data/qasc" in out[5]
    assert "--origin g5_delivery" in out[3]


@needs_inputs
def test_steps_keep_the_resolver_and_refuse_unknown_names(tmp_path, capsys):
    args = ["--run-folder", str(_run_folder(tmp_path)), "--config", str(_config(tmp_path)),
            "--work", str(tmp_path / "w"), "--dry-run"]
    assert rp.main(args + ["--steps", "probe"]) == 0
    names = [line.split("]")[0].lstrip("[") for line in capsys.readouterr().out.splitlines()[1:]]
    assert names == ["g5_root", "probe"]
    with pytest.raises(SystemExit):
        rp.main(args + ["--steps", "probe,train"])


def test_a_work_folder_inside_the_repository_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository"):
        rp.main(["--run-folder", str(tmp_path), "--config", str(tmp_path / "c.json"), "--work", str(HERE / "w"),
                 "--dry-run"])
