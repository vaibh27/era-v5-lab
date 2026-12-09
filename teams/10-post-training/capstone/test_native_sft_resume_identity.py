"""AUDIT-V4 PT-005: the G5 SFT resume key binds the validated slice receipt and the evaluation file's bytes on the native route, by content and not
by path: a changed receipt (length profile, firewall record, codec) or changed evaluation bytes at the same path refuses the resume, and moving
byte-identical files to a new folder still resumes. The legacy route keeps the key it always had (test_sft_g5_resume_key.py)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
try:
    from test_sft_g5_native import PINS, native_standin, write, write_receipt  # noqa: F401  (fixtures)
    from test_sft_g5_resume import _argv, _die_in_update, deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402


def crash_at_update_four(d, monkeypatch, receipt):
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        sft_g5.run(sft_g5.parse_args(_argv(d, "r", "full", "--save-every", "2", "--slice-receipt", str(receipt), steps=5)))
    restore()
    assert (d / "r" / "train_state.pt").exists()


def resume(d, receipt, train=None, eval_=None):
    argv = _argv(d, "r", "full", "--save-every", "2", "--slice-receipt", str(receipt), steps=5)
    for flag, path in (("--train", train), ("--eval", eval_)):
        if path is not None:
            argv[argv.index(flag) + 1] = str(path)
    return sft_g5.run(sft_g5.parse_args(argv))


@pytest.mark.parametrize("change", [{"max_tokens": 256}, {"firewall_record_sha256": "e" * 64}, {"codec": {"dictionary_sha256": PINS["dictionary_sha256"],
                                                                                                       "encoder_sha256": PINS["encoder_sha256"], "note": "x"}}])
def test_a_receipt_that_changed_at_the_same_path_refuses_the_resume(native_standin, monkeypatch, change):
    d, _ = native_standin
    receipt = write_receipt(d)
    crash_at_update_four(d, monkeypatch, receipt)
    write_receipt(d, **change)                      # the files are the same bytes, the receipt (a different admission or length profile) is not
    with pytest.raises(SystemExit, match="belongs to a different run"):
        resume(d, receipt)


def test_the_resume_key_binds_the_evaluation_bytes_on_the_native_route(tmp_path):
    train, ev = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train.write_text('{"id": "a"}\n')
    ev.write_text('{"id": "e1"}\n')

    class Native:
        def identity(self):
            return {"pins": "p"}

    def key():
        a = argparse.Namespace(train=train, eval=ev, steps=5, out=tmp_path / "o", save_every=2)
        return sft_g5.resume_key(a, {"block_size": 8}, torch.nn.Linear(2, 2), Native(), {"slice_receipt_sha256": "r" * 64})
    before = key()
    ev.write_text('{"id": "e2"}\n')                  # other evaluation bytes at the same path
    assert key() != before


def test_byte_identical_files_moved_to_a_new_folder_still_resume(native_standin, monkeypatch):
    d, _ = native_standin
    receipt = write_receipt(d)
    crash_at_update_four(d, monkeypatch, receipt)
    moved = d / "elsewhere"
    moved.mkdir()
    for name in ("train.jsonl", "eval.jsonl", "slice.json"):
        shutil.move(str(d / name), str(moved / name))
    done = resume(d, moved / "slice.json", moved / "train.jsonl", moved / "eval.jsonl")
    assert done["resumed_from_step"] == 2
