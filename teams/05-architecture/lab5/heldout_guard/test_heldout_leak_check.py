"""heldout_leak_check.py: the loader's train shards against the held-out file a run scores (#1006 follow-up).

Shards are written with Data A's test helper (G6's baseline tokenizer), so a leak can be planted.

  python -m pytest teams/05-architecture/lab5/heldout_guard/test_heldout_leak_check.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "01-data-a" / "shards" / "tests"))
sys.path.insert(0, str(HERE))
import test_leak_check as T  # noqa: E402  (Data A's write_shard, tokenizer and texts)
import heldout_leak_check as H  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "harness"))
from week2 import mixture_source  # noqa: E402


def heldout(path, texts):
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    return path


def run(tmp_path, held):
    out = tmp_path / "leak"
    code = H.main(["--train", str(tmp_path / "tr"), "--heldout", str(held), "--tokenizer", str(T.BASE), "--out", str(out)])
    if not (out / "leak_summary.json").is_file():
        return code, None, None
    with (out / "leaks.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    return code, json.loads((out / "leak_summary.json").read_text(encoding="utf-8")), rows


def test_no_shared_doc_passes_and_the_trainer_guard_accepts_it(tmp_path):
    m0 = T.write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", T.WATER), ("a1", T.GO)])
    m1 = T.write_shard(tmp_path / "tr", "pk-b-train-000000", [("b0", T.HINDI)])
    T.write_shard(tmp_path / "tr", "pk-a-validation-000000", [("v0", T.STARS)])        # not train: not read
    held = heldout(tmp_path / "heldout_v1.jsonl", [T.STARS])
    code, s, rows = run(tmp_path, held)
    assert code == 0 and s["passed"] and rows == []
    assert s["sets"]["train"]["shards"] == 2 and s["heldout_sets"][0]["docs"] == 1
    sha = hashlib.sha256(held.read_bytes()).hexdigest()
    assert s["heldout_sets"][0]["sha256"] == sha
    shards = {m["shard_id"]: m["payload_sha256"] for m in (m0, m1)}
    manifest = T.lc.shard_list_sha256({k: {"payload_sha256": v} for k, v in shards.items()})
    assert s["sets"]["train"]["shard_list_sha256"] == manifest           # Team 6's loader manifest, same text
    assert mixture_source.check_leak_summary(s, shards, manifest, heldout_sha256=sha) == []
    other = hashlib.sha256(b"another file").hexdigest()
    assert mixture_source.check_leak_summary(s, shards, manifest, heldout_sha256=other)


def test_a_planted_leak_is_found_at_both_levels(tmp_path):
    T.write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", T.WATER), ("a1", T.GO)])
    code, s, rows = run(tmp_path, heldout(tmp_path / "h.jsonl", [T.STARS, T.GO]))
    assert code == 1 and not s["passed"]
    assert rows == [["tokens+h1", "2", "pk-a-train-000000", "1"]]
    assert s["leaks"]["by_level"] == {"tokens": {"pairs": 1}, "h1": {"pairs": 1}}


def test_a_case_and_spacing_variant_is_an_h1_leak(tmp_path):
    T.write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", T.WATER)])
    code, s, rows = run(tmp_path, heldout(tmp_path / "h.jsonl", [T.WATER.upper().replace(" ", "  ")]))
    assert code == 1 and rows == [["h1", "1", "pk-a-train-000000", "0"]]


def test_refused_without_train_shards_or_with_another_tokenizer(tmp_path, capsys):
    held = heldout(tmp_path / "h.jsonl", [T.STARS])
    (tmp_path / "tr").mkdir()
    assert run(tmp_path, held)[0] == 2
    T.write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", T.WATER)], tokenizer_sha="f" * 64)
    assert run(tmp_path, held)[0] == 2
    assert "tokenizer_sha256" in capsys.readouterr().out
