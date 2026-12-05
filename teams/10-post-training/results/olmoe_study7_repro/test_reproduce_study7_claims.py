from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import reproduce_study7_claims as repro


def test_cli_defaults_and_selection():
    default = repro.parse_args([])
    assert (default.tier, default.claims, default.seed) == (None, (1, 2, 3, 4), 1234)
    assert repro.parse_args(["--tier", "A", "--claims", "2,1"]).claims == (1, 2)
    assert repro.parse_args(["--tier", "dry"]).tier == repro.parse_args(["--dry"]).tier == "dry"


@pytest.mark.parametrize("options", [["--claims", value] for value in ("0", "1,1", "1,", "12", "")] + [
    ["--dry", "--tier", "L"],
])
def test_cli_rejects_invalid_options(options):
    with pytest.raises(SystemExit) as e:
        repro.parse_args(options)
    assert e.value.code == 2


def test_split_membership_and_original_order():
    ids = [int(i) for i in (repro.HERE / "heldout_ids.txt").read_text().split()]
    order = "".join(f"mbpp/{i}\n" for i in ids).encode()
    assert hashlib.sha256(order).hexdigest() == "9b7a85f77251ffcbceccc147b7febf06e67cc84fc7b507cff77c046b7f706c35"
    train = [{"task_id": i} for i in reversed(range(601, 975))]
    test = [{"task_id": i} for i in reversed(range(11, 511))]
    assert [r["task_id"] for r in repro.ordered_rows("train", train)] == list(range(601, 975))
    assert [r["task_id"] for r in repro.ordered_rows("test", test, ids)] == ids
    with pytest.raises(RuntimeError, match="test IDs"):
        repro.ordered_rows("test", test, [601, *ids[1:]])
    with pytest.raises(RuntimeError, match="train split"):
        repro.ordered_rows("train", [test[0], *train[1:]])


def test_sha256_rejects_changed_shard(tmp_path):
    shard = tmp_path / "fixture.safetensors"
    shard.write_bytes(b"weights")
    repro.verify_sha256(shard, hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        repro.verify_sha256(shard, hashlib.sha256(b"other").hexdigest())


def test_function_only_reward_uses_train_and_heldout_contract():
    # A synthetic function passes two official-style assertions and fails the third.
    from mbpp_task import score

    row = {"test_setup_code": "", "test_list": ["assert f(3) == 3", "assert f(7) == 7", "assert f(9) == 1"]}
    completion = "def f(x):\n    return x\n```\n"
    assert score(row, completion, heldout=False, truncated=False) == (1.0, "pass2_fail3")
    assert score(row, completion, heldout=True, truncated=False) == (0.0, "pass2_fail3")
    assert score(row, completion.split("```")[0], heldout=False, truncated=True) == (0.0, "no_function")


def assert_numeric_metrics(value):
    if isinstance(value, dict):
        for item in value.values():
            assert_numeric_metrics(item)
    elif isinstance(value, list):
        for item in value:
            assert_numeric_metrics(item)
    elif isinstance(value, str):
        assert value in {"objective_v1", "dr_grpo", "gspo"}
    else:
        assert math.isfinite(value)


def launch(tmp_path, *claims):
    script = repro.HERE / "reproduce_study7_claims.py"
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(script), "--dry", "--claims", ",".join(claims)], cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"},
        text=True, capture_output=True, timeout=20, check=True,
    )
    assert time.monotonic() - started < 20
    assert "Wrote claims_summary.json and claims_summary.md." in result.stdout
    return [(tmp_path / name).read_bytes() for name in ("claims_summary.json", "claims_summary.md")]


def test_dry_end_to_end(tmp_path):
    status_args = ("status", "--porcelain", "--untracked-files=all")
    status_before = repro.git(*status_args)
    first = launch(tmp_path, "1", "2", "3", "4")
    assert launch(tmp_path, "1", "2", "3", "4") == first
    data = json.loads(first[0])
    assert data["mode"] == "synthetic CPU smoke"
    assert data["seed"] == 1234 and data["git_commit"] == repro.git("rev-parse", "HEAD")
    assert data["hardware"]["device"] == "CPU"
    assert data["verified_weight_shards"] == 0
    assert data["command"].endswith("--dry --claims 1,2,3,4")
    claims = data["claims"]
    assert list(claims) == ["1", "2", "3", "4"]
    assert_numeric_metrics(claims)
    assert claims["1"]["mixed_groups"] > 0
    repeat = claims["2"]["identical_repeat"]
    assert repeat["max_abs_logprob_gap"] == repeat["mean_abs_logprob_gap"] == repeat["k3"] == 0.0
    assert repeat["top1_flip_share_by_layer"] == repeat["topk_set_flip_share_by_layer"] == [0.0, 0.0]
    assert claims["3"]["updated_steps"] == 2 and claims["3"]["sequences"] > 0
    assert {arm: entry["draws"] for arm, entry in claims["4"]["arms"].items()} == {"V": 8, "D": 8, "S": 8}
    for n in claims:
        assert f"## Claim {n} ".encode() in first[1]
    for payload in first:
        for forbidden in (b'"prompt"', b'"completion"', b'"test_list"', b'```python', b"def f(", b"assert f(",
                          str(Path.home()).encode()):
            assert forbidden not in payload
    assert sorted(p.name for p in tmp_path.iterdir()) == ["claims_summary.json", "claims_summary.md"]
    assert repro.git(*status_args) == status_before


def test_diagnostic_selection(tmp_path):
    payload, md = launch(tmp_path, "1", "2")
    assert set(json.loads(payload)["claims"]) == {"1", "2"}
    assert b"## Claim 3 " not in md and b"## Claim 4 " not in md
