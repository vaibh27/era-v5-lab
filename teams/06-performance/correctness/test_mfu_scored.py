"""MFU on scored tokens (docs/METRICS.md section 2.3): padding is not counted as model work."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from models.config import ModelConfig
from models.gpt import GPT
from perfkit.bench import compute_metrics, scored_mfu, summary
from perfkit.schema import example_run, validate_run


def _setup():
    core = GPT(ModelConfig(n_layer=1, n_embd=32, n_head=2, block_size=8, vocab_size=64,
                           embedding="table", reversible=False))
    return SimpleNamespace(core=core, loader=SimpleNamespace(B=2, T=4), opt=SimpleNamespace(flops=lambda: 0.0))


def test_no_mask_scored_mfu_equals_mfu():
    # 8 positions, all scored: the two values are the same number
    out = compute_metrics(_setup(), 10.0, 312.0, scored_bytes_per_step=8)
    assert out["mfu_scored"] == out["mfu"]
    assert out["scored_model_tflops_per_s"] == out["model_tflops_per_s"]
    assert out["mfu_scored_unavailable_reason"] is None


def test_padding_lowers_scored_mfu_only():
    # 8 positions, 5 scored, 10 ms: mfu over 800 positions/s, mfu_scored over 500 scored tokens/s
    s = _setup()
    full = compute_metrics(s, 10.0, 312.0, scored_bytes_per_step=8)
    out = compute_metrics(s, 10.0, 312.0, scored_tokens_per_step=5, scored_bytes_per_step=5)
    fpt = out["model_flops_per_token"]
    assert out["mfu"] == pytest.approx(fpt * 800 / 312e12)            # positions-based value unchanged
    assert out["mfu"] == full["mfu"] and out["hfu"] == full["hfu"]     # hfu stays positions-based too
    assert out["tokens_per_s"] == pytest.approx(800.0)
    assert out["mfu_scored"] == pytest.approx(fpt * 500 / 312e12)
    assert out["mfu_scored"] == pytest.approx(out["mfu"] * 5 / 8)
    assert out["scored_model_tflops_per_s"] == pytest.approx(fpt * 500 / 1e12)


def test_no_peak_gives_the_same_reason_as_mfu():
    out = compute_metrics(_setup(), 10.0, None, "unknown_gpu", scored_tokens_per_step=5, scored_bytes_per_step=5)
    assert out["mfu"] is None and out["mfu_scored"] is None
    assert out["mfu_scored_unavailable_reason"] == out["mfu_unavailable_reason"] == "unknown_gpu"
    assert out["scored_model_tflops_per_s"] is not None                # the work rate needs no peak


def test_scored_mfu_formula():
    # 1 GFLOP per token x 1,000 scored tokens/s = 1 TFLOP/s, over a 100 TFLOP/s peak = 1%
    out = scored_mfu({"model_flops_per_token": 1e9, "hw_flops_per_token": 2e9}, 1000.0, 100.0)
    assert out == {"scored_model_tflops_per_s": pytest.approx(1.0), "mfu_scored": pytest.approx(0.01),
                   "mfu_scored_unavailable_reason": None}


def test_schema_accepts_old_runs_and_checks_the_reason_pair():
    run = example_run()
    assert "mfu_scored" not in run["metrics"] and validate_run(run) == []    # older run JSON stays valid
    ok = copy.deepcopy(run)
    ok["metrics"].update(mfu_scored=0.02, mfu_scored_unavailable_reason=None)
    assert validate_run(ok) == []
    missing = copy.deepcopy(run)
    missing["metrics"].update(mfu_scored=None, mfu_scored_unavailable_reason=None)
    assert any("mfu_scored_unavailable_reason is required" in p for p in validate_run(missing))
    both = copy.deepcopy(run)
    both["metrics"].update(mfu_scored=0.02, mfu_scored_unavailable_reason="unknown_gpu")
    assert any("mfu_scored_unavailable_reason must be null" in p for p in validate_run(both))


def test_summary_shows_scored_mfu_only_when_counts_differ():
    stats = {"median": 10.0, "p10": 9.0, "p90": 11.0, "spread_pct": 2.0}
    run = {"meta": {"gpu": "GPU", "dtype": "bf16", "batch_size": 2, "seq_len": 4, "vocab_size": 64,
                    "commit": "0" * 40, "dirty": False, "tag": "t"},
           "clean": {"step_ms": stats, "data_ms": stats},
           "metrics": {"tokens_per_s": 800.0, "mfu": 0.08, "hfu": 0.09,
                       "positions_per_s": 800.0, "scored_tokens_per_s": 800.0, "mfu_scored": 0.08}}
    assert "scored" not in summary(run, 1)
    run["metrics"].update(scored_tokens_per_s=500.0, mfu_scored=0.05)
    line = next(l for l in summary(run, 1).splitlines() if "MFU" in l)
    assert "MFU 8.0% (scored 5.0%)   HFU 9.0%" in line
