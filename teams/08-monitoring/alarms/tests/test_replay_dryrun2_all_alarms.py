"""Tests for unified Week 5 dryrun2-1234 alarm replay (`replay_dryrun2_all_alarms.py`)."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_dryrun2_all_alarms import ALL_RULES, run_all_replays


def test_all_nine_team8_alarms_fire_once_on_dryrun2_replay():
    res = run_all_replays()
    assert res["steps"] == 1222
    assert res["natural_count"] == 3
    fired = res["events_by_rule"]
    assert set(fired.keys()) == set(ALL_RULES), f"missing rules: {set(ALL_RULES) - set(fired.keys())}"

    # Verify none of the 4 injected rules fire on the unmodified dryrun2-1234 run
    assert res["unmodified_injected_counts"] == {
        "non_finite": 0,
        "moe_routing": 0,
        "static_bound": 0,
        "eval_lag": 0,
    }

    # Verify natural default dryrun2-1234 firings
    assert fired["indic_share"]["step"] == 50  # first full window: indic_window 50 (docs/composition_w5.md §3)
    assert fired["indic_share"]["severity"] == "page"
    assert fired["throughput_drop"]["step"] == 226
    assert fired["throughput_drop"]["severity"] == "warn"
    assert fired["spike_score"]["step"] == 1184
    assert fired["spike_score"]["severity"] == "page"

    # Verify natural opt-in dryrun2-1234 firings
    assert fired["ema_z"]["step"] == 544
    assert fired["ema_z"]["severity"] == "warn"
    assert fired["val_regression"]["step"] == 50
    assert fired["val_regression"]["severity"] == "warn"

    # Verify exact step and severity of every single-fault injected firing
    assert fired["non_finite"]["step"] == 1221
    assert fired["non_finite"]["severity"] == "stop"
    assert fired["moe_routing"]["step"] == 1221
    assert fired["moe_routing"]["severity"] == "warn"
    assert fired["static_bound"]["step"] == 1221
    assert fired["static_bound"]["severity"] == "warn"

    # Verify real EvalLagMonitor.check() event shape and once-per-episode latch
    assert res["eval_lag_episode_pages"] == 1
    assert fired["eval_lag"]["metric"] == "eval_mini"
    assert fired["eval_lag"]["rule"] == "eval_lag"
    assert fired["eval_lag"]["severity"] == "page"
    assert fired["eval_lag"]["step"] == 590
    assert fired["eval_lag"]["eval_step"] == 195
    assert fired["eval_lag"]["lag_s"] > 1200.0
