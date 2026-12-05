"""Three alarm states (TSAI review of #1087): each rule is evaluated, not_evaluated (with the reason) or off.

A rule that did not fire is "ok" only when it evaluated the data. AlarmMonitor.coverage() records it per rule, and
`alarms.py --jsonl ... --coverage FILE` writes it; panel 39 shows "could not evaluate" as its own state.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alarms import RULES, AlarmMonitor  # noqa: E402

G8 = Path(__file__).resolve().parents[2]
REPO = Path(__file__).resolve().parents[4]
ALARMS_PY = G8 / "alarms" / "alarms.py"
DRYRUN2 = REPO / "teams/05-architecture/results/dryrun2-1234/metrics.jsonl"


def feed(rows, **kwargs):
    mon = AlarmMonitor(**kwargs)
    for step, metrics in rows:
        mon.step(step, **metrics)
    return mon.coverage()


def test_every_rule_has_a_status_and_counts():
    cov = feed([(s, {"loss_ntp": 3.0}) for s in range(5)])
    assert set(cov) == set(RULES)
    for info in cov.values():
        assert info["status"] in ("evaluated", "not_evaluated", "off")
        assert set(info) == {"status", "rows_with_input", "rows_evaluated", "longest_consecutive",
                             "needed_consecutive", "reason"}


def test_off_rules_are_off_until_configured():
    cov = feed([(s, {"gradient_norm": 1.0, "gpu_alloc_gib": 3.0}) for s in range(5)])
    assert [cov[r]["status"] for r in ("ema_z", "static_bound", "val_regression")] == ["off"] * 3
    cov = feed([(s, {"gpu_alloc_gib": 3.0}) for s in range(5)], bounds={"gpu_alloc_gib": (None, 40.0)})
    assert cov["static_bound"]["status"] == "evaluated" and cov["static_bound"]["rows_evaluated"] == 5


def test_missing_input_is_not_evaluated():
    cov = feed([(s, {"loss_ntp": 3.0}) for s in range(200)])
    assert cov["indic_share"] == {"status": "not_evaluated", "rows_with_input": 0, "rows_evaluated": 0,
                                  "longest_consecutive": 0, "needed_consecutive": 1, "reason": "no row has indic_share"}
    assert cov["moe_routing"]["status"] == "not_evaluated" and "no row has expert_load" in cov["moe_routing"]["reason"]


def test_spike_score_before_its_window_fills_is_not_evaluated():
    assert feed([(s, {"loss_ntp": 3.0}) for s in range(50)])["spike_score"]["status"] == "not_evaluated"
    assert feed([(s, {"loss_ntp": 3.0}) for s in range(150)])["spike_score"]["status"] == "evaluated"


def test_moe_list_of_lists_is_read_per_layer():
    """The trainer's own format (a list of per-layer lists) is read, one entry per layer (TSAI review, defect 11)."""
    rows = [(s, {"expert_load": [[0.5, 0.5], [0.9, 0.1]]}) for s in range(0, 500, 50)]
    info = feed(rows, moe_patience=1)["moe_routing"]
    assert info["status"] == "evaluated" and info["rows_with_input"] == 10 and info["rows_evaluated"] == 10
    sparse = feed(rows, moe_patience=2)["moe_routing"]          # every 50 steps, default gap 1: cannot reach 2
    assert sparse["status"] == "not_evaluated" and "set --moe-gap" in sparse["reason"]
    assert feed(rows, moe_patience=2, moe_gap_steps=50)["moe_routing"]["status"] == "evaluated"


def test_moe_sparse_logging_cannot_reach_its_patience():
    rows = [(s, {"expert_load": {0: [0.5, 0.5], 1: [0.9, 0.1]}}) for s in range(0, 500, 50)]  # every 50 steps
    info = feed(rows, moe_patience=2)["moe_routing"]
    assert info["status"] == "not_evaluated" and info["rows_evaluated"] == 10 and info["longest_consecutive"] == 1
    assert "needs 2 in a row" in info["reason"]
    assert feed(rows, moe_patience=1)["moe_routing"]["status"] == "evaluated"
    every_step = [(s, {"expert_load": {0: [0.5, 0.5]}}) for s in range(5)]
    assert feed(every_step, moe_patience=3)["moe_routing"]["status"] == "evaluated"


def test_throughput_needs_its_patience_in_consecutive_steps():
    sparse = [(s, {"tokens_per_second": 1000.0}) for s in range(1, 5000, 10)]
    info = feed(sparse)["throughput_drop"]
    assert info["status"] == "not_evaluated" and info["needed_consecutive"] == 100
    assert feed([(s, {"tokens_per_second": 1000.0}) for s in range(1, 200)])["throughput_drop"]["status"] == "evaluated"


def test_coverage_survives_a_restart():
    rows = [(s, {"loss_ntp": 3.0, "tokens_per_second": 1000.0}) for s in range(1, 300)]
    straight = feed(rows)
    mon = AlarmMonitor()
    for step, m in rows[:150]:
        mon.step(step, **m)
    resumed = AlarmMonitor()
    resumed.load_state_dict(json.loads(json.dumps(mon.state_dict())))
    for step, m in rows[150:]:
        resumed.step(step, **m)
    assert resumed.coverage() == straight


def test_firing_does_not_change():
    """Coverage only records; the alarms fired are the same as before."""
    rows = [(s, {"loss_ntp": 3.0 if s != 150 else float("nan")}) for s in range(200)]
    mon = AlarmMonitor()
    fired = [a for s, m in rows for a in mon.step(s, **m)]
    assert [(a["step"], a["rule"]) for a in fired] == [(150, "non_finite")]


def _cli(*args):
    return subprocess.run([sys.executable, "-I", str(ALARMS_PY), *args], capture_output=True, text=True)


def test_cli_coverage_file_and_unchanged_stdout(tmp_path):
    f, cov = tmp_path / "m.jsonl", tmp_path / "cov.jsonl"
    f.write_text("\n".join(json.dumps({"step": s, "loss_ntp": 3.0}) for s in range(3)) + "\n", encoding="utf-8")
    out = _cli("--jsonl", str(f), "--coverage", str(cov))
    assert out.returncode == 0 and out.stdout == ""  # stdout still has alarm hits only
    rows = [json.loads(x) for x in cov.read_text(encoding="utf-8").splitlines()]
    assert [r["rule"] for r in rows] == list(RULES)
    assert "could not evaluate:" in out.stderr
    assert _cli("--coverage", str(cov)).returncode != 0  # only with --jsonl


def test_dryrun2_raw_log_moe_routing_could_not_evaluate(tmp_path):
    """The replay TSAI asked for: dry run 2's raw log, as #869 recorded it, with the default settings. moe_routing reads
    'could not evaluate', not 'ok': expert_load is readable now, but logged every 50 steps it never gives the default
    1,000 consecutive snapshots; docs/events_expert_load_w5.md section 4."""
    if not DRYRUN2.exists():
        pytest.skip("dry run 2 record not in this checkout")
    cov_file = tmp_path / "cov.jsonl"
    out = _cli("--jsonl", str(DRYRUN2), "--coverage", str(cov_file))
    assert out.returncode == 0
    cov = {r["rule"]: r for r in map(json.loads, cov_file.read_text(encoding="utf-8").splitlines())}
    moe = cov["moe_routing"]
    assert moe["status"] == "not_evaluated" and moe["rows_with_input"] == 24 and moe["rows_evaluated"] == 24
    assert moe["longest_consecutive"] == 1 and "needs 1000 in a row" in moe["reason"] and "--moe-gap" in moe["reason"]
    assert cov["indic_share"]["status"] == "not_evaluated"  # the raw log has no composition
    assert [cov[r]["status"] for r in ("non_finite", "spike_score", "throughput_drop")] == ["evaluated"] * 3
    fired = {json.loads(x)["rule"] for x in out.stdout.splitlines()}
    assert fired == {"spike_score", "throughput_drop"}



def test_dryrun2_raw_log_moe_routing_fires_with_the_logging_gap(tmp_path):
    """With --moe-gap 50 (dry run 2 logs expert_load every 50 steps) and --moe-patience 3, the rule evaluates the raw
    log and fires at step 150 in every layer: three snapshots in a row over the MaxVio limit (50, 100, 150). Worth a
    look by Team 05; 24 snapshots are not proof of a sustained fault."""
    if not DRYRUN2.exists():
        pytest.skip("dry run 2 record not in this checkout")
    cov_file = tmp_path / "cov.jsonl"
    out = _cli("--jsonl", str(DRYRUN2), "--moe-patience", "3", "--moe-gap", "50", "--coverage", str(cov_file))
    assert out.returncode == 0
    moe = [json.loads(x) for x in out.stdout.splitlines() if '"moe_routing"' in x]
    assert {a["step"] for a in moe[:8]} == {150} and len({a["layer"] for a in moe[:8]}) == 8
    cov = {r["rule"]: r for r in map(json.loads, cov_file.read_text(encoding="utf-8").splitlines())}
    assert cov["moe_routing"]["status"] == "evaluated" and cov["moe_routing"]["longest_consecutive"] == 24


def test_moe_gap_option_needs_jsonl_and_a_positive_value(tmp_path):
    no_jsonl = _cli("--moe-gap", "50")
    assert no_jsonl.returncode != 0 and "--moe-gap" in no_jsonl.stderr
    f = tmp_path / "m.jsonl"
    f.write_text('{"step": 1, "loss_ntp": 3.0}\n', encoding="utf-8")
    assert _cli("--jsonl", str(f), "--moe-gap", "0").returncode != 0
