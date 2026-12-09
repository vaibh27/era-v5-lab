"""V3-PF-001: the Muon summary takes batch and sequence from the resolved overrides and flags a raw rate that does not reconcile with them."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "jobs"))
import run_dryrun2_muon_ns as r  # noqa: E402

CFG = ["run.batch_size=8", "model.block_size=2048"]


def test_later_overrides_win_over_the_fixed_config_table():
    assert r._resolved_shape(CFG, [], 8, 2048) == (8, 2048)
    assert r._resolved_shape(CFG, ["model.block_size=4096", "run.batch_size=1"], 8, 2048) == (1, 4096)


def test_the_derived_rate_uses_the_resolved_work_and_reconciles_with_the_raw_rate():
    b, t = r._resolved_shape(CFG, ["model.block_size=4096", "run.batch_size=1"], 8, 2048)
    step_ms, tps = 1000.0, 4096.0
    assert r._rates(step_ms, b, t)["positions_per_s"] == tps               # was 16384: four times the raw rate
    assert r._work_check(tps, step_ms, b, t) == ""
    assert "implies 4096" in r._work_check(tps, step_ms, 8, 2048)         # the old denominator is caught


# --- V4-PF-001: a missing or inconsistent measurement is NOT_MEASURED, never a speedup of 1.0 ---

import json  # noqa: E402


def _run_main(monkeypatch, tmp_path, runner):
    monkeypatch.setattr(r, "_run_bench", runner)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), "--batch", "B8T2048", "--seeds", "1", "--synthetic"])
    rc = r.main()
    return rc, json.loads((tmp_path / "result_muon_ns.json").read_text())


def _writer(tmp_path, clean, tps, ns=1.0, missing=False):
    def run(cmd):
        if not missing:
            tag = next(cmd[i + 1] for i, a in enumerate(cmd) if a == "--tag")
            impl = "loop" if "loop" in tag else "batched"
            step = clean * (2.0 if impl == "loop" else 1.0) if isinstance(clean, (int, float)) else clean
            rec = {"clean": {"step_ms": {"median": step}} if clean is not None else {},
                   "metrics": {"tokens_per_s": tps if tps is not None else 16384 * 1000.0 / step}, "layer": {"regions": {"opt:opt.muon.ns": {"median": ns}}, "step_ms": {"median": 10}}}
            (tmp_path / f"{tag}.json").write_text(json.dumps(rec))
        return 0, "fixture", 0.0
    return run


def test_missing_record_gives_not_measured_and_nonzero_exit(monkeypatch, tmp_path):
    rc, out = _run_main(monkeypatch, tmp_path, _writer(tmp_path, 1, 1, missing=True))
    assert rc != 0 and out["status"] == "NOT_MEASURED" and out["speedup_loop_to_batched"] is None
    assert all(c["measurement"] == "NOT_MEASURED" and c["shape_check"] != "ok" for c in out["cases"])


def test_missing_clean_section_zero_negative_and_nonfinite_are_not_measured(monkeypatch, tmp_path):
    for clean in (None, 0.0, -5.0, float("nan"), float("inf")):
        d = tmp_path / str(clean); d.mkdir()
        rc, out = _run_main(monkeypatch, d, _writer(d, clean, 16384 / 100.0))
        assert rc != 0 and out["speedup_loop_to_batched"] is None, clean


def test_inconsistent_work_is_not_measured(monkeypatch, tmp_path):
    rc, out = _run_main(monkeypatch, tmp_path, _writer(tmp_path, 100.0, 999.0))   # 999 tok/s x 0.1 s is not 8 x 2048
    assert rc != 0 and out["status"] == "NOT_MEASURED" and out["speedup_loop_to_batched"] is None


def test_a_clean_matched_run_reports_a_speedup_with_provenance(monkeypatch, tmp_path):
    rc, out = _run_main(monkeypatch, tmp_path, _writer(tmp_path, 100.0, None))   # loop 200 ms, batched 100 ms, rates match B x T
    assert rc == 0 and out["status"] == "complete" and out["speedup_loop_to_batched"] == 2.0
    assert out["cases"][0]["raw_record_sha256"] and out["cases"][0]["resolved_overrides"] and out["source_commit"]
