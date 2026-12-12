"""V10-PT-002: a final SFT model carries the exposure snapshot it was trained up to, in a versioned sidecar bound to its exact digest.

Covers the plain safetensors file, Team 7's final export and the kept run folder, with the real guard, the real Checkpointer on a directory
store and the tiny CPU model. The reference is prepared after the last update and confirmed only once the exact model file is on disk.

    python -m pytest capstone/test_sft_g5_final_exposure.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "rl-loop")]
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("torch.distributed.checkpoint")
from test_sft_g5_exposure import budget, totals  # noqa: E402
from test_sft_g5_resume import _die_in_update, _run, deterministic, standin  # noqa: E402,F401
from test_sft_g5_resume_team7 import _crash, _t7  # noqa: E402
import exposure_artifact as xa  # noqa: E402
import sft_g5  # noqa: E402


def _guard(d: Path, name: str, **kw) -> list:
    p = d / f"{name}.budget.json"
    p.write_text(json.dumps(budget(d, ledger_path=str(d / f"{name}.ledger.jsonl"), **kw)))
    return ["--exposure-budget", str(p)]


def _t(d: Path, name: str, **kw) -> dict:
    return totals(d, name, ledger_path=str(d / f"{name}.ledger.jsonl"), **kw)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar(d: Path, name: str) -> dict:
    return json.loads(xa.sidecar_path(d / name / "model.safetensors").read_text())


def _assert_final_is_accepted(d: Path, name: str, report: dict, **kw) -> dict:
    """The sidecar is bound to the file's digest, names the report's final reference, and that reference is the ledger's confirmed frontier."""
    side = _sidecar(d, name)
    assert side["format"] == "g10-final-exposure" and side["version"] == 1 and side["kind"] == "plain_safetensors"
    assert side["artifact_sha256"] == _sha(d / name / "model.safetensors")
    assert side["snapshot"]["checkpoint"] == report["final_exposure_ref"]["checkpoint"]
    assert side["snapshot"]["checkpoint"].startswith(f"{name}:final.a")
    t = _t(d, name, **kw)
    assert t["frontier"] == side["snapshot"]["checkpoint"]
    assert t["accepted_lineage"] == t["processed"] > 0 and t["reserved"] == 0
    return side


def test_a_run_with_no_interval_save_binds_its_final_snapshot(standin):
    report = _run(standin, "a", "full", *_guard(standin, "a"))
    side = _assert_final_is_accepted(standin, "a", report)
    assert side["steps"] == 7 and side["transform"]["method"] == "full" and not side["transform"]["lora_merged"]


@pytest.mark.parametrize("method,key", [("lora", "lora_merged"), ("dt", "dt_baked")])
def test_the_merge_or_bake_step_is_named_in_the_sidecar(standin, method, key):
    report = _run(standin, "a", method, *_guard(standin, "a"))
    side = _assert_final_is_accepted(standin, "a", report)
    assert side["transform"][key] is True
    assert (side["transform"]["keep_masks_sha256"] is not None) == (method == "dt")


def test_a_final_step_that_is_not_a_multiple_of_the_interval_is_still_accepted(standin):
    report = _run(standin, "a", "full", "--save-every", "2", *_guard(standin, "a"))        # saves at 2, 4, 6; the seventh update has no save
    _assert_final_is_accepted(standin, "a", report)


def test_team7_interval_saves_leave_the_final_tail_accepted_too(standin):
    report = _run(standin, "a", "full", *_t7(standin, "a", 2), *_guard(standin, "a"))
    _assert_final_is_accepted(standin, "a", report)
    assert report["team7_checkpoint"]["export_sha256"] == _sha(Path(report["team7_checkpoint"]["export_path"]))


def test_the_team7_final_export_has_its_own_sidecar_bound_to_the_export_digest(standin):
    report = _run(standin, "a", "full", "--team7-ckpt-remote", str(standin / "store"), "--team7-allow-unchecked-env", *_guard(standin, "a"))
    plain = _assert_final_is_accepted(standin, "a", report)
    export = Path(report["team7_checkpoint"]["export_path"])
    side = json.loads(xa.sidecar_path(export).read_text())
    assert side["kind"] == "team7_final_export" and side["artifact_sha256"] == report["team7_checkpoint"]["export_sha256"] == _sha(export)
    assert side["snapshot"] == plain["snapshot"]                                       # the same final reference, bound to the other file's digest
    assert side["transform"]["team7"]["run_id"] == "a" and side["transform"]["team7"]["step"] == 7
    assert xa.read(export, _sha(export))["snapshot"]["checkpoint"] == plain["snapshot"]["checkpoint"]


def test_the_kept_run_folder_has_a_sidecar_bound_to_its_manifest(standin):
    report = _run(standin, "a", "full", "--keep-weights-dir", str(standin / "kept"), "--keep-run-id", "k", *_guard(standin, "a"))
    plain = _assert_final_is_accepted(standin, "a", report)
    kept = report["kept_weights"]
    side = xa.read(Path(kept["run_dir"]), kept["manifest_sha256"])
    assert side["kind"] == "kept_run_folder" and side["snapshot"] == plain["snapshot"]
    assert side["transform"]["state_digest"] == kept["state_digest"]


def test_a_resumed_run_binds_the_same_accepted_total_as_an_unbroken_run(standin, monkeypatch):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole"), *_guard(standin, "whole"))
    _crash(standin, monkeypatch, "crashed", "full", *_guard(standin, "crashed"), update=6, committed=4)
    done = _run(standin, "crashed", "full", *_t7(standin, "crashed"), *_guard(standin, "crashed"))
    assert done["resumed_from_step"] == 4
    side = _sidecar(standin, "crashed")
    t, w = _t(standin, "crashed"), _t(standin, "whole")
    assert t["frontier"] == side["snapshot"]["checkpoint"] and side["artifact_sha256"] == _sha(standin / "crashed" / "model.safetensors")
    assert t["processed"] > t["accepted_lineage"]                    # the lost attempts stay spent and are not part of the final lineage
    assert t["accepted_lineage"] == w["accepted_lineage"] == w["processed"]


def test_a_cap_stop_binds_the_work_that_was_done(standin):
    report = _run(standin, "a", "full", *_guard(standin, "a", cap=200))
    assert report["stopped_early"]["exposure_refused"]
    _assert_final_is_accepted(standin, "a", report, cap=200)


def test_a_local_serializer_failure_confirms_nothing_and_keeps_the_spend(standin, monkeypatch):
    def failing(*a, **kw):
        raise OSError("injected serializer failure")

    monkeypatch.setattr(sft_g5, "save_state", failing)
    with pytest.raises(OSError, match="serializer"):
        _run(standin, "a", "full", *_guard(standin, "a"))
    t = _t(standin, "a")
    assert t["processed"] > 0 and t["reserved"] == 0
    assert t["accepted_lineage"] == 0 and not (t["frontier"] or "").startswith("a:final")
    assert not xa.sidecar_path(standin / "a" / "model.safetensors").exists()


def test_a_failed_team7_upload_keeps_the_plain_binding_and_writes_no_export_sidecar(standin, monkeypatch):
    real = sft_g5._load_team7_ckpt()

    class Failing(real.Checkpointer):
        def wait(self):
            super().wait()
            return False                                              # the background upload did not commit

    monkeypatch.setattr(real, "Checkpointer", Failing)
    monkeypatch.setattr(sft_g5, "_load_team7_ckpt", lambda: real)
    with pytest.raises(RuntimeError, match="upload/commit failed"):
        _run(standin, "a", "full", "--team7-ckpt-remote", str(standin / "store"), "--team7-allow-unchecked-env", *_guard(standin, "a"))
    side = _sidecar(standin, "a")                                      # the plain file was published and confirmed before the export began
    t = _t(standin, "a")
    assert t["frontier"] == side["snapshot"]["checkpoint"] and t["accepted_lineage"] == t["processed"] > 0
    assert not xa.sidecar_path(standin / "a" / "team7_exported_model.safetensors").exists()


def test_with_the_budget_off_no_sidecar_is_written(standin):
    report = _run(standin, "a", "full")
    assert "final_exposure_ref" not in report
    assert not xa.sidecar_path(standin / "a" / "model.safetensors").exists()


def test_the_next_stage_reads_back_exactly_the_reference_this_run_wrote(standin):
    """The consumer in rl-loop/train.py accepts the sidecar of the real SFT output for its own digest, for the plain file and for the export."""
    import train  # noqa: PLC0415
    report = _run(standin, "a", "full", "--team7-ckpt-remote", str(standin / "store"), "--team7-allow-unchecked-env", *_guard(standin, "a"))
    plain = standin / "a" / "model.safetensors"
    export = Path(report["team7_checkpoint"]["export_path"])
    for path in (plain, export):
        parent = train.initializer_parent(path, _sha(path), paid=True)
        assert parent["checkpoint"] == report["final_exposure_ref"]["checkpoint"] and parent["ledger_id"] == report["final_exposure_ref"]["ledger_id"]
    with pytest.raises(Exception, match="no verifiable exposure parent"):
        train.initializer_parent(plain, "0" * 64, paid=True)
