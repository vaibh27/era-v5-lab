"""Tests for g5_adapter.py (train_week2.py --logger-factory -> MetricsWriter).

    cd teams/08-monitoring/metrics_logger && python -m pytest test_g5_adapter.py -q
"""
import importlib
import json
import math
from pathlib import Path

import pytest

from g5_adapter import G5_ONLY, make_writer


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def g5_train_row(step, norm_clipped=False):
    """The row train_week2.py builds for one optimizer step (same keys)."""
    return {"step": step, "train/ce_loss": 3.2, "loss_total": 3.5, "loss_ntp": 3.2, "loss_mtp": 3.0,
            "gradient_clipping_applied": norm_clipped, "train/scored_tokens": 1200, "train/input_positions": 1536,
            "train/utf8_bytes": 4800, "perf/step_ms": 250.0, "tokens_per_second": 6144.0, "gpu_alloc_gb": 12.5}


def g5_eval(nll=3000.0, tokens=1000, nbytes=4000):
    """The keys G5's week2.evaluation.evaluate() returns."""
    return {"val/nll_nats": nll, "val/utf8_bytes": nbytes, "val/scored_tokens": tokens,
            "val/bpb": nll / math.log(2) / nbytes, "val/perplexity": math.exp(nll / tokens)}


def test_factory_as_train_week2_calls_it(tmp_path):
    # train_week2.py: module,name=args.logger_factory.split(":",1); getattr(import_module(module),name)(args.out)
    module, name = "g5_adapter:make_writer".split(":", 1)
    writer = getattr(importlib.import_module(module), name)(tmp_path)
    writer.write(g5_train_row(1))
    writer.flush()
    writer.close()
    assert (tmp_path / "g8" / "metrics.jsonl").is_file()
    assert not (tmp_path / "metrics.jsonl").exists()  # G5's own file is not touched


def test_train_row_mapped(tmp_path, capsys):
    writer = make_writer(tmp_path)
    writer.write(g5_train_row(1, norm_clipped=True))
    writer.write(g5_train_row(2, norm_clipped=False))
    writer.close()
    r1, r2 = rows(tmp_path / "g8" / "metrics.jsonl")
    assert r1["step"] == 1 and r2["step"] == 2
    assert r1["loss_ntp"] == 3.2 and r1["loss_mtp"] == 3.0 and r1["tokens_per_second"] == 6144.0
    assert r1["gpu_alloc_gib"] == 12.5 and "gpu_alloc_gb" not in r1
    assert r1["gradient_clipping_applied"] == 1 and r2["gradient_clipping_applied"] == 0
    assert r1["tokens_per_byte"] == pytest.approx(1200 / 4800)
    assert r1["perf/step_ms"] == 250.0
    assert r1["train/input_positions"] == 1536
    assert r1["train/scored_tokens"] == 1200
    assert not set(r1) & G5_ONLY
    assert "skipping unknown metric" not in capsys.readouterr().err  # G5-only names dropped quietly


def test_g5_adapter_rows_bill_in_cost_panel(tmp_path):
    """Reproduces code-review #5: cost_panel must bill steps written through MetricsWriter."""
    import sys

    t08 = str(Path(__file__).resolve().parents[1])
    if t08 not in sys.path:
        sys.path.insert(0, t08)
    from cost.cost_panel import summary

    writer = make_writer(tmp_path)
    for step in range(1, 5):
        writer.write(g5_train_row(step))
    writer.close()
    written = rows(tmp_path / "g8" / "metrics.jsonl")
    s = summary(written, node_hour_usd=36.0, nodes=2)
    assert s["steps"] == 4
    assert s["tokens"] == pytest.approx(4 * 1536)
    assert s["scored_tokens"] == pytest.approx(4 * 1200)
    assert s["billed_s"] >= 1.0
    assert s["cost_usd"] > 0.0


def test_validation_step(tmp_path):
    writer = make_writer(tmp_path)
    writer.write(dict(step=0, **g5_eval()))                       # train_week2's step-0 eval row
    writer.write({**g5_train_row(10), **g5_eval(2500.0, 1000)})   # eval_every_steps row
    writer.close()
    r0, r10 = rows(tmp_path / "g8" / "metrics.jsonl")
    assert r0 == {"step": 0, "time": r0["time"], "validation_loss": pytest.approx(3.0),
                  "validation_bpb": pytest.approx(g5_eval()["val/bpb"])}
    assert r10["validation_loss"] == pytest.approx(2.5)
    assert r10["validation_bpb"] == pytest.approx(2500.0 / math.log(2) / 4000)
    assert r10["validation_loss"] == pytest.approx(math.log(g5_eval(2500.0, 1000)["val/perplexity"]))
    assert not any(k.startswith("val/") for k in r10)


def test_unknown_g5_field_still_warns(tmp_path, capsys):
    writer = make_writer(tmp_path)
    writer.write({**g5_train_row(1), "train/new_field": 1.0})
    writer.close()
    assert "train/new_field" in capsys.readouterr().err
    assert "train/new_field" not in rows(tmp_path / "g8" / "metrics.jsonl")[0]


def test_tokens_per_byte_edge_cases(tmp_path):
    writer = make_writer(tmp_path)
    writer.write({**g5_train_row(1), "train/utf8_bytes": 0})       # no bytes: not written
    writer.write({**g5_train_row(2), "tokens_per_byte": 0.5})      # a value already there wins
    writer.close()
    r1, r2 = rows(tmp_path / "g8" / "metrics.jsonl")
    assert "tokens_per_byte" not in r1
    assert r2["tokens_per_byte"] == 0.5


def test_flush_cadence_and_nonfinite(tmp_path):
    writer = make_writer(tmp_path)
    path = tmp_path / "g8" / "metrics.jsonl"
    writer.write(g5_train_row(1))
    assert path.read_text() == ""                                  # buffered until step % 10 == 0
    writer.write({**g5_train_row(2), "loss_ntp": float("nan")})     # non-finite: flushed at once, stored "nan"
    assert [r["loss_ntp"] for r in rows(path)] == [3.2, "nan"]
    writer.close()


def test_row_without_step_rejected(tmp_path):
    writer = make_writer(tmp_path)
    with pytest.raises(ValueError):
        writer.write({"loss_ntp": 1.0})
    writer.close()


# --- #847: which attempt wrote the file, and where the run was last rolled back to ---

def attempt_out(tmp_path, folder="4188.0", events=None, run_id="v5main", rollback_key=True):
    """An --out folder as Team 7's launcher names it, <run>/<job>.<restart>/train, with a trainer manifest."""
    out = tmp_path / run_id / folder / "train"
    out.mkdir(parents=True)
    manifest = {"run_id": run_id}
    if rollback_key:
        manifest["rollback_events"] = events or []
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out


def rollback_event(step):
    """One entry of manifest["rollback_events"], as train_week2.py writes it."""
    return {"from_path": f"v5main/step_{step}", "step": step, "tokens": step * 1000, "branch": "main",
            "replay_guaranteed": False}


def test_first_attempt_tagged(tmp_path):
    out = attempt_out(tmp_path, "4101.0")
    writer = make_writer(out)
    writer.write(g5_train_row(1))
    writer.close()
    (r,) = rows(out / "g8" / "metrics.jsonl")
    assert (r["run_id"], r["attempt"], r["rollback_count"]) == ("v5main", "4101.0", 0)
    assert "rollback_step" not in r


def test_rollback_attempt_tagged_with_newest_event(tmp_path):
    out = attempt_out(tmp_path, "4188.0", [rollback_event(900), rollback_event(500)])
    writer = make_writer(out)
    writer.write(g5_train_row(500))
    writer.write(g5_train_row(501))
    writer.close()
    for r in rows(out / "g8" / "metrics.jsonl"):
        assert (r["attempt"], r["rollback_count"], r["rollback_step"]) == ("4188.0", 2, 500)


def test_manifest_without_rollback_events(tmp_path):
    # A trainer from before #847 writes no rollback_events: count 0, as a first attempt.
    out = attempt_out(tmp_path, "4101.0", rollback_key=False)
    writer = make_writer(out)
    writer.write(g5_train_row(1))
    writer.close()
    (r,) = rows(out / "g8" / "metrics.jsonl")
    assert (r["attempt"], r["rollback_count"]) == ("4101.0", 0)


def test_out_not_named_train_uses_the_whole_path(tmp_path):
    # Not the launcher's layout (a hand-run job): the full --out path, so two attempts never share a name.
    out = tmp_path / "runs" / "r1"
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps({"run_id": "r1", "rollback_events": []}), encoding="utf-8")
    writer = make_writer(out)
    writer.write(g5_train_row(1))
    writer.close()
    assert rows(out / "g8" / "metrics.jsonl")[0]["attempt"] == str(out.resolve())


def test_no_manifest_no_tags(tmp_path):
    writer = make_writer(tmp_path)
    writer.write(g5_train_row(1))
    writer.close()
    r = rows(tmp_path / "g8" / "metrics.jsonl")[0]
    assert not {"run_id", "attempt", "rollback_count", "rollback_step"} & set(r)


@pytest.mark.parametrize("bad", [None, -1, "500", True, 1.5])
def test_bad_rollback_step_refused(tmp_path, bad):
    out = attempt_out(tmp_path, "4188.0", [{**rollback_event(500), "step": bad}])
    with pytest.raises(ValueError, match="rollback_events"):
        make_writer(out)


# --- #1479: Team 5's attempt block in manifest.json, and attempt_id on each row ---

OLD, NEW = "5b91d04a" * 4, "a7f3c2e1" * 4


def lineage_out(tmp_path, attempt, folder="4188.0", events=None):
    """An --out folder whose manifest has #1479's attempt block."""
    out = attempt_out(tmp_path, folder, events)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["attempt"] = attempt
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return out


def rollback_block(parent=OLD):
    return {"id": NEW, "parent_id": parent, "reason": "rollback", "start_step": 500}


def test_replayed_row_keeps_its_producer(tmp_path, capsys):
    out = lineage_out(tmp_path, rollback_block(), events=[rollback_event(500)])
    writer = make_writer(out)
    writer.write({**g5_train_row(500), "attempt_id": OLD})  # replayed history
    writer.write({**g5_train_row(501), "attempt_id": NEW})  # trained by this attempt
    writer.close()
    replay, new = rows(out / "g8" / "metrics.jsonl")
    assert (replay["attempt_id"], new["attempt_id"]) == (OLD, NEW)
    for r in (replay, new):
        assert (r["written_by"], r["parent_id"], r["reason"], r["start_step"]) == (NEW, OLD, "rollback", 500)
        assert (r["attempt"], r["rollback_count"], r["rollback_step"]) == ("4188.0", 1, 500)
    assert "attempt_id" not in capsys.readouterr().err


def test_legacy_row_without_attempt_id(tmp_path):
    # A row restored from a checkpoint made before #1479 has no ID; the line gets none, not the manifest's.
    out = lineage_out(tmp_path, rollback_block(parent=None))
    writer = make_writer(out)
    writer.write(g5_train_row(500))
    writer.close()
    (r,) = rows(out / "g8" / "metrics.jsonl")
    assert "attempt_id" not in r
    assert "parent_id" not in r  # unknown parent: left out
    assert r["written_by"] == NEW


def test_manifest_without_attempt_block_writes_todays_lines(tmp_path):
    out = attempt_out(tmp_path, "4101.0")
    writer = make_writer(out)
    writer.write(g5_train_row(1))
    writer.close()
    (r,) = rows(out / "g8" / "metrics.jsonl")
    assert not {"attempt_id", "written_by", "parent_id", "reason", "start_step"} & set(r)


@pytest.mark.parametrize("bad", [
    {"id": "", "parent_id": None, "reason": "fresh", "start_step": 0},
    {"id": 7, "parent_id": None, "reason": "fresh", "start_step": 0},
    {"id": NEW, "parent_id": None, "reason": "restart", "start_step": 0},
    {"id": NEW, "parent_id": None, "reason": "fresh", "start_step": -1},
    {"id": NEW, "parent_id": None, "reason": "fresh", "start_step": True},
    {"id": NEW, "parent_id": 5, "reason": "fresh", "start_step": 0},
    "not a block",
])
def test_bad_attempt_block_refused(tmp_path, bad):
    out = lineage_out(tmp_path, bad)
    with pytest.raises(ValueError, match="attempt"):
        make_writer(out)


@pytest.mark.parametrize("bad", ["", 7, True])
def test_bad_row_attempt_id_refused(tmp_path, bad):
    out = lineage_out(tmp_path, rollback_block())
    writer = make_writer(out)
    with pytest.raises(ValueError, match="attempt_id"):
        writer.write({**g5_train_row(501), "attempt_id": bad})
    writer.close()


def test_initializer_block_without_reason(tmp_path):
    # #1479: a --growth-initial / --puzzle-initial attempt keeps id, parent and start_step but has no reason key.
    out = lineage_out(tmp_path, {"id": NEW, "parent_id": OLD, "start_step": 0})
    writer = make_writer(out)
    writer.write({**g5_train_row(1), "attempt_id": NEW})
    writer.close()
    (r,) = rows(out / "g8" / "metrics.jsonl")
    assert "reason" not in r  # left out, not guessed
    assert (r["written_by"], r["parent_id"], r["start_step"], r["attempt_id"]) == (NEW, OLD, 0, NEW)
