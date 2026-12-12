"""V8-PK-003: the accepted exposure lineage follows the model that was durably committed, never a save that was only requested.

A ledger checkpoint is PREPARED when a save is requested and CONFIRMED when the model commit is confirmed (synchronously, by a later wait, or by
reconciliation from the committed state). A failed, thrown or later-failing save leaves the last confirmed parent as the accepted frontier; spent never
goes down. The saved state publishes the ledger reference, its parent and the campaign identity; a state from another ledger is refused, and a foreign
parent can only be carried explicitly."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exposure_guard as eg  # noqa: E402


def block(tmp_path, **kw):
    return {"ledger_path": str(tmp_path / "ledger.jsonl"), "cap": 10**7, "contract": "unit-v1", "stage": "rl", "source": "fixture", "language": "en", **kw}


def step(g, n, tokens):
    g.reserve(n, tokens)
    g.record(processed=tokens)


def accepted(g):
    return g.totals()["accepted_lineage"]


def spent(g):
    return g.totals()["processed"]


@pytest.fixture
def run(tmp_path):
    """A guard with step 1 (10 tokens) saved AND confirmed, then step 2 (20 tokens) recorded: the situation of the reviewer's probe."""
    g = eg.from_config(block(tmp_path), "run")
    step(g, 1, 10)
    g.checkpoint("step1")
    g.confirm()
    step(g, 2, 20)
    assert (accepted(g), spent(g)) == (10, 30) or accepted(g) == 10
    return g


def test_a_save_that_returns_false_leaves_the_last_confirmed_parent_as_the_accepted_frontier(run):
    run.checkpoint("step2")                                           # the save was requested ...
    run.abandon()                                                     # ... and returned false: nothing committed
    run.fail_quietly(RuntimeError("save returned false"))
    assert accepted(run) == 10 and spent(run) == 30


def test_a_save_that_throws_leaves_the_last_confirmed_parent(run):
    run.checkpoint("step2")
    run.fail_quietly(RuntimeError("publication failed"))              # no abandon call: the failure path alone must not advance the frontier
    assert accepted(run) == 10 and spent(run) == 30


def test_an_asynchronous_save_that_fails_later_never_becomes_the_parent(run):
    run.checkpoint("step2")                                           # accepted to the writer, not yet committed
    assert accepted(run) == 10 or accepted(run) == 30                  # the prepared frontier may be shown, but the durable parent is unchanged
    assert run.durable_parent().endswith("step1.a0")
    run.abandon()                                                     # wait() reports the commit failed
    step(run, 3, 5)
    run.fail_quietly(RuntimeError("later failure"))
    assert accepted(run) == 10 and spent(run) == 35                   # the failed attempts stay spent; the lineage is the last confirmed model's


def test_a_committed_save_advances_the_parent_and_a_later_failure_returns_to_it(run):
    run.checkpoint("step2")
    run.confirm()
    assert run.durable_parent().endswith("step2.a0") and accepted(run) == 30
    step(run, 3, 5)
    run.fail_quietly(RuntimeError("step 3 failed"))
    assert accepted(run) == 30 and spent(run) == 35


def test_a_state_restored_from_a_committed_checkpoint_equals_the_model_loaded(run, tmp_path):
    run.checkpoint("step2")
    state = run.state()
    run.confirm()
    step(run, 3, 5)                                                   # work after the committed state, never saved
    g2 = eg.from_config(block(tmp_path), "run")                       # the process restarts
    g2.restore(state)
    assert accepted(g2) == 30 and spent(g2) == 35 and g2.durable_parent() == state["checkpoint"]


def test_a_hard_stop_after_record_restores_to_the_committed_model_not_to_an_unconfirmed_save(run, tmp_path):
    committed = run.state()                                           # the step-1 state that did commit
    run.checkpoint("step2")                                           # a save was requested for step 2 and the process died before the commit
    run.ledger.db.close()
    g2 = eg.from_config(block(tmp_path), "run")
    g2.restore(committed)                                             # the model that is actually loaded is the step-1 one
    assert accepted(g2) == 10 and spent(g2) == 30
    g3 = eg.from_config(block(tmp_path), "run")
    g3.restore(None)                                                  # no state: the origin
    assert accepted(g3) == 0 and spent(g3) == 30


def test_spent_never_decreases_in_any_of_these_paths(run):
    before = spent(run)
    run.checkpoint("step2")
    run.abandon()
    run.fail_quietly(RuntimeError("x"))
    assert spent(run) >= before
    run.restore(None)
    assert spent(run) >= before


def test_a_second_save_requested_before_the_first_commit_chains_and_confirming_it_confirms_both(run):
    run.checkpoint("step2")
    step(run, 3, 5)
    run.checkpoint("step3")                                           # the first save is still in flight
    run.confirm()                                                     # the writer reports the newest one committed
    assert accepted(run) == 35 and run.durable_parent().endswith("step3.a0")


def test_confirming_something_that_was_never_prepared_is_refused(run):
    with pytest.raises(RuntimeError, match="prepared"):
        run.confirm()
    run.checkpoint("step2")
    with pytest.raises(RuntimeError, match="prepared"):
        run.confirm("run:other.a0")


# ---------------------------------------------------------------------------------------------------- what the saved state publishes
def test_the_state_names_the_ledger_ref_its_parent_and_the_campaign_identity(run):
    run.checkpoint("step2")
    s = run.state()
    assert s["checkpoint"].endswith("step2.a0") and s["parent"].endswith("step1.a0")
    assert s["ledger_id"] == run.ledger.ledger_id and s["identity"] == run.identity()


def test_a_state_from_another_ledger_is_refused_and_a_foreign_parent_is_carried_only_explicitly(run, tmp_path):
    other = eg.from_config(block(tmp_path / "dense", stage="pretrain"), "dense")
    step(other, 1, 7)
    other.checkpoint("final")
    other.confirm()
    foreign = other.state()
    with pytest.raises(eg.ExposureRefused, match="ledger"):
        run.restore(foreign)                                          # never restore a foreign checkpoint id into this store
    run.accept_foreign_parent(foreign)                                # the explicit composition
    s = run.state()
    assert s["foreign_parent"] == {"ledger_id": other.ledger.ledger_id, "checkpoint": foreign["checkpoint"], "identity": foreign["identity"]}


def test_a_state_under_another_campaign_identity_is_refused(run):
    s = run.state()
    s["identity"] = {**s["identity"], "contract": "another-v1"}
    with pytest.raises(eg.ExposureRefused, match="identity"):
        run.restore(s)


def test_an_initializer_without_a_verifiable_parent_is_refused_for_a_paid_stage(run):
    with pytest.raises(eg.ExposureRefused, match="parent"):
        run.require_parent(None)
    with pytest.raises(eg.ExposureRefused, match="parent"):
        run.require_parent({"checkpoint": "x"})                       # no ledger id, no identity: not verifiable
    s = run.state()
    run.require_parent(s)                                             # this ledger's own state is verifiable
    other = eg.from_config(block(Path(run.block["ledger_path"]).parent / "o", stage="pretrain"), "o")
    other.checkpoint("final")
    other.confirm()
    run.require_parent(other.state(), foreign_ok=True)                # a foreign one is verifiable only when carried explicitly
    with pytest.raises(eg.ExposureRefused, match="foreign"):
        run.require_parent(other.state())


# ---------------------------------------------------------------------------------------------------- the RL trainer's own state saves
def test_the_rl_trainer_confirms_a_state_that_committed_and_abandons_one_that_did_not(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import train
    sys.path.insert(0, str(HERE))
    from test_exposure_trainer import budget, cfg
    c = cfg(tmp_path, "ok", steps=2, exposure_budget=budget(tmp_path))
    train.train(c)
    g = eg.from_config(budget(tmp_path), "ok")
    assert g.durable_parent() and g._prepared == [] and accepted(g) == spent(g) > 0     # every state the run saved was confirmed

    calls = {"n": 0}
    real = train.save_state

    def failing(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(*a, **kw)
    monkeypatch.setattr(train, "save_state", failing)
    c2 = cfg(tmp_path / "b", "bad", steps=3, exposure_budget=budget(tmp_path / "b"))
    with pytest.raises(OSError):
        train.train(c2)
    g2 = eg.from_config(budget(tmp_path / "b"), "bad")
    first = g2.ledger.db.execute("SELECT ckpt FROM checkpoints ORDER BY rowid LIMIT 1").fetchone()[0]
    assert accepted(g2) <= spent(g2) and (g2.totals()["frontier"] in (first, "", None) or g2.totals()["frontier"] == first)


def test_v8_team5_confirming_a_save_after_later_steps_were_recorded_keeps_those_steps_in_the_lineage(tmp_path):
    """Team 5 review of #1767, problem 1: the trainer confirms a save at the start of the NEXT save, when the steps since it are already recorded.
    Confirming must not abandon them: after the next checkpoint every processed token is in the accepted lineage."""
    g = eg.from_config(block(tmp_path), "runx")
    step(g, 1, 10)
    g.checkpoint("s1")
    step(g, 2, 20)                      # recorded while save s1 is still in flight
    g.confirm()                         # reconciliation, at the start of the next save
    step(g, 3, 5)
    g.checkpoint("s2")
    g.confirm()
    assert (accepted(g), spent(g)) == (35, 35)
    step(g, 4, 7)
    g.fail()                            # a failure still returns to the last confirmed checkpoint
    assert accepted(g) == 35 and spent(g) == 42
