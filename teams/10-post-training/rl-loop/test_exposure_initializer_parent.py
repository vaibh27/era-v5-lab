"""V10-PT-002, consumer side: an RL run that starts from a trained initializer verifies the exposure reference beside it, or composes it as an
explicit foreign parent, and refuses a missing or mismatched one where the ancestry must be known. Real guard and ledger, real tiny model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
import exposure_artifact as xa  # noqa: E402
import exposure_guard as eg  # noqa: E402
import train  # noqa: E402
from test_exposure_trainer import budget, cfg  # noqa: E402


def sft_snapshot(tmp_path, ledger="sft.jsonl", stage="sft"):
    """A final SFT snapshot reference from a real guard: 10 tokens trained, the checkpoint prepared and confirmed."""
    g = eg.from_config(budget(tmp_path, ledger_path=str(tmp_path / ledger), stage=stage), "sft")
    g.restore(None)
    g.reserve(1, 10)
    g.record(10)
    g.checkpoint("final")
    state = g.state()
    g.confirm()
    return g, state


def initializer(tmp_path, name="start.safetensors"):
    from safetensors.torch import save_file
    policy, _ = train.build_model(cfg(tmp_path)["model"], "cpu")
    path = tmp_path / name
    save_file({k: v.detach().clone().contiguous() for k, v in policy.model.state_dict().items()}, str(path))
    return path, xa.file_sha256(path)


def bind(tmp_path, snapshot, path, digest, **kw):
    xa.write(path, "plain_safetensors", digest, snapshot, transform={"method": "full"}, **kw)


def run_rl(tmp_path, path, digest, ledger="rl.jsonl", **kw):
    c = cfg(tmp_path, "rl", steps=1)
    c["model"]["init_state"], c["model"]["init_state_sha256"] = str(path), digest
    c["train"]["exposure_budget"] = budget(tmp_path, ledger_path=str(tmp_path / ledger), **kw)
    return train.train(c)


def test_a_foreign_ledger_parent_is_verified_and_composed_explicitly(tmp_path):
    _, snap = sft_snapshot(tmp_path)
    path, digest = initializer(tmp_path)
    bind(tmp_path, snap, path, digest)
    s = run_rl(tmp_path, path, digest)
    consumed = s["init_state"]["exposure_parent"]
    assert consumed["checkpoint"] == snap["checkpoint"] and consumed["ledger_id"] == snap["ledger_id"] and consumed["identity"] == snap["identity"]
    states = sorted((tmp_path / "rl" / "state").glob("*"))
    assert states and snap["checkpoint"] in json.dumps(torch.load(states[-1], weights_only=False)["exposure"])   # the saved RL state carries it as the foreign parent


def test_a_parent_on_the_same_ledger_moves_the_accepted_lineage_to_it(tmp_path):
    g, snap = sft_snapshot(tmp_path, ledger="shared.jsonl", stage="rl")   # one ledger, one campaign identity
    g.ledger.db.close()
    path, digest = initializer(tmp_path)
    bind(tmp_path, snap, path, digest)
    s = run_rl(tmp_path, path, digest, ledger="shared.jsonl")
    assert s["init_state"]["exposure_parent"]["checkpoint"] == snap["checkpoint"]
    t = eg.from_config(budget(tmp_path, ledger_path=str(tmp_path / "shared.jsonl")), "rl").totals()
    assert t["events"] == 2 and t["accepted_lineage"] == 10           # the SFT tokens are the lineage the RL states build on (the toy step itself processed none)
    assert t["frontier"].startswith("rl:state1.a")


def test_a_missing_reference_is_refused_for_a_paid_launch_and_noted_otherwise(tmp_path):
    path, digest = initializer(tmp_path)
    s = run_rl(tmp_path, path, digest)                                # not a paid launch: it runs and says there is no parent
    assert s["init_state"]["exposure_parent"] is None
    with pytest.raises(eg.ExposureRefused, match="no verifiable exposure parent"):
        train.initializer_parent(path, digest, paid=True)


def test_a_reference_for_other_bytes_is_refused_even_when_the_launch_is_not_paid(tmp_path):
    _, snap = sft_snapshot(tmp_path)
    path, digest = initializer(tmp_path)
    bind(tmp_path, snap, path, "0" * 64)                              # the sidecar belongs to some other model file
    with pytest.raises(eg.ExposureRefused, match="bound to"):
        run_rl(tmp_path, path, digest)
    assert not (tmp_path / "rl.jsonl").exists() or eg.from_config(budget(tmp_path, ledger_path=str(tmp_path / "rl.jsonl")), "rl").totals()["processed"] == 0


@pytest.mark.parametrize("damage", ["not json", json.dumps({"format": "g10-final-exposure", "version": 2}),
                                    json.dumps({"format": "g10-final-exposure", "version": 1, "artifact_sha256": "x", "snapshot": {}})])
def test_a_damaged_or_other_version_sidecar_is_refused(tmp_path, damage):
    path, digest = initializer(tmp_path)
    xa.sidecar_path(path).write_text(damage)
    with pytest.raises(eg.ExposureRefused):
        train.initializer_parent(path, digest, paid=False)


def test_the_sidecar_is_not_taken_from_a_modified_model_file(tmp_path):
    _, snap = sft_snapshot(tmp_path)
    path, digest = initializer(tmp_path)
    bind(tmp_path, snap, path, digest)
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(eg.ExposureRefused, match="bound to"):
        train.initializer_parent(path, xa.file_sha256(path), paid=False)


def test_the_writer_refuses_an_incomplete_snapshot_and_an_unknown_kind(tmp_path):
    path, digest = initializer(tmp_path)
    with pytest.raises(xa.ExposureArtifactError):
        xa.write(path, "plain_safetensors", digest, {"checkpoint": "x"}, transform={})
    _, snap = sft_snapshot(tmp_path)
    with pytest.raises(xa.ExposureArtifactError):
        xa.write(path, "other", digest, snap, transform={})


def test_a_parent_on_the_same_ledger_with_another_campaign_identity_is_refused(tmp_path):
    g, snap = sft_snapshot(tmp_path, ledger="shared.jsonl", stage="sft")
    g.ledger.db.close()
    path, digest = initializer(tmp_path)
    bind(tmp_path, snap, path, digest)
    with pytest.raises(eg.ExposureRefused, match="campaign identity"):
        run_rl(tmp_path, path, digest, ledger="shared.jsonl")
