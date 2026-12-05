"""R2 config-input and step-zero checks; no download or production shape required."""
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.growth_loss_parity import compare_losses, measure_step0_parity
from week2.growth_reference import build_copy_reference, load_copy_reference

spec = importlib.util.spec_from_file_location("r2_proof", TEAM / "lab5/readiness_r2/check_step0.py")
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)


@pytest.mark.parametrize("atol,rtol", [(-1, 0), (0, -1), (math.nan, 0), (0, math.inf), (True, 0)])
def test_tolerance_must_be_explicit_finite_and_nonnegative(atol, rtol):
    with pytest.raises(ValueError):
        compare_losses(1.0, 1.0, atol=atol, rtol=rtol)


def test_reference_scaled_tolerance_and_zero_reference():
    assert compare_losses(10.0, 10.02, atol=0.0, rtol=0.003)["within_tolerance"]
    assert not compare_losses(10.0, 10.02, atol=0.001, rtol=0.0)["within_tolerance"]
    assert compare_losses(0.0, 0.0, atol=0.0, rtol=0.0)["relative_difference"] == 0
    assert compare_losses(0.0, 0.01, atol=0.0, rtol=0.0)["relative_difference"] is None
    with pytest.raises(ValueError):
        compare_losses(1.0, math.nan, atol=1.0, rtol=1.0)


def test_batch_cancellation_cannot_hide_failed_parity():
    parent, grown = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    batches = [dict(y=torch.tensor([1]), delta=0.1), dict(y=torch.tensor([1]), delta=-0.1)]
    def score(model, batch):
        return 1.0 + (batch["delta"] if model is grown else 0.0)
    report = measure_step0_parity(parent, grown, batches, score, atol=1e-6, rtol=1e-6)
    assert report["absolute_difference"] < 1e-6
    assert not report["within_tolerance"]


def test_modes_rng_and_empty_batch_failure_are_preserved():
    parent, grown = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout()), torch.nn.Linear(1, 1)
    parent.train()
    parent[0].eval()
    grown.eval()
    modes = [m.training for x in (parent, grown) for m in x.modules()]
    before = torch.get_rng_state().clone()
    def score(model, batch):
        assert not model.training
        torch.rand(3)
        return 1.0
    assert measure_step0_parity(parent, grown, [dict(y=torch.tensor([1]))], score,
                               atol=0, rtol=0)["within_tolerance"]
    assert torch.equal(before, torch.get_rng_state())
    with pytest.raises(ValueError, match="empty scored"):
        measure_step0_parity(parent, grown, [dict(y=torch.tensor([-100]))], score, atol=0, rtol=0)
    assert modes == [m.training for x in (parent, grown) for m in x.modules()]


@pytest.mark.parametrize("head,width,length", [("dense", 8, 4), ("dense", 24, 10), ("kas_v2", 16, 8)])
def test_config_input_all_expert_copy_has_loss_parity(tmp_path, head, width, length):
    torch.set_num_threads(1)
    config, art, batches = proof.fixture_inputs(tmp_path, head, width=width, length=length)
    options = SimpleNamespace(device="cpu", autocast="none", atol=1e-6, rtol=1e-6)
    parent = proof.model_for(config, art, 1234, "cpu")
    proof.train_parent(parent, batches)
    import copy
    child_config = copy.deepcopy(config)
    child_config["moe"].update(num_experts=4, top_k=4, ffn_hidden=8)
    grown = proof.model_for(child_config, art, 1235, "cpu")
    state, receipt = build_copy_reference(parent, grown)
    load_copy_reference(parent, grown, state, receipt)
    result = proof.measure("copy", parent, grown, batches, options, True, "actual copy converter")
    assert result["within_tolerance"] and result["scored_tokens"] > 0


@pytest.mark.parametrize("head", ["dense", "kas_v2"])
def test_native_conversion_proves_top1_growth_and_exposes_sparse_jump(tmp_path, head):
    torch.set_num_threads(1)
    config, art, batches = proof.fixture_inputs(tmp_path, head)
    options = SimpleNamespace(device="cpu", autocast="none", atol=1e-6, rtol=1e-6)
    rows = proof.native_case(config, art, batches, batches, 1234, options, tmp_path)
    sparse, clones = rows
    assert not sparse["within_tolerance"]
    assert clones["within_tolerance"]
    assert clones["grown_parameters"] > clones["source_parameters"]
    assert clones["parent_completed_updates"] == 2 and clones["grown_completed_updates"] == 0
    assert clones["conversion_entrypoint"] == "growth_native.convert_native_stage"


def test_sparse_fixed_topk_and_depth_do_not_receive_a_loose_pass(tmp_path):
    torch.set_num_threads(1)
    config, art, batches = proof.fixture_inputs(tmp_path, "dense")
    options = SimpleNamespace(device="cpu", autocast="none", atol=1e-6, rtol=1e-6)
    rows = {r["case"]: r for r in proof.conversion_cases(config, art, batches, 1234, options)}
    assert rows["expert_clones_top1_noise0.0"]["within_tolerance"]
    for name in ["partitioned_sparse", "expert_clones_top2_noise0.0", "depth_terminal", "depth_interior"]:
        assert not rows[name]["within_tolerance"]
        assert not rows[name]["function_preservation_expected"]



def test_recovery_gate_boundary_and_incomplete_trace():
    from week2.growth_loss_parity import check_recovery
    assert check_recovery(2.0, [(0, 2.1), (200, 2.0)])["recovery_pass"]
    assert not check_recovery(2.0, [(0, 2.1), (201, 1.9)])["recovery_pass"]
    assert not check_recovery(2.0, [(0, 2.1), (199, 2.01)])["complete"]
    assert check_recovery(2.0, [(0, 1.99)])["recovered_at_step"] == 0
    with pytest.raises(ValueError):
        check_recovery(2.0, [(0, 2.1), (0, 2.0)])
    with pytest.raises(ValueError):
        check_recovery(2.0, [(0, 2.1), (1, float("nan"))])


@pytest.mark.parametrize("epsilon", [0.0, 0.1])
def test_production_upcycle_epsilon_and_inheritance(tmp_path, epsilon):
    config, art, batches = proof.fixture_inputs(tmp_path, "dense")
    source = proof.model_for(config, art, 1234, "cpu")
    proof.train_parent(source, batches)
    grown, receipt = proof.production_upcycle(source, art, 1234, epsilon, "cpu")
    for index, block in enumerate(grown.blocks):
        for role in ("gate", "up", "down"):
            assert torch.equal(getattr(block.moe.shared[0], role).weight,
                               getattr(source.blocks[index].moe.experts[0], role).weight)
        assert block.moe.experts[0].gate.weight.shape[0] == 16
    options = SimpleNamespace(device="cpu", autocast="none", atol=1e-6, rtol=0.0)
    result = proof.measure("epsilon", source, grown, batches, options, epsilon == 0, "production_upcycle")
    if epsilon == 0:
        assert result["within_tolerance"]
        assert all(not bool(b.moe.experts[0].down.weight.any()) for b in grown.blocks)
    assert receipt["epsilon"] == epsilon
    unit, _ = proof.production_upcycle(source, art, 1234, 1.0, "cpu")
    for a, b in zip(grown.blocks, unit.blocks):
        for child, original in zip(a.moe.experts, b.moe.experts):
            assert torch.allclose(child.down.weight, original.down.weight * epsilon, atol=1e-8, rtol=1e-6)
            assert torch.equal(child.gate.weight, original.gate.weight)
            assert torch.equal(child.up.weight, original.up.weight)
        assert torch.equal(a.moe.router.weight, b.moe.router.weight)



def test_controlled_plan_changes_one_factor_and_fixes_gate():
    plan=proof.controlled_plan([1234,1235])
    base=plan["arms"]["baseline"]
    expected={"parent_only":"parent_updates","data_only":"train_batches","schedule_only":"schedule"}
    for arm,factor in expected.items():
        differences=[key for key in base if plan["arms"][arm][key]!=base[key]]
        assert differences==[factor]
    assert plan["epsilon"]==0.1 and plan["continuation_updates"]==200
    assert plan["parent_training_batches"]==2 and plan["parent_schedule"]=="constant"
    assert plan["seeds"]==[1234,1235]
