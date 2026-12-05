"""CPU tests of router_precision.py on synthetic data (no model): python -m pytest teams/12-quantization/router_precision/test_router_precision.py -v"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_precision as rp  # noqa: E402


def rand_router(E=32, d=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(E, d, generator=g) * 0.05, torch.randn(1000, d, generator=g)


def test_f32_is_the_identity_and_bf16_f16_are_the_casts():
    w, _ = rand_router()
    assert torch.equal(rp.round_trip(w, "F32"), w)
    assert torch.equal(rp.round_trip(w, "BF16"), w.to(torch.bfloat16).float())
    assert torch.equal(rp.round_trip(w, "F16"), w.to(torch.float16).float())


def test_storage_error_grows_as_the_format_gets_coarser():
    w, _ = rand_router()
    err = {p: float((rp.round_trip(w, p) - w).abs().mean()) for p in rp.WEIGHT_PRECISIONS}
    assert err["F16"] < err["BF16"] < err["Q8_0"] < err["Q5_1"]
    assert err["Q8_0"] < err["Q5_0"] < err["Q4_0"] and err["Q5_1"] < err["Q4_1"]


def test_routing_follows_g5s_rule_the_bias_selects_but_the_gates_are_unbiased():
    w, x = rand_router(E=8)
    bias = torch.zeros(8); bias[3] = 5.0                                       # a huge bias: expert 3 is always chosen
    choice, dense = rp.route(x, w, bias, topk=2)
    assert (choice == 3).any(-1).all() and dense.shape == (1000, 8)
    assert torch.allclose(dense.sum(-1), torch.ones(1000), atol=1e-5) and ((dense > 0).sum(-1) == 2).all()
    scores = torch.nn.functional.linear(x, w).softmax(-1)
    g3 = dense[:, 3] / dense.sum(-1)
    expect = scores[:, 3] / (scores[:, 3] + torch.where(choice[:, 0] == 3, scores.gather(1, choice[:, 1:2])[:, 0], scores.gather(1, choice[:, 0:1])[:, 0]))
    assert torch.allclose(g3, expect, atol=1e-5)                                # gates come from the unbiased scores
    choice_nb, _ = rp.route(x, w, bias, topk=2, use_bias=False)
    assert not (choice_nb == 3).any(-1).all()


def test_the_same_router_agrees_with_itself_and_a_coarser_one_agrees_less():
    w, x = rand_router()
    bias = torch.zeros(32)
    ref = rp.route(x, w, bias, 8)
    same = rp.compare_routing(ref, rp.route(x, w, bias, 8))
    assert same["same_topk_set"] == 1.0 and same["same_top1"] == 1.0 and same["gate_l1_all"] == pytest.approx(0, abs=1e-7)
    agree = [rp.compare_routing(ref, rp.route(x, rp.round_trip(w, p), bias, 8))["same_topk_set"] for p in ("BF16", "Q8_0", "Q5_0", "Q4_0")]
    assert agree[0] >= agree[2] >= agree[3] and agree[3] < 1.0 and agree[1] >= agree[3]


def test_a_bf16_bias_changes_which_experts_are_chosen_when_biases_differ_by_less_than_its_step():
    w, x = rand_router(E=16)
    g = torch.Generator().manual_seed(5)
    bias = 0.33 + torch.rand(16, generator=g) * 0.004                          # values 0.33 to 0.334: bf16's step there is 0.002
    ref = rp.route(x, w, bias, 4)
    out = rp.compare_routing(ref, rp.route(x, w, rp.round_trip(bias, "BF16"), 4))
    assert out["same_topk_set"] < 1.0
    assert rp.compare_routing(ref, rp.route(x, w, rp.round_trip(bias, "F16"), 4))["same_topk_set"] > out["same_topk_set"]   # fp16 has 3 more bits


def make_gguf(path, router_type):
    w = gguf.GGUFWriter(str(path), arch="granitemoe")
    w.add_name("tiny")
    rng = np.random.default_rng(0)
    w.add_tensor("blk.0.ffn_gate_inp.weight", rng.standard_normal((4, 8)).astype(router_type))
    w.add_tensor("blk.0.ffn_gate_exps.weight", rng.standard_normal((4, 8, 8)).astype(np.float16))
    w.add_tensor("output.weight", rng.standard_normal((6, 8)).astype(np.float16))
    w.add_tensor("blk.0.attn_output.weight", rng.standard_normal((8, 8)).astype(np.float32))      # must not be counted as the output layer
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def test_the_type_table_and_the_f32_check_on_a_tiny_gguf(tmp_path):
    ok, bad = tmp_path / "ok.gguf", tmp_path / "bad.gguf"
    make_gguf(ok, np.float32); make_gguf(bad, np.float16)
    t = rp.gguf_tensor_types(ok)
    assert t["router (ffn_gate_inp)"] == ["F32"] and t["expert gate (ffn_gate_exps)"] == ["F16"] and t["output"] == ["F16"]      # attn_output is F32 in this file: output stays F16 only if it is not counted
    assert rp.check_router_f32(ok) == []
    assert rp.check_router_f32(bad) == [("blk.0.ffn_gate_inp.weight", "F16")]
