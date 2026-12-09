"""AUDIT-V2 area E (RL loop): PT-002 native prompt protocol and padded-column mask, PT-003 finite guards, PT-004 resume identity,
PT-005 temperature, PT-007 capability matrix, PT-008 stop-set contract. CPU, real torch autograd, tiny fixtures, no network.
Run: python -m pytest teams/10-post-training/rl-loop/test_audit_v2_e.py -q -p no:cacheprovider"""
from __future__ import annotations

import copy
import hashlib
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
sys.path.insert(0, str(HERE.parent / "chat-format"))

import g5_decode  # noqa: E402
import grpo  # noqa: E402
import native_protocol as NP  # noqa: E402
import rollout  # noqa: E402
import team5_adapter as ta  # noqa: E402
import test_objective_v1_trainer as OV  # noqa: E402
import test_resume_state as R  # noqa: E402
import test_rl_loop as T  # noqa: E402
import test_vllm_boundary as VB  # noqa: E402
import train  # noqa: E402
from policy import completion_logprobs  # noqa: E402
from rl_guards import RolloutIntegrityError  # noqa: E402

ALGOS = ("grpo", "dr_grpo", "rloo", "gspo")


# ------------------------------------------------------------------ PT-003
@pytest.mark.parametrize("algo", ALGOS)
def test_pt003_ratio_overflow_from_finite_logprobs_is_refused(algo):
    new = torch.tensor([[-1.0], [-1.0]], requires_grad=True)
    old = torch.tensor([[-1000.0], [-1.0]])
    with pytest.raises(ValueError, match="non-finite"):
        grpo.policy_loss(new, old, torch.tensor([-1.0, 1.0]), torch.ones(2, 1, dtype=torch.bool), algo)


def test_pt003_kl_overflow_is_refused():
    new, ref = torch.tensor([[-1000.0]], requires_grad=True), torch.tensor([[-1.0]])
    with pytest.raises(ValueError, match="non-finite"):
        grpo.policy_loss(new, new.detach(), torch.tensor([1.0]), torch.ones(1, 1, dtype=torch.bool), "grpo", 0.2, ref, 0.1)


@pytest.mark.parametrize("algo", ALGOS)
def test_pt003_padding_nan_does_not_reach_kl_loss_or_gradient(algo):
    model, pol, seq, cmask, adv, old, ref, plen = T._uneven_group()
    real = completion_logprobs

    def nan_pad(p, s, pl):  # NaN only on padding positions, with autograd
        lp = real(p, s, pl)
        return torch.where(cmask, lp, torch.full_like(lp, float("nan")))
    orig = train.completion_logprobs
    train.completion_logprobs = nan_pad
    try:
        model.zero_grad(set_to_none=True)
        total, st = train.backward_group(pol, (seq, cmask, adv, old, ref, plen, None), algo, 0.2, 0.1, 1, None)
    finally:
        train.completion_logprobs = orig
    assert math.isfinite(total) and math.isfinite(st["ratio_mean"])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_pt003_clip_grad_finite_refuses_nonfinite_gradient():
    p = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.tensor([1.0, float("inf"), 0.0])
    with pytest.raises(ValueError, match="non-finite gradient"):
        train.clip_grad_finite([p], 1.0)
    p.grad = torch.tensor([3.0, 4.0, 0.0])
    assert train.clip_grad_finite([p], 1.0) == pytest.approx(5.0)


def _inf_grad(monkeypatch):
    real = train.completion_logprobs

    def hooked(pol, seq, plen):
        lp = real(pol, seq, plen)
        if lp.requires_grad:
            lp.register_hook(lambda g: g * float("inf"))  # finite loss, non-finite gradient
        return lp
    monkeypatch.setattr(train, "completion_logprobs", hooked)


def test_pt003_ordinary_rl_finite_loss_nonfinite_grad_never_steps(monkeypatch, tmp_path):
    _inf_grad(monkeypatch)
    with pytest.raises(ValueError, match="non-finite gradient"):
        T._run(monkeypatch, tmp_path, "g", {T.MIXED: [0, 1, 0, 1]})
    opt = T._RecAdamW.made[0]
    assert opt.n_steps == 0 and len(opt.state) == 0
    assert all(torch.equal(p, p0) for p, p0 in zip(opt.params(), opt.start))


def test_pt003_objective_v1_finite_loss_nonfinite_grad_never_steps(monkeypatch, tmp_path):
    _inf_grad(monkeypatch)
    with pytest.raises(ValueError, match="non-finite gradient"):
        OV._run_v1(monkeypatch, tmp_path, "v", {T.MIXED: [0, 1, 0, 1]})
    opt = T._RecAdamW.made[0]
    assert opt.n_steps == 0 and len(opt.state) == 0
    assert all(torch.equal(p, p0) for p, p0 in zip(opt.params(), opt.start))


def test_pt003_zero_action_groups_still_skip_the_step(monkeypatch, tmp_path):
    s, opt, recs, rec = OV._run_v1(monkeypatch, tmp_path, "e", {T.MIXED: [0, 1, 0, 1]}, wrap={"empty": True})
    assert opt.n_steps == 0 and not recs[0]["optimizer_stepped"]


def test_pt003_sft_checks_loss_before_the_update():
    src = (HERE.parent / "capstone" / "sft_g5.py").read_text()
    body = src[src.index("loss, count = bench.accumulate(wrapper, mbs, device)"):]
    i_loss, i_step = body.index("math.isfinite(loss)"), body.index("opt.step(")
    i_clip = body.index("error_if_nonfinite=True")
    assert i_loss < i_clip < i_step


# ------------------------------------------------------------------ PT-005
@pytest.mark.parametrize("temp", [0.5, 2.0, 0.0])
@pytest.mark.parametrize("sampler", ["policy", "hf_batch", "g5_batch", "vllm"])
def test_pt005_non_unit_temperature_is_refused_before_any_model(monkeypatch, tmp_path, temp, sampler):
    def boom(*a, **k):
        raise AssertionError("model was loaded")
    monkeypatch.setattr(train, "build_model", boom)
    cfg = R.base_cfg(tmp_path / "r", 1)
    cfg["train"].update(temperature=temp, sampler=sampler)
    with pytest.raises(ValueError, match="temperature 1.0"):
        train.train(cfg)


def test_pt005_tempered_logprob_would_differ_from_the_stored_denominator():
    """The reviewer's fixture: at T=.5 the sampling logprob of token 0 is about -4.018, the raw one about -2.127."""
    logits = torch.tensor([0.0, -30.0, 2.0])[None]
    raw = torch.log_softmax(logits, -1)[0, 0].item()
    tempered = torch.log_softmax(logits / 0.5, -1)[0, 0].item()
    assert raw == pytest.approx(-2.1269, abs=1e-3) and tempered == pytest.approx(-4.0181, abs=1e-3)  # why T!=1 is refused


# ------------------------------------------------------------------ PT-004
class Tok:
    chat_template, eos_token_id, special_tokens_map = "T", 2, {"eos_token": "E"}

    def __init__(self, ids):
        self.ids = ids

    def get_vocab(self):
        return {"a": 0, "b": 1, "E": 2}

    def encode(self, text):
        return self.ids(text)


def test_pt004_tokenizer_identity_sees_changed_encoding_at_fixed_vocab():
    a = train._tokenizer_sha256(Tok(lambda t: [ord(c) % 3 for c in t]))
    b = train._tokenizer_sha256(Tok(lambda t: [(ord(c) + 1) % 3 for c in t]))
    assert a != b
    assert a == train._tokenizer_sha256(Tok(lambda t: [ord(c) % 3 for c in t]))


def test_pt004_serialised_tokenizer_normaliser_change_is_seen():
    class S(Tok):
        def __init__(self, blob):
            super().__init__(lambda t: [0])
            self.blob = blob

        def to_str(self):
            return self.blob
    assert train._tokenizer_sha256(S("nfc")) != train._tokenizer_sha256(S("nfkc"))


def _ident(tmp_path, d, train_extra=None, sampler=None):
    cfg = R.base_cfg(tmp_path, 2)
    cfg["model"].update(kind="hf", path=str(d))
    cfg["train"].update(train_extra or {})
    pol = types.SimpleNamespace(eos_id=2)
    named = [("w", torch.nn.Parameter(torch.zeros(2, 2)))]
    return train.state_identity(cfg, named, protocol=train.protocol_identity(cfg["model"], pol, Tok(lambda t: [0]), None, sampler))


def test_pt004_frozen_weight_file_replaced_in_same_directory_changes_identity(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"A" * 100)
    a = _ident(tmp_path, d)
    assert a == _ident(tmp_path, d)  # unchanged artifacts: deterministic
    (d / "model.safetensors").write_bytes(b"B" * 100)
    assert _ident(tmp_path, d) != a


def test_pt004_vllm_and_dt_optimizer_routing_change_identity(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    (d / "config.json").write_text("{}")
    base = _ident(tmp_path, d, {"vllm": {"dtype": "bfloat16"}}, "vllm")
    assert _ident(tmp_path, d, {"vllm": {"dtype": "float16"}}, "vllm") != base
    assert _ident(tmp_path, d, {"vllm": {"dtype": "bfloat16"}}, "hf_batch") != base  # stop contract tag
    plain = _ident(tmp_path, d, {"dt": {"targets": "gate"}})
    assert _ident(tmp_path, d, {"dt": {"targets": "gate"}, "dt_gate_optim": "shape"}) != plain
    assert _ident(tmp_path, d, {"dt": {"targets": "gate"}, "dt_gate_optim": "adamw"}) == plain


def test_pt004_native_pins_are_part_of_the_adapter_identity():
    pol = types.SimpleNamespace(eos_id=2)

    def ident(native):
        ad = types.SimpleNamespace(manifest={"tokenizer": {"sha256": "a" * 64}, "native": native}, status="ready")
        return train.protocol_identity({"kind": "team5_adapter"}, pol, None, ad)
    assert ident({"encoder_sha256": "1"}) != ident({"encoder_sha256": "2"})


# ------------------------------------------------------------------ PT-002
SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def _enc(texts, merge_newlines):
    out = []
    for text in texts:
        ids, i = [], 0
        while i < len(text):
            if merge_newlines and text[i] == "\n" and i + 1 < len(text):
                ids.append(5000 + ord(text[i + 1]))
                i += 2
            else:
                ids.append(5 + ord(text[i]))
                i += 1
        out.append(np.array(ids, dtype=np.uint32))
    return out


MARKERS = {m: 900 + i for i, m in enumerate(__import__("splice_encode").LIVE_MARKERS)}
PIN = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}
V_PAD, V_VALID = 6000, 5800


def _codec():
    import native_codec
    return native_codec.NativeCodec.from_encoder(lambda ts: _enc(ts, True), MARKERS, provenance=dict(PIN),
                                              vocab_size=V_VALID)  # #1653: the VALID vocabulary is required


def _bundle(native=True):
    import splice_encode
    render = ta._load_render(HERE.parent)
    json_view = splice_encode.ChatSplicer(lambda ts: _enc(ts, False), MARKERS)  # what tokenizer JSON gives: no newline merging
    model = types.SimpleNamespace(head=lambda h: h)
    special = {"tokens": {"end_of_turn": {"token": "<|im_end|>", "id": MARKERS["<|im_end|>"]},
                          "end_of_sequence": {"token": "<|endoftext|>", "id": MARKERS["<|endoftext|>"]},
                          "im_start": {"token": "<|im_start|>", "id": MARKERS["<|im_start|>"]}, "pad": {"token": "p", "id": 7}},
               "stop_ids": [MARKERS["<|im_end|>"], MARKERS["<|endoftext|>"]], "pad_id": 7}

    class Tpl:
        def render(self, messages, effort, add_generation_prompt):
            closed = render.render(messages, effort=effort)
            return closed[:-len("<|endoftext|>")] + "<|im_start|>assistant\n" if add_generation_prompt else closed
    b = ta.Bundle("fixture", model, {"vocab_size": V_PAD, "block_size": 64},
                  types.SimpleNamespace(encode=lambda t: [int(i) for i in json_view.encode(t)]), special, {}, {}, Path("x"), render)
    b._template = Tpl()
    if native:
        b.attach_native(NP.NativeProtocol(_codec(), V_VALID, PIN))
    return b


MSG = [{"role": "user", "content": "Q\nline"}]


def test_pt002_prompt_ids_come_from_the_sft_codec_not_tokenizer_json():
    legacy, native = _bundle(False), _bundle(True)
    a, b = legacy.encode_generation_prefix(MSG), native.encode_generation_prefix(MSG)
    assert a != b  # the JSON view and the native view really differ on this text
    text = native._template.render(MSG, "4k", True)
    assert b == [int(i) for i in _codec().splicer.encode(text)]


def test_pt002_prefix_equals_sft_full_prefix_ids_and_marker_round_trip():
    native = _bundle(True)
    prefix = native.encode_generation_prefix(MSG)
    full = MSG + [{"role": "assistant", "content": "A"}]
    sft_text = native.render_mod.render(full, effort="4k")
    sft_ids = [int(i) for i in _codec().splicer.encode(sft_text)]
    assert sft_ids[:len(prefix)] == prefix
    assert prefix[-len(native._assistant_tail()):] == native._assistant_tail()
    assert all(i < V_VALID for i in prefix) and prefix.count(MARKERS["<|im_start|>"]) == 3


def test_pt002_attach_refuses_marker_pin_and_vocab_mismatches():
    b = _bundle(False)
    with pytest.raises(NP.NativeProtocolError, match="declared"):
        NP.NativeProtocol(_codec(), V_VALID, {**PIN, "encoder_sha256": "f" * 64})
    bad = dict(MARKERS, **{"<|im_end|>": 901 + 50})
    import native_codec
    codec = native_codec.NativeCodec.from_encoder(lambda ts: _enc(ts, True), bad, provenance=dict(PIN), vocab_size=V_VALID)
    with pytest.raises(ta.ArtifactError, match="native marker"):
        b.attach_native(NP.NativeProtocol(codec, V_VALID, PIN))
    with pytest.raises(NP.NativeProtocolError, match="valid_vocab_size"):        # V3-PT-003: a bound that is not the loaded dictionary's
        NP.NativeProtocol(_codec(), V_PAD + 1, PIN)
    import native_codec as _nc
    wide = _nc.NativeCodec.from_encoder(lambda ts: _enc(ts, True), MARKERS, provenance=dict(PIN), vocab_size=V_PAD + 1)
    with pytest.raises(ta.ArtifactError, match="exceeds the head width"):          # a dictionary wider than the model head
        _bundle(False).attach_native(NP.NativeProtocol(wide, V_PAD + 1, PIN))
    with pytest.raises(NP.NativeProtocolError, match="outside the valid vocabulary"):
        NP.NativeProtocol(_codec(), 905, PIN)


def test_pt002_a_real_delivery_without_native_is_refused(monkeypatch):
    b = _bundle(False)
    res = ta.Result(ta.READY, "run_folder", [], {}, b)
    monkeypatch.setattr(ta, "build", lambda *a, **k: res)
    with pytest.raises(ta.ArtifactError, match="native"):
        ta.build_policy_and_codec({}, allow_fixture=False)


def test_pt002_native_block_is_a_known_adapter_key_and_job_requires_it():
    assert "native" in ta.TOP_KEYS
    sys.path.insert(0, str(HERE.parent / "capstone"))
    import rl_job_v1
    a = types.SimpleNamespace(native_config=None, origin="g5_delivery", allow_fixture_smoke=False)
    with pytest.raises(ValueError, match="native-config"):
        rl_job_v1.adapter_native(a)
    assert rl_job_v1.adapter_native(types.SimpleNamespace(native_config=None, origin="g10_rehearsal", allow_fixture_smoke=True)) is None


class _Head(torch.nn.Module):
    """A head whose PADDED-ONLY columns hold the highest logit, to prove they are never used."""
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(4, V_PAD) * 0.1)

    def forward(self, h):
        out = h @ self.w
        out[..., V_VALID:] += 50.0
        return out


def test_pt002_padded_only_columns_never_sampled_and_not_in_the_normaliser():
    head = _Head()
    lm = types.SimpleNamespace(head=head)
    h = torch.randn(64, 4)
    for temp in (0.0, 1.0):
        g = torch.Generator().manual_seed(0)
        nxt = g5_decode._next_token(lm, h, temp, g, V_VALID)
        assert int(nxt.max()) < V_VALID
    assert int(g5_decode._next_token(lm, h, 0.0, None, None).min()) >= V_VALID  # without the mask the padded column wins
    b = _bundle(True)
    b.model = types.SimpleNamespace(head=head)
    logits = b.head(h)
    assert logits.shape[-1] == V_VALID
    full = head(h)
    tgt = torch.randint(0, V_VALID, (64,))
    lp = torch.log_softmax(logits.float(), -1).gather(-1, tgt[:, None]).squeeze(-1)
    want = torch.log_softmax(full[..., :V_VALID].float(), -1).gather(-1, tgt[:, None]).squeeze(-1)
    assert torch.allclose(lp, want) and bool((lp > -20).all())  # actor and learner see the same distribution
    b.valid_vocab == V_VALID


# ------------------------------------------------------------------ PT-007
def _refuse(monkeypatch, tmp_path, kind="tiny_olmoe", match="", **tr):
    def boom(*a, **k):
        raise AssertionError("model was allocated before the refusal")
    monkeypatch.setattr(train, "build_model", boom)
    cfg = R.base_cfg(tmp_path / "r", 1)
    cfg["model"]["kind"] = kind
    cfg["train"].update(tr)
    with pytest.raises(ValueError, match=match):
        train.train(cfg)


@pytest.mark.parametrize("case,kind,tr,match", [
    ("g5 + dt", "team5_adapter", {"dt": {"targets": "gate"}, "sampler": "policy"}, "G5"),
    ("grpo + dt", "tiny_olmoe", {"dt": {"targets": "gate"}, "algo": "grpo"}, "objective_v1"),
    ("decoupled + dt", "tiny_olmoe", {"dt": {"targets": "gate"}, "algo": "decoupled_objective_v1"}, "objective_v1"),
    ("quant + dt", "tiny_olmoe", {"dt": {"targets": "gate"}, "sampler": "quant", "quant": {"scheme": "int8"}}, "quant|Deletion"),
    ("logprob_gate + dt", "tiny_olmoe", {"dt": {"targets": "gate"}, "logprob_gate": True}, "logprob_gate"),
    ("g5 + vllm", "team5_adapter", {"sampler": "vllm"}, "not available for the G5"),
    ("g5 + hf_batch", "team5_adapter", {"sampler": "hf_batch"}, "not available for the G5"),
])
def test_pt007_unsupported_dt_and_g5_combinations_fail_before_model_allocation(monkeypatch, tmp_path, case, kind, tr, match):
    _refuse(monkeypatch, tmp_path, kind, match, **tr)


# ------------------------------------------------------------------ PT-008
def _vs(monkeypatch, script, max_model_len=0):
    s, seen = VB._sampler(monkeypatch, script)
    s.max_model_len = max_model_len
    return s, seen


def _out(prompts, comps):
    return [VB._Out(p, comps) for p in prompts]


def test_pt008_engine_default_eos_is_off_and_outside_the_contract_is_refused(monkeypatch):
    s, seen = _vs(monkeypatch, lambda p, kw: _out(p, [VB._Comp([10, VB.DEFAULT_EOS], finish="stop", stop_reason=VB.DEFAULT_EOS),
                                                       VB._Comp([10] * 5, finish="length")]))
    with pytest.raises(RolloutIntegrityError, match="declared stop id"):
        s.sample(VB.PROMPTS, 2, 5, 1.0)
    assert seen["ignore_eos"] is True and seen["stop_token_ids"] == [VB.IM_END]


def test_pt008_declared_stop_length_cap_and_context_cap_keep_their_reasons(monkeypatch):
    s, _ = _vs(monkeypatch, lambda p, kw: _out(p, [VB._Comp([10, 11, VB.IM_END], finish="stop", stop_reason=VB.IM_END),
                                                    VB._Comp([10] * 5, finish="length")]))
    for r in s.sample(VB.PROMPTS, 2, 5, 1.0):
        assert r.reasons == ["stop", "length"] and r.cmask.sum(1).tolist() == [3, 5]
        assert r.seq[0, -2:].tolist()[-1] == VB.PAD and VB.DEFAULT_EOS not in r.seq.tolist()[0]  # no EOS appended
    ctx, _ = _vs(monkeypatch, lambda p, kw: _out(p, [VB._Comp([10, 11], finish="length"), VB._Comp([10] * 5, finish="length")]),
                 max_model_len=len(VB.PROMPTS[0]) + 2)
    rolls = ctx.sample([VB.PROMPTS[0]], 2, 5, 1.0)
    assert rolls[0].reasons == ["context", "length"]


@pytest.mark.parametrize("comp", [
    VB._Comp([10, 11], finish="length"),          # short unexplained output
    VB._Comp([10] * 5, finish="abort"),           # cancellation
    VB._Comp([10] * 5, finish=None),              # error / missing report
    VB._Comp([10, VB.IM_END], finish="length"),   # length claimed but the stop id was sampled
    VB._Comp([10, 11], finish="stop", stop_reason=VB.IM_END),  # stop claimed, stop id absent
])
def test_pt008_unexplained_or_failed_termination_is_refused(monkeypatch, comp):
    s, _ = _vs(monkeypatch, lambda p, kw: _out(p, [comp, VB._Comp([10] * 5, finish="length")]))
    with pytest.raises(RolloutIntegrityError):
        s.sample(VB.PROMPTS, 2, 5, 1.0)


def test_pt008_g5_second_stop_id_is_accounted_as_stop():
    stops = (130816, 130822)
    seq = torch.tensor([[1, 2, 10, 130822, 7], [1, 2, 10, 11, 12]])
    cm = torch.tensor([[True, True, False], [True, True, True]])
    r = rollout.Rollout(seq, cm)
    rollout.tag_reasons([r], [[1, 2]], stops, 3)
    assert r.reasons == ["stop", "length"]
    pol = types.SimpleNamespace(eos_id=130816, stop_ids=stops)
    assert rollout.policy_stops(pol) == stops and rollout.policy_stops(types.SimpleNamespace(eos_id=3)) == (3,)
