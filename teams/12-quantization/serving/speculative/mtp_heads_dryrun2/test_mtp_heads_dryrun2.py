"""CPU tests for mtp_heads_dryrun2.py on a tiny random ERNIE 4.5 MoE (use_bias=True, a non-zero lm_head.bias and a non-zero
router selection bias, like dry run 2's export) in float64. They run on any machine with torch and transformers; none is
skipped when transformers is installed. #1076's own tests (../mtp_heads) cover its decoding loops on a Llama; these cover
what changes here: the base with a head bias and a router bias, head A's bias, one document per row starting with BOS,
padding not scored, safetensors + card round trips and the packaging hashes."""
import argparse
import hashlib
import json
import math

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import mtp_heads_dryrun2 as dr  # noqa: E402

mh = dr.mh
V = 96
CPU = torch.device("cpu")


def tiny_config():
    return transformers.Ernie4_5_MoeConfig(
        vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        intermediate_size=32, hidden_act="silu", rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=2048,
        use_bias=True, tie_word_embeddings=False, moe_num_experts=4, moe_k=2, moe_intermediate_size=16,
        moe_num_shared_experts=1, moe_layer_start_index=0, moe_layer_end_index=1, moe_layer_interval=1,
        moe_norm_min=1e-12, use_cache=True, bos_token_id=1, eos_token_id=2, pad_token_id=3)


def router_biases(m):
    """The selection-only router bias of every layer (its module path differs between transformers 4.57 and 5.x)."""
    found = [p for n, p in m.named_parameters() if n.endswith("e_score_correction_bias")]
    assert len(found) == m.config.num_hidden_layers
    return found


def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = transformers.Ernie4_5_MoeForCausalLM(tiny_config())
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2 and "norm" not in n:
                p.normal_(0, 0.35)
        m.lm_head.bias.normal_(0, 1.2)                                   # the unigram prior: large and non-zero
        for b in router_biases(m):
            b.normal_(0, 0.5)                                                # selection-only router bias, non-zero
    return m


@pytest.fixture(scope="module")
def base():
    m = tiny_model().double().eval()
    for n, mod in m.named_modules():         # transformers keeps the router and its selection bias in float32 (as in the export)
        if n.endswith(("mlp.gate", "moe_statics")):
            mod.float()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def prompt(seed=1, n=12):
    return torch.randint(0, V, (1, n), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- the base
def test_the_tiny_base_has_both_biases_and_uses_them_and_its_context(base):
    assert base.lm_head.bias is not None and base.lm_head.bias.abs().max() > 2
    ids = prompt(n=24)
    ref = base(input_ids=ids).logits
    lm_bias = base.lm_head.bias.clone()
    base.lm_head.bias.zero_()
    try:
        assert not torch.allclose(base(input_ids=ids).logits, ref)           # the head bias is in the logits
    finally:
        base.lm_head.bias.copy_(lm_bias)
    saved = [b.clone() for b in router_biases(base)]
    for b in router_biases(base):
        b.zero_()
    try:
        assert not torch.allclose(base(input_ids=ids).logits, ref)           # the router bias changes the experts picked
    finally:
        for b, s in zip(router_biases(base), saved):
            b.copy_(s)
    seq = mh.plain_greedy(base, prompt(), 40)
    other = prompt().clone()
    other[0, 2] = (other[0, 2] + 7) % V
    assert len(set(seq)) >= 12
    assert sum(x != y for x, y in zip(seq, mh.plain_greedy(base, other, 40))) >= 15


def test_h_t_is_the_final_normed_state_the_logits_come_from(base):
    ids = prompt(n=16)
    h = base.model(input_ids=ids).last_hidden_state
    torch.testing.assert_close(base.lm_head(h), base(input_ids=ids).logits, rtol=0, atol=1e-9)


# ---------------------------------------------------------------- heads
def test_head_a_starts_by_redrafting_the_base_token_including_the_bias(base):
    head = dr.make_head("A", base)
    h = base.model(input_ids=prompt(n=16)).last_hidden_state
    torch.testing.assert_close(head(h), base.lm_head(h).float(), rtol=0, atol=1e-5)
    assert torch.equal(head(h).argmax(-1), base.lm_head(h).argmax(-1))
    assert [p is head.W for p in mh.trainable(head)] == [True]            # the bias is frozen, not trained
    assert "lm_bias" in mh.head_state(head)                              # but it travels with the head's weights


def test_head_a_without_the_bias_does_not_start_there(base):
    # what #1076's HeadA would do on this base: it drops the prior, so it does not re-draft the base's token
    h = base.model(input_ids=torch.randint(0, V, (4, 64), generator=torch.Generator().manual_seed(0))).last_hidden_state
    plain = dr.HeadA(base, bias="none")
    assert plain.lm_bias is None
    assert (plain(h).argmax(-1) != base.lm_head(h).argmax(-1)).float().mean() > 0.2
    assert (plain(h) - base.lm_head(h).float()).abs().max() > 2


@pytest.mark.parametrize("arm", ["B", "Bh"])
def test_heads_b_and_bh_start_as_the_base_head_with_its_bias(base, arm):
    head = dr.make_head(arm, base)
    assert head.head is base.lm_head and head.head.bias is base.lm_head.bias
    h = base.model(input_ids=prompt(n=16)).last_hidden_state
    x1 = prompt(seed=5, n=16)
    expected = head.head(head.n_u(head.n_h(h.float())).to(h.dtype)).float()
    torch.testing.assert_close(head(h, x1), expected, rtol=0, atol=1e-6)
    # the bias (std 1.2) matters in a tiny random model's logits: the start must keep it
    no_bias = torch.nn.functional.linear(head.n_u(head.n_h(h.float())).to(h.dtype), base.lm_head.weight).float()
    assert (head(h, x1) - no_bias).abs().max() > 2


def trained_like(arm, base, seed=0):
    torch.manual_seed(seed)
    head = dr.make_head(arm, base)
    with torch.no_grad():
        for p in mh.trainable(head):
            p.add_(torch.randn_like(p) * 0.1)
    return head


@pytest.mark.parametrize("arm", ["A", "B", "Bh"])
def test_speculative_greedy_equals_plain_greedy_on_this_base(base, arm):
    head = trained_like(arm, base)
    for s in range(4):
        toks, st = mh.spec_greedy(base, head, prompt(s), 40)
        assert toks == mh.plain_greedy(base, prompt(s), 40)
        assert st["forwards"] + st["accepted"] >= 39


class Scripted(torch.nn.Module):
    def __init__(self, base, seq, right):
        super().__init__()
        self.base, self.seq, self.right, self.i = base, seq, right, 0

    def forward(self, h, x1):
        assert x1.item() == self.seq[self.i]
        nxt = self.seq[self.i + 1]
        tok = nxt if self.right else (nxt + 1) % V
        self.i += 2 if self.right else 1
        out = torch.full((1, 1, V), -1e9, dtype=torch.float64)
        out[0, 0, tok] = 0.0
        return out


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("n", [2, 9, 30])
def test_always_right_and_always_wrong_drafts_give_plain_greedy(base, right, n):
    seq = mh.plain_greedy(base, prompt(), n + 2)
    toks, st = mh.spec_greedy(base, Scripted(base, seq, right), prompt(), n)
    assert toks == seq[:n]
    if right:
        assert st["accepted"] == st["forwards"] == math.ceil((n - 1) / 2)
    else:
        assert st["accepted"] == 0 and st["forwards"] == n - 1


# ---------------------------------------------------------------- rows: BOS, one document per row, padding
def test_rows_are_one_document_starting_with_bos_and_long_documents_are_windowed(monkeypatch):
    doc = list(range(10, 10 + 2500))
    w = dr.windows(doc)
    assert [len(r) for r in w] == [1024, 1024, 1 + (2500 - 2 * 1023)]
    assert w[0][0] == dr.BOS == 130725 and w[0][1:] == doc[:1023]
    assert w[1][0] == doc[1022] and w[1][1:] == doc[1023:2046]            # a later window starts with the previous token
    assert w[2][0] == doc[2045]
    assert sum(len(r) - 1 for r in w) == len(doc)                          # every document token appears once
    assert dr.windows([5, 6]) == [[dr.BOS, 5, 6]]
    arr, lens = dr.to_matrix([[dr.BOS, 5, 6], [dr.BOS, 7]], T=6)
    assert arr.tolist() == [[dr.BOS, 5, 6] + [dr.PAD] * 3, [dr.BOS, 7] + [dr.PAD] * 4] and lens.tolist() == [3, 2]


def test_padding_is_not_scored_and_pad_ids_do_not_matter(base):
    head = trained_like("B", base)
    real = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(7))
    real[:, 0] = 1
    lens = torch.tensor([13, 20])
    a = real.clone()
    a[0, 13:] = 3
    b = real.clone()
    b[0, 13:] = torch.randint(0, V, (7,), generator=torch.Generator().manual_seed(8))
    la, ta, _ = dr.draft_batch(base, head, a, lens)
    lb, tb, _ = dr.draft_batch(base, head, b, lens)
    assert (ta != -100).sum().item() == (13 - 2) + (20 - 2)
    assert (ta[0, 11:] == -100).all() and (ta[0, :11] != -100).all() and (ta[1] != -100).all()
    ca = torch.nn.functional.cross_entropy(la.reshape(-1, V), ta.reshape(-1), ignore_index=-100)
    # the padding ids differ (so do b's draft inputs there), the scored positions and the loss do not
    assert torch.equal(ta, tb)
    torch.testing.assert_close(ca, torch.nn.functional.cross_entropy(lb.reshape(-1, V), tb.reshape(-1), ignore_index=-100),
                               rtol=0, atol=1e-5)
    # and the loss is the one over the unpadded row: the first row cut to its real length
    l0, t0, _ = dr.draft_batch(base, head, a[:1, :13], torch.tensor([13]))
    l1, t1, _ = dr.draft_batch(base, head, a[1:], torch.tensor([20]))
    ref = torch.nn.functional.cross_entropy(torch.cat([l0.reshape(-1, V), l1.reshape(-1, V)]),
                                            torch.cat([t0.reshape(-1), t1.reshape(-1)]))
    torch.testing.assert_close(ca, ref, rtol=0, atol=1e-5)


def test_teacher_forced_counts_only_real_positions(base):
    held = np.full((4, 20), dr.PAD % V, dtype=np.int32)
    held_len = np.array([13, 20, 9, 5], dtype=np.int32)
    rng = np.random.default_rng(0)
    for i, n in enumerate(held_len):
        held[i, :n] = rng.integers(0, V, n)
        held[i, 0] = dr.BOS % V
    r = dr.teacher_forced(base, trained_like("A", base), held, held_len)
    assert r["heldout_positions"] == int((held_len - 2).sum())
    # a head that hands back the base's own logits at t+1 agrees with the base's t+2 choice at every real position
    ids = torch.from_numpy(held.astype(np.int64))
    nxt = base.lm_head(base.model(input_ids=ids).last_hidden_state)[:, 1:-1]

    class PeekNext(torch.nn.Module):
        def forward(self, h, x1):
            return nxt

    r = dr.teacher_forced(base, PeekNext(), held, held_len)
    assert r["draft_top1_vs_base_greedy_t2"] == 1.0
    greedy = base.lm_head(base.model(input_ids=ids).last_hidden_state).argmax(-1).numpy()
    hits = sum(int(greedy[i, t] == held[i, t + 1]) for i in range(4) for t in range(held_len[i] - 1))
    assert r["base_top1_t1"] == pytest.approx(hits / int((held_len - 1).sum()))
    # rows that are the base's own greedy text: top-1 for t+1 is right at every real position, and padding is not counted
    gen = np.full((4, 20), dr.PAD % V, dtype=np.int32)
    for i, n in enumerate(held_len):
        gen[i, :n] = [1] + mh.plain_greedy(base, torch.tensor([[1]]), int(n) - 1)
    assert dr.teacher_forced(base, PeekNext(), gen, held_len)["base_top1_t1"] == 1.0


def test_prompt_matrix_layout_matches_what_1076s_speculative_reads():
    prompts = np.arange(3 * dr.PROMPT_LEN, dtype=np.int32).reshape(3, dr.PROMPT_LEN)
    rows = dr.prompt_matrix(prompts).reshape(-1, mh.ROW)
    assert rows.shape == (3, mh.ROW)
    for i in range(3):
        assert np.array_equal(rows[i, :dr.PROMPT_LEN], prompts[i])


# ---------------------------------------------------------------- train, save, load, evaluate, package
def tiny_data(tmp_path, n_rows=10, T=48, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.full((n_rows, T), dr.PAD % V, dtype=np.int32)
    lens = rng.integers(10, T + 1, n_rows).astype(np.int32)
    for i, n in enumerate(lens):
        rows[i, :n] = rng.integers(0, V, n)
        rows[i, 0] = 1
    prompts = rng.integers(0, V, (4, dr.PROMPT_LEN)).astype(np.int32)
    np.savez(tmp_path / "data.npz", train=rows, train_len=lens, held=rows[:8], held_len=lens[:8], prompts=prompts)
    (tmp_path / "meta.json").write_text(json.dumps({"npz": "tiny"}))


@pytest.fixture(scope="module")
def saved_base(tmp_path_factory):
    d = tmp_path_factory.mktemp("base")
    tiny_model(1).save_pretrained(d / "m")
    return d / "m"


def run_train(saved_base, tmp_path, arm, steps=2, lr=1e-2, seed=1):
    tiny_data(tmp_path)
    a = argparse.Namespace(model=str(saved_base), data=str(tmp_path), arm=arm, seed=seed, out=str(tmp_path / arm),
                           steps=steps, lr=lr, dtype="fp32")
    dr.train(a)
    return a


@pytest.mark.parametrize("arm", ["A", "B", "Bh"])
def test_train_moves_only_the_head_and_saves_safetensors_and_a_card(saved_base, tmp_path, monkeypatch, arm):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, arm)
    card = json.loads((tmp_path / f"{arm}.card.json").read_text())
    assert card["arm"] == arm and card["steps"] == 2 and card["rows"] == 2 * dr.B and card["lr"] == 1e-2
    assert len(card["log"]) == 2 and card["train_dtype_of_base"] == "fp32"
    d = np.load(tmp_path / "data.npz")                                      # the scored tokens are the real t+2 targets of the 8 rows used
    used = np.random.default_rng(1).permutation(len(d["train"]))[:2 * dr.B]
    assert card["scored_tokens"] == int((d["train_len"][used] - 2).sum())
    base = mh.load_base(a.model, CPU, torch.float32)
    start = dr.head_tensors(dr.make_head(arm, base))
    from safetensors.torch import load_file
    saved = load_file(str(tmp_path / f"{arm}.safetensors"))
    assert set(saved) == set(start) and not any(k.startswith(("embed.", "head.")) for k in saved)
    moved = {k for k in start if not torch.equal(saved[k], start[k])}
    assert moved and "lm_bias" not in moved                                 # the frozen bias did not move
    # the base is untouched: reloading it gives the same weights
    again = mh.load_base(a.model, CPU, torch.float32)
    assert all(torch.equal(p, q) for p, q in zip(base.parameters(), again.parameters()))


@pytest.mark.parametrize("arm", ["A", "B", "Bh"])
def test_head_files_round_trip(saved_base, tmp_path, monkeypatch, arm):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, arm)
    base = mh.load_base(a.model, CPU, torch.float32)
    card, loaded = dr.load_head_files(tmp_path / arm, base, CPU)
    assert card["arm"] == arm
    ids = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(2))
    h = base.model(input_ids=ids).last_hidden_state
    x1 = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(3))
    fresh = dr.make_head(arm, base)
    assert not torch.equal(loaded(h, x1), fresh(h, x1))                      # the trained weights were loaded, not the start
    from safetensors.torch import load_file
    saved = load_file(str(tmp_path / f"{arm}.safetensors"))
    assert all(torch.equal(v.cpu(), saved[k]) for k, v in mh.head_state(loaded).items())


def test_a_head_file_with_a_missing_or_extra_tensor_is_refused(saved_base, tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, "B")
    base = mh.load_base(a.model, CPU, torch.float32)
    t = load_file(str(tmp_path / "B.safetensors"))
    save_file({k: v for k, v in t.items() if k != "down.weight"}, str(tmp_path / "B.safetensors"))
    with pytest.raises(AssertionError):
        dr.load_head_files(tmp_path / "B", base, CPU)
    save_file({**t, "extra.weight": torch.zeros(1)}, str(tmp_path / "B.safetensors"))
    with pytest.raises(AssertionError):
        dr.load_head_files(tmp_path / "B", base, CPU)


def test_evaluate_and_diverge_on_the_tiny_base(saved_base, tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, "A", steps=0)                       # the untrained start, as the A0 reference
    card = json.loads((tmp_path / "A.card.json").read_text())
    assert card["steps"] == 0 and card["scored_tokens"] == 0
    ev = argparse.Namespace(model=a.model, data=a.data, head=str(tmp_path / "A"), out=str(tmp_path / "e.json"), prompts=3,
                            new_tokens=12, dtype="fp32", cpu=True)
    dr.evaluate(ev)
    r = json.loads((tmp_path / "e.json").read_text())
    assert r["arm"] == "A" and r["prompts"] == 3 and r["train_tokens"] == 0 and len(r["per_prompt"]) == 3
    assert r["drafts"] == sum(x["forwards"] for x in r["per_prompt"]) > 0
    assert 0 <= r["acceptance"] <= 1 and r["base_dtype"] == "fp32"
    assert r["heldout_positions"] == int((np.load(tmp_path / "data.npz")["held_len"][:8] - 2).sum())
    dv = argparse.Namespace(model=a.model, data=a.data, head=str(tmp_path / "A"), out=str(tmp_path / "d.json"), prompts=3,
                            new_tokens=12, dtype="fp32", cpu=True)
    dr.diverge(dv)
    s = json.loads((tmp_path / "d.json").read_text())["summary"]
    assert s["prompts"] == 3 and s["diverged"] == 0                          # fp32 on the CPU: spec text == plain text
    with pytest.raises(SystemExit):                                          # one prompt is the warm-up
        dr.evaluate(argparse.Namespace(**{**vars(ev), "prompts": 4}))


def test_package_writes_matching_hashes_the_label_and_a_sums_file(saved_base, tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    run_train(saved_base, tmp_path, "B")
    info = tmp_path / "base.json"
    info.write_text(json.dumps({"final_model_sha256": "8d1600b2"}))
    ev = tmp_path / "B.eval.json"
    ev.write_text(json.dumps({"acceptance": 0.5, "per_prompt": [1], "data": {}}))
    out = tmp_path / "out"
    dr.package(argparse.Namespace(heads=[str(tmp_path / "B")], out=str(out), base_info=str(info), evals=[str(ev)]))
    names = sorted(p.name for p in out.iterdir())
    assert names == ["SHA256SUMS", "dryrun2-1234-8d1600b2-headB-s1.card.json", "dryrun2-1234-8d1600b2-headB-s1.safetensors"]
    card = json.loads((out / names[1]).read_text())
    assert card["safetensors_sha256"] == hashlib.sha256((out / names[2]).read_bytes()).hexdigest()
    assert card["proxy_label"] == dr.PROXY_LABEL and card["proxy_label"].startswith("Proxy. Draft heads trained after the fact")
    assert card["base"] == {"final_model_sha256": "8d1600b2"} and card["evaluation"] == {"acceptance": 0.5}
    assert set(card["tensors"]) == {"proj.weight", "n_h.weight", "n_e.weight", "n_z.weight", "n_u.weight", "up.weight",
                                    "gate.weight", "down.weight"}
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert {l.split("  ")[1] for l in (out / "SHA256SUMS").read_text().splitlines()} == set(names) - {"SHA256SUMS"}


def test_the_proxy_label_names_what_it_must():
    for part in ("dryrun2-1234", "1,221", "8d1600b2", "mtp: false", "Not the production MTP", "router bias and head bias kept",
                 "no softcap", "Greedy, batch 1, one draft token", "Tokens/s are specific"):
        assert part in dr.PROXY_LABEL


def test_diverge_reports_where_the_texts_split(saved_base, tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, "A", steps=0)
    real = mh.spec_greedy

    def altered(*args, **kw):
        toks, st = real(*args, **kw)
        toks[4] = (toks[4] + 1) % V
        return toks, st

    monkeypatch.setattr(mh, "spec_greedy", altered)
    dr.diverge(argparse.Namespace(model=a.model, data=a.data, head=str(tmp_path / "A"), out=str(tmp_path / "d.json"),
                                  prompts=3, new_tokens=12, dtype="fp32", cpu=True))
    d = json.loads((tmp_path / "d.json").read_text())
    assert d["summary"]["diverged"] == 3 and [r["first_difference"] for r in d["rows"]] == [4, 4, 4]


def test_the_report_labels_the_base_dtype(tmp_path, capsys):
    per = [{"plain_s": 1.0, "spec_s": 1.0}]
    r = {"arm": "B", "seed": 1, "lr": 1e-3, "train_tokens": 10, "trainable_params": 1000, "draft_top1_t2": 0.1,
         "draft_top1_vs_base_greedy_t2": 0.2, "acceptance": 0.3, "tokens_per_forward": 1.3, "plain_tok_s": 1.0,
         "spec_tok_s": 1.0, "speedup": 1.0, "check_step_vs_plain_step": 1.0, "prompts_differing_from_plain_greedy": 0,
         "prompts": 1, "per_prompt": per, "base_top1_t1": 0.3, "heldout_positions": 5, "base_dtype": "bf16"}
    (tmp_path / "x.eval.json").write_text(json.dumps(r))
    original = mh.label
    try:
        dr.main(["report", str(tmp_path / "x.eval.json")])
    finally:
        mh.label = original
    assert "[bf16 base]" in capsys.readouterr().out


# ---------------------------------------------------------------- the t+2 shift, pinned
class Recorder(torch.nn.Module):
    """A head that records what draft_batch hands it and returns constant logits."""

    def forward(self, h, x1):
        self.h, self.x1 = h, x1
        return torch.zeros(h.shape[0], h.shape[1], V, dtype=torch.float64)


class Oracle(torch.nn.Module):
    """A head that is always right about t+2 (it is given the row): one-hot logits for ids[:, t+2]."""

    def __init__(self, ids):
        super().__init__()
        self.ids = ids

    def forward(self, h, x1):
        return 50.0 * torch.nn.functional.one_hot(self.ids[:, 2:], V).double()


def distinct_rows(n=12):
    """Two rows whose tokens are all different, so that ids[t], ids[t+1], ids[t+2] are told apart by value."""
    return torch.stack([(torch.arange(n) * 7 + 5 * b + 1) % V for b in range(2)])


def test_draft_batch_gives_the_head_h_t_and_the_true_t_plus_1_and_targets_t_plus_2(base):
    ids = distinct_rows()
    assert all(len(set(r.tolist())) == ids.shape[1] for r in ids)
    lens = torch.tensor([ids.shape[1], 9])
    rec = Recorder()
    logits, target, h = dr.draft_batch(base, rec, ids, lens)
    h_full = base.model(input_ids=ids).last_hidden_state
    torch.testing.assert_close(h, h_full, rtol=0, atol=1e-12)
    # input 1: h_t for t = 0 .. T-3 (not h_{t+1}: the two differ in this model)
    torch.testing.assert_close(rec.h, h_full[:, :-2], rtol=0, atol=1e-12)
    assert not torch.allclose(rec.h, h_full[:, 1:-1])
    # input 2: the true token t+1 (not t+2, which would hand the head its own target)
    assert torch.equal(rec.x1, ids[:, 1:-1]) and not torch.equal(rec.x1, ids[:, 2:])
    # target: the true token t+2, -100 where t+2 is beyond the row's real length
    want = ids[:, 2:].clone()
    want[1, 9 - 2:] = -100                                                    # row 1 has 9 real tokens: targets at t = 0 .. 6
    assert torch.equal(target, want)
    assert not torch.equal(target[0], ids[0, 1:-1])                           # not t+1
    assert target.shape == logits.shape[:2] == (2, ids.shape[1] - 2)


def test_the_loss_is_zero_for_a_head_that_knows_t_plus_2_and_large_on_t_plus_1(base):
    ids = distinct_rows()
    lens = torch.tensor([ids.shape[1], 9])
    logits, target, _ = dr.draft_batch(base, Oracle(ids), ids, lens)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, V), target.reshape(-1), ignore_index=-100)
    assert ce.item() < 1e-6
    wrong = torch.nn.functional.cross_entropy(logits.reshape(-1, V), ids[:, 1:-1].reshape(-1))      # the same head scored on t+1
    assert wrong.item() > 40


def test_the_training_loss_is_the_t_plus_2_cross_entropy(saved_base, tmp_path, monkeypatch):
    monkeypatch.setattr(mh, "device", lambda: CPU)
    a = run_train(saved_base, tmp_path, "A", steps=1, lr=1e-2)
    logged = json.loads((tmp_path / "A.card.json").read_text())["log"][0]["loss"]
    # recompute step 0's loss from the base alone: the first batch of the seeded order, the head at its start
    d = np.load(tmp_path / "data.npz")
    idx = np.random.default_rng(a.seed).permutation(len(d["train"]))[:dr.B]
    ids = torch.from_numpy(d["train"][idx].astype(np.int64))
    ln = torch.from_numpy(d["train_len"][idx].astype(np.int64))
    base = mh.load_base(a.model, CPU, torch.float32)
    head = dr.make_head("A", base)
    with torch.no_grad():
        h = base.model(input_ids=ids).last_hidden_state
        z = head(h[:, :-2], ids[:, 1:-1])
    tgt = ids[:, 2:].clone()
    tgt[torch.arange(2, ids.shape[1])[None] >= ln[:, None]] = -100
    expected = torch.nn.functional.cross_entropy(z.reshape(-1, V), tgt.reshape(-1), ignore_index=-100).item()
    assert logged == pytest.approx(expected, abs=2e-4)
    other = torch.nn.functional.cross_entropy(z.reshape(-1, V), ids[:, 1:-1].reshape(-1)).item()
    assert abs(other - expected) > 0.05                                       # this data tells t+1 from t+2 scoring


def test_prepare_starts_every_prompt_and_first_window_with_bos_and_continues_later_windows_with_the_previous_token(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    tk = pytest.importorskip("tokenizers")
    vocab = {f"w{i}": i for i in range(400)}
    vocab.update({"<|begin_of_text|>": dr.BOS, "<|endoftext|>": dr.EOS, "<|pad|>": dr.PAD, "<unk>": 400})
    tok = tk.Tokenizer(tk.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tk.pre_tokenizers.WhitespaceSplit()
    tok.save(str(tmp_path / "tokenizer.json"))

    def doc(n, k):
        return [(k * 37 + 11 * i) % 400 for i in range(n)]

    def text(ids):
        return " ".join(f"w{i}" for i in ids)

    long_doc, short_doc = doc(2500, 1), doc(300, 2)
    pq.write_table(pa.table({"text": [text(long_doc), text(short_doc)]}), str(tmp_path / "train.parquet"))
    held = [doc(200, k) for k in (3, 4, 5, 6)]
    (tmp_path / "held.jsonl").write_text("".join(json.dumps({"id": f"h{i}", "text": text(t)}) + "\n" for i, t in enumerate(held)))
    (tmp_path / "src.jsonl").write_text("".join(json.dumps({"id": f"h{i}", "slice": "en" if i != 2 else "fr"}) + "\n"
                                                for i in range(4)))
    dr.prepare(argparse.Namespace(tokenizer=str(tmp_path / "tokenizer.json"), train=str(tmp_path / "train.parquet"),
                                  heldout_jsonl=str(tmp_path / "held.jsonl"), heldout_sources=str(tmp_path / "src.jsonl"),
                                  out=str(tmp_path / "data"), train_tokens=10 ** 9, n_prompts=3, new_tokens=8))
    d = np.load(tmp_path / "data" / "data.npz")
    # every prompt is BOS + the first 127 tokens of an English held-out document (the French one is not used)
    en = [held[0], held[1], held[3]]
    assert d["prompts"].shape == (3, dr.PROMPT_LEN)
    assert dr.BOS == 130725 and (d["prompts"][:, 0] == 130725).all()
    for p, t in zip(d["prompts"], en):
        assert p[1:].tolist() == t[:dr.PROMPT_LEN - 1]
    # training rows: the long document in three windows (BOS, then the token before each later window), then the short one
    tr, ln = d["train"], d["train_len"]
    assert ln.tolist() == [1024, 1024, 1 + 2500 - 2 * 1023, 301]
    assert tr[0, 0] == dr.BOS and tr[0, 1:].tolist() == long_doc[:1023]
    assert tr[1, 0] == long_doc[1022] and tr[1, 1] == long_doc[1023]
    assert tr[2, 0] == long_doc[2045] and tr[3, 0] == dr.BOS
    assert (tr[3, 301:] == dr.PAD).all()
    assert (d["held"][:, 0] == dr.BOS).all() and d["held_len"].tolist() == [201, 201, 201]
