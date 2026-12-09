"""Design task 4 (architecture discovery at 49M): arms, runner patches, fold head, optimizer timing.

The models here are Team 5's tiny KAS fixture (test_week2_kas_v2.py), not the 49M model, so the tests run on a laptop
CPU in seconds. The patches are process-global; every test restores them (``installed`` / ``head_installed``).
"""

import dataclasses
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

TEAMS = Path(__file__).resolve().parents[2]
SRC = TEAMS / "04-ke2" / "src"
HARNESS = TEAMS / "05-architecture" / "harness"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(TEAMS / "05-architecture" / "tests"))

from arch49m.arms import ARMS  # noqa: E402
from arch49m.install import arch_model_class, head_installed, time_optimizer  # noqa: E402
from test_week2_model import fixture  # noqa: E402
from week2.optim import build_optimizer  # noqa: E402

pytestmark = pytest.mark.no_kronecker


def tiny_cfg(tmp):
    """Team 5's tiny KAS model config (as in test_week2_kas_v2.FixtureParity.model)."""
    cfg, rows, lengths = fixture()
    rows = np.pad(rows, ((0, 0), (0, 28)))
    count = len(rows)
    path = Path(tmp) / "counts.json"
    spec = {"tokenizer_sha256": "a" * 64, "vocab_size": count,
            "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
            "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
            "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}
    path.write_text(json.dumps(spec))
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    cfg["optim"].update(name="muon", muon_lr=0.006)
    return cfg, rows, lengths


def tiny_arch_model(arm, seed=0, head="fold"):
    with tempfile.TemporaryDirectory() as tmp:
        cfg, rows, lengths = tiny_cfg(tmp)
        torch.manual_seed(seed)
        with head_installed(head):
            return arch_model_class(arm)(cfg["model"], rows, lengths)


def ids_and_valid(vocab=31, b=2, t=8):
    ids = torch.randint(0, vocab, (b, t), generator=torch.Generator().manual_seed(3))
    return ids, torch.ones_like(ids, dtype=torch.bool)


def lm_loss(model):
    ids, valid = ids_and_valid()
    logits = model(ids, valid)
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                             ids[:, 1:].reshape(-1))


def diff_fields(a, b):
    return [f.name for f in dataclasses.fields(a) if f.name != "name" and getattr(a, f.name) != getattr(b, f.name)]


def test_arm_names():
    assert set(ARMS) == {"base", "drop00", "drop10", "drop20", "ngram2", "ngram3", "ngram4", "layerattn", "mtp"}


def test_arms_differ_from_base_in_one_field():
    for name, arm in ARMS.items():
        assert arm.name == name
        if name != "base":
            assert len(diff_fields(arm, ARMS["base"])) == 1, name


def test_dropout_rates():
    assert [ARMS[n].tok_dropout for n in ("drop00", "base", "drop10", "drop20")] == [0.0, 0.05, 0.10, 0.20]


@pytest.mark.parametrize("name", ["base", "drop00", "drop10", "drop20"])
def test_arm_sets_head_dropout(name):
    assert tiny_arch_model(ARMS[name]).head.tok_dropout == ARMS[name].tok_dropout


def test_dropout_zero_is_identity():
    m = tiny_arch_model(ARMS["drop00"])
    h = torch.randn(3, m.spec["n_embd"])
    m.train()
    train_logits = m.head(h)
    m.eval()
    assert torch.equal(train_logits, m.head(h))


def test_fold_head_installed_and_restored():
    from week2 import kas_v2
    original = kas_v2.KASHead
    m = tiny_arch_model(ARMS["base"], head="fold")
    assert type(m.head).__name__ == "FoldedKASHead"
    assert kas_v2.KASHead is original
    assert type(tiny_arch_model(ARMS["base"], head="gather").head) is original


def test_fold_head_matches_kas_head():
    g = tiny_arch_model(ARMS["base"], head="gather")
    f = tiny_arch_model(ARMS["base"], seed=9, head="fold")
    f.load_state_dict(g.state_dict(), strict=True)
    for mode in ("eval", "train"):
        getattr(g, mode)(), getattr(f, mode)()
        torch.manual_seed(0)
        lg = lm_loss(g)
        torch.manual_seed(0)
        lf = lm_loss(f)
        assert torch.allclose(lg, lf, rtol=0, atol=1e-5), (mode, lg.item(), lf.item())


def test_fold_head_rejects_a_chunk_correction():
    m = tiny_arch_model(ARMS["base"], head="fold")
    h = torch.randn(3, m.spec["n_embd"])
    with pytest.raises(ValueError, match="head_chunk"):
        m.head(h, m.head.dropped_correction())


def test_time_optimizer_logs_each_step(tmp_path):
    m = tiny_arch_model(ARMS["base"])
    cfg, _, _ = tiny_cfg(tmp_path)

    class Train:
        build_optimizer = staticmethod(build_optimizer)

    restore = time_optimizer(Train, tmp_path)
    try:
        opt = Train.build_optimizer(m, cfg["optim"])
        for _ in range(2):
            lm_loss(m).backward()
            opt.step()
            opt.zero_grad()
    finally:
        restore()
    rows = [json.loads(x) for x in (tmp_path / "optim_time.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2] and all(r["optim_ms"] > 0 for r in rows)
    assert Train.build_optimizer is build_optimizer


def test_run_arch_leaves_out_fresh_for_the_trainer(tmp_path, monkeypatch):
    """train_week2 refuses an existing --out ("Use a fresh output directory"), so nothing may create it first."""
    import train_week2
    from arch49m import run_arch

    out = tmp_path / "run"
    seen = {}
    monkeypatch.setattr(train_week2, "main", lambda: seen.setdefault("exists", out.exists()) or 0)
    saved = (train_week2.LanguageModel, train_week2.build_optimizer)
    try:
        run_arch.main(["--arm", "drop10", "--", "--config", "x.yaml", "--eval-batch-tokens", "64", "--out", str(out)])
    finally:
        train_week2.LanguageModel, train_week2.build_optimizer = saved
    assert seen == {"exists": False}


NOT_YET = set()


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(raises=NotImplementedError, strict=True)) if n in NOT_YET else n
    for n in sorted(ARMS)])
def test_arm_state_dict_roundtrip(name):
    a, b = tiny_arch_model(ARMS[name], seed=0), tiny_arch_model(ARMS[name], seed=1)
    b.load_state_dict(a.state_dict(), strict=True)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


# ---- Task 5: n-gram input memory -------------------------------------------------------------------------------

def segments_with_boundary_at(pos, b=2, t=8):
    """Packed-row segments (doc_ids, pos_ids) with a new document starting at position `pos`."""
    doc = (torch.arange(t) >= pos).long().expand(b, t).clone()
    start = torch.where(torch.arange(t) >= pos, torch.full((t,), pos), torch.zeros(t, dtype=torch.long))
    return doc, (torch.arange(t) - start).expand(b, t).clone()


def test_ngram_hash_in_range_at_full_vocab():
    from arch49m.ngram import ngram_bucket
    b = ngram_bucket(torch.full((1, 8), 131_071), 4, 65_536)
    assert b.dtype == torch.long and int(b.min()) >= 0 and int(b.max()) < 65_536


def test_ngram_hash_depends_on_the_whole_window():
    from arch49m.ngram import ngram_bucket
    a = torch.tensor([[5, 6, 7, 8]])
    c = torch.tensor([[9, 6, 7, 8]])          # differs only in the oldest id of the last 4-gram
    assert ngram_bucket(a, 4, 65_536)[0, 3] != ngram_bucket(c, 4, 65_536)[0, 3]
    assert ngram_bucket(a, 2, 65_536)[0, 3] == ngram_bucket(c, 2, 65_536)[0, 3]


def test_ngram_zero_init_equals_base():
    base, ng = tiny_arch_model(ARMS["base"], seed=0), tiny_arch_model(ARMS["ngram3"], seed=0)
    base.eval(), ng.eval()
    ids, valid = ids_and_valid()
    assert torch.equal(base(ids, valid), ng(ids, valid))


def test_ngram_respects_segments():
    from arch49m.ngram import NgramMemory
    mem = NgramMemory(3, 16, buckets=64, dim=4)
    torch.nn.init.normal_(mem.proj.weight)
    ids, _ = ids_and_valid()
    out = mem(ids, segments_with_boundary_at(5))
    zero = torch.zeros_like(out[:, :1])
    assert torch.equal(out[:, 5:7], zero.expand_as(out[:, 5:7]))    # windows that reach back across position 5
    assert torch.equal(out[:, :2], zero.expand_as(out[:, :2]))      # t < n - 1
    assert out[:, 2:5].abs().sum() > 0 and out[:, 7:].abs().sum() > 0


def test_ngram_same_size_for_every_order():
    counts = {n: sum(p.numel() for p in tiny_arch_model(ARMS[f"ngram{n}"]).ngram.parameters()) for n in (2, 3, 4)}
    assert len(set(counts.values())) == 1


def test_ngram_params_on_muon(tmp_path):
    m = tiny_arch_model(ARMS["ngram2"])
    cfg, _, _ = tiny_cfg(tmp_path)
    owner = {id(p): name for name, o in build_optimizer(m, cfg["optim"]).named for g in o.param_groups
             for p in g["params"]}
    assert owner[id(m.ngram.table)] == "muon" and owner[id(m.ngram.proj.weight)] == "muon"


# ---- Task 6: attention across earlier layers' outputs ------------------------------------------------------------

def test_depth_attention_weights_sum_to_one():
    from arch49m.layer_attn import DepthAttention
    da = DepthAttention(4, 16, 1e-5)
    torch.nn.init.normal_(da.queries)
    s = [torch.randn(2, 5, 16) for _ in range(3)]
    w = da.weights(2, s)
    assert w.shape == (2, 5, 3) and torch.allclose(w.sum(-1), torch.ones(2, 5))


def test_depth_attention_zero_init_is_mean():
    from arch49m.layer_attn import DepthAttention
    da = DepthAttention(4, 16, 1e-5)
    s = [torch.randn(2, 5, 16) for _ in range(3)]
    assert torch.allclose(da.mix(2, s), torch.stack(s).mean(0), atol=1e-6)


def test_layerattn_causal_in_depth():  # layer l reads states 0..l only
    from arch49m.layer_attn import DepthAttention
    da = DepthAttention(4, 16, 1e-5)
    torch.nn.init.normal_(da.queries)
    s = [torch.randn(2, 5, 16) for _ in range(4)]
    before = da.mix(1, s)
    s[2], s[3] = s[2] * 7, s[3] - 3
    assert torch.equal(before, da.mix(1, s))


def test_layerattn_trains_one_step():
    m = tiny_arch_model(ARMS["layerattn"]).train()
    loss = lm_loss(m)
    loss.backward()
    assert torch.isfinite(loss) and m.depth_attn.queries.grad is not None
    assert m.depth_attn.queries.grad[1:].abs().sum() > 0


def test_layerattn_differs_from_base():  # replaces the residual input from layer 1 on, so it is not base at step 0
    base, la = tiny_arch_model(ARMS["base"], seed=0).eval(), tiny_arch_model(ARMS["layerattn"], seed=0).eval()
    ids, valid = ids_and_valid()
    assert not torch.equal(base(ids, valid), la(ids, valid))


# ---- Task 7: shared MTP block ----------------------------------------------------------------------------------

def lm_batch():
    ids, _ = ids_and_valid()
    targets = torch.full_like(ids, -100)
    targets[:, :-1] = ids[:, 1:]
    return ids, targets


def test_mtp_targets_masked_across_segments():
    from arch49m.shared_mtp import mtp_targets
    _, targets = lm_batch()
    t = mtp_targets(targets, 2, segments_with_boundary_at(5))
    assert (t[:, 3:5] == -100).all() and (t[:, -2:] == -100).all()
    assert torch.equal(t[:, :3], targets[:, 2:5]) and torch.equal(t[:, 5], targets[:, 7])
    assert torch.equal(mtp_targets(targets, 1, None)[:, :-1], targets[:, 1:])


def test_patched_loss_equals_plain_in_eval():
    import train_week2
    from arch49m.shared_mtp import make_patched_loss
    m = tiny_arch_model(ARMS["mtp"]).eval()
    ids, targets = lm_batch()
    patched = make_patched_loss(train_week2.scored_ntp_loss)
    assert torch.equal(patched(m, ids, targets), train_week2.scored_ntp_loss(m, ids, targets))


def test_mtp_loss_adds_weighted_mtp_in_training():
    import train_week2
    from arch49m.arms import MTP_WEIGHT
    from arch49m.shared_mtp import make_patched_loss, mtp_and_main_loss
    m = tiny_arch_model(ARMS["mtp"]).train()
    ids, targets = lm_batch()
    torch.manual_seed(0)
    total = make_patched_loss(train_week2.scored_ntp_loss)(m, ids, targets)
    torch.manual_seed(0)
    main, mtp = mtp_and_main_loss(m, ids, targets)
    assert torch.allclose(total, main + MTP_WEIGHT / 2 * mtp, rtol=1e-6)
    assert torch.isfinite(total) and m.last_mtp_loss is not None


def test_mtp_chunked_equals_unchunked():
    from arch49m.shared_mtp import mtp_and_main_loss
    m = tiny_arch_model(ARMS["mtp"]).train()
    ids, targets = lm_batch()
    torch.manual_seed(0)
    a = mtp_and_main_loss(m, ids, targets, piece=0)
    torch.manual_seed(0)
    b = mtp_and_main_loss(m, ids, targets, piece=3)
    assert torch.allclose(a[0], b[0], rtol=1e-6) and torch.allclose(a[1], b[1], rtol=1e-6)


def test_mtp_shares_main_head_and_trains():
    import train_week2
    from arch49m.shared_mtp import make_patched_loss
    m = tiny_arch_model(ARMS["mtp"]).train()
    assert m.mtp_head is None                              # the trainer keeps its scored (chunk-free) path
    assert not any("head" in n for n, _ in m.mtp.named_parameters())
    ids, targets = lm_batch()
    make_patched_loss(train_week2.scored_ntp_loss)(m, ids, targets).backward()
    assert m.mtp.merge.weight.grad.abs().sum() > 0 and m.head.W_out.grad.abs().sum() > 0


def test_run_arch_skips_a_run_claimed_elsewhere(tmp_path, monkeypatch):
    """A driver started before elsewhere.txt existed still launches run_arch.py per run, from the pulled code."""
    import train_week2
    from arch49m import run_arch

    monkeypatch.delenv("ARCH_SCREEN_EXPLICIT", raising=False)
    monkeypatch.setattr(train_week2, "main", lambda: pytest.fail("a claimed run must not train"))
    assert run_arch.main(["--arm", "base", "--", "--seed", "1235", "--eval-batch-tokens", "64", "--out", str(tmp_path / "r")]) == run_arch.CLAIMED
    monkeypatch.setenv("ARCH_SCREEN_EXPLICIT", "1")
    monkeypatch.setattr(train_week2, "main", lambda: 0)
    saved = (train_week2.LanguageModel, train_week2.build_optimizer)
    try:
        assert run_arch.main(["--arm", "base", "--", "--seed", "1235", "--eval-batch-tokens", "64", "--out", str(tmp_path / "s")]) == 0
    finally:
        train_week2.LanguageModel, train_week2.build_optimizer = saved


def test_run_arch_declines_a_run_that_cannot_finish_before_the_kaggle_cap(tmp_path, monkeypatch):
    """Kaggle ends a session at 12 h; a run that cannot finish by then is declined (exit 4) so the notebook ends cleanly."""
    import time as _time

    import train_week2
    from arch49m import run_arch

    out = tmp_path / "working"
    (out / "arch49m").mkdir(parents=True)
    started = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(_time.time() - 10 * 3600))   # 10 h ago
    (out / "kaggle_screen.log").write_text(f"== {started} commit abc\n")
    monkeypatch.setenv("ARCH_SCREEN_EXPLICIT", "1")
    monkeypatch.setattr(train_week2, "main", lambda: pytest.fail("must not train"))
    run = out / "arch49m" / "ngram4-1234"
    assert run_arch.main(["--arm", "ngram4", "--", "--seed", "1234", "--eval-batch-tokens", "64", "--out", str(run)]) == run_arch.NO_TIME
    assert run_arch.session_hours_left(run) == pytest.approx(run_arch.SESSION_HOURS - 10, abs=0.05)


def test_run_arch_time_guard_only_on_kaggle(tmp_path):
    from arch49m import run_arch
    local = tmp_path / "out"
    (local / "arch49m").mkdir(parents=True)
    (local / "local_screen.log").write_text("== 2020-01-01T00:00:00Z commit abc\n")
    assert run_arch.session_hours_left(local / "arch49m" / "x-1") is None
    assert run_arch.expected_hours("mtp") > run_arch.expected_hours("base")


def test_run_arch_caps_the_trainer_time_at_the_session_end(tmp_path, monkeypatch):
    """A run that starts in time but runs slower than expected still stops (cleanly, timed_out) before Kaggle's cap."""
    import time as _time

    import train_week2
    from arch49m import run_arch

    out = tmp_path / "working"
    (out / "arch49m").mkdir(parents=True)
    started = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(_time.time() - 8 * 3600))    # 8 h ago
    (out / "kaggle_screen.log").write_text(f"== {started} commit abc\n")
    monkeypatch.setenv("ARCH_SCREEN_EXPLICIT", "1")
    monkeypatch.setattr(train_week2, "resolve_run_config", lambda cfg, resolution, smoke: cfg)
    seen = {}

    def fake_main():
        seen["cap"] = train_week2.resolve_run_config({"run": {"max_time_min": 690}}, None, True)["run"]["max_time_min"]
        return 0

    monkeypatch.setattr(train_week2, "main", fake_main)
    saved = (train_week2.LanguageModel, train_week2.build_optimizer)
    try:
        assert run_arch.main(["--arm", "base", "--", "--seed", "1234", "--eval-batch-tokens", "64", "--out", str(out / "arch49m" / "base-1234")]) == 0
    finally:
        train_week2.LanguageModel, train_week2.build_optimizer = saved
    expected = (run_arch.SESSION_HOURS - 8) * 60 - run_arch.END_MARGIN_MIN
    assert seen["cap"] == pytest.approx(expected, abs=2)
    assert train_week2.resolve_run_config({"run": {"max_time_min": 690}}, None, True)["run"]["max_time_min"] == 690
