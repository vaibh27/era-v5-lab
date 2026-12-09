"""Trainer batch (TSAI, 7 Dec, gap 3) in KE2's format (#1543): tokens / mask / doc_ids [rows, T + 1 + D], prev_slot,
group, hash. T is the stage's seq_len and D its mtp_depths, both from the config's stage list (no default).
MixtureLoader.next() is unchanged; next_trainer() and loader.trainer() give the Trainer's view of the same ledger.
"""
from __future__ import annotations

import json
import types

import numpy as np
import pytest
import torch
import yaml

from dataio.mixture import __main__ as cli, fields, loader as ml, to_trainer_rows, trainer_sha256
from test_mixture_loader import EOS_ID, Corpus, Fixed, _with_bounds, run_to_cap


def reference_convert(tb, T, extra):
    """KE2's reference adapter, #1543 TRAINER_BATCH_FORMAT.md section 2 (Adapter._convert), verbatim: the oracle."""
    f = fields(tb)
    inp, tgt, did = f["input_ids"].numpy(), f["targets"].numpy(), f["doc_ids"].numpy()
    R, W = inp.shape[0], T + extra
    tok = np.zeros((R, W), np.int64); msk = np.zeros((R, W), bool); dd = np.zeros((R, W), np.int32)
    for r in range(R):
        pos = 0
        for d in np.unique(did[r][did[r] > 0]):              # pieces in the row, doc_id 0 is padding
            idx = np.nonzero(did[r] == d)[0]
            seq = np.concatenate([inp[r, idx[:1]], tgt[r, idx]])[:W - pos]
            tok[r, pos:pos + len(seq)] = seq
            msk[r, pos:pos + len(seq)] = True
            dd[r, pos:pos + len(seq)] = d
            pos += len(seq)
            if pos >= W:
                break
    return tok, msk, dd


def _corpus(tmp_path, lengths=(5, 16, 17, 30)):
    return Corpus(tmp_path / "c", rng=Fixed(lengths))


def _stages(*spec):
    """[(from_batch, seq_len, rows, mtp_depths)] -> config stages."""
    return [{"from_batch": f, "seq_len": t, "rows": r, "mtp_depths": d} for f, t, r, d in spec]


def _cfg(c, *spec):
    return c.config(stages=_stages(*spec))


@pytest.mark.parametrize("seq_len, D, lengths", [
    (16, 3, (5, 16, 17, 30)),
    (16, 0, (5, 16, 17, 30)),
    (32, 3, (2, 3, 4, 40)),          # many short docs: many pieces per row, so rows are cut at T + 1 + D
    (8, 1, (1, 2, 9)),
])
def test_rows_match_reference(tmp_path, seq_len, D, lengths):
    """Rows equal KE2's reference adapter; fields, dtypes and their meaning hold on every batch."""
    c = _corpus(tmp_path, lengths)
    base = ml.MixtureLoader(c.config(rows=4, seq_len=seq_len))
    t = ml.MixtureLoader(_cfg(c, (0, seq_len, 4, D))).trainer()
    assert (t.B, t.T, t.extra, t.rank, t.world) == (4, seq_len, D + 1, 0, 1)
    cut = 0
    for n in range(12):
        mix = base.global_batch(n)
        b = t.next()
        # the reference adapter, row for row
        tok, msk, dd = reference_convert(mix, seq_len, D + 1)
        assert np.array_equal(b.tokens, tok) and np.array_equal(b.mask, msk) and np.array_equal(b.doc_ids, dd)
        # fields and dtypes
        assert b.tokens.shape == (4, seq_len + 1 + D)
        assert (b.tokens.dtype, b.mask.dtype, b.doc_ids.dtype, b.prev_slot.dtype) == (np.int64, bool, np.int32, np.int32)
        assert (b.prev_slot == -1).all() and b.group == ["mix"] * 4
        assert b.hash == trainer_sha256(b.tokens, b.mask, b.doc_ids)
        assert b.bag_tokens is None and b.bag_anything is None
        with pytest.raises(AttributeError):
            b.not_a_field
        # meaning: mask = real; kept targets are the mixture's, in order (a cut row keeps a prefix); EOS EOS only
        # across doc ids
        mix = mix.numpy()
        assert np.array_equal(b.mask, b.doc_ids > 0) and (b.tokens[~b.mask] == 0).all()
        same = (b.doc_ids[:, 1:] == b.doc_ids[:, :-1]) & b.mask[:, 1:]
        assert int(same.sum()) == b.stats["targets_kept"]
        assert b.stats["targets_placed"] == int((mix[:, 3] > 0).sum())
        for r in range(4):
            want = mix[r, 1][mix[r, 3] > 0]
            got = b.tokens[r, 1:][same[r]]
            assert np.array_equal(got, want[:len(got)])
            pairs = np.nonzero((b.tokens[r, :-1] == EOS_ID) & (b.tokens[r, 1:] == EOS_ID) & b.mask[r, 1:])[0]
            for p in pairs:
                assert b.doc_ids[r, p] != b.doc_ids[r, p + 1]
        cut += b.stats["targets_cut"]
    assert t.stats["targets_placed"] > 0
    if lengths == (2, 3, 4, 40):
        assert cut > 0                                                    # the case the reference cuts


def test_config(tmp_path):
    """mtp_depths: on every stage or none, a whole number >= 0, no default; changes no batch; the stage 1 config
    gives 3; the CLI shape override keeps it."""
    c = _corpus(tmp_path)
    # without it: the Trainer batch is refused before reading, next() works as before
    plain = ml.MixtureLoader(c.config(rows=4, seq_len=16))
    for call in (plain.trainer, plain.next_trainer, plain.next_trainer_batch_id):
        with pytest.raises(ValueError, match="needs mtp_depths on every stage"):
            call()
    assert plain.position == 0
    # all or none; whole numbers >= 0; no other stage key
    half = [{"from_batch": 0, "seq_len": 16, "rows": 4, "mtp_depths": 3}, {"from_batch": 5, "seq_len": 16, "rows": 4}]
    with pytest.raises(ValueError, match="mtp_depths on every stage or on none"):
        ml.MixtureLoader(c.config(stages=half))
    for bad in (-1, 1.5, True, None, "3"):
        with pytest.raises(ValueError, match="mtp_depths must be a whole number"):
            ml.MixtureLoader(c.config(stages=[{"from_batch": 0, "seq_len": 16, "rows": 4, "mtp_depths": bad}]))
    with pytest.raises(ValueError, match="each stage is"):
        ml.MixtureLoader(c.config(stages=[{"from_batch": 0, "seq_len": 16, "rows": 4, "mtp": 3}]))
    with pytest.raises(ValueError, match="no default"):
        to_trainer_rows(plain.global_batch(0), 16, None)
    with pytest.raises(ValueError, match="expected"):
        to_trainer_rows(torch.zeros(2, 4, 8, dtype=torch.int64), 8, 3)
    # it changes no batch: same config_sha256, five-field batches and state
    withd = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3)))
    assert withd.config_sha256 == plain.config_sha256
    for _ in range(3):
        assert torch.equal(withd.next(), plain.next())
    assert withd.state_dict() == plain.state_dict()
    # the stage 1 config names D on its stages (KE2, #1543: 3 in the stages)
    stages = yaml.safe_load((cli.CONFIGS / "stage1_placeholder.yaml").read_text())["stages"]
    assert stages and all(s.get("mtp_depths") == 3 for s in stages)
    # the CLI's --seq-len / --rows rebuild the one stage: its mtp_depths stays; a stage without it stays without
    (tmp_path / "w.yaml").write_text(yaml.safe_dump(c.config()["weights"]))
    for stage, want in (({"from_batch": 0, "seq_len": 16, "rows": 4, "mtp_depths": 2}, 2),
                        ({"from_batch": 0, "seq_len": 16, "rows": 4}, None)):
        cfg = c.config()
        cfg["stages"] = [stage]
        base = tmp_path / f"base{want}.yaml"
        base.write_text(yaml.safe_dump(cfg))
        a = types.SimpleNamespace(config=str(base), data=str(c.root), fix_lanes=None, weights=str(tmp_path / "w.yaml"),
                                  allow_missing=False, seq_len=8, rows=2)
        work = tmp_path / f"work{want}"
        work.mkdir()
        got = yaml.safe_load(cli.build_config(a, work).read_text())["stages"]
        assert got == [{"from_batch": 0, "seq_len": 8, "rows": 2} | ({"mtp_depths": want} if want is not None else {})]
        if want is not None:
            t = ml.MixtureLoader(str(work / "config.yaml")).trainer()
            assert (t.T, t.B, t.extra) == (8, 2, want + 1)


def test_stage_change(tmp_path):
    """T, B and extra are the next batch's stage's (a stage change needs no new object), and a state saved before
    the change resumes into the next stage with its own T, B and D."""
    c = _corpus(tmp_path)
    cfg = lambda: _cfg(c, (0, 16, 4, 3), (3, 32, 2, 1))
    t = ml.MixtureLoader(cfg()).trainer()
    ref = []
    for _ in range(3):
        assert (t.T, t.B, t.extra) == (16, 4, 4)
        ref.append(t.next())
    assert (t.T, t.B, t.extra) == (32, 2, 2)
    ref += [t.next(), t.next()]
    assert [x.tokens.shape for x in ref] == [(4, 20)] * 3 + [(2, 34)] * 2
    # resume from batch 2 across the change
    a = ml.MixtureLoader(cfg()).trainer()
    for _ in range(2):
        a.next()
    b = ml.MixtureLoader(cfg()).trainer()
    b.load_state_dict(a.state_dict())
    assert (b.T, b.B, b.extra) == (16, 4, 4)
    assert [b.next().hash for _ in range(3)] == [x.hash for x in ref[2:5]]


def test_ledger_ranks_resume_ids(tmp_path):
    """next() and next_trainer() consume the same batches; rank r gets the converted global rows [r::world]; resume
    and skip; next_batch_id() is the hash of the batch next() returns (world 1), the same on every rank."""
    T, D = 16, 3
    c = _corpus(tmp_path)
    cfg = lambda: _cfg(c, (0, T, 4, D))
    glob = ml.MixtureLoader(cfg())
    whole = [to_trainer_rows(glob.global_batch(n), T, D)[0] for n in range(8)]
    # ranks
    for r in range(2):
        t = ml.MixtureLoader(cfg(), dp_rank=r, dp_world=2).trainer()
        assert (t.B, t.rank, t.world) == (2, r, 2)
        for n in range(6):
            assert np.array_equal(t.next().tokens, whole[n][r::2])
    # one ledger: batch 0 as five fields, batch 1 as the Trainer's
    mixed = ml.MixtureLoader(cfg())
    mixed.next()
    assert np.array_equal(mixed.next_trainer().tokens, whole[1])
    # batch id = hash of the batch next() returns (Team 7's rule at world 1)
    a = ml.MixtureLoader(cfg()).trainer()
    for _ in range(3):
        peek = a.next_batch_id()
        assert peek["sha256"] == a.next().hash
    # resume and skip
    state, bid = a.state_dict(), a.next_batch_id()
    b = ml.MixtureLoader(cfg()).trainer()
    b.load_state_dict(state)
    assert b.next_batch_id() == bid and bid["position"] == 3
    for n in range(3, 6):
        x, y = a.next(), b.next()
        assert x.hash == y.hash and np.array_equal(x.tokens, whole[n])
    a.add_skip(1)                                                           # skip the next batch (6)
    b.add_skip(1)
    x, y = a.next(), b.next()
    assert x.hash == y.hash and np.array_equal(x.tokens, whole[7])
    # world 2: the id is the whole global batch's, the same on every rank, and moves with skips
    ranks = [ml.MixtureLoader(cfg(), dp_rank=r, dp_world=2).trainer() for r in range(2)]
    one = ml.MixtureLoader(cfg()).trainer()
    for v in ranks + [one]:
        v.add_skip(1)                                                       # skip the next batch (0)
    ids = [v.next_batch_id() for v in ranks]
    assert ids[0] == ids[1] == one.next_batch_id() and ids[0]["position"] == 1
    assert ranks[0].loader.next_batch_id()["position"] == 1                 # the loader's own id moves alike
    for v in ranks:
        v.next()
    assert one.next().hash == ids[0]["sha256"]
    assert ranks[0].next_batch_id()["position"] == ranks[1].next_batch_id()["position"] == 2


def test_prefetch_and_log_unchanged(tmp_path):
    """runtime.prefetch: 1 gives the same Trainer batches and ids; the composition log (written by next()) has the
    same lines whether next() or the Trainer view reads."""
    c = _corpus(tmp_path)
    cfg = _cfg(c, (0, 16, 4, 3))
    got = {}
    for on in (0, 1):
        t = ml.MixtureLoader(dict(cfg, runtime=dict(cfg["runtime"], prefetch=on))).trainer()
        got[on] = []
        for _ in range(8):
            bid = t.next_batch_id()
            b = t.next()
            assert bid["sha256"] == b.hash
            got[on].append((bid["position"], b.hash))
        t.close()
    assert got[1] == got[0]
    lines = {}
    for how in ("next", "trainer"):
        log = tmp_path / f"{how}.jsonl"
        loader = ml.MixtureLoader(cfg, log_path=log)
        t = loader.trainer()
        for _ in range(6):
            loader.next() if how == "next" else t.next()
        loader.close()
        loader._log.close()
        lines[how] = [json.loads(x) for x in log.read_text().splitlines()]
    assert lines["trainer"] == lines["next"] and len(lines["next"]) == 7     # header + 6 batches


def test_errors_keep_the_position(tmp_path):
    """CapReached and ShareOutOfBounds raised for a batch reach next_trainer() as they reach next(); the position
    stays at that batch, with and without prefetch."""
    c = _corpus(tmp_path)
    cfg = c.config(stages=_stages((0, 16, 4, 3)), caps={"max_source_passes": 2})
    stop = run_to_cap(ml.MixtureLoader(cfg))
    for on in (0, 1):
        t = ml.MixtureLoader(dict(cfg, runtime=dict(cfg["runtime"], prefetch=on))).trainer()
        for _ in range(stop):
            t.next()
        for _ in range(2):
            with pytest.raises(ml.CapReached):
                t.next()
            assert t.loader.position == stop
        t.close()
    cfg = _cfg(c, (0, 256, 8, 3))
    tight = _with_bounds(cfg, ml.MixtureLoader(cfg), 1.0, 100, on="error")   # lanes swing more than 1 point
    t = ml.MixtureLoader(tight).trainer()
    n = 0
    with pytest.raises(ml.ShareOutOfBounds, match=r"batch \d+:"):
        for n in range(40):
            t.next()
    assert t.loader.position == n


def test_edge_rows():
    """An all-padding row stays empty; a piece of one target; a target of -100 at a real position is refused."""
    pad = [130726, -100, 0, 0, 0]
    row_pad = np.array([pad] * 6).T                                        # [5, 6]
    row = np.array([[EOS_ID, 7, 8, 9, 130726, 130726],                    # input_ids: doc 1 (7, 8, EOS), doc 2 (9)
                    [7, 8, EOS_ID, EOS_ID, -100, -100],                   # targets: doc 2 is a one-target piece
                    [1, 1, 0, 0, 0, 0],
                    [1, 1, 1, 2, 0, 0],
                    [0, 1, 2, 0, 0, 0]])
    tokens, mask, doc_ids, stats = to_trainer_rows(np.stack([row_pad, row]), 4, 2)
    assert not mask[0].any() and not tokens[0].any() and not doc_ids[0].any()
    assert tokens[1].tolist() == [EOS_ID, 7, 8, EOS_ID, 9, EOS_ID, 0]
    assert doc_ids[1].tolist() == [1, 1, 1, 1, 2, 2, 0]
    assert stats["targets_placed"] == stats["targets_kept"] == 4 and stats["pieces"] == 2
    bad = row.copy()
    bad[1, 1] = -100
    with pytest.raises(ValueError, match="real position .* has target -100"):
        to_trainer_rows(bad[None], 4, 2)


def test_ld007_the_trainer_state_holds_the_mtp_depths_and_the_representation(tmp_path):
    """LD-007: a changed D on a stage already started is refused at load; an unchanged D resumes to the same next batch; a later stage may carry another D; a
    state saved by the loader alone (no trainer record) or by another representation is refused; the dp world size is not in the identity."""
    c = _corpus(tmp_path)
    a = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3))).trainer()
    for _ in range(2):
        a.next()
    saved = a.state_dict()
    assert {k: v for k, v in saved["trainer"].items() if k != "counters"} == {"representation": "trainer-rows-v1", "mtp_depths": [3]}
    ref = a.next().hash
    same = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3))).trainer()
    same.load_state_dict(saved)
    assert same.next().hash == ref
    changed = ml.MixtureLoader(_cfg(c, (0, 16, 4, 2))).trainer()
    with pytest.raises(ValueError, match="MTP depths"):
        changed.load_state_dict(saved)
    later = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3), (5, 16, 4, 1))).trainer()   # a stage after the saved position may differ
    later.load_state_dict(saved)
    assert later.next().hash == ref
    with pytest.raises(ValueError, match="no trainer record"):
        ml.MixtureLoader(_cfg(c, (0, 16, 4, 3))).trainer().load_state_dict({k: v for k, v in saved.items() if k != "trainer"})
    with pytest.raises(ValueError, match="no trainer record"):
        ml.MixtureLoader(_cfg(c, (0, 16, 4, 3))).trainer().load_state_dict(dict(saved, trainer={"representation": "other", "mtp_depths": [3]}))
    two = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3)), dp_rank=1, dp_world=2).trainer()   # another world size: same identity
    two.load_state_dict(saved)


def test_ld007_a_stage_declared_exactly_at_the_saved_position_may_carry_its_own_depth(tmp_path):
    """Review of #1625: a stage that starts at the saved position has produced no batch yet, so a new stage there (same or other D) is accepted, as the loader does;
    a changed D on a stage with a batch already produced is still refused."""
    c = _corpus(tmp_path)
    a = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3))).trainer()
    for _ in range(5):
        a.next()
    saved = a.state_dict()
    for d in (3, 1):                                                   # a new stage at batch 5, same D and other D
        b = ml.MixtureLoader(_cfg(c, (0, 16, 4, 3), (5, 16, 4, d))).trainer()
        b.load_state_dict(saved)
        assert b.extra == d + 1
    with pytest.raises(ValueError, match="MTP depths"):                # stage 0 has produced batches: its D may not change
        ml.MixtureLoader(_cfg(c, (0, 16, 4, 2), (5, 16, 4, 3))).trainer().load_state_dict(saved)


# ---- LD-006: the cut counters are kept by pack and saved in the trainer state -------------------------------------

PACK_KEYS = ("targets_placed", "targets_kept", "targets_cut", "pieces", "pieces_cut")


def _short_view(c):
    return ml.MixtureLoader(_cfg(c, (0, 8, 6, 0))).trainer()          # short docs, small T: many pieces per row, so rows are cut


def _check_counts(counters):
    tot, by = counters["total"], counters["by_pack"]
    for c in [tot, *by.values()]:
        assert c["targets_placed"] == c["targets_kept"] + c["targets_cut"]
    for k in PACK_KEYS:
        assert sum(c[k] for c in by.values()) == tot[k]
        assert sum(c[k] for c in counters["by_language"].values()) == tot[k]


def test_ld006_cut_targets_are_counted_by_pack(tmp_path):
    c = _corpus(tmp_path, (1, 2, 3, 9))
    t = _short_view(c)
    for _ in range(6):
        t.next()
    counters = t.state_dict()["trainer"]["counters"]
    assert counters["total"]["targets_cut"] > 0 and counters["total"]["pieces_cut"] > 0
    assert len(counters["by_pack"]) > 1
    _check_counts(counters)
    assert counters["total"] == t.stats
    assert any(v["targets_cut"] > 0 for v in counters["by_pack"].values())


def test_ld006_a_resume_gives_the_same_totals_as_an_uninterrupted_run(tmp_path):
    c = _corpus(tmp_path, (1, 2, 3, 9))
    N, k = 7, 3
    whole = _short_view(c)
    for _ in range(N):
        whole.next()
    first = _short_view(c)
    for _ in range(k):
        first.next()
    saved = json.loads(json.dumps(first.state_dict()))                 # as a checkpoint file holds it
    second = _short_view(c)
    second.load_state_dict(saved)
    assert second.stats == first.stats and second.by_pack == first.by_pack
    for _ in range(N - k):
        second.next()
    assert second.stats == whole.stats
    assert second.by_pack == whole.by_pack
    assert second.state_dict()["trainer"]["counters"] == whole.state_dict()["trainer"]["counters"]
    _check_counts(second.state_dict()["trainer"]["counters"])


def test_ld006_a_state_without_counters_starts_from_zero(tmp_path):
    c = _corpus(tmp_path, (1, 2, 3, 9))
    a = _short_view(c)
    a.next()
    saved = a.state_dict()
    del saved["trainer"]["counters"]
    b = _short_view(c)
    b.load_state_dict(saved)
    assert all(v == 0 for v in b.stats.values()) and b.by_pack == {}


def _world_view(c, rank, world):
    return ml.MixtureLoader(_cfg(c, (0, 8, 6, 0)), dp_rank=rank, dp_world=world).trainer()


def _counters(t):
    return t.state_dict()["trainer"]["counters"]


def test_ld006_counters_are_global_and_the_same_on_every_rank(tmp_path):
    """The counters count the whole global batch: every rank holds the same dict, equal to the world-1 dict, and a world-1 state
    loaded on both ranks of world 2 resumes to the uninterrupted totals. (An uneven row split is refused by the loader, so it has no case.)"""
    c = _corpus(tmp_path, (1, 2, 3, 9))
    one = _world_view(c, 0, 1)
    for _ in range(8):
        one.next()
    ranks = [_world_view(c, r, 2) for r in range(2)]
    for _ in range(8):
        for t in ranks:
            t.next()
    assert _counters(ranks[0]) == _counters(ranks[1]) == _counters(one)             # (a) and (b)
    assert _counters(one)["total"]["targets_cut"] > 0
    first = _world_view(c, 0, 1)
    for _ in range(4):
        first.next()
    saved = json.loads(json.dumps(first.state_dict()))
    resumed = [_world_view(c, r, 2) for r in range(2)]
    for t in resumed:
        t.load_state_dict(saved)
        assert _counters(t) == _counters(first)
    for _ in range(4):
        for t in resumed:
            t.next()
    assert _counters(resumed[0]) == _counters(resumed[1]) == _counters(one)         # (c)
    _check_counts(_counters(resumed[1]))


def test_ld006_the_global_counts_equal_the_sum_of_the_rank_counts(tmp_path):
    c = _corpus(tmp_path, (1, 2, 3, 9))
    ranks = [_world_view(c, r, 2) for r in range(2)]
    for _ in range(5):
        bs = [t.next() for t in ranks]
        for k in ml.COUNTER_KEYS:
            assert sum(b.stats[k] for b in bs) == bs[0].stats["global"]["total"][k]
