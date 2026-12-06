import glob
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from common import LANES, discover_shards
from conftest import BOS, EOS, LANE_ID_BASE, LANE_PACKS, write_lane_shards
from mixture import MixtureSampler, MixWeights, PackStream, load_weights, split_into_pieces, _read_indic_split

W = {"english": 0.5, "code": 0.22, "code-adjacent": 0.05, "math": 0.08, "science": 0.07, "indic": 0.08}
PIECE_LANES = [l for l in W if l != "indic"]


def mix(lanes=W, **kw):
    return MixWeights("t", dict(lanes), kw.get("indic_split"), tuple(kw.get("exclude", ())), "x", "x")


def sampler(root, seed=1, rows=4, seq=256, weights=None):
    return MixtureSampler(discover_shards(root, "train"), weights or mix(), seed=seed, rows=rows, seq_len=seq, bos_id=BOS)


# ------------------------------------------------------------------------------------------------ shares
def test_indic_is_exactly_008_of_every_batch_within_one_token(synth_train):
    root, _ = synth_train
    for rows, seq in ((4, 256), (16, 1024)):
        s = sampler(root, rows=rows, seq=seq)
        n, tot = rows * seq, 0
        for t in range(1, 61):
            b = s.next_batch()
            assert sum(b.lane_tokens.values()) == n == b.targets.size
            assert abs(b.lane_tokens["indic"] - 0.08 * n) <= 1.0, (t, b.lane_tokens["indic"])
            tot += b.lane_tokens["indic"]
            assert abs(tot - 0.08 * n * t) <= 1.0  # and cumulatively
        if rows == 16:
            assert {b for b in (1310, 1311)} >= {s.next_batch().lane_tokens["indic"] for _ in range(20)}


def test_piece_lanes_cumulative_shares_within_one_piece_of_the_quota_debt_rule(synth_train):
    root, _ = synth_train
    seq, rows = 32, 4  # documents are 30-90 tokens: 1 to 3 pieces of at most 32 tokens
    s = sampler(root, rows=rows, seq=seq)
    n, delivered = rows * seq, Counter()
    worst_taken = worst_deliv = 0.0
    for t in range(1, 401):
        b = s.next_batch()
        delivered.update(b.lane_tokens)
        for lane in PIECE_LANES:
            target = W[lane] * n * t
            over = s.lanes[lane].taken - target
            assert -1e-6 <= over < seq, (lane, t, over)  # scheduled: at or above the target, by less than one piece
            worst_taken = max(worst_taken, over)
            worst_deliv = max(worst_deliv, abs(delivered[lane] - target))
    # delivered: a regression guard, not a proven bound (measured: 1.28 pieces here, up to 1.49 cumulative / 2.04 in one batch on the real shards)
    assert worst_deliv < 2 * seq
    for lane in PIECE_LANES:  # long-run share exact to a few tokens
        assert abs(delivered[lane] / (400 * n) - W[lane]) < 2 * seq / (400 * n)


def test_deterministic_by_seed_and_logs_pack_epochs(synth_train):
    root, _ = synth_train
    a, b, c = sampler(root, seed=5), sampler(root, seed=5), sampler(root, seed=6)
    for _ in range(20):
        x, y, z = a.next_batch(), b.next_batch(), c.next_batch()
        assert np.array_equal(x.targets, y.targets) and np.array_equal(x.inputs, y.inputs) and np.array_equal(x.seg, y.seg)
        assert x.lane_mean_ctx == y.lane_mean_ctx and x.pack_epochs == y.pack_epochs
    assert not np.array_equal(x.targets, z.targets)
    assert set(x.pack_epochs) == set(LANE_PACKS) and all(e >= 0 for e in x.pack_epochs.values())


def test_pack_share_inside_lane_follows_token_counts(synth_train):
    root, _ = synth_train
    s = sampler(root, rows=8, seq=512)
    pk = Counter()
    for _ in range(200):
        pk.update(s.next_batch().pack_tokens)
    cnt = {k: p.token_count for k, p in s.packs.items()}
    for a, b in [("en-a", "en-b"), ("ind-hi", "ind-bn")]:
        assert pk[a] / (pk[a] + pk[b]) == pytest.approx(cnt[a] / (cnt[a] + cnt[b]), abs=0.02)


# ------------------------------------------------------------------------------------------ indic split / exclude
def test_indic_split_csv_and_exclude(synth_train, tmp_path):
    root, _ = synth_train
    f = tmp_path / "split.csv"
    f.write_text("pack,weight\nind-hi,1\nind-bn,3\n")
    s = sampler(root, rows=8, seq=512, weights=mix(indic_split=_read_indic_split(f, tmp_path)))
    pk = Counter()
    for _ in range(300):
        pk.update(s.next_batch().pack_tokens)
    assert pk["ind-bn"] / (pk["ind-hi"] + pk["ind-bn"]) == pytest.approx(0.75, abs=0.02)
    s2 = sampler(root, weights=mix(exclude=["ind-bn"]))
    assert "ind-bn" not in s2.packs and "ind-bn" not in s2.next_batch().pack_tokens


def test_sampler_refuses_an_indic_split_that_omits_a_non_excluded_indic_pack(synth_train, tmp_path):
    root, _ = synth_train
    with pytest.raises(ValueError, match=r"omits.*ind-bn"):
        sampler(root, weights=mix(indic_split={"ind-hi": 1.0}))
    sampler(root, weights=mix(indic_split={"ind-hi": 1.0}, exclude=["ind-bn"]))  # excluded: fine
    sampler(root, weights=mix(indic_split={"ind-hi": 1.0, "ind-bn": 0.0}))  # listed with weight 0: explicit, fine
    sampler(root, weights=mix(indic_split={"ind-hi": 1.0, "ind-bn": 1.0, "not-there": 1.0}))  # extra names are ignored


def test_data_b_split_csv_format(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("lang,packs,native_tokens,share_of_native_tokens,share_of_batch_pct\nhi,ind-hi-fw2 ind-hi-hplt,1,29%,2.0\nbn,ind-bn-fw2,1,12%,1.0\n")
    assert _read_indic_split(f, tmp_path) == {"ind-hi-fw2": 1.0, "ind-hi-hplt": 1.0, "ind-bn-fw2": 1.0}


# ------------------------------------------------------------------------------------------------- pack walking
def test_without_replacement_within_epoch_then_new_epoch(synth_train):
    root, docs = synth_train
    shards = [s for s in discover_shards(root, "train") if s.pack_id == "math-a"]
    ps = PackStream("math-a", shards, seed=3)
    n = len(docs["math-a"])
    first = [bytes(ps.next_doc().tobytes()) for _ in range(n)]
    assert len(set(first)) == n and set(first) == {d.astype("<u4").tobytes() for d in docs["math-a"]}
    assert ps.epoch == 0
    second = [bytes(ps.next_doc().tobytes()) for _ in range(n)]
    assert ps.epoch == 1 and set(second) == set(first) and second != first


def test_pack_order_does_not_depend_on_the_mix(synth_train):
    root, _ = synth_train
    shards = [s for s in discover_shards(root, "train") if s.pack_id == "math-a"]
    a, b = PackStream("math-a", shards, 3), PackStream("math-a", shards, 3)
    assert all(np.array_equal(a.next_doc(), b.next_doc()) for _ in range(50))


# ---------------------------------------------------------------------------------------------------- pieces
def test_pieces_are_cut_at_fixed_offsets_from_the_document_start():
    doc = np.arange(1, 251, dtype=np.uint32)  # 250 tokens
    ps = split_into_pieces(doc, 100, BOS, "p", "code")
    assert [len(p.tokens) for p in ps] == [100, 100, 50]
    assert [p.prev for p in ps] == [BOS, 100, 200]  # BOS, then the previous token of the document
    assert np.array_equal(np.concatenate([p.tokens for p in ps]), doc)
    assert [len(p.tokens) for p in split_into_pieces(doc[:200], 100, BOS, "p", "code")] == [100, 100]


def test_lane_stream_takes_whole_pieces_of_whole_documents(synth_train):
    """A lane hands out pieces at fixed offsets of real documents: no piece is cut to meet a quota."""
    root, docs = synth_train
    from mixture import LaneStream
    packs = {"code-a": PackStream("code-a", [x for x in discover_shards(root, "train") if x.pack_id == "code-a"], 1)}
    ls = LaneStream("code", packs, {"code-a": 1.0}, BOS, 32)
    for target in (50, 77, 300, 313, 1000, 1007, 2500):
        ls.take_until(target)
        assert 0 <= ls.taken - target < 32  # overshoot less than one piece, carried by the cumulative target
    flat = np.concatenate([p.tokens for p in ls.ready]).astype(np.int64)
    known = {d.astype(np.int64).tobytes() for d in docs["code-a"]}
    pieces = np.split(flat, np.flatnonzero(flat == EOS) + 1)
    complete = [p for p in pieces[:-1]]  # each ends at an EOS: whole documents, pieces laid end to end
    assert len(complete) > 20 and all(p.tobytes() in known for p in complete)
    assert all(len(p.tokens) == 32 or p.tokens[-1] == EOS for p in ls.ready)  # only the last piece of a document is short


def test_inputs_targets_and_segments(synth_train):
    root, docs = synth_train
    bigrams = {(int(d[i]), int(d[i + 1])) for ds in docs.values() for d in ds for i in range(len(d) - 1)}
    s = sampler(root, rows=4, seq=128)
    for _ in range(30):
        b = s.next_batch()
        inp, tgt, seg = (x.reshape(-1) for x in (b.inputs, b.targets, b.seg))
        start = np.r_[True, seg[1:] != seg[:-1]]
        assert np.all(inp[1:][~start[1:]] == tgt[:-1][~start[1:]])
        starts = np.flatnonzero(start)
        assert all(r * 128 in starts for r in range(4))
        assert BOS not in tgt and not np.any(inp[~start] == BOS)
        for p in starts:
            if inp[p] != BOS:
                assert (int(inp[p]), int(tgt[p])) in bigrams
        assert seg.max() + 1 == len(starts)


def test_segments_start_with_bos_or_real_context(synth_train):
    root, _ = synth_train
    s = sampler(root, rows=2, seq=32)
    cont = bos = 0
    for _ in range(100):
        b = s.next_batch()
        inp = b.inputs.reshape(-1)
        start = np.r_[True, b.seg.reshape(-1)[1:] != b.seg.reshape(-1)[:-1]]
        n_bos = int((inp[start] == BOS).sum())
        assert n_bos == b.docs_started
        bos += n_bos
        cont += int(start.sum()) - n_bos
    assert cont > 20 and bos > 20


# ------------------------------------------------------------------------- context length independent of the weight
def lengths_lognormal(n, seed):
    """FIXED SYNTHETIC document lengths: lognormal(mu 5.99, sigma 1.25), the fit to the pooled token counts of the real
    D6 train shards (mean ~1,000 tokens, median ~400). Used when the real shards are not on this machine."""
    return np.maximum(2, np.round(np.exp(np.random.default_rng(seed).normal(5.99, 1.25, n)))).astype(int)


# the real D6 train shards (the `shards` folder of the d6-sample33-noh3 run): set D6_REAL_SHARDS to use them; the tests that need them skip without
REAL = Path(os.environ["D6_REAL_SHARDS"]).expanduser() if os.environ.get("D6_REAL_SHARDS") else None


def lengths_real(n, seed):
    """Document lengths sampled from the real D6 train shards' idx.npy offsets (all packs pooled), capped at 30,000."""
    files = sorted(glob.glob(str(REAL / "*-train-*.idx.npy"))) if REAL else []
    if not files:
        pytest.skip(f"real shards not found (D6_REAL_SHARDS={REAL})")
    a = np.concatenate([np.diff(np.load(f)) for f in files])
    a = a[a >= 2]
    return np.minimum(np.random.default_rng(seed).choice(a, n), 30000)


def lane_ctx(root, lane, w, steps, seed):
    others = {l: v for l, v in W.items() if l != lane}
    scale = (1 - w) / sum(others.values())
    lanes = {l: (w if l == lane else others[l] * scale) for l in W}
    s = MixtureSampler(discover_shards(root, "train"), mix(lanes), seed=seed, rows=16, seq_len=1024, bos_id=BOS)
    num = den = 0
    for _ in range(steps):
        b = s.next_batch()
        num += (b.lane_mean_ctx[lane] or 0) * b.lane_tokens[lane]
        den += b.lane_tokens[lane]
    return num / den


@pytest.mark.parametrize("source", ["lognormal", "real"])
def test_context_length_does_not_depend_on_the_lane_weight(tmp_path, source):
    """Mean visible context per target token of one lane at weight 0.034 against 0.10 (all six lanes have the same document-length
    distribution, `source`): differs by < 3%. (The old quota rule cut documents at the lane quota: 181 vs 287 tokens.)"""
    f = lengths_lognormal if source == "lognormal" else lengths_real
    write_lane_shards(tmp_path, {lane: f(5000, 11 + i) for i, lane in enumerate(sorted(LANE_ID_BASE))}, seed=3)
    for lane in ("code-adjacent", "science"):
        lo, hi = lane_ctx(tmp_path, lane, 0.034, 1200, 1), lane_ctx(tmp_path, lane, 0.10, 1200, 1)
        assert abs(lo - hi) / hi < 0.03, (source, lane, lo, hi)


def test_logged_lane_stats_match_a_brute_force_count(tmp_path):
    write_lane_shards(tmp_path, {lane: lengths_lognormal(800, 5 + i) for i, lane in enumerate(sorted(LANE_ID_BASE))}, seed=1)
    s = MixtureSampler(discover_shards(tmp_path, "train"), mix(), seed=2, rows=8, seq_len=1024, bos_id=BOS)
    names = sorted(LANE_ID_BASE)
    for _ in range(6):
        b = s.next_batch()
        seg, tgt = b.seg.reshape(-1), b.targets.reshape(-1)
        lane_of = np.where(tgt == EOS, -1, tgt // 1000 - 1)
        for i in np.flatnonzero(lane_of < 0):  # an EOS takes the lane of the token before it
            lane_of[i] = lane_of[i - 1] if i and seg[i - 1] == seg[i] else -1
        start = np.r_[True, seg[1:] != seg[:-1]]
        pos = np.arange(len(seg)) - np.flatnonzero(start)[np.cumsum(start) - 1] + 1
        for k, lane in enumerate(names):
            m = lane_of == LANE_ID_BASE[lane] // 1000 - 1
            if m.sum() > 50 and b.lane_tokens[lane] == m.sum():  # skip the rare lane whose segment is only an EOS
                assert b.lane_mean_ctx[lane] == pytest.approx(pos[m].mean(), rel=1e-9)
                nseg = len(set(seg[m].tolist()))
                assert b.lane_seg_mean_len[lane] == pytest.approx(m.sum() / nseg, rel=0.02)


def test_weights_validation(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("name: bad\nlanes: {english: 0.5, code: 0.2, code-adjacent: 0.05, math: 0.08, science: 0.07, indic: 0.08}\n")
    with pytest.raises(ValueError, match="not 1.0"):
        load_weights(f)
    f.write_text("name: bad\nlanes: {english: 1.0}\n")
    with pytest.raises(ValueError, match="lanes must be"):
        load_weights(f)
