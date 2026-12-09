"""Default stop (caps.on_exhausted: stop) while the ordinary pool still holds windows (loader.py, the row fill; follow-up to V3-LD-001).

After a cap is hit no new ordinary window is pulled, and the windows already in the pool are placed first. A row the always-on
pieces have started cannot take a waiting window longer than the space left. Before this fix such a row ended with no ordinary
token and no error, because the stop check needed the pool to be empty: the batch carried the always-on share only, which is the
changed mixture V3-LD-001 says the default stop must not return. Now that row stops the run; the waiting windows are the pending
tail (epoch_accounting) that a stop leaves unread. on_exhausted: redistribute keeps its declared drain.
"""
from __future__ import annotations

import itertools

import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import Corpus, Fixed


def _loader(tmp_path, en, caps, rows=1, seq_len=4, share=0.5, ind=(1,) * 60, name="c"):
    """en-web (ordinary) docs of en[i] ids + EOS; ind-hi-fw2 (always on, share) docs of ind[i] ids + EOS."""
    c = Corpus(tmp_path / name, packs={"en-web": ("english", "en", [len(en)]), "ind-hi-fw2": ("indic", "hi", [len(ind)])},
               rng=Fixed(list(en) + list(ind)), split_rows=[("hi", "ind-hi-fw2", 5.0)])
    return ml.MixtureLoader(c.config(rows=rows, seq_len=seq_len, lanes={"english": 1.0}, caps=caps, always_on=c.always_on(share)))


def _batches(loader, limit=400):
    """[(packs in the batch, real tokens)] up to the first CapReached, and that batch number."""
    out, n = [], 0
    while n < limit:
        try:
            lay = loader.layout(n)
        except ml.CapReached:
            return out, n
        out.append((sorted({loader.packs[int(p)] for p in lay.pack}), int(lay.length.sum())))
        n += 1
    return out, None


def test_a_waiting_window_that_does_not_fit_stops_the_run_instead_of_an_always_on_only_batch(tmp_path):
    """en-web: docs of 2 and 4 tokens (supply 6), rows of 4, always-on share 0.5. Batch 0 holds 2 always-on and the 2-token doc; filling
    the pool already reached the cap. In batch 1 the always-on pieces take 2 positions and the waiting 4-token window does not fit."""
    loader = _loader(tmp_path, en=(1, 3), caps={"max_source_passes": 1})
    batches, stop = _batches(loader)
    assert batches == [(["en-web", "ind-hi-fw2"], 4)] and stop == 1           # was: batch 1 = always-on only (2 of 4), batch 2 = en-web only
    with pytest.raises(ml.CapReached, match="en-web"):
        loader.layout(1)
    acc = loader.epoch_accounting(1)
    assert acc["packs"]["en-web"]["pending"] == 4                             # the waiting window is the unread tail of the stop


def test_redistribute_keeps_its_declared_drain(tmp_path):
    """The explicit fallback still places the waiting window later and lets the always-on share run on: the batches main gives."""
    loader = _loader(tmp_path, en=(1, 3), caps={"max_source_passes": 1, "on_exhausted": "redistribute"}, name="r")
    batches, _ = _batches(loader, limit=3)
    assert batches[:3] == [(["en-web", "ind-hi-fw2"], 4), (["ind-hi-fw2"], 2), (["en-web"], 4)]


def test_the_refused_batch_leaves_the_committed_plan_unchanged(tmp_path):
    loader = _loader(tmp_path, en=(1, 3), caps={"max_source_passes": 1})
    loader.layout(0)
    before = loader._plan_next.copy()
    for _ in range(2):
        with pytest.raises(ml.CapReached):
            loader.layout(1)
    after = loader._plan_next
    assert (after.n, after.rows, list(after.pulled_tokens), list(after.placed_tokens)) == \
           (before.n, before.rows, list(before.pulled_tokens), list(before.placed_tokens))
    assert loader.layout(0).length.sum() == 4


@pytest.mark.parametrize("rows, seq_len, share", list(itertools.product((1, 2, 3), (4, 8), (0.25, 0.5))))
def test_no_batch_after_the_cap_loses_the_ordinary_pack(tmp_path, rows, seq_len, share):
    """Small sweep: every batch the default stop returns is either the batch an uncapped twin gives (before the cap changes anything)
    or carries an ordinary token. Doc lengths mix short docs and docs longer than a row, so waiting windows of several sizes occur."""
    for k, en in enumerate([(1, 3), (1, 7), (3, 30, 3, 30), (2, 5, 2, 5, 2, 5), (9,) * 6]):
        capped = _loader(tmp_path, en=en, caps={"max_source_passes": 1}, rows=rows, seq_len=seq_len, share=share, name=f"a{k}")
        free = _loader(tmp_path, en=en, caps={"max_source_passes": 50}, rows=rows, seq_len=seq_len, share=share, name=f"b{k}")
        batches, stop = _batches(capped)
        assert stop is not None
        for n, (packs, _) in enumerate(batches):
            twin = free.layout(n)
            same = sorted({free.packs[int(p)] for p in twin.pack}) == packs and int(twin.length.sum()) == batches[n][1]
            assert same or "en-web" in packs, (en, n, packs)


def test_a_row_the_always_on_pieces_fill_completely_after_the_cap_is_not_returned(tmp_path):
    """Always-on docs of 8 tokens cut into windows of 6 can fill a whole row of 6 after the cap: one row per batch, so that batch would
    hold the always-on share alone (found by a sweep: batch 38 of this config on main)."""
    en, ind = (3, 30) * 6, (7,) * 300
    capped = _loader(tmp_path, en=en, caps={"max_source_passes": 1}, seq_len=6, share=0.25, ind=ind, name="a")
    free = _loader(tmp_path, en=en, caps={"max_source_passes": 50}, seq_len=6, share=0.25, ind=ind, name="b")
    batches, stop = _batches(capped)
    assert stop is not None
    for n, (packs, tokens) in enumerate(batches):
        twin = free.layout(n)
        same = sorted({free.packs[int(p)] for p in twin.pack}) == packs and int(twin.length.sum()) == tokens
        assert same or "en-web" in packs, (n, packs, tokens)
