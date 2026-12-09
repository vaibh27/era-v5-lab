"""LOAD-03: per-epoch accounting of repeated and pending windows, and a rank step-count check, from the loader state (no config change)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import PACKS, Corpus, corpus  # noqa: F401


def test_accounting_matches_the_layouts_batch_by_batch(corpus):
    loader = ml.MixtureLoader(corpus.config())
    n = 12
    acc = loader.epoch_accounting(n)
    placed = np.zeros(len(loader.packs), dtype=np.int64)
    capacity = 0
    for b in range(n):                                   # an independent count from the laid-out pieces
        lay = loader.layout(b)
        placed += np.bincount(lay.pack, weights=lay.length, minlength=len(loader.packs)).astype(np.int64)
        capacity += lay.stage.tokens
    assert [acc["packs"][p]["placed"] for p in loader.packs] == placed.tolist()
    assert acc["real_tokens"] == int(placed.sum()) and acc["capacity_tokens"] == capacity
    assert acc["padding_tokens"] == capacity - int(placed.sum()) >= 0
    for i, p in enumerate(loader.packs):
        v = acc["packs"][p]
        assert v["supply"] == loader._supply_of[i] and v["passes"] == pytest.approx(v["placed"] / v["supply"])
        assert v["repeated"] == max(0, v["placed"] - v["supply"]) and v["pending"] >= 0


def test_a_tiny_pack_is_repeated_and_the_repeat_is_counted(tmp_path):
    tiny = Corpus(tmp_path, packs=dict(PACKS, **{"math-web": ("math", "en", [3])}), max_len=5)
    loader = ml.MixtureLoader(tiny.config())
    acc = loader.epoch_accounting(40)
    m = acc["packs"]["math-web"]
    assert m["passes"] > 1 and m["repeated"] == m["placed"] - m["supply"] > 0
    assert acc["epochs_completed"]["math-web"] == int(m["placed"] // m["supply"]) >= 1


def test_pending_windows_are_pulled_but_not_placed(corpus):
    loader = ml.MixtureLoader(corpus.config())
    plan = loader._plan_at(7)
    acc = loader.epoch_accounting(7)
    for i, p in enumerate(loader.packs):
        assert acc["packs"][p]["pending"] == plan.pulled_tokens[i] - plan.placed_tokens[i]
    assert acc["pending_tokens"] == sum(v["pending"] for v in acc["packs"].values())


def test_accounting_does_not_move_the_loader_state(corpus):
    loader = ml.MixtureLoader(corpus.config())
    [loader.next() for _ in range(3)]
    before = (loader.position, loader.state_dict())
    loader.epoch_accounting(10)
    assert (loader.position, loader.state_dict()) == before


@pytest.mark.parametrize("world", [1, 2, 4])
def test_rank_step_check_agrees_with_real_per_rank_loaders(corpus, world):
    cfg = corpus.config(rows=8)
    chk = ml.MixtureLoader(cfg).rank_step_check(world, 5)
    shapes = []
    for r in range(world):
        l = ml.MixtureLoader(cfg, dp_rank=r, dp_world=world)
        shapes.append([tuple(l.next().shape) for _ in range(5)])
    assert chk["equal_shapes"] and chk["steps"] == 5 and chk["ranks"] == world
    assert all(s == shapes[0] for s in shapes) and chk["rows_per_rank"] == shapes[0][0][0] == 8 // world


def test_rank_step_check_refuses_rows_that_do_not_divide_by_the_world(corpus):
    loader = ml.MixtureLoader(corpus.config(rows=6))
    chk = loader.rank_step_check(4, 3)
    assert chk["equal_shapes"] is False and chk["bad_stages"] == [{"from_batch": 0, "rows": 6}]


def test_rank_step_check_reads_every_stage_up_to_n(corpus):
    stages = [{"from_batch": 0, "seq_len": 64, "rows": 8}, {"from_batch": 4, "seq_len": 64, "rows": 6}]
    loader = ml.MixtureLoader(corpus.config(stages=stages))
    assert loader.rank_step_check(2, 4)["equal_shapes"] is True       # batches 0..3 are in stage 0 only
    late = loader.rank_step_check(4, 6)
    assert late["equal_shapes"] is False and late["bad_stages"] == [{"from_batch": 4, "rows": 6}]


def test_the_default_config_keeps_its_config_sha256(corpus):
    assert ml.MixtureLoader(corpus.config()).config_sha256 == "ac352f62ba57a65ca6cf8807db6cbc725410ee407bea976dd04681333769a743"
