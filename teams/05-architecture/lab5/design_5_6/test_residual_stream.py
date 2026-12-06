"""The one-stream arm matches the model. The mixed arm adds only the 2 by 2 mixes.

The sizes below are the arguments for these checks. The file that trains does not
keep them as defaults.
"""

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / "teams" / "05-architecture" / "harness"))

from residual_stream import (  # noqa: E402
    STREAMS,
    build,
    new_mixes,
    one_seed,
    parse,
    split_data,
    two_stream_logits,
)


def make_run(**over):
    flags = {
        "--steps": "1",
        "--batch": "2",
        "--seq": "32",
        "--width": "64",
        "--layers": "8",
        "--vocab": "64",
        "--pos": "8",
        "--train-n": "4",
        "--held-n": "2",
        "--ns-steps": "1",
        "--muon-lr": "0.006",
        "--adamw-lr": "0.001",
        "--weight-decay": "0",
        "--muon-momentum": "0.95",
        "--seeds": "0",
    }
    flags.update(over)
    argv = []
    for flag, value in flags.items():
        argv.extend([flag, value])
    run, _seeds = parse(argv)
    return run


def test_a_missing_sequence_length_stops():
    with pytest.raises(SystemExit):
        parse(["--steps", "1", "--batch", "2"])


def test_one_stream_is_the_block_forward():
    run = make_run()
    model = build(0, run)
    model.eval()
    ids = torch.randint(0, run.vocab, (2, run.seq))
    valid = torch.ones(2, run.seq, dtype=torch.bool)
    with torch.no_grad():
        hidden = model.embedding(ids)
        for block in model.blocks:
            hidden = block(hidden, valid)
        manual = model.head(model.norm(hidden))
        full = model(ids, valid)
    assert torch.equal(manual, full)


def test_held_out_sequences_are_disjoint():
    run = make_run()
    train, held = split_data(7, run)
    train_set = {tuple(row.tolist()) for row in train}
    assert all(tuple(row.tolist()) not in train_set for row in held)


def test_mix_starts_equal_and_adds_only_those_parameters():
    run = make_run()
    model = build(1, run)
    before = sum(p.numel() for p in model.parameters())
    mixes = new_mixes(run)
    assert len(mixes) == run.layers
    for logit in mixes:
        weight = logit.softmax(-1)
        assert torch.allclose(weight, torch.full_like(weight, 1 / STREAMS))
    ids = torch.randint(0, run.vocab, (2, run.seq))
    valid = torch.ones(2, run.seq, dtype=torch.bool)
    with torch.no_grad():
        logits = two_stream_logits(model, ids, valid, mixes)
    assert logits.shape == (2, run.seq, run.vocab)
    assert sum(p.numel() for p in model.parameters()) == before
    assert sum(p.numel() for p in mixes) == run.layers * STREAMS * STREAMS


def test_mixed_streams_are_not_the_same_forward():
    run = make_run()
    torch.manual_seed(2)
    model = build(2, run)
    model.eval()
    ids = torch.randint(0, run.vocab, (2, run.seq))
    valid = torch.ones(2, run.seq, dtype=torch.bool)
    with torch.no_grad():
        one = model(ids, valid)
        two = two_stream_logits(model, ids, valid, new_mixes(run))
    assert one.shape == two.shape
    assert not torch.allclose(one, two)


def test_another_size_runs_one_step():
    run = make_run(**{
        "--steps": "1",
        "--batch": "2",
        "--seq": "4",
        "--width": "16",
        "--layers": "2",
        "--vocab": "16",
        "--pos": "4",
        "--train-n": "4",
        "--held-n": "2",
        "--seeds": "3",
    })
    row = one_seed(3, run)
    assert row["seed"] == 3
    assert row["one_stream"]["held_out_after"] > 0
    assert row["mixed_streams"]["held_out_after"] > 0
