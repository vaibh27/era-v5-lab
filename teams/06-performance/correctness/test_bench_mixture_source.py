"""data.source=mixture (perfkit/mixture_source.py): bench reads the production MixtureLoader inside the timed step.

The source hands out the loader's own inputs and targets (padding target -100), counts scored targets and their bytes,
and refuses a batch whose shape is not the one bench was built for. CPU only, on the loader tests' small corpus.
"""
from __future__ import annotations

import pytest
import torch
import yaml

from dataio.mixture import loader as ml
from models.config import load_config
from perfkit import bench
from perfkit.mixture_source import IGNORE_INDEX, MixtureSource
from test_mixture_loader import Corpus, Fixed

ROWS, SEQ = 8, 64


def _config_file(tmp_path, cfg):
    path = tmp_path / "mixture.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path)


def test_batches_are_the_loaders_inputs_and_targets(tmp_path, corpus):
    cfg = corpus.config(rows=ROWS, seq_len=SEQ)
    src = MixtureSource(_config_file(tmp_path, cfg), ROWS, SEQ, "cpu", 131072)
    ref = ml.MixtureLoader(cfg)                                    # same config: the same batches
    for _ in range(4):
        x, y = src.next_batch()
        b = ref.next()
        assert x.shape == y.shape == (ROWS, SEQ) and x.dtype == y.dtype == torch.int64
        assert torch.equal(x, b[:, 0]) and torch.equal(y, b[:, 1])
    assert src.prefetch_enabled is False                           # the loader's own thread prefetches


def test_scored_tokens_and_bytes_are_the_real_counts(tmp_path, corpus):
    cfg = corpus.config(rows=ROWS, seq_len=SEQ)
    src = MixtureSource(_config_file(tmp_path, cfg), ROWS, SEQ, "cpu", 131072)
    ref = ml.MixtureLoader(cfg)
    assert src.scored_tokens_per_step() is None and src.scored_bytes_per_step() is None
    tokens = byts = 0
    for _ in range(5):
        src.next_batch()
        b = ref.next()
        keep = b[:, 1] != IGNORE_INDEX
        tokens += int(keep.sum())
        byts += int(b[:, 2][keep].sum())
    assert src.scored_tokens_per_step() == tokens / 5 and src.scored_bytes_per_step() == byts / 5
    assert 0 < src.scored_tokens_per_step() <= ROWS * SEQ


def test_padding_counts_as_positions_not_as_scored_tokens(tmp_path):
    c = Corpus(tmp_path / "short", rng=Fixed((3, 5, 7)))   # many short docs: padding, where a row has any, is not scored
    cfg = c.config(rows=ROWS, seq_len=SEQ)
    src = MixtureSource(_config_file(tmp_path, cfg), ROWS, SEQ, "cpu", 131072)
    pads = 0
    for _ in range(6):
        _, y = src.next_batch()
        pads += int((y == IGNORE_INDEX).sum())
    assert pads > 0                                         # the fixture has padding (38 of 3072 positions)
    assert src.scored_tokens_per_step() == (6 * ROWS * SEQ - pads) / 6


def test_a_shape_other_than_the_stage_is_refused(tmp_path, corpus):
    path = _config_file(tmp_path, corpus.config(rows=ROWS, seq_len=SEQ))
    with pytest.raises(ValueError, match="rows x"):
        MixtureSource(path, ROWS * 2, SEQ, "cpu", 131072)
    with pytest.raises(ValueError, match="rows x"):
        MixtureSource(path, ROWS, SEQ * 2, "cpu", 131072)


def test_a_stage_change_inside_the_run_stops_it(tmp_path, corpus):
    stages = [{"from_batch": 0, "seq_len": SEQ, "rows": ROWS}, {"from_batch": 2, "seq_len": SEQ, "rows": ROWS * 2}]
    src = MixtureSource(_config_file(tmp_path, corpus.config(stages=stages)), ROWS, SEQ, "cpu", 131072)
    src.next_batch()
    src.next_batch()
    with pytest.raises(ValueError, match="from batch 2"):
        src.next_batch()


def test_a_model_vocabulary_smaller_than_the_dictionary_is_refused(tmp_path, corpus):
    with pytest.raises(ValueError, match="vocab_size"):
        MixtureSource(_config_file(tmp_path, corpus.config(rows=ROWS, seq_len=SEQ)), ROWS, SEQ, "cpu", 1000)


def test_missing_config_and_ke1_are_refused(tmp_path):
    with pytest.raises(ValueError, match="mixture_config"):
        MixtureSource(None, ROWS, SEQ, "cpu", 131072)
    cfg = load_config(bench.ROOT / "configs" / "tiny_cpu.yaml",
                      ["data.source=mixture", f"data.mixture_config={tmp_path / 'none.yaml'}", "model.embedding=ke1",
                       "run.device=cpu"])
    with pytest.raises(ValueError, match="ke1"):
        bench.build(cfg, torch.device("cpu"))


def test_identity_names_what_the_batches_came_from(tmp_path, corpus):
    cfg = corpus.config(rows=ROWS, seq_len=SEQ)
    src = MixtureSource(_config_file(tmp_path, cfg), ROWS, SEQ, "cpu", 131072)
    ident = src.identity()
    assert ident["config_sha256"] == src.loader.config_sha256 and ident["manifest_sha256"] == src.loader.manifest
    assert ident["byte_table_sha256"] == src.loader.byte_table["sha256"]
