"""PT-001: the MixtureLoader is the pretraining loader: it emits every real token as a target and has no field for a loss mask. A config
that points it at persisted SFT records (sft-record-v1: input_ids, loss_mask, turns, provenance) must be refused with a message that names
the SFT route, never silently turned into all-target batches. CPU only, no download."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataio.mixture import loader as ml  # noqa: E402
from test_mixture_loader import Corpus  # noqa: E402

REFUSAL = "persisted-record collator"


@pytest.fixture
def c(tmp_path):
    return Corpus(tmp_path / "c")


def write_records(folder: Path, schema="sft-record-v1"):
    folder.mkdir(parents=True, exist_ok=True)
    rec = {"schema": schema, "id": "t/0", "input_ids": [1, 2, 3], "loss_mask": [0, 1, 1], "turns": [], "provenance": {"codec": {}}}
    (folder / "sft.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return folder


def test_a_shard_root_that_holds_sft_records_is_refused(c, tmp_path):
    cfg = c.config()
    cfg["shards"]["roots"] = [str(write_records(tmp_path / "records"))]
    with pytest.raises(ValueError, match=REFUSAL):
        ml.MixtureLoader(cfg)


def test_a_shard_format_of_sft_records_is_refused(c):
    cfg = c.config()
    cfg["shards"]["format"] = "sft-record-v1"
    with pytest.raises(ValueError, match=REFUSAL):
        ml.MixtureLoader(cfg)


def test_an_sft_records_key_is_refused(c, tmp_path):
    cfg = c.config()
    cfg["sft_records"] = str(write_records(tmp_path / "records"))
    with pytest.raises(ValueError, match=REFUSAL):
        ml.MixtureLoader(cfg)


def test_the_refusal_names_the_route(c):
    cfg = c.config()
    cfg["shards"]["format"] = "sft-record-v1"
    with pytest.raises(ValueError) as e:
        ml.MixtureLoader(cfg)
    assert "loss mask" in str(e.value) and "sft/native_codec.py" in str(e.value)


def test_a_normal_shard_config_and_an_unrelated_jsonl_are_unaffected(c, tmp_path):
    other = tmp_path / "c" / "notes"
    write_records(other, schema="something-else")             # a jsonl with another schema is not an SFT record file
    cfg = c.config()
    ml.MixtureLoader(cfg).global_batch(0)                      # unchanged behaviour
