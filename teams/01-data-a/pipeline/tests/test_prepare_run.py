"""pipeline/prepare_run.py: the run config it writes carries the shard stage's tokenizer values (R1), pinned to the frozen p1536
and checked against the tokenizer file. The corpus-v1 job's own prepare_run.py is a closed job and is not used here. No real
data: a made-up raw folder and a made-up tokenizer; the one real file read is the frozen p1536 in teams/03-tokenizer/release."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

PIPELINE = Path(__file__).resolve().parents[1]
DATA_A = PIPELINE.parent
JOB = DATA_A / "jobs" / "2026-11-19-first-training"
P1536 = DATA_A.parent / "03-tokenizer" / "release" / "tokenizer.json"
sys.path.insert(0, str(DATA_A / "shards"))
import verify_shards  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_run = load("pipeline_prepare_run", PIPELINE / "prepare_run.py")
builder = load("first_training_inputs", JOB / "build_inventory.py")
EOS = prepare_run.EOS_TOKEN


def tiny_tokenizer(path, vocab=1000, eos_id=999, eos=EOS):
    """A made-up tokenizer of `vocab` ids with `eos` at `eos_id`; returns its sha256."""
    tokens = {f"t{i}": i for i in range(vocab) if i != eos_id}
    tokens[eos] = eos_id
    Tokenizer(WordLevel(tokens, unk_token="t0")).save(str(path))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_pinned_values_are_the_frozen_p1536s():
    """The constants are the real tokenizer's: its sha256, its vocabulary, and <|endoftext|> at the EOS id."""
    assert hashlib.sha256(P1536.read_bytes()).hexdigest() == prepare_run.TOKENIZER_SHA256
    prepare_run.check_tokenizer(P1536)
    tok = Tokenizer.from_file(str(P1536))
    assert (prepare_run.VOCAB_SIZE, prepare_run.EOS_ID, EOS) == (131072, 130822, "<|endoftext|>")
    assert EOS == verify_shards.EOS_NAME      # the name the shard writer requires at the EOS id
    assert tok.get_vocab_size(with_added_tokens=True) == prepare_run.VOCAB_SIZE
    assert tok.id_to_token(prepare_run.EOS_ID) == EOS
    verify_shards.make_spec(prepare_run.VOCAB_SIZE, prepare_run.EOS_ID, prepare_run.TOKENIZER_SHA256, prepare_run.SPECIAL_START)


@pytest.mark.parametrize("change, message", [
    (dict(vocab=999, eos_id=998), "vocabulary is 999"),
    (dict(eos="<|other|>"), "is '<|other|>', not '<|endoftext|>'"),
])
def test_check_tokenizer_refuses_a_file_that_differs_from_the_pinned_values(tmp_path, monkeypatch, change, message):
    monkeypatch.setattr(prepare_run, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(prepare_run, "EOS_ID", 999)
    monkeypatch.setattr(prepare_run, "SPECIAL_START", 900)
    tiny_tokenizer(tmp_path / "ok.json")
    prepare_run.check_tokenizer(tmp_path / "ok.json")
    tiny_tokenizer(tmp_path / "bad.json", **change)
    with pytest.raises(ValueError, match=message):
        prepare_run.check_tokenizer(tmp_path / "bad.json")


@pytest.fixture
def made_up_job(tmp_path, monkeypatch):
    """A bundle of the job's 38 packs (two made-up train rows and one held-out row each), a tiny tokenizer and the offline model
    stand-in, with prepare_run's pins pointed at them. Returns (out, raw, tokenizer, model)."""
    scope = json.loads((JOB / "approved_inputs.json").read_bytes())
    raw = tmp_path / "raw"
    for pack in scope["packs"]:
        for split in ("train", "heldout"):
            folder = raw / split / pack["pack_id"]
            folder.mkdir(parents=True)
            n = 2 if split == "train" else 1
            pq.write_table(pa.table({"doc_id": [f"{split}-{i}" for i in range(n)], "text": ["synthetic input"] * n,
                                     "pack_id": [pack["pack_id"]] * n, "lang_label": [pack["lang_label"]] * n}),
                           folder / "part-00000.parquet")
    out = tmp_path / "out" / "inputs"
    builder.build(raw, out, JOB / "approved_inputs.json")
    monkeypatch.setattr(prepare_run, "REPO", tmp_path)
    tokenizer = tmp_path / "tokenizer.json"
    monkeypatch.setattr(prepare_run, "TOKENIZER_SHA256", tiny_tokenizer(tokenizer))
    monkeypatch.setattr(prepare_run, "VOCAB_SIZE", 1000)
    monkeypatch.setattr(prepare_run, "EOS_ID", 999)
    monkeypatch.setattr(prepare_run, "SPECIAL_START", 900)
    model, pins = tmp_path / "model", {}
    for name in prepare_run.MODEL_FILES:
        file = model / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
        pins[name] = (file.stat().st_size, prepare_run.sha256(file))
    monkeypatch.setattr(prepare_run, "MODEL_FILES", pins)
    return out, raw, tokenizer, model


def test_run_config_carries_the_tokenizer_values(made_up_job):
    out, raw, tokenizer, model = made_up_job
    cfg = json.loads(prepare_run.prepare(out, raw, tokenizer, None, "first-training-v1", model).read_text())
    shards = cfg["stages"]["shards"]
    assert (shards["vocab_size"], shards["eos_id"], shards["special_start"]) == (1000, 999, 900)
    assert shards["tokenizer_sha256"] == hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    verify_shards.make_spec(shards["vocab_size"], shards["eos_id"], shards["tokenizer_sha256"], shards["special_start"])
    assert shards["dataset_version"] == "corpus-v1" and shards["split"] == "all"
    for name in ("run_clean.json", "run_production.json"):          # the gate configs derive from run.json and carry them too
        assert json.loads((out / name).read_text())["stages"]["shards"]["eos_id"] == 999


def test_prepare_writes_nothing_for_a_tokenizer_with_another_vocabulary(made_up_job, monkeypatch):
    out, raw, tokenizer, model = made_up_job
    monkeypatch.setattr(prepare_run, "TOKENIZER_SHA256", tiny_tokenizer(tokenizer, vocab=1001))
    with pytest.raises(ValueError, match="vocabulary is 1001"):
        prepare_run.prepare(out, raw, tokenizer, None, "first-training-v1", model)
    assert not (out / "run.json").exists()

