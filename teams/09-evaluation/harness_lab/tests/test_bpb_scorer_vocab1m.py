"""verify_bpb_scorer.py at the production vocabulary size (Lab 6: 1,131,084 ids), against val_bpb.py.

    python -m pytest -q teams/09-evaluation/harness_lab/tests/test_bpb_scorer_vocab1m.py

KE2's top-1M dictionary and encoder are not public yet. The vocabulary, byte table, unigram counts and stand-in encoder
are the synthetic ones of val_bpb's own 1M test (../../val_bpb/tests/test_val_bpb_vocab1m.py, #1453 and #1503): p1536's
131,072 ids, a dictionary above them, then TSAI's 12 forced rows. The model is Team 5's real LanguageModel on a tiny
config with a KAS head of that size, saved once as a checkpoint that both scorers load. Only Team 5's YAML loader is
replaced, because the tiny config is not an arm file. Text is made up.

CPU only, about 2.2 GiB. VAL_BPB_TEST_VOCAB and VAL_BPB_TEST_EXTRA shrink the vocabulary as in val_bpb's test.
"""
import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
VAL_BPB_TESTS = HARNESS.parent / "val_bpb" / "tests"
for folder in (HARNESS, VAL_BPB_TESTS.parent, VAL_BPB_TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import val_bpb  # noqa: E402
import verify_bpb_scorer  # noqa: E402
from test_val_bpb import REPO, TINY, write_shards  # noqa: E402
from test_val_bpb_vocab1m import BASE, FORCED, TEXTS_1M, VOCAB, build  # noqa: E402

BLOCK = TINY["block_size"]
ALL_TEXTS = [text for texts in TEXTS_1M.values() for text in texts]


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """The synthetic production vocabulary, shards of the test texts, the same texts as a jsonl, and one checkpoint."""
    b = build(tmp_path_factory.mktemp("vocab"))
    b.shards = b.root / "shards"
    write_shards(b.shards, b.encoder, texts_by_pack=TEXTS_1M)
    b.heldout = b.root / "heldout.jsonl"
    b.heldout.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in ALL_TEXTS), encoding="utf-8")
    b.model_config = val_bpb.load_model_config(b.config)
    t5 = val_bpb.Team5(REPO)
    art = t5.Artifacts(b.tokenizer, b.table, expected_tokenizer_sha=b.tokenizer_sha, expected_vocab=VOCAB)
    torch.manual_seed(0)
    model = t5.LanguageModel(b.model_config, art.bytes, art.lengths)
    b.checkpoint = b.root / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "step": 0}, b.checkpoint)
    return b


def independent(big, monkeypatch, **kwargs):
    import week2.config

    monkeypatch.setattr(week2.config, "load_runtime", lambda path: {"model": big.model_config})
    monkeypatch.setattr(sys, "path", list(sys.path))  # the scorer inserts into sys.path; undo that after the test
    return verify_bpb_scorer.independent_bpb(big.checkpoint, big.heldout, None, block_size=BLOCK, config_path="tiny",
                                             tokenizer_path=big.tokenizer, table_path=big.table, **kwargs)


def test_production_ids_give_the_same_bits_as_val_bpb_under_the_lab_rule(tmp_path, big, monkeypatch):
    """Same checkpoint, same production-encoded ids: the two scorers agree on tokens, bytes and bits."""
    ids = [big.encoder.encode(t) for t in ALL_TEXTS]
    assert sum(BASE <= i < min(FORCED.values(), default=VOCAB) for doc in ids for i in doc) > 0  # dictionary ids
    assert not FORCED or sum(i in FORCED.values() for doc in ids for i in doc) > 0             # forced rows

    mine = independent(big, monkeypatch, encode=big.encoder.encode)

    out = tmp_path / "val_bpb"
    val_bpb.main(["--shards", str(big.shards), "--allow-flat-shards", "--rule", "lab", "--max-batch-tokens", "64", "--repo", str(REPO),
                  "--model-config", str(big.config), "--tokenizer", str(big.tokenizer), "--tokenizer-sha256",
                  big.tokenizer_sha, "--byte-table", str(big.table), "--checkpoint", str(big.checkpoint), "--out", str(out)])
    theirs = json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))["result"]["all"]

    assert mine["scored_tokens"] == theirs["scored_tokens"] == sum(len(doc) for doc in ids)
    assert mine["raw_utf8_bytes"] == theirs["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in ALL_TEXTS)
    assert mine["ids_above_p1536"] == theirs["ids_above_p1536"] == sum(i >= BASE for doc in ids for i in doc)
    assert mine["vocab_size"] == VOCAB
    assert mine["nll_nats"] / math.log(2) == pytest.approx(theirs["bits"], rel=1e-6)
    assert mine["bpb"] == pytest.approx(theirs["bits"] / theirs["utf8_bytes"], rel=1e-6)
    print(f"vocab1m: independent {mine['bpb']:.9f} bpb, val_bpb {theirs['bits'] / theirs['utf8_bytes']:.9f} bpb, "
          f"relative difference {abs(mine['nll_nats'] / math.log(2) - theirs['bits']) / theirs['bits']:.1e}, "
          f"{mine['scored_tokens']} tokens, {mine['ids_above_p1536']} above p1536")


@pytest.mark.parametrize("texts", ["plain", "with placeholders"])
def test_text_from_the_tokenizer_json_is_not_scored_at_a_larger_vocabulary(big, monkeypatch, texts):
    """The tokenizer.json reaches no dictionary unit, so its ids are a segmentation the production model never saw.
    The forced rows are added tokens and do not count: any tokenizer.json matches them."""
    if texts == "plain":
        heldout = big.root / "plain.jsonl"
        heldout.write_text(json.dumps({"text": "A made-up line about rivers and roads."}) + "\n", encoding="utf-8")
        monkeypatch.setattr(big, "heldout", heldout)
    with pytest.raises(SystemExit, match="production encoder"):
        independent(big, monkeypatch)


def test_an_id_outside_the_vocabulary_is_named(big, monkeypatch):
    with pytest.raises(SystemExit, match=f"id {VOCAB}"):
        independent(big, monkeypatch, encode=lambda text: [BASE, VOCAB])
