"""verify_bpb_scorer.py encodes with add_special_tokens=False (T09, TSAI's review note on #1483).

    pytest teams/09-evaluation/harness_lab/tests/test_bpb_scorer_no_added_specials.py -q

The flag only controls the tokenizer's post-processor (a BOS/EOS template). p1536 has no BOS/EOS template (its
post-processor is ByteLevel, which adds no tokens), so the ids are the same as with the default call today; the flag
makes that explicit and keeps the scorer right if a template is ever added.
Text that contains a special tag (``<think>``, ``<|endoftext|>``) still becomes its one special id, as TSAI ruled on
5 Dec; this file does not change that.

CPU only. The scorer's own ``independent_bpb`` runs end to end with a stand-in for Team 5's model and loader (no
checkpoint, no GPU), so the ids the scorer builds are the ones the test looks at. Text is made up.
"""
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
torch = pytest.importorskip("torch")
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors  # noqa: E402

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
P1536 = HARNESS.parents[1] / "03-tokenizer" / "release" / "tokenizer.json"
sys.path.insert(0, str(HARNESS))

import verify_bpb_scorer  # noqa: E402

TAGS = ("<|endoftext|>", "<think>", "<tool_call>")


def toy_with_bos():
    """Words a and b, the tags as special tokens, and a post-processor that puts <s> in front of every encode."""
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken(t, special=True) for t in TAGS + ("<s>",)])
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))])
    return tok


def run_scorer(tmp_path, monkeypatch, tokenizer_file, texts, vocab_size, start_id):
    """Run verify_bpb_scorer.independent_bpb on `texts`; return (result, the model inputs it built, one list per document).

    The model is a stand-in that returns zero logits and records its input; Team 5's loader and config are stand-ins too.
    `start_id` is the id the scorer puts in front of the first block (Artifacts.bos_id in the real run).
    """
    seen = []

    class StandInModel(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()

        def forward(self, x, valid):
            seen.append(x[0].tolist())
            return torch.zeros(x.shape[0], x.shape[1], vocab_size)

    week2 = types.ModuleType("week2")
    week2.__path__ = []
    parts = {
        "week2.model": {"LanguageModel": StandInModel},
        "week2.artifacts": {"Artifacts": lambda *a, **k: types.SimpleNamespace(
            bos_id=start_id, bytes=None, lengths=None)},
        "week2.config": {"load_runtime": lambda path: {"model": {"vocab_size": vocab_size, "block_size": 64}}},
        "week2.scoring": {"source_slices": lambda *a, **k: [], "group_metrics": lambda slice_bpb: {}},
    }
    monkeypatch.setitem(sys.modules, "week2", week2)
    for name, attrs in parts.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys, "path", list(sys.path))     # the scorer inserts into sys.path; undo that after the test
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"model": {}, "step": 1})

    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    ckpt = tmp_path / "checkpoint.pt"
    ckpt.write_bytes(b"stand-in")                          # only hashed; torch.load is replaced above
    result = verify_bpb_scorer.independent_bpb(
        ckpt, heldout, None, block_size=64, config_path="stand-in", tokenizer_path=tokenizer_file, table_path="stand-in")
    return result, seen


def test_scorer_adds_no_bos_even_if_the_tokenizer_has_a_bos_template(tmp_path, monkeypatch):
    tok = toy_with_bos()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    start = tok.get_vocab_size(with_added_tokens=True)       # one id past the vocabulary: no token uses it
    text = "a <think> b <|endoftext|> a"                     # made-up text
    bos = tok.token_to_id("<s>")
    assert tok.encode(text).ids[0] == bos                    # the default call WOULD put <s> in front: the test can fail
    want = tok.encode(text, add_special_tokens=False).ids
    assert bos not in want and want == [1, tok.token_to_id("<think>"), 2, tok.token_to_id("<|endoftext|>"), 1]

    result, seen = run_scorer(tmp_path, monkeypatch, path, [text], vocab_size=start + 1, start_id=start)

    assert seen == [[start] + want[:-1]]                     # the model input is the start id, then the ids without <s>
    assert result["scored_tokens"] == len(want)              # one scored token per id, none for an added <s>


def _have_p1536():
    if not P1536.is_file():
        return False
    with open(P1536, "rb") as f:
        return not f.read(20).startswith(b"version https://git-")   # not a git-lfs pointer


@pytest.mark.skipif(not _have_p1536(), reason="needs the frozen p1536 tokenizer.json (teams/03-tokenizer/release)")
def test_real_p1536_ids_are_the_same_as_the_default_call(tmp_path, monkeypatch):
    tok = Tokenizer.from_file(str(P1536))
    tok.no_padding()
    tok.no_truncation()
    texts = [
        "namaste duniya, a made-up line",
        "step one <think> step two </think> done",            # special-tag text: still one special id
        "first <|endoftext|> second",                         # EOS text: still one special id
        "",                                                   # empty: the scorer skips it
    ]
    think, eos = tok.token_to_id("<think>"), tok.token_to_id("<|endoftext|>")
    assert (think, eos) == (128512, 130822)
    vocab = tok.get_vocab_size(with_added_tokens=True)
    default_ids = [tok.encode(t).ids for t in texts if t]    # what the scorer built before this change
    assert default_ids[1].count(think) == 1 and default_ids[2].count(eos) == 1

    # vocab_size is p1536's own: a larger one is the production vocabulary, where tokenizer.json ids are not scored
    # (test_bpb_scorer_vocab1m.py). The start id is only a model input, so the stand-in needs no row for it.
    result, seen = run_scorer(tmp_path, monkeypatch, P1536, texts, vocab_size=vocab, start_id=vocab)

    assert [x[1:] for x in seen] == [ids[:-1] for ids in default_ids]     # same ids as the default call
    assert result["scored_tokens"] == sum(len(ids) for ids in default_ids)
    for t in texts:
        assert tok.encode(t, add_special_tokens=False).ids == tok.encode(t).ids
