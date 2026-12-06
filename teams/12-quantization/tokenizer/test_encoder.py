"""Tests for encoder.py and encoder_check.py on the frozen p1536 tokenizer.json (CPU, no model, no download).

Run from the repo root:  python -m pytest teams/12-quantization/tokenizer/test_encoder.py -v
"""
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder import DEFAULT_TOKENIZER, P1536_SHA256, Encoder  # noqa: E402
import encoder_check as ec  # noqa: E402

# llama.cpp b11669, src/llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI (MIT): the pattern the check reads
LLAMA_LINE = r'''"[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",'''

TEXTS = ["भारत एक देश है", "The quick brown fox.", "def f(x):\n    return x  # ok", "ΑΘΗΝΑ και ΜΟΣΚΒΑ", "AÇÃO e INFORMACIÓN",
         "মাতৃভাষা", "ਪੰਜਾਬ ਸ਼ਹਿਰ", "കേരളം അവൻ", "  spaces\tand\nnewlines  ", "12345 + 678"]


@pytest.fixture(scope="module")
def enc():
    return Encoder()


def test_refuses_a_tokenizer_without_the_frozen_sha256(tmp_path):
    bad = tmp_path / "tokenizer.json"
    bad.write_bytes(DEFAULT_TOKENIZER.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256"):
        Encoder(bad)
    assert Encoder(bad, sha256=None).sha256 != P1536_SHA256


def test_ids_are_the_training_shards_ids(enc):
    from tokenizers import Tokenizer
    train = Tokenizer.from_file(str(DEFAULT_TOKENIZER))     # shard_writer.py: encode_batch_fast, add_special_tokens=False
    want = [e.ids for e in train.encode_batch_fast(TEXTS, add_special_tokens=False)]
    assert enc.encode_batch(TEXTS) == want == [enc.encode(t) for t in TEXTS]
    assert enc.document(TEXTS[0]) == want[0] + [enc.eos_id] and enc.eos_id == 130822


def test_the_files_normalizer_is_applied(enc):
    """Old-style Malayalam chillu, decomposed Bengali and Gurmukhi nukta letters and NFD text give the ids of the
    composed spelling: the normalizer comes from tokenizer.json, nothing is retyped."""
    old_chillu = "അവന്‍"              # ന + virama + ZWJ
    assert enc.encode(old_chillu) == enc.encode("അവൻ")   # atomic chillu ൻ
    assert enc.encode("ড়") == enc.encode("ড়")
    assert enc.encode("ਸ਼") == enc.encode("ਸ਼")
    for t in TEXTS:
        assert enc.encode(unicodedata.normalize("NFD", t)) == enc.encode(t)
    steps = json.loads(DEFAULT_TOKENIZER.read_text(encoding="utf-8"))["normalizer"]["normalizers"]
    assert steps[0]["type"] == "NFC" and len(steps) == 16 and all(s["type"] == "Replace" for s in steps[1:])


def test_decode_gives_the_normalized_text(enc):
    for t in TEXTS + ["അവന്‍"]:
        assert enc.decode(enc.encode(t)) == enc.normalize(t)


def test_special_token_strings_in_user_text_stay_plain_text(enc):
    t = "hi <|endoftext|> there"
    assert enc.eos_id in enc.encode(t)                       # as training: the string becomes the special id
    lit = enc.encode(t, parse_special=False)
    assert enc.eos_id not in lit and enc.decode(lit) == t
    assert enc.encode(TEXTS[0], parse_special=False) == enc.encode(TEXTS[0])
    body = enc.completion_body(t, n_predict=8)
    assert body == {"prompt": lit, "n_predict": 8}


def test_classify_names_the_cause():
    assert ec.classify([1, 2], [1, 2], [9], True, [9]) is None                  # llama.cpp agrees
    assert ec.classify([5], [1, 2], [5], True, [5]) == "normalizer"             # same cut, normalizer changes the line
    assert ec.classify([5, 6], [7], [5, 6], False, [7]) == "case_rule"          # cut differs, no normalizer change
    assert ec.classify([5, 6], [8], [5, 6], True, [7]) == "both"
    assert ec.classify([4], [7], [5, 6], True, [7]) == "unexplained"            # the simulation does not give llama.cpp's ids


def test_the_simulation_cuts_accented_capitals_like_llama_cpp(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "llama-vocab.cpp").write_text("            case LLAMA_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI:\n"
                                         "                regex_exprs = {\n                    " + LLAMA_LINE + "\n                };\n",
                                         encoding="utf-8")
    pat = ec.llama_split_pattern(tmp_path, "granite-embed-multi-97m")
    plain, sim = ec.variants(json.loads(DEFAULT_TOKENIZER.read_text(encoding="utf-8")), pat)
    assert plain.encode("ÇÃO", add_special_tokens=False).ids == [38969]          # one of Team 3's 6 ids
    assert sim.encode("ÇÃO", add_special_tokens=False).ids != [38969]             # llama.cpp's pattern cuts ÇÃ | O
    for t in ["भारत एक देश है", "the fox", "def f(x):"]:                         # no case: the same cut
        assert plain.encode(t, add_special_tokens=False).ids == sim.encode(t, add_special_tokens=False).ids
    assert plain.normalizer is None and sim.normalizer is None
