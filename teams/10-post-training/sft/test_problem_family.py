"""PT-009 (c): problem_family is persisted on every SFT record, and held-out families are excluded in conversion with a counted reason."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_family", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # PT-009: pinned explicitly
pspec = importlib.util.spec_from_file_location("post_adapters_family", HERE.parent / "adapters" / "post_adapters.py")
pa = importlib.util.module_from_spec(pspec)
pspec.loader.exec_module(pa)



def row(question, answer="def add(a, b):\n    return a + b\n"):
    return {"commit": "c", "instruction": question, "response": answer}


A, B = "Write add(a, b).", "Write a function that reverses a string."
REASON = "held-out problem family"


def test_every_record_carries_problem_family_and_it_reads_back():
    lines, manifest = convert.convert("sft-code-commitpackft", [row(A), row(B)], None, None)
    recs = [json.loads(l) for l in lines]                       # the persisted line, read back
    assert [r["problem_family"] for r in recs] == [pa.problem_family(A), pa.problem_family(B)]
    assert all(r["problem_family"].startswith("pf:") and len(r["problem_family"]) == 3 + 20 for r in recs)


def test_a_heldout_family_row_is_skipped_with_a_counted_reason():
    held = {pa.problem_family(A)}
    lines, manifest = convert.convert("sft-code-commitpackft", [row(A), row(B), row(A, "x = 1\n")], None, None, heldout_families=held)
    recs = [json.loads(l) for l in lines]
    assert len(recs) == 1 and recs[0]["problem_family"] == pa.problem_family(B) and recs[0]["id"].endswith("/1")
    assert manifest["skipped"] == {REASON: 2} and manifest["rows"] == 1 and manifest["rows_in"] == 3


def test_the_family_is_the_normalised_question_so_spacing_and_case_cannot_hide_a_row():
    held = {pa.problem_family(A)}
    for q in ("  WRITE   add(a,  b). ", "write add(a, b)."):
        lines, manifest = convert.convert("sft-code-commitpackft", [row(q)], None, None, heldout_families=held)
        assert lines == [] and manifest["skipped"] == {REASON: 1}


def test_no_heldout_list_excludes_nothing_but_still_persists_the_family():
    lines, manifest = convert.convert("sft-code-commitpackft", [row(A)], None, None)
    assert len(lines) == 1 and manifest["skipped"] == {}


@pytest.mark.parametrize("bad", ["pf:abc", "sha256:abc", "sha256:" + "A" * 64, "", 5, "pf:" + "A" * 20])
def test_a_malformed_heldout_family_is_refused(bad):
    with pytest.raises(ValueError, match="held-out famil"):
        convert.convert("sft-code-commitpackft", [row(A)], None, None, heldout_families={bad})


def test_skip_keeps_token_encodings_aligned(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token=None))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=400, special_tokens=list(convert.T.values()),
                                             initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["def add(a, b): return a + b", "Write add.", "reverse a string"], trainer)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    lines, manifest = convert.convert("sft-code-commitpackft", [row(A), row(B)], None, str(path), no_length_gate=True,
                                      heldout_families={pa.problem_family(A)})
    rec = json.loads(lines[0])
    assert len(lines) == 1 and tok.decode(rec["input_ids"], skip_special_tokens=False) == rec["text"]   # B's ids, not A's


def test_cli_reads_a_heldout_family_file():
    src = (HERE / "convert.py").read_text(encoding="utf-8")
    assert '"--heldout-families"' in src
