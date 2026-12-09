"""Tests for heldout_lengths.py: the sequence lengths to count for are an input (TSAI's stage-value rule, 6 Dec), no default.

Runs on the committed heldout_v1 with a tiny whitespace word tokenizer built here (every word is one token), so the expected
counts are computed in the test from the same tokenizer. CPU only, needs `tokenizers`.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_heldout_lengths.py -q
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import heldout_lengths as hl  # noqa: E402

if not hl.HELDOUT.is_file():
    pytest.skip("heldout_v1 is not in this checkout", allow_module_level=True)


@pytest.fixture(scope="module")
def words(tmp_path_factory):
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(path))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), tok


def expected_counts(tok, lengths):
    docs = [json.loads(x) for x in hl.HELDOUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    n = [len(tok.encode(d["text"], add_special_tokens=False).ids) for d in docs]
    return {t: sum(k >= t for k in n) for t in lengths}


@pytest.mark.parametrize("lengths", [[2048, 4096, 8192, 16384], [1, 300], [999999]])
def test_counts_documents_at_or_above_each_given_length(words, capsys, lengths):
    path, sha, tok = words
    hl.main(["--tokenizer", str(path), "--tokenizer-sha256", sha, "--lengths", *map(str, lengths)])
    out = capsys.readouterr().out.splitlines()
    assert f"lengths    {' '.join(map(str, sorted(lengths)))}" in out
    got = {int(line.split()[1]): int(line.split()[2]) for line in out if line.startswith(">=")}
    assert got == expected_counts(tok, lengths)


@pytest.mark.parametrize("bad", [[], ["--lengths"], ["--lengths", "0"], ["--lengths", "-5"]])
def test_lengths_are_required_and_positive(words, bad):
    path, sha, _ = words
    with pytest.raises(SystemExit) as e:
        hl.main(["--tokenizer", str(path), "--tokenizer-sha256", sha, *bad])
    assert e.value.code == 2
