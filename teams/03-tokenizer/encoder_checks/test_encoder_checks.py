"""T03 closure item 1: CPU test. Run: python -m pytest -q teams/03-tokenizer/encoder_checks/test_encoder_checks.py"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOK = HERE.parent / "release" / "tokenizer.json"
_spec = importlib.util.spec_from_file_location("t03_encoder_checks", HERE / "encoder_checks.py")
ec = importlib.util.module_from_spec(_spec)
sys.modules["t03_encoder_checks"] = ec
_spec.loader.exec_module(ec)
pytest.importorskip("tokenizers")


@pytest.fixture(scope="module")
def result():
    return ec.run(TOK)


def test_tokenizer_is_pinned():
    assert ec.sha_file(TOK) == ec.pinned_sha()


@pytest.mark.parametrize("prefix", ["R ", "D ", "S1", "S2", "S3", "S4", "S5", "S6", "S7"])
def test_check(result, prefix):
    res, _, _ = result
    (k, (ok, detail)), = [(k, v) for k, v in res.items() if k.startswith(prefix)]
    assert ok, f"{k}: {detail}"


def test_committed_fixture_matches(result):
    _, fixture, _ = result
    committed = json.loads((HERE / "fixture_p1536.json").read_text(encoding="utf-8"))
    assert committed["cases"] == fixture["cases"]
