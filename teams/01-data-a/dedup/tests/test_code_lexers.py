"""CODE_LEXERS (overlap_rules.py): every code pack of the shards pack table has a Pygments lexer, so the clean job can write
its parts' MinHash signatures ("minhash": true in pipeline/clean.json). The lexer only shapes the signature.

Run: python3 -B -m pytest teams/01-data-a/dedup/tests/test_code_lexers.py
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pygments")
DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
from overlap_rules import CODE_LEXERS, domain, lexer  # noqa: E402

PACK_TABLE = DEDUP.parent / "shards" / "pack_table.json"
WEEK2 = {"code-cpp": "cpp", "code-go": "go", "code-java": "java", "code-js-ts": "typescript", "code-python": "python",
         "code-rust": "rust"}
# TSAI, #1577 (7 Dec 2026): Pygments' python lexer for the mixed-language code packs (overlap measurement only).
MIXED = ("code-ling-coder-sqa", "code-nemotron-cc-code", "code-nemotron-code-v2", "code-opc-annealing", "code-stack-v3",
         "code-swallow-code-v2")


def code_packs():
    return sorted(p for p in json.loads(PACK_TABLE.read_text(encoding="utf-8"))["packs"] if p.startswith("code-"))


def test_every_code_pack_of_the_pack_table_has_a_lexer_that_pygments_knows():
    packs = code_packs()
    assert packs and set(packs) <= set(CODE_LEXERS), sorted(set(packs) - set(CODE_LEXERS))
    for pack in CODE_LEXERS:
        assert domain(pack) == "code" and lexer(pack).aliases, pack


def test_the_six_week2_code_packs_keep_their_lexers():
    assert {p: CODE_LEXERS[p] for p in WEEK2} == WEEK2


def test_the_mixed_language_code_packs_are_lexed_as_python():
    assert {p: CODE_LEXERS.get(p) for p in MIXED} == dict.fromkeys(MIXED, "python")


def test_a_code_pack_without_a_lexer_is_refused():
    with pytest.raises(ValueError, match="no code lexer configured for code-none"):
        domain("code-none")
