"""Special tags in text that the Team 9 scorers encode (T09 R2, from Team 3's #1470 note).

    pytest teams/09-evaluation/harness_lab/tests/test_special_tags.py -q

A text that contains the literal ``<|endoftext|>``, ``<think>`` or ``<tool_call>`` encodes to the special id, also
with ``add_special_tokens=False`` (that flag only controls the post-processor, not the added tokens in the text). TSAI
ruled on 5 Dec (G1, 17:19) that this splitting stays on, as in the shard writer, and that the verifier rejects documents
with special text. So there is no switch. These tests show that every scorer path keeps the splitting, with made-up
text and a toy tokenizer (no checkpoint, no cache, no real tokenizer file).

Two kinds of test:
* an inventory of every tokenizer encode call in Team 9's code (and Team 5's ``Artifacts.encode``), so a new call
  cannot appear without a line in ``special_tags_audit.md`` and here;
* the callable sites run on the toy tokenizer, and the inline ones (inside a ``main``) run with the same call.
"""
import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tokenizers")
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors  # noqa: E402

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
TEAMS = HARNESS.parents[1]
sys.path.insert(0, str(HARNESS))

TAGS = ("<|endoftext|>", "<think>", "<tool_call>")
TEXT = "a <|endoftext|> b <think> a <tool_call> b"   # made-up text; nothing from any benchmark or corpus


def toy(with_start=False):
    """Words a and b, the three tags as special tokens. With ``with_start`` a post-processor adds <s> in front, as a
    tokenizer with a BOS template does when ``add_special_tokens`` is True."""
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken(tag, special=True) for tag in TAGS] + [AddedToken("<s>", special=True)])
    if with_start:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))])
    return tok


def expected_ids(tok):
    t = {tag: tok.token_to_id(tag) for tag in TAGS}
    return [1, t["<|endoftext|>"], 2, t["<think>"], 1, t["<tool_call>"], 2]


def test_the_tags_become_special_ids_with_and_without_the_flag():
    tok = toy()
    want = expected_ids(tok)
    assert tok.encode(TEXT, add_special_tokens=False).ids == want
    assert tok.encode(TEXT).ids == want            # no post-processor: the default call gives the same ids
    assert 0 not in want                           # none of the three fell back to [UNK]
    assert {tok.token_to_id(tag) for tag in TAGS} <= set(want)


def test_all_three_call_forms_in_the_code_split_the_same_way():
    tok = toy()
    want = expected_ids(tok)
    assert tok.encode(TEXT, add_special_tokens=False).ids == want                     # heldout_lengths, tokenizer_units
    assert [e.ids for e in tok.encode_batch([TEXT], add_special_tokens=False)] == [want]   # lm_eval_lab, minibench_gguf
    assert [e.ids for e in tok.encode_batch_fast([TEXT], add_special_tokens=False)] == [want]   # eval_data_plan


def test_tokenizer_units_ntokens_counts_the_tags_as_one_token_each():
    import tokenizer_units as tu

    tok = toy()
    assert tu.ntokens(tok, TEXT) == 7                       # a, tag, b, tag, a, tag, b
    assert tu.ntokens(tok, "<think>") == 1                  # the tag alone is one token, not seven characters
    assert tu.ntokens(toy(with_start=True), TEXT) == 7      # add_special_tokens=False: no start token added


def test_default_encode_call_would_add_a_start_token_only_with_a_post_processor():
    # verify_bpb_scorer.py used to call tok.encode(text) with the default (it passes False since the #1483 review).
    # The tags split the same; a tokenizer with a BOS template would also get a start token with the default call.
    # p1536 has no BOS/EOS template (its post-processor is ByteLevel, which adds no tokens; checked below when the
    # file is given).
    tok = toy(with_start=True)
    want = expected_ids(tok)
    assert tok.encode(TEXT).ids == [tok.token_to_id("<s>")] + want
    assert tok.encode(TEXT, add_special_tokens=False).ids == want


@pytest.mark.skipif(not os.environ.get("MINIBENCH_TOKENIZER"), reason="needs the frozen p1536 tokenizer.json")
def test_real_p1536_splits_the_tags_and_adds_no_start_or_end_token():
    tok = Tokenizer.from_file(os.environ["MINIBENCH_TOKENIZER"])
    ids = {tag: tok.token_to_id(tag) for tag in TAGS}
    assert all(i is not None for i in ids.values())
    for flag in (False, True):
        got = tok.encode(TEXT, add_special_tokens=flag).ids
        assert [got.count(i) for i in ids.values()] == [1, 1, 1]
    assert tok.encode(TEXT).ids == tok.encode(TEXT, add_special_tokens=False).ids   # the default adds nothing


# --- the scorer classes (need lm_eval and torch, as the scorers do) -------------------------------------------------

def test_minibench_gguf_token_ids_keep_the_tags_split():
    pytest.importorskip("lm_eval")
    pytest.importorskip("torch")
    from minibench_gguf import FixedTokensLM

    tok = toy()
    me = SimpleNamespace(art=SimpleNamespace(tokenizer=tok))
    assert FixedTokensLM.token_ids(me, [TEXT, "<think>"]) == [expected_ids(tok), [tok.token_to_id("<think>")]]


def test_lab_lm_encode_many_keeps_the_tags_split():
    pytest.importorskip("lm_eval")
    pytest.importorskip("torch")
    from lm_eval_lab import LabLM

    tok = toy()
    size = tok.get_vocab_size(with_added_tokens=True)
    table = np.zeros((size, 16), dtype=np.uint8)
    lengths = np.ones(size, dtype=np.int16)
    me = SimpleNamespace(art=SimpleNamespace(tokenizer=tok, bytes=table, lengths=lengths), _ids={"": np.zeros(0)},
                         encode_fallbacks=0)
    LabLM._encode_many(me, [TEXT])
    assert me._ids[TEXT].tolist() == expected_ids(tok)   # the toy table does not rebuild the bytes: only the ids matter


# --- inventory of every encode call ---------------------------------------------------------------------------------

BYTE_CODECS = {"utf-8", "utf8", "ascii", "UTF-8", "latin-1"}

# file -> the add_special_tokens argument of each tokenizer encode call in it (None: the call does not pass it)
EXPECTED = {
    "09-evaluation/data_plan/eval_data_plan.py": ["False"],
    "09-evaluation/harness_lab/heldout_lengths.py": ["False"],
    "09-evaluation/harness_lab/lm_eval_lab.py": ["False"],
    "09-evaluation/harness_lab/minibench_gguf.py": ["False"],
    "09-evaluation/harness_lab/minibench_lab.py": [None, None],   # art.encode: Team 5's Artifacts.encode, which passes False
    "09-evaluation/harness_lab/tokenizer_units.py": ["False", "False"],
    "09-evaluation/harness_lab/verify_bpb_scorer.py": ["False"],
    "09-evaluation/harness_code_indic/run_codegen.py": ["False", "False"],
    "09-evaluation/harness_code_indic/codegen_2023_protocol.py": [None, "False"],   # HF tokenizer of the CodeGen run
    "05-architecture/harness/week2/artifacts.py": ["False"],      # Artifacts.encode, used by minibench_lab and val_bpb
}


# harness_code_indic/compare.py nests the same quote inside an f-string (PEP 701), so it needs Python 3.12. It is the
# only file that may be skipped, and only on Python older than 3.12. Any other file that does not parse is a failure.
NEEDS_PY312 = {"09-evaluation/harness_code_indic/compare.py"}
PY312 = (3, 12)


def parse_source(source, name, python=None):
    """On Python older than 3.12 a SyntaxError in a file listed in NEEDS_PY312 gives None (the caller skips and names
    it); any other SyntaxError, and any SyntaxError on 3.12 or newer, is raised. `name` is the path relative to TEAMS
    (as_posix); `python` is the running version, and the tests pass another one."""
    try:
        return ast.parse(source, filename=name)
    except SyntaxError:
        if name in NEEDS_PY312 and tuple(python or sys.version_info[:2]) < PY312:
            return None
        raise


def encode_calls(path):
    """The add_special_tokens argument of each tokenizer encode call in `path`; None when the file is skipped (see
    parse_source)."""
    tree = parse_source(path.read_text(encoding="utf-8"), path.relative_to(TEAMS).as_posix())
    if tree is None:
        return None
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"encode", "encode_batch", "encode_batch_fast"}):
            continue
        first = node.args[0] if node.args else None
        if node.func.attr == "encode" and (first is None or (isinstance(first, ast.Constant) and first.value in BYTE_CODECS)
                                           or any(k.arg == "errors" for k in node.keywords)):
            continue   # str.encode to bytes, not a tokenizer call
        flag = {k.arg: ast.unparse(k.value) for k in node.keywords}.get("add_special_tokens")
        found.append((node.lineno, flag))
    return [flag for _, flag in sorted(found)]


def test_every_tokenizer_encode_call_is_listed():
    seen = {}
    skipped = []
    for path in listed_paths():
        rel = path.relative_to(TEAMS).as_posix()
        flags = encode_calls(path)
        if flags is None:
            skipped.append(rel)
        elif flags:
            seen[rel] = flags
    extra = sorted(set(seen) - set(EXPECTED))
    assert not extra, f"new tokenizer encode calls in {extra}: add them to special_tags_audit.md and EXPECTED"
    expected = {rel: flags for rel, flags in EXPECTED.items() if rel not in skipped}   # a skipped file cannot be compared
    assert {rel: sorted(map(str, flags)) for rel, flags in seen.items()} == \
        {rel: sorted(map(str, flags)) for rel, flags in expected.items()}
    if skipped:
        pytest.skip(f"Python {sys.version_info.major}.{sys.version_info.minor} cannot parse {skipped} (needs 3.12); "
                    "the other files were checked")


def listed_paths():
    paths = sorted((TEAMS / "09-evaluation").rglob("*.py")) + [TEAMS / "05-architecture/harness/week2/artifacts.py"]
    return [p for p in paths if "/tests/" not in p.relative_to(TEAMS).as_posix() and not p.name.startswith("test_")]


def test_only_compare_py_may_be_skipped_and_only_on_python_older_than_3_12():
    broken = "def f(:\n"
    compare = next(iter(NEEDS_PY312))
    assert parse_source(broken, compare, python=(3, 11)) is None      # allow-listed file, older Python: skipped
    with pytest.raises(SyntaxError):                                  # allow-listed file, 3.12: a real problem
        parse_source(broken, compare, python=PY312)
    with pytest.raises(SyntaxError):                                  # any other file, older Python: fails
        parse_source(broken, "09-evaluation/harness_lab/other.py", python=(3, 10))
    with pytest.raises(SyntaxError):                                  # any other file, 3.12: fails
        parse_source(broken, "09-evaluation/harness_lab/other.py", python=PY312)
    assert parse_source("x = 1\n", compare, python=(3, 11)) is not None   # valid source is parsed
    assert parse_source("x = 1\n", "09-evaluation/harness_lab/other.py", python=(3, 10)) is not None


def test_the_audit_note_names_every_listed_file():
    note = (HARNESS / "special_tags_audit.md").read_text(encoding="utf-8")
    for rel in EXPECTED:
        assert Path(rel).name in note, f"{rel} is not in special_tags_audit.md"
