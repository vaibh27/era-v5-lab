"""Review follow-ups to PT-009 (#1636: a source with no pinned Hub revision raises in convert, no default to main).

1. The two capstone callers of `convert.py` (kaggle_e2e/stage.py, rehearsal_20261130/prep_public.py) run it with the
   committed pins file and a declared length gate, so their convert step succeeds on Dolly rows.
2. `--hf-rows` (the datasets-server, which serves main and cannot be pinned) is refused at parse time.
Hand-written rows and a toy tokenizer only; no network.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import string
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
CAPSTONE = TEAM / "capstone"

parametrize = pytest.mark.parametrize

DOLLY_ROWS = [  # databricks-dolly-15k columns, made-up text
    {"instruction": "What is two plus two?", "context": "", "response": "Four.", "category": "open_qa"},
    {"instruction": "Summarise the passage.", "context": "The sky is blue on clear days.",
     "response": "The sky is blue when it is clear.", "category": "summarization"},
    {"instruction": "Name a colour.", "context": "", "response": "Red.", "category": "brainstorming"},
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def convert():
    return _load("g10_convert_followups", HERE / "convert.py")


@pytest.fixture(scope="module")
def toy_tokenizer(tmp_path_factory, convert) -> str:
    """One token per character plus the nine chat markers as added (special) tokens."""
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Regex, decoders, models, normalizers, pre_tokenizers

    vocab = {c: i for i, c in enumerate(dict.fromkeys(string.printable))}
    vocab["[UNK]"] = len(vocab)
    tok = tokenizers.Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("[\\s\\S]"), "isolated")
    tok.decoder = decoders.Fuse()
    T = convert.T
    tok.add_special_tokens([T[k] for k in ("endoftext", "im_start", "im_end", "think", "think_end", "tool_call",
                                           "tool_call_end", "tool_result", "tool_result_end")])
    path = tmp_path_factory.mktemp("tok") / "toy.json"
    tok.save(str(path))
    return str(path)


def _dolly_file(tmp_path: Path) -> Path:
    kept = tmp_path / "dolly_kept.jsonl"
    kept.write_text("".join(json.dumps(r) + "\n" for r in DOLLY_ROWS), encoding="utf-8")
    return kept


def _run_and_check(cmd: list[str], conv: Path, dolly_revision: str) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len([x for x in conv.read_text(encoding="utf-8").splitlines() if x.strip()]) == len(DOLLY_ROWS)
    manifest = json.loads(Path(f"{conv}.manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == len(DOLLY_ROWS) and manifest["skipped"] == {}
    assert manifest["route"] == "legacy-tokenizer" and manifest["max_len"] is None
    assert manifest["hub_revision"] == dolly_revision  # the commit the script downloads Dolly at


def test_kaggle_stage_convert_command_runs_on_dolly_rows(tmp_path, toy_tokenizer):
    stage = _load("g10_kaggle_stage_followups", CAPSTONE / "kaggle_e2e" / "stage.py")
    conv = tmp_path / "dolly.conv.jsonl"
    cmd = stage.convert_cmd(_dolly_file(tmp_path), toy_tokenizer, conv)
    _run_and_check(cmd, conv, stage.PINS["dolly"][1])
    # each added flag is needed: without the pins file convert raises (PT-009), without a length declaration it refuses
    i = cmd.index("--revisions-json")
    for drop, error in ((cmd[i:i + 2], "UnpinnedSourceError"), (["--no-length-gate"], "max_len is required")):
        without = [x for x in cmd if x not in drop]
        done = subprocess.run(without, capture_output=True, text=True, timeout=300)
        assert done.returncode != 0 and error in done.stderr


def test_rehearsal_prep_public_runs_the_same_convert_command(tmp_path, toy_tokenizer):
    prep = _load("g10_prep_public_followups", CAPSTONE / "rehearsal_20261130" / "prep_public.py")
    body = inspect.getsource(prep.main)
    # prep_public builds its convert argv with stage.convert_cmd (st = C.stage()), not an inline copy without the pins
    assert "st.convert_cmd(" in body and '"convert.py"' not in body
    st = prep.C.stage()
    conv = tmp_path / "dolly.conv.jsonl"
    _run_and_check(st.convert_cmd(_dolly_file(tmp_path), toy_tokenizer, conv), conv, prep.C.PINS["dolly"][1])


@parametrize("set_id", ["sft-dolly-15k", "sft-agentic-when2call"])  # When2Call is the one source pinned by default
@parametrize("pins", [False, True])
def test_hf_rows_is_refused_at_parse_time(convert, monkeypatch, capsys, tmp_path, set_id, pins):
    def no_network(*a, **k):
        raise AssertionError("--hf-rows reached the network")

    monkeypatch.setattr(convert.urllib.request, "urlopen", no_network)
    out = tmp_path / "out.jsonl"
    argv = ["convert.py", "--set", set_id, "--hf-rows", "3", "--out", str(out)]
    if pins:
        argv += ["--revisions-json", str(HERE / "results" / "sft_v1_hf_pins.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        convert.main()
    assert exc.value.code == 2  # argparse usage error, before any file or network read
    assert "--hf-rows is refused" in capsys.readouterr().err
    assert not out.exists()
