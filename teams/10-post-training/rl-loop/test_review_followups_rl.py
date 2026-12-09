"""Review follow-ups (#1578, #1607, #1650) on the RL path: the rl_job_v1 guard refuses a non-docker runner up front, native
completions decode through the SFT codec, --native-config paths resolve against that file, the declared valid vocabulary must
be the loaded dictionary's, length_stats uses every sampler stop id, model.stop_token_id must be below the head width, and the
job requests carry --native-config. CPU, tiny fixtures, no network.
Run: python -m pytest teams/10-post-training/rl-loop/test_review_followups_rl.py -q -p no:cacheprovider"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM10 / "rl-data"))
sys.path.insert(0, str(TEAM10 / "sft"))
sys.path.insert(0, str(TEAM10 / "chat-format"))
sys.path.insert(0, str(TEAM10 / "capstone"))

import native_protocol as NP  # noqa: E402
import rl_job_v1 as job  # noqa: E402
import test_audit_v2_e as AE  # noqa: E402  (the PT-002 fixtures: toy encoder, markers, pins, bundle)
import train  # noqa: E402
from rollout import Rollout  # noqa: E402


# ------------------------------------------------------------------ #1607: guard refuses a non-docker runner
@pytest.mark.parametrize("runner", ["local", "local_unisolated"])
def test_guard_refuses_a_non_docker_runner_before_the_known_answer_check(tmp_path, monkeypatch, runner):
    import stdio_check as sc
    f = tmp_path / "cc.jsonl"
    f.write_text(json.dumps({"id": "x", "tests": [{"input": "1\n", "output": "2\n"}]}) + "\n")
    monkeypatch.setenv("G10_STDIO_SECRET_PATHS", str(f))
    monkeypatch.setenv("G10_STDIO_RUNNER", runner)
    monkeypatch.setattr(sc, "RUNNER_KIND", runner)
    monkeypatch.setattr(sc, "preflight_isolation", lambda: None)
    scored = []

    def score(rec, text):  # would pass the known-answer and attack checks: only the runner rule can refuse
        scored.append(text)
        return {"reward": int("+ 1" in text and rec["id"] == "guard-known-answer")}
    monkeypatch.setattr(sc, "score", score)
    with pytest.raises(RuntimeError, match="docker"):
        job.guard(argparse.Namespace(rl_tasks=f), tmp_path)
    assert scored == []  # refused before any program ran


def test_guard_runner_rule_matches_train_require_docker_runner(tmp_path, monkeypatch):
    """The guard refuses exactly what rl-loop/train.py would refuse at the rl step (after SFT): same switch for tests."""
    import stdio_check as sc
    monkeypatch.setenv("G10_STDIO_RUNNER", "local")
    with pytest.raises(SystemExit, match="Docker"):
        train.require_docker_runner()
    monkeypatch.setattr(train, "ALLOW_UNISOLATED_RUNNER_FOR_TESTS", True)
    train.require_docker_runner()  # the test switch lets it through ...
    f = tmp_path / "cc.jsonl"
    f.write_text(json.dumps({"id": "x", "tests": [{"input": "1\n", "output": "2\n"}]}) + "\n")
    monkeypatch.setenv("G10_STDIO_SECRET_PATHS", str(f))
    monkeypatch.setattr(sc, "RUNNER_KIND", "local")
    monkeypatch.setattr(sc, "preflight_isolation", lambda: None)
    monkeypatch.setattr(sc, "score", lambda rec, text: {"reward": int(rec["id"] == "guard-known-answer" and "+ 1" in text)})
    res = job.guard(argparse.Namespace(rl_tasks=f), tmp_path)  # ... and the guard too (preflight still runs)
    assert res["runner"] == "local" and res["preflight_isolation"] == "passed"


def test_stdio_task_docstring_no_longer_offers_the_local_runner():
    doc = train.stdio_task.__doc__
    assert "Docker only" in doc and "G10_STDIO_RUNNER=local where Docker is absent" not in doc


# ------------------------------------------------------------------ #1650: native completions decode through the SFT codec
def _decode_rows(ids):
    """Inverse of AE._enc(merge_newlines=True): 5000 + c is "\\n" + chr(c), any other id is chr(id - 5)."""
    out = []
    for i in ids:
        out.append(("\n" + chr(i - 5000)) if i >= 5000 else chr(i - 5))
    return "".join(out).encode("utf-8")


def _native_bundle(ke2_rows: int, decode_rows=_decode_rows):
    import native_codec
    b = AE._bundle(False)
    # A KE2 byte table with fewer rows than the native ids reach, and wrong bytes in the rows it has.
    b.artifacts = types.SimpleNamespace(encode=b.artifacts.encode, bytes=np.full((ke2_rows, 1), ord("?"), dtype=np.uint8),
                                        lengths=np.ones(ke2_rows, dtype=np.int64))
    codec = native_codec.NativeCodec.from_encoder(lambda ts: AE._enc(ts, True), AE.MARKERS, decode_rows=decode_rows,
                                                  provenance=dict(AE.PIN), vocab_size=AE.V_VALID)
    return b.attach_native(NP.NativeProtocol(codec, AE.V_VALID, AE.PIN))


def _native_files(tmp_path, vocab=AE.V_VALID):
    sub = tmp_path / "cfgdir"
    (sub / "dict").mkdir(parents=True)
    (sub / "bin").mkdir()
    (sub / "bin" / "enc").write_bytes(b"x")
    cfg = sub / "native.yaml"
    cfg.write_text(json.dumps({"dictionary_dir": "dict", "encoder": "bin/enc", **AE.PIN, "valid_vocab_size": vocab}))
    return sub, cfg


def test_native_config_relative_paths_resolve_against_that_file(tmp_path, monkeypatch):
    sub, cfg = _native_files(tmp_path)
    monkeypatch.chdir(tmp_path)  # neither the working directory ...
    block = job.adapter_native(types.SimpleNamespace(native_config=cfg, origin="g5_delivery", allow_fixture_smoke=False))
    assert block["dictionary_dir"] == str((sub / "dict").resolve()) and block["encoder"] == str((sub / "bin" / "enc").resolve())
    seen = {}

    def from_dirs(d, enc, threads=2):
        seen.update(d=d, enc=enc)
        return AE._codec()
    monkeypatch.setattr(NP, "_sft_native_codec", lambda: types.SimpleNamespace(NativeCodec=types.SimpleNamespace(from_dirs=from_dirs)))
    out = tmp_path / "job_out"  # ... nor the folder of adapter.yaml (the job --out) is the base of the paths
    out.mkdir()
    NP.NativeProtocol.from_config(block, out)
    assert seen == {"d": str((sub / "dict").resolve()), "enc": str((sub / "bin" / "enc").resolve())}


def test_make_adapter_config_load_native_keeps_absolute_paths_and_refuses_non_mappings(tmp_path):
    import make_adapter_config as mac
    sub, cfg = _native_files(tmp_path)
    absolute = tmp_path / "abs.yaml"
    absolute.write_text(json.dumps({"dictionary_dir": str(sub / "dict"), "encoder": str(sub / "bin" / "enc")}))
    assert mac.load_native(absolute)["dictionary_dir"] == str((sub / "dict").resolve())
    bad = tmp_path / "bad.yaml"
    bad.write_text("[1, 2]")
    with pytest.raises(ValueError, match="mapping"):
        mac.load_native(bad)


def test_declared_valid_vocab_must_equal_the_loaded_dictionary_vocab(tmp_path, monkeypatch):
    sub, cfg = _native_files(tmp_path, vocab=AE.V_VALID - 1)
    block = job.adapter_native(types.SimpleNamespace(native_config=cfg, origin="g5_delivery", allow_fixture_smoke=False))
    monkeypatch.setattr(NP, "_sft_native_codec", lambda: types.SimpleNamespace(
        NativeCodec=types.SimpleNamespace(from_dirs=lambda d, enc, threads=2: AE._codec())))
    with pytest.raises(NP.NativeProtocolError, match="vocab_size"):
        NP.NativeProtocol.from_config(block, tmp_path)
    block["valid_vocab_size"] = AE.V_VALID
    assert NP.NativeProtocol.from_config(block, tmp_path).valid_vocab_size == AE.V_VALID


# ------------------------------------------------------------------ #1650: length_stats and the sampler's stop set
def test_length_stats_counts_a_row_ended_by_any_sampler_stop_id_as_ended():
    im_end, eot = 8, 9  # end_of_turn and end_of_sequence (G5 stops on both)
    seq = torch.tensor([[1, 5, 5, 5], [1, 5, 5, eot], [1, 5, 5, im_end], [1, 5, im_end, 0]])
    cmask = torch.tensor([[True, True, True], [True, True, True], [True, True, True], [True, True, False]])
    rolls = [Rollout(seq, cmask)]
    policy = types.SimpleNamespace(eos_id=im_end, stop_ids=[im_end, eot])
    import rollout
    st = train.length_stats(rolls, 3, rollout.policy_stops(policy))
    assert st["truncated"] == round(1 / 4, 4)  # only row 0 is cut; row 1 ended on the second stop id
    assert train.length_stats(rolls, 3, im_end)["truncated"] == round(2 / 4, 4)  # one id: as before
    assert train.length_stats(rolls, 3, None)["truncated"] == round(3 / 4, 4)  # no stop: every full row is cut


def test_train_passes_the_sampler_stop_set_to_length_stats():
    src = (HERE / "train.py").read_text(encoding="utf-8")
    calls = [ln for ln in src.splitlines() if "length_stats(" in ln and "def length_stats" not in ln and "completion_length_stats" not in ln]
    assert calls and all("rollout.policy_stops(policy)" in ln for ln in calls)


# ------------------------------------------------------------------ #1578: stop_token_id upper bound
class _Tok:
    eos_token_id, unk_token_id = 0, 99


def test_stop_token_id_at_or_past_the_head_width_is_refused():
    width = 16
    model = torch.nn.Module()
    model.get_output_embeddings = lambda: torch.nn.Linear(4, width, bias=False)
    assert train.stop_below_head(train.stop_id(_Tok(), {"stop_token_id": width - 1}), model) == width - 1
    with pytest.raises(ValueError, match="head width"):
        train.stop_below_head(train.stop_id(_Tok(), {"stop_token_id": width}), model)
    assert train.stop_below_head(width, object()) == width  # no head accessor (a loader stand-in): not checked
    assert train.stop_below_head(None, model) is None


# ------------------------------------------------------------------ #1650: job requests carry --native-config
@pytest.mark.parametrize("name", ["2026-11-17-dt-then-rl-code.md", "2026-11-19-g10-rl-dryrun1.md"])
def test_documented_rl_job_commands_carry_native_config(name):
    text = (TEAM10 / "jobs" / name).read_text(encoding="utf-8")
    command = next(ln.split("Command:", 1)[1] for ln in text.splitlines() if ln.startswith("Command:") and "rl_job_v1.py" in ln)
    assert "--origin g5_delivery --native-config <native.yaml> " in command
    if "'" not in command:  # the dry-run-1 line has prose placeholders (<STEPS of #587's A4>) that do not parse
        words = shlex.split(command)
        a = job.parse_args(words[words.index("teams/10-post-training/capstone/rl_job_v1.py") + 1:])
        assert a.origin == "g5_delivery" and str(a.native_config) == "<native.yaml>"
    for key in ("dictionary_dir", "encoder", "dictionary_sha256", "encoder_sha256", "valid_vocab_size"):
        assert key in text


def test_completion_length_stats_counts_every_declared_stop_id_as_an_end():
    """#1650 follow-up: a full row that ends on the policy's SECOND stop id (Team 5 end_of_sequence) ended; it is not at the cap."""
    import torch
    import rollout
    seq = torch.tensor([[1, 2, 7, 7, 7, 9], [1, 2, 7, 7, 7, 8], [1, 2, 7, 7, 7, 7]])  # prompt 2 ids, completion 4 ids
    roll = rollout.Rollout(seq, torch.ones(3, 4))
    assert rollout.completion_length_stats([roll], 4, 9)["at_cap_share"] == pytest.approx(2 / 3)       # one stop id: old rule
    assert rollout.completion_length_stats([roll], 4, (9, 8))["at_cap_share"] == pytest.approx(1 / 3)  # both stop ids end a row
