"""CPU checks for src/timing/lattn_two_process.py: bit-equal layer attention across separate processes.

The children are real processes (sys.executable), at a tiny shape, so these tests run anywhere. The GPU-only fused arm
is checked to be reported as `needs GPU run`, not skipped silently and not an error.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

from timing import lattn_two_process as ref  # noqa: E402

pytestmark = pytest.mark.no_kronecker

PINNED = TEAM / "kegram_gate" / "v5_pin"  # the pinned review files, v5/model/lattn.py among them


def _lf_copy() -> Path:
    """The pinned files with LF endings, as the review checkout has them (a CRLF checkout changes the file's sha256)."""
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="v5_pin_lf_"))
    for f in (PINNED / "v5").rglob("*.py"):
        dest = root / f.relative_to(PINNED)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    return root


PIN = _lf_copy()
# test values only, never defaults of the code: width 16, 3 layers, batch 1, seq 8, 1 head, 2 runs
FULL = {
    "--device": "cpu",
    "--dtype": "fp32",
    "--d-model": "16",
    "--n-layer": "3",
    "--batch": "1",
    "--seq": "8",
    "--n-heads": "1",
    "--per-slice-norm": "off",
    "--block": "2",
    "--chunk-size": "3",
    "--seed": "0",
    "--runs": "2",
    "--arms": "unchunked chunked chunked_ckpt",
    "--review": str(PIN),
    "--out": "set per test",
}
REQUIRED = list(FULL)


def argv(out: Path, drop: str | None = None, **override) -> list[str]:
    words = []
    for k, v in FULL.items():
        if k == drop:
            continue
        key = k[2:].replace("-", "_")
        v = str(override[key]) if key in override else (str(out) if k == "--out" else v)
        words += [k, *v.split(" ")]
    return words


def run_referee(words: list[str]) -> tuple[int, dict, str]:
    """main() in this process; the children are real processes. Returns the exit code, the JSON report and the log."""
    with contextlib.redirect_stdout(io.StringIO()):
        code = ref.main(words)
    out = Path(words[words.index("--out") + 1])
    return code, json.loads(out.read_text(encoding="utf-8")), out.with_suffix(".log").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------- the flags
@pytest.mark.parametrize("flag", REQUIRED)
def test_every_stage_value_and_setting_is_required_and_refused_by_name(tmp_path, flag, capsys):
    """TSAI's rule (6 Dec): every stage value and setting is given on the command line, with no default in the code."""
    action = next(a for a in ref.build_parser()._actions if flag in a.option_strings)
    assert action.required and action.default is None, flag
    ref.parse(argv(tmp_path / "r.json"))
    with pytest.raises(SystemExit):
        ref.parse(argv(tmp_path / "r.json", drop=flag))
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(
    "override, message",
    [
        ({"runs": 1}, "--runs"),
        ({"block": 3}, "1..2"),
        ({"block": 0}, "1..2"),
        ({"arms": "unchunked nope"}, "nope"),
        ({"n_heads": 3}, "not divisible"),
        ({"chunk_size": 0}, "--chunk-size"),
    ],
)
def test_bad_values_are_refused(tmp_path, override, message, capsys):
    with pytest.raises(SystemExit):
        ref.parse(argv(tmp_path / "r.json", **override))
    assert message in capsys.readouterr().err


def test_a_candidate_names_an_arm(tmp_path):
    a = ref.parse([*argv(tmp_path / "r.json", arms="noisy"), "--candidate", f"noisy={tmp_path / 'c.py'}:make"])
    assert a.arms == ["noisy"] and a.candidate == [f"noisy={tmp_path / 'c.py'}:make"]


# ------------------------------------------------------------------------------------------------------ the referee
@pytest.fixture(scope="module")
def three_arms():
    """One real run of the three CPU arms, two processes each, both modes: shared by the checks below."""
    import tempfile

    out = Path(tempfile.mkdtemp(prefix="lattn_two_process_")) / "three.json"
    return run_referee(argv(out, arms="unchunked chunked chunked_ckpt fused"))


def test_the_three_cpu_arms_are_bit_equal_across_processes_in_both_modes(three_arms):
    code, rep, _log = three_arms
    assert code == 0
    assert set(rep["arms"]) == {"unchunked", "chunked", "chunked_ckpt", "fused"}
    for arm in ("unchunked", "chunked", "chunked_ckpt"):
        for mode in ("default_algorithms", "deterministic_algorithms"):
            r = rep["arms"][arm][mode]
            assert r["status"] == "ok" and r["bit_equal_all"] is True and r["max_abs_diff"] == 0.0, (arm, mode)
            assert set(r["tensors"]) == {"output", "grad_x", "grad_y", "grad_delta_0", "grad_delta_1"}, (arm, mode)
            for name, t in r["tensors"].items():
                assert t["bit_equal"] is True and t["max_abs_diff"] == 0.0 and len(set(t["sha256"])) == 1, (
                    arm,
                    mode,
                    name,
                )
                assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in t["sha256"])
            assert len(r["children"]) == 2
            pids = {c["pid"] for c in r["children"]}
            assert len(pids) == 2, "each run is its own process"
            for c in r["children"]:
                assert c["deterministic_algorithms"] is (mode == "deterministic_algorithms")
                assert c["device_type"] == "cpu" and c["threads"] >= 1 and c["torch"]
    assert rep["bit_equal_all"] is True


def test_the_fused_arm_needs_a_gpu_run_on_cpu(three_arms):
    _code, rep, log = three_arms
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available here, so the fused arm runs")
    for mode in ("default_algorithms", "deterministic_algorithms"):
        r = rep["arms"]["fused"][mode]
        assert r["status"] == "needs GPU run" and r["bit_equal_all"] is None and r["children"] == []
    assert "fused" in log and "needs GPU run" in log


def test_the_report_records_the_values_given_and_the_sources(three_arms):
    _code, rep, log = three_arms
    assert rep["config"] == {
        "device": "cpu",
        "dtype": "fp32",
        "d_model": 16,
        "n_layer": 3,
        "batch": 1,
        "seq": 8,
        "n_heads": 1,
        "per_slice_norm": False,
        "block": 2,
        "deltas_read": 2,
        "chunk_size": 3,
        "seed": 0,
        "runs": 2,
    }
    assert rep["matches_pin"] is True and len(rep["lattn_sha256"]) == 64 and len(rep["chunked_lattn_sha256"]) == 64
    assert rep["device_type"] == "cpu" and rep["torch"] and rep["code_commit"]
    assert "check_determinism.py" in rep["check"]
    assert log.splitlines()[1] == f"# code: {rep['code_commit']}"
    assert log.splitlines()[0].startswith("$ python ")


def test_no_local_path_and_no_gpu_memory_size_in_the_report_or_the_log(three_arms):
    _code, rep, log = three_arms
    text = json.dumps(rep)
    for blob, what in ((text, "json"), (log, "log")):
        for local in (str(PIN), str(Path.home()), str(TEAM.parents[1]), sys.executable, sys.prefix):
            assert local not in blob, (what, local)
        assert not re.search(r"\d+(\.\d+)?\s*(GiB|GB|MiB|MB|VRAM)", blob), what
        assert "/Users/" not in blob and "/home/" not in blob and "C:\\" not in blob, what
    assert rep["command"].startswith("python ")
    for child in rep["arms"]["unchunked"]["default_algorithms"]["children"]:
        assert child["device_type"] in ("cpu", "cuda gpu")


# ---------------------------------------------------------------------------------- a planted nondeterministic arm
NOISY = '''
import os
import torch


def make(bench):
    """The pinned mix plus rand noise from a seed that differs per process: the referee must see it."""
    pinned = bench.pinned_mix
    g = torch.Generator().manual_seed(int.from_bytes(os.urandom(8), "little"))

    def mix(x, deltas, n_heads, per_slice_norm):
        return pinned(x, deltas, n_heads, per_slice_norm) + 1e-3 * torch.rand(x.shape, generator=g).to(x.dtype)

    return mix
'''


def test_a_planted_nondeterministic_candidate_is_reported_as_not_bit_equal(tmp_path):
    cand = tmp_path / "noisy_candidate.py"
    cand.write_text(NOISY, encoding="utf-8")
    code, rep, log = run_referee(
        [*argv(tmp_path / "noisy.json", arms="noisy unchunked"), "--candidate", f"noisy={cand}:make"]
    )
    assert code == 1 and rep["bit_equal_all"] is False
    for mode in ("default_algorithms", "deterministic_algorithms"):
        r = rep["arms"]["noisy"][mode]
        assert r["status"] == "ok" and r["bit_equal_all"] is False and r["max_abs_diff"] > 0, mode
        assert r["tensors"]["output"]["bit_equal"] is False and r["tensors"]["output"]["max_abs_diff"] > 0
        assert len(set(r["tensors"]["output"]["sha256"])) == 2
        assert rep["arms"]["unchunked"][mode]["bit_equal_all"] is True
    assert str(cand) not in json.dumps(rep) and str(cand) not in log  # the candidate path is local too
    assert "no" in log and "noisy" in log


# ------------------------------------------------------------------------------------------------- the comparison
def test_compare_sees_one_bit_and_a_sign_of_zero():
    import torch

    a = {"output": torch.ones(2, 3), "grad_x": torch.ones(2, 3)}
    b = {k: v.clone() for k, v in a.items()}
    b["grad_x"].view(torch.int32)[0, 0] += 1  # the next float after 1.0
    c = ref.compare([a, b])
    assert c["bit_equal_all"] is False and c["tensors"]["output"]["bit_equal"] is True
    assert (
        0 < c["tensors"]["grad_x"]["max_abs_diff"] < 1e-6
        and c["max_abs_diff"] == c["tensors"]["grad_x"]["max_abs_diff"]
    )
    a["grad_x"][0, 0] = 0.0
    b["grad_x"] = a["grad_x"].clone()
    b["grad_x"][0, 0] = -0.0
    c = ref.compare([a, b])
    assert c["tensors"]["grad_x"]["bit_equal"] is False and c["tensors"]["grad_x"]["max_abs_diff"] == 0.0
    assert c["tensors"]["grad_x"]["torch_equal"] is True  # equal values, different bits: the sha256 tells them apart
    c = ref.compare([a, {k: v.clone() for k, v in a.items()}, {k: v.clone() for k, v in a.items()}])
    assert c["bit_equal_all"] is True and c["max_abs_diff"] == 0.0 and len(c["tensors"]["output"]["sha256"]) == 3


def test_a_child_that_fails_is_an_error_not_a_pass(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom\n"))
    code, rep, log = run_referee(argv(tmp_path / "err.json", arms="unchunked"))
    assert code == 1
    r = rep["arms"]["unchunked"]["default_algorithms"]
    assert r["status"] == "error" and r["bit_equal_all"] is None and "boom" in r["message"]
    assert "boom" in log
