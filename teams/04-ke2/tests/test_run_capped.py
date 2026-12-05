"""CPU checks for src/run_capped.py (CUDA is faked, so these run without a GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

import run_capped  # noqa: E402

pytestmark = pytest.mark.no_kronecker

GIB = 2**30


@pytest.fixture
def fake_cuda(monkeypatch):
    """Pretend a 16 GiB GPU is present; record the cap the wrapper sets."""
    caps = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a, **k: caps.append(f))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=16 * GIB))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 3 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 5 * GIB)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return caps


def write(tmp_path, body: str) -> str:
    path = tmp_path / "timer.py"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_usage_and_fraction_are_checked():
    with pytest.raises(SystemExit, match="usage"):
        run_capped.main([])
    for bad in ("0", "1.5", "-0.2"):
        with pytest.raises(SystemExit, match="fraction"):
            run_capped.main(["--fraction", bad, "timer.py"])


def test_without_cuda_it_says_needs_gpu_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="needs GPU run"):
        run_capped.main(["timer.py"])


def test_runs_the_script_as_main_with_its_arguments_under_the_cap(tmp_path, fake_cuda, capsys):
    out = tmp_path / "seen.json"
    script = write(
        tmp_path, f"import json, sys\njson.dump({{'argv': sys.argv, 'name': __name__}}, open({str(out)!r}, 'w'))\n"
    )
    assert run_capped.main(["--fraction", "0.5", script, "--batch", "2"]) == 0
    seen = json.loads(out.read_text())
    assert seen == {"argv": [script, "--batch", "2"], "name": "__main__"}
    assert fake_cuda == [0.5]
    line = [x for x in capsys.readouterr().err.splitlines() if x.startswith("run_capped ")][-1]
    report = json.loads(line.split(" ", 1)[1])
    assert report == {
        "cap_fraction": 0.5,
        "device_total_gib": 16.0,
        "peak_allocated_gib": 3.0,
        "peak_reserved_gib": 5.0,
    }


def test_default_cap_is_ninety_percent(tmp_path, fake_cuda):
    assert run_capped.main([write(tmp_path, "pass\n")]) == 0
    assert fake_cuda == [0.9]


def test_exit_codes_pass_through_and_out_of_memory_is_3(tmp_path, fake_cuda, capsys):
    assert run_capped.main([write(tmp_path, "raise SystemExit(2)\n")]) == 2
    assert run_capped.main([write(tmp_path, "raise SystemExit('needs GPU run')\n")]) == 1
    assert run_capped.main([write(tmp_path, "import torch\nraise torch.OutOfMemoryError('no room')\n")]) == 3
    assert "does not fit" in capsys.readouterr().err
