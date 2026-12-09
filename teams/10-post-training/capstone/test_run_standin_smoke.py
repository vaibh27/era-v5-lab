"""run_standin_smoke.py writes hard-coded placeholder numbers. These tests pin the guard: it refuses without
--allow-mock and writes nothing; with --allow-mock every output says it is a synthetic mock, not a result.

The script monkeypatches dryrun2_dt_compare / sft_slice_v1 module globals inside main(), so every run here is a
subprocess; running main() in-process would leak those patches into other capstone tests.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "run_standin_smoke.py"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rl-loop"))

import run_standin_smoke as rs  # noqa: E402  (import has no side effects; patches happen inside main)

DONE_LINE = "SYNTHETIC MOCK COMPLETE (NOT A REAL REHEARSAL RESULT)"


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          cwd=HERE, timeout=300)


def test_default_refuses_and_writes_nothing(tmp_path):
    out, canary = tmp_path / "out", tmp_path / "canary"
    r = _run("--out", out, "--keep-canary-state-dir", canary)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "--allow-mock" in r.stderr and "synthetic placeholder" in r.stderr and "rehearsal evidence" in r.stderr
    assert not out.exists() and not canary.exists()
    assert list(tmp_path.iterdir()) == []
    assert "SUCCESS" not in r.stdout and DONE_LINE not in r.stdout


def test_allow_mock_marks_every_output(tmp_path):
    out, canary = tmp_path / "out", tmp_path / "canary"
    r = _run("--allow-mock", "--eval-batch-tokens", 4096, "--out", out, "--keep-canary-state-dir", canary)
    assert r.returncode == 0, r.stdout + r.stderr
    assert DONE_LINE in r.stdout and "SUCCESS" not in r.stdout
    assert r.stdout.splitlines()[0].startswith(f"*** {rs.BANNER}")

    # sentinel in the output folder, the canary folder, and every subfolder that holds files
    for d in (out, canary, canary / "dt", out / "sft_full", out / "sft_lora", out / "sft_dt", out / "_inputs"):
        s = d / rs.SENTINEL
        assert s.is_file(), d
        assert rs.BANNER in s.read_text(encoding="utf-8")

    md = (out / "compare.md").read_text(encoding="utf-8")
    assert md.startswith(f"> **{rs.BANNER}**")

    jsons = sorted([*out.rglob("*.json"), *canary.rglob("*.json")])
    names = {p.relative_to(tmp_path).as_posix() for p in jsons}
    for must in ("out/compare.json", "out/summary.json", "out/sft_full/sft_report.json",
                 "out/sft_lora/sft_report.json", "out/sft_dt/sft_report.json", "canary/dt/dt_keep_masks.bin.json"):
        assert must in names, (must, names)
    for p in jsons:
        assert json.loads(p.read_text(encoding="utf-8")).get("synthetic_mock") is True, p


def test_failed_mock_run_is_still_marked(tmp_path):
    # In a subprocess: make the comparison write a partial JSON then fail; the finally-block must still mark it.
    out = tmp_path / "out"
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]); import run_standin_smoke as rs\n"
        "def boom(parsed, out):\n"
        "    (out / 'summary.json').write_text(json.dumps({'ok': False}))\n"
        "    (out / 'compare.md').write_text('| partial |\\n')\n"
        "    return 3\n"
        "rs.cmp.run = boom\n"
        "sys.exit(rs.main(['--allow-mock', '--eval-batch-tokens', '4096', '--out', sys.argv[2]]))\n"
    )
    r = subprocess.run([sys.executable, "-c", code, str(HERE), str(out)], capture_output=True, text=True,
                       cwd=HERE, timeout=300)
    assert r.returncode == 3, r.stdout + r.stderr
    assert DONE_LINE not in r.stdout and "SUCCESS" not in r.stdout
    assert (out / rs.SENTINEL).is_file()
    assert json.loads((out / "summary.json").read_text())["synthetic_mock"] is True
    assert (out / "compare.md").read_text().startswith(f"> **{rs.BANNER}**")


def test_mark_synthetic_overrides_false_and_wraps_non_objects(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"synthetic_mock": False, "x": 1}))
    (tmp_path / "b.json").write_text(json.dumps([1, 2]))
    (tmp_path / "c.json").write_text("not json")
    marked = rs.mark_synthetic([tmp_path, None, tmp_path / "missing"])
    assert sorted(p.name for p in marked) == ["a.json", "b.json"]
    assert json.loads((tmp_path / "a.json").read_text()) == {"synthetic_mock": True, "x": 1}
    assert json.loads((tmp_path / "b.json").read_text()) == {"synthetic_mock": True, "data": [1, 2]}
    assert (tmp_path / "c.json").read_text() == "not json"
    assert (tmp_path / rs.SENTINEL).is_file() and not (tmp_path / "missing").exists()


def test_stamp_compare_md_is_idempotent(tmp_path):
    (tmp_path / "compare.md").write_text("# table\n")
    rs.stamp_compare_md(tmp_path)
    rs.stamp_compare_md(tmp_path)
    md = (tmp_path / "compare.md").read_text()
    assert md.startswith(f"> **{rs.BANNER}**") and md.count(rs.BANNER) == 1 and md.endswith("# table\n")


def test_allow_mock_refuses_nonempty_out_and_preserves_files(tmp_path):
    out, canary = tmp_path / "out", tmp_path / "canary"
    earlier = out / "earlier_run"
    earlier.mkdir(parents=True)
    rep = earlier / "sft_report.json"
    md = out / "compare.md"
    rep.write_text('{"real": 1}\n', encoding="utf-8")
    md.write_text("# real compare\n", encoding="utf-8")

    r = _run("--allow-mock", "--eval-batch-tokens", 4096, "--out", out, "--keep-canary-state-dir", canary)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "not an empty folder" in r.stderr
    assert rep.read_text(encoding="utf-8") == '{"real": 1}\n'
    assert md.read_text(encoding="utf-8") == "# real compare\n"
    assert not (out / rs.SENTINEL).exists() and not canary.exists()


def test_allow_mock_refuses_nonempty_canary_and_preserves_weights(tmp_path):
    out, canary = tmp_path / "out", tmp_path / "canary"
    dt_dir = canary / "dt"
    dt_dir.mkdir(parents=True)
    weights = dt_dir / "model.safetensors"
    weights.write_bytes(b"REAL_WEIGHTS_BYTES")

    r = _run("--allow-mock", "--eval-batch-tokens", 4096, "--out", out, "--keep-canary-state-dir", canary)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "--keep-canary-state-dir" in r.stderr and "not an empty folder" in r.stderr
    assert weights.read_bytes() == b"REAL_WEIGHTS_BYTES"
    assert not out.exists() and not (canary / rs.SENTINEL).exists()


def test_allow_mock_refuses_file_path_as_out(tmp_path):
    target = tmp_path / "existing_file.txt"
    target.write_text("keep me\n", encoding="utf-8")
    r = _run("--allow-mock", "--eval-batch-tokens", 4096, "--out", target)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "not an empty folder" in r.stderr
    assert target.read_text(encoding="utf-8") == "keep me\n"
