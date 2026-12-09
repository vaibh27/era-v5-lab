"""T04 R1: the three standalone timers take every stage value and timer setting from the command line (TSAI's rule, 6 Dec).

CPU only. The parsers are checked without a GPU. The two kegram_gate timers also run once on CPU at a tiny shape (the pinned
production copy, or KE2_V5_REVIEW), so the values given reach the report. bench_arch_step.py needs CUDA, so only its parser is
checked here. The R1 runner's own commands (src/r1_rerun.py) must satisfy all three parsers.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "kegram_gate"))
sys.path.insert(0, str(TEAM / "src"))

import bench_arch_step  # noqa: E402
import bench_kegram_step  # noqa: E402
import bench_lattn_step  # noqa: E402
import r1_rerun  # noqa: E402

pytestmark = pytest.mark.no_kronecker

P1536 = TEAM / "results/tables/p1536-s0/raw_table_P32.npz"
# a full command line for each timer: test values only, never defaults of the code
FULL = {
    bench_kegram_step: {"--dtype": "fp32", "--d-model": "64", "--n-layer": "4", "--kegram-n": "3", "--hash-slots": "0",
                        "--batch": "2", "--seq": "16", "--table": "synthetic", "--vocab": "300", "--warmup": "1", "--steps": "2"},
    bench_lattn_step: {"--dtype": "fp32", "--d-model": "64", "--n-layer": "4", "--n-heads": "2", "--batch": "2", "--seq": "16",
                       "--warmup": "1", "--steps": "2"},
    bench_arch_step: {"--review-root": "review", "--byte-table": "table.npz", "--config-json": "config.json", "--warmup": "1",
                      "--repeats": "2"},
}
# the stage values and timer settings; none may have a default
REQUIRED = {
    bench_kegram_step: ["--dtype", "--d-model", "--n-layer", "--kegram-n", "--hash-slots", "--batch", "--seq", "--table",
                        "--warmup", "--steps"],
    bench_lattn_step: ["--dtype", "--d-model", "--n-layer", "--n-heads", "--batch", "--seq", "--warmup", "--steps"],
    bench_arch_step: ["--review-root", "--byte-table", "--config-json", "--warmup", "--repeats"],
}
CASES = [(mod, flag) for mod, flags in REQUIRED.items() for flag in flags]


def argv(mod, drop: str | None = None) -> list[str]:
    return [x for k, v in FULL[mod].items() if k != drop for x in (k, v)]


@pytest.mark.parametrize("mod,flag", CASES, ids=[f"{m.__name__}{f}" for m, f in CASES])
def test_every_stage_value_and_timer_setting_is_required(mod, flag, capsys):
    """The flag is required with no default to fall back on, and leaving it out alone is refused, naming it."""
    action = next(a for a in mod.build_parser()._actions if flag in a.option_strings)
    assert action.required and action.default is None
    mod.build_parser().parse_args(argv(mod))
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(argv(mod, drop=flag))
    assert flag in capsys.readouterr().err


def test_vocab_goes_with_the_synthetic_table_only(capsys):
    """--vocab sizes the synthetic table, so it has no default either; a real byte table's rows give the vocabulary."""
    with pytest.raises(SystemExit):
        bench_kegram_step.main(argv(bench_kegram_step, drop="--vocab"))
    assert "--table synthetic needs --vocab" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        bench_kegram_step.main([*argv(bench_kegram_step, drop="--table"), "--table", str(P1536)])
    assert "--vocab is only for --table synthetic" in capsys.readouterr().err


def test_the_timers_accept_the_runners_commands(tmp_path, monkeypatch):
    """With no defaults, every flag a timer requires must be on the R1 runner's command. Each of the runner's four
    commands parses with its timer's own parser. subprocess.run is faked: the commands are recorded, not run."""
    timers = {"bench_arch_step.py": bench_arch_step, "bench_kegram_step.py": bench_kegram_step,
              "bench_lattn_step.py": bench_lattn_step}
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or SimpleNamespace(returncode=1, stdout="",
                                                                                                    stderr="not run\n"))
    stage = r1_rerun.normalise({"name": "s1", "width": 256, "seq_len": 64, "rows": 2, "layers": 4, "lattn_heads": 2,
                                "kegram_n": 2, "hash_slots": 5}, {}, 0)
    r1_rerun.run_stage(stage, tmp_path / "review", tmp_path / "out", P1536, r1_rerun.read_table(P1536), 40, 20, code="c0de")
    assert [Path(c[3]).name for c in calls] == ["bench_arch_step.py"] * 2 + ["bench_kegram_step.py", "bench_lattn_step.py"]
    for cmd in calls:
        a = timers[Path(cmd[3]).name].build_parser().parse_args(cmd[4:])
        assert a.warmup == 40
    kg = calls[2]
    assert "--vocab" not in kg and kg[kg.index("--table") + 1] == str(P1536), "a real table, so no --vocab"


def test_kegram_timer_reports_the_values_it_was_given(tmp_path):
    out = tmp_path / "kegram.json"
    assert bench_kegram_step.main([*argv(bench_kegram_step), "--device", "cpu", "--seed", "5", "--json", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    cfg = rep["config"]
    assert (cfg["d_model"], cfg["n_layer"], cfg["kegram_n"], cfg["hash_slots"], cfg["batch"], cfg["seq"], cfg["seed"]) == \
        (64, 4, 3, 0, 2, 16, 5)
    assert (rep["dtype_mode"], rep["table"], rep["V"], rep["warmup"], rep["steps"]) == ("fp32", "synthetic", 300, 1, 2)
    assert len(rep["ms_per_step_all"]) == 2


def test_lattn_timer_reports_the_values_it_was_given(tmp_path):
    out = tmp_path / "lattn.json"
    assert bench_lattn_step.main([*argv(bench_lattn_step), "--device", "cpu", "--all-blocks", "--seed", "5",
                                  "--json", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["config"] == {"d_model": 64, "n_layer": 4, "n_heads": 2, "batch": 2, "seq": 16, "tokens": 32, "seed": 5}
    assert (rep["dtype"], rep["warmup"], rep["steps"], rep["blocks_timed"]) == ("fp32", 1, 2, [1, 2, 3])
