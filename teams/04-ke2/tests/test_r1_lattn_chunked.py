"""CPU checks for src/timing/bench_lattn_chunked.py and src/r1_lattn_chunked.py, the R1 comparison for #1627.

The R1 numbers need a GPU. Here the timer runs at tiny shapes on the CPU, and the runner's processes are run in this
process on the CPU instead (subprocess.run is faked), so these tests run anywhere.
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

import r1_lattn_chunked as runner  # noqa: E402
import r1_rerun  # noqa: E402
from timing import bench_lattn_chunked as bench  # noqa: E402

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
# test values only, never defaults of the code: a tiny shape whose sequence does not divide into the chunks evenly
SHAPE = {"--device": "cpu", "--dtype": "fp32", "--d-model": "32", "--n-layer": "5", "--batch": "2", "--seq": "13",
         "--n-heads": "1", "--per-slice-norm": "off", "--seed": "0"}


def cli(mode: str, out: Path, **extra) -> list[str]:
    words = [mode, "--review", str(PIN), "--json", str(out)]
    for k, v in SHAPE.items():
        words += [k, v]
    for k, v in extra.items():
        flag = "--" + k.replace("_", "-")
        words += [flag] if v is True else [flag, str(v)]
    return words


def run_bench(argv: list[str]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        assert bench.main(argv) == 0
    return json.loads(Path(argv[argv.index("--json") + 1]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------- the timer's flags
@pytest.mark.parametrize("flag", ["--review", "--json", *SHAPE])
def test_every_shape_value_and_setting_is_required(tmp_path, flag, capsys):
    """TSAI's rule (6 Dec): no stage value or setting has a default in the code."""
    argv = cli("time", tmp_path / "t.json", arm="unchunked", all_blocks=True, warmup=0, steps=1)
    i = argv.index(flag)
    with pytest.raises(SystemExit):
        bench.parse(argv[:i] + argv[i + 2:])
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("drop", ["--arm", "--warmup", "--steps"])
def test_the_timing_settings_are_required(tmp_path, drop):
    argv = cli("time", tmp_path / "t.json", arm="unchunked", all_blocks=True, warmup=0, steps=1)
    i = argv.index(drop)
    with pytest.raises(SystemExit):
        bench.parse(argv[:i] + argv[i + 2:])


@pytest.mark.parametrize("extra, message", [
    ({"arm": "chunked"}, "needs --chunk-size"),
    ({"arm": "chunked_ckpt"}, "needs --chunk-size"),
    ({"arm": "unchunked", "chunk_size": 4}, "takes no --chunk-size"),
    ({"arm": "chunked", "chunk_size": 0}, "must be at least 1"),
])
def test_the_chunk_size_goes_with_the_chunked_arms_only(tmp_path, extra, message, capsys):
    with pytest.raises(SystemExit):
        bench.parse(cli("time", tmp_path / "t.json", all_blocks=True, warmup=0, steps=1, **extra))
    assert message in capsys.readouterr().err


def test_parity_needs_a_chunk_size_and_a_block_with_earlier_deltas(tmp_path, capsys):
    with pytest.raises(SystemExit):
        bench.parse(cli("parity", tmp_path / "p.json", block=4))
    assert "needs --chunk-size" in capsys.readouterr().err
    for block in (0, 5):
        with pytest.raises(SystemExit):
            bench.parse(cli("parity", tmp_path / "p.json", block=block, chunk_size=4))
        assert "1..4" in capsys.readouterr().err


def test_the_width_must_divide_into_the_heads(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(SHAPE, "--n-heads", "3")
    with pytest.raises(SystemExit):
        bench.parse(cli("time", tmp_path / "t.json", arm="unchunked", all_blocks=True, warmup=0, steps=1))
    assert "not divisible" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------------- the arms
def test_only_the_mix_changes_and_the_unchunked_arm_is_the_pinned_module(tmp_path):
    b = bench.Bench(bench.parse(cli("parity", tmp_path / "p.json", block=4, chunk_size=4)))
    assert b.lattn.lattn_mix is b.pinned_mix
    b.use("chunked_ckpt")
    assert b.lattn.lattn_mix is not b.pinned_mix
    b.use("unchunked")
    assert b.lattn.lattn_mix is b.pinned_mix


@pytest.mark.parametrize("arm, chunk", [("unchunked", None), ("chunked", 4), ("chunked_ckpt", 4), ("chunked", 20)])
def test_each_arm_times_every_block_and_records_its_values(tmp_path, arm, chunk):
    extra = {"arm": arm, "all_blocks": True, "warmup": 0, "steps": 2}
    if chunk is not None:
        extra["chunk_size"] = chunk
    r = run_bench(cli("time", tmp_path / "t.json", **extra))
    assert r["arm"] == arm and r["recompute"] == (arm == "chunked_ckpt")
    assert r["blocks_timed"] == [1, 2, 3, 4] and set(r["ms_per_block_median"]) == {"1", "2", "3", "4"}
    assert r["config"] == {"d_model": 32, "n_layer": 5, "n_heads": 1, "per_slice_norm": False, "batch": 2, "seq": 13,
                           "tokens": 26, "chunk_size": chunk, "seed": 0}
    assert r["matches_pin"] is True and len(r["chunked_lattn_sha256"]) == 64


@pytest.mark.parametrize("dtype, heads, slice_norm, chunk", [
    ("fp32", "1", "off", 1), ("fp32", "1", "off", 4), ("fp32", "1", "off", 13), ("fp32", "1", "off", 20),
    ("fp32", "2", "on", 4), ("fp32", "4", "off", 5), ("bf16", "1", "off", 4), ("bf16", "2", "on", 6),
])
def test_parity_compares_every_tensor_of_the_chunked_arms_with_the_unchunked_one(tmp_path, monkeypatch, dtype, heads,
                                                                                 slice_norm, chunk):
    for k, v in (("--dtype", dtype), ("--n-heads", heads), ("--per-slice-norm", slice_norm)):
        monkeypatch.setitem(SHAPE, k, v)
    r = run_bench(cli("parity", tmp_path / "p.json", block=4, chunk_size=chunk))
    assert r["arms_run"] == ["chunked", "chunked_rerun", "chunked_ckpt", "unchunked"] and r["not_run"] == {}
    assert set(r["comparisons"]) == {"chunked vs chunked_rerun", "chunked vs chunked_ckpt", "unchunked vs chunked",
                                     "unchunked vs chunked_ckpt"}
    for name, c in r["comparisons"].items():
        assert c["grad_deltas"]["count"] == 4, name
        worst = max(c["output"]["max_abs_diff"], c["grad_x"]["max_abs_diff"], c["grad_y"]["max_abs_diff"],
                    c["grad_deltas"]["max_abs_diff"])
        scale = max(c["output"]["ref_max_abs"], c["grad_x"]["ref_max_abs"], c["grad_deltas"]["ref_max_abs"])
        # each position is computed by the same code, so any difference is rounding: well under one bf16 step
        assert worst <= (1e-6 if dtype == "fp32" else 1e-2) * scale, (name, worst, scale)
    # recomputing a chunk, or running it again, repeats it exactly
    assert r["comparisons"]["chunked vs chunked_rerun"]["bit_equal_all"]
    assert r["comparisons"]["chunked vs chunked_ckpt"]["bit_equal_all"]


def test_compare_sees_a_one_bit_difference():
    import torch
    a = {"output": torch.ones(2, 3), "grad_x": torch.ones(2, 3), "grad_y": torch.ones(2, 3), "grad_delta_0": torch.ones(2, 3)}
    b = {k: v.clone() for k, v in a.items()}
    b["grad_delta_0"].view(torch.int32)[0, 0] += 1  # the next float after 1.0
    c = bench.compare(a, b)
    assert not c["bit_equal_all"] and c["output"]["bit_equal"] and c["grad_deltas"]["bit_equal"] == 0
    assert 0 < c["grad_deltas"]["max_abs_diff"] < 1e-6
    b["grad_delta_0"][0, 0] = -0.0
    a["grad_delta_0"][0, 0] = 0.0
    assert not bench.compare(a, b)["grad_deltas"]["bit_equal"]  # -0.0 and 0.0 are equal values but not equal bits


# -------------------------------------------------------------------------------------------------------- the runner
STAGE = {"name": "tiny", "width": 32, "seq_len": 13, "rows": 2, "layers": 5, "lattn_heads": 1, "kegram_n": 3,
         "hash_slots": 0}
CAP = 'run_capped {"cap_fraction": 0.9, "device_total_gib": "not stated", "peak_allocated_gib": 1.0, "peak_reserved_gib": 1.5}'


def on_cpu(oom: tuple[str, ...] = ()):
    """subprocess.run for the runner: the timer runs here on the CPU, or reports out of memory for the names in oom."""
    def fake(cmd, **kwargs):
        argv = list(cmd[cmd.index(str(runner.TIMER)) + 1:])
        argv[argv.index("--device") + 1] = "cpu"
        name = Path(argv[argv.index("--json") + 1]).stem
        if name in oom:
            return SimpleNamespace(returncode=3, stdout="", stderr="run_capped: out of memory under the 90% cap "
                                   "(this shape does not fit)\n" + CAP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.main(argv)
        return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=CAP)
    return fake


def runner_argv(tmp_path: Path, stage_file: Path, **drop) -> list[str]:
    words = {"--review-root": str(PIN), "--out": str(tmp_path / "out"), "--stages": str(stage_file), "--dtype": "fp32",
             "--chunk-sizes": ["4", "6"], "--warmup": "0", "--steps": "1", "--seed": "0"}
    argv = []
    for k, v in words.items():
        if k not in drop:
            argv += [k, *(v if isinstance(v, list) else [v])]
    return argv


def stage_file(tmp_path: Path) -> Path:
    p = tmp_path / "stages.json"
    p.write_text(json.dumps({"stages": [STAGE]}), encoding="utf-8")
    return p


def test_every_process_of_a_stage_carries_the_stage_values_and_runs_under_the_cap(tmp_path):
    a = SimpleNamespace(dtype="bf16", chunk_sizes=[512, 1024], warmup=40, steps=20, seed=0)
    procs = runner.processes(dict(STAGE, width=4096, seq_len=8192, rows=1, layers=24), PIN, tmp_path, a)
    assert list(procs) == ["unchunked", "chunked_c512", "chunked_ckpt_c512", "chunked_c1024", "chunked_ckpt_c1024",
                           "parity_c512", "parity_c1024"]
    for name, cmd in procs.items():
        assert cmd[2].endswith("run_capped.py") and cmd[3] == str(runner.TIMER), name
        line = " ".join(cmd[4:])
        for want in ("--device cuda", "--dtype bf16", "--d-model 4096", "--n-layer 24", "--batch 1", "--seq 8192",
                     "--n-heads 1", "--per-slice-norm off", "--seed 0"):
            assert want in line, (name, want)
        assert ("--chunk-size" in cmd) == (name != "unchunked")
        if name.startswith("parity"):
            assert "--block 23" in line and "--warmup" not in line
        else:
            assert "--all-blocks --warmup 40 --steps 20" in line


@pytest.mark.parametrize("drop", ["--review-root", "--out", "--dtype", "--chunk-sizes", "--warmup", "--steps", "--seed"])
def test_the_runner_has_no_default_for_any_setting(tmp_path, drop):
    with pytest.raises(SystemExit):
        runner.main(runner_argv(tmp_path, stage_file(tmp_path), **{drop: True}))


def test_a_stage_without_every_value_is_refused(tmp_path):
    p = tmp_path / "stages.json"
    p.write_text(json.dumps({"stages": [{k: v for k, v in STAGE.items() if k != "lattn_heads"}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="lattn_heads"):
        runner.main(runner_argv(tmp_path, p))


def test_the_runner_writes_the_report_and_an_oom_arm_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", on_cpu(oom=("unchunked",)))
    monkeypatch.setattr(r1_rerun, "gpu_type", lambda: "one GPU (hardware type only)")
    monkeypatch.setattr(r1_rerun, "code_commit", lambda: "0123abcd")
    assert runner.main(runner_argv(tmp_path, stage_file(tmp_path))) == 0
    rep = json.loads((tmp_path / "out" / "r1_lattn_chunked.json").read_text(encoding="utf-8"))
    (st,) = rep["stages"]
    assert [(r["arm"], r["chunk_size"], r["status"]) for r in st["timing"]] == [
        ("unchunked", None, "OOM"), ("chunked", 4, "ok"), ("chunked_ckpt", 4, "ok"), ("chunked", 6, "ok"),
        ("chunked_ckpt", 6, "ok")]
    assert [r["chunk_size"] for r in st["parity"] if r["compared"] == "unchunked vs chunked"] == [4, 6]
    md = (tmp_path / "out" / "r1_lattn_chunked.md").read_text(encoding="utf-8")
    assert "Code: 0123abcd." in md and "| tiny | unchunked |  |" in md and "OOM" in md and "Not timed: tiny unchunked" in md
    for name in ("unchunked", "chunked_c4", "chunked_ckpt_c6", "parity_c4"):
        log = (tmp_path / "out" / "tiny" / f"{name}.log").read_text(encoding="utf-8")
        assert log.splitlines()[1] == "# code: 0123abcd"
        assert str(tmp_path) not in log and str(PIN) not in log
    assert "tiny: parity_c6 ok" in capsys.readouterr().out
    # the report again from the JSON alone: no timer runs, and it names both commits
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("rebuilding the report runs nothing"))
    monkeypatch.setattr(r1_rerun, "code_commit", lambda: "4567cdef")
    assert runner.main(["--rebuild-report", str(tmp_path / "out")]) == 0
    again = (tmp_path / "out" / "r1_lattn_chunked.md").read_text(encoding="utf-8")
    assert "rebuilt from r1_lattn_chunked.json by the code at 4567cdef" in again and "run at 0123abcd" in again
    assert again.replace(again.split("\n\n")[2] + "\n\n", "", 1) == md  # only the rebuilt line is new


def test_times_keep_every_digit_and_one_decimal():
    assert runner._ms(1381.6) == "1,381.6" and runner._ms(8433) == "8,433" and runner._ms(None) == ""
    assert runner._num(0.000244140625) == "0.000244" and runner._num(5.53125) == "5.53"


# ---------------------------------------------------------------------------- the deepest block where unchunked fits
import r1_lattn_parity_fit as fit  # noqa: E402

FIVE = dict(STAGE, layers=5)  # blocks 1..4


def fit_argv(tmp_path: Path) -> list[str]:
    p = tmp_path / "stages.json"
    p.write_text(json.dumps({"stages": [FIVE, dict(STAGE, name="other")]}), encoding="utf-8")
    return ["--review-root", str(PIN), "--out", str(tmp_path / "out"), "--stages", str(p), "--only", "tiny", "--dtype", "fp32",
            "--chunk-sizes", "4", "6", "--seed", "0"]


def unchunked_fits_up_to(limit: int, parity_drops_unchunked_at: tuple[int, ...] = ()):
    """subprocess.run for the fit script: probes above `limit` run out of memory; parity runs here on the CPU, and at the
    blocks in `parity_drops_unchunked_at` it reports the unchunked arm out of memory."""
    calls = []

    def fake(cmd, **kwargs):
        argv = list(cmd[cmd.index(str(runner.TIMER)) + 1:])
        argv[argv.index("--device") + 1] = "cpu"
        block = int(argv[argv.index("--block") + 1])
        calls.append((argv[0], block))
        if argv[0] == "time" and block > limit:
            return SimpleNamespace(returncode=3, stdout="", stderr="run_capped: out of memory under the 90% cap\n" + CAP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.main(argv)
        if argv[0] == "parity" and block in parity_drops_unchunked_at:
            js = Path(argv[argv.index("--json") + 1])
            r = json.loads(js.read_text(encoding="utf-8"))
            r["arms_run"].remove("unchunked")
            r["not_run"] = {"unchunked": "out of memory (this arm does not fit at this shape)"}
            r["comparisons"] = {k: v for k, v in r["comparisons"].items() if not k.startswith("unchunked")}
            js.write_text(json.dumps(r), encoding="utf-8")
        return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=CAP)
    return fake, calls


@pytest.fixture
def quiet_env(monkeypatch):
    monkeypatch.setattr(r1_rerun, "gpu_type", lambda: "one GPU (hardware type only)")
    monkeypatch.setattr(r1_rerun, "code_commit", lambda: "89abcdef")


def test_the_deepest_fitting_block_is_bisected_and_parity_runs_there(tmp_path, monkeypatch, quiet_env):
    fake, calls = unchunked_fits_up_to(2)
    monkeypatch.setattr(subprocess, "run", fake)
    assert fit.main(fit_argv(tmp_path)) == 0
    assert [c for c in calls if c[0] == "time"] == [("time", 4), ("time", 2), ("time", 3)]  # L-1 first, then bisection
    assert [c for c in calls if c[0] == "parity"] == [("parity", 2), ("parity", 2)]  # one per chunk size
    rep = json.loads((tmp_path / "out" / "parity_fit.json").read_text(encoding="utf-8"))
    (st,) = rep["stages"]  # --only: the other stage of the list is not run
    assert st["deepest_fitting_block"] == 2 and st["parity_block"] == 2
    assert {b: p["status"] for b, p in st["probes"].items()} == {"2": "ok", "3": "OOM", "4": "OOM"}
    assert {(r["chunk_size"], r["compared"]) for r in st["parity_rows"]} >= {(4, "unchunked vs chunked"), (6, "unchunked vs chunked_ckpt")}
    md = (tmp_path / "out" / "parity_fit.md").read_text(encoding="utf-8")
    assert "Code: 89abcdef." in md and "Deepest block where the unchunked arm fits: 2. Parity block: 2." in md
    for name in ("fit_probe_block3", "parity_block2_c6"):
        assert (tmp_path / "out" / "tiny" / f"{name}.log").read_text(encoding="utf-8").splitlines()[1] == "# code: 89abcdef"


def test_parity_steps_down_a_block_when_the_unchunked_arm_runs_out_inside_it(tmp_path, monkeypatch, quiet_env):
    fake, calls = unchunked_fits_up_to(3, parity_drops_unchunked_at=(3,))
    monkeypatch.setattr(subprocess, "run", fake)
    assert fit.main(fit_argv(tmp_path)) == 0
    st = json.loads((tmp_path / "out" / "parity_fit.json").read_text(encoding="utf-8"))["stages"][0]
    assert st["deepest_fitting_block"] == 3 and st["parity_block"] == 2 and set(st["parity"]) == {"3", "2"}
    assert [c for c in calls if c[0] == "parity"] == [("parity", 3), ("parity", 3), ("parity", 2), ("parity", 2)]


def test_no_fitting_block_is_reported_and_fails_the_run(tmp_path, monkeypatch, quiet_env):
    fake, calls = unchunked_fits_up_to(0)
    monkeypatch.setattr(subprocess, "run", fake)
    assert fit.main(fit_argv(tmp_path)) == 1
    st = json.loads((tmp_path / "out" / "parity_fit.json").read_text(encoding="utf-8"))["stages"][0]
    assert st["deepest_fitting_block"] is None and st["parity_rows"] == [] and not any(c[0] == "parity" for c in calls)
    assert "did not fit at any block tried" in (tmp_path / "out" / "parity_fit.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("drop", ["--review-root", "--out", "--stages", "--only", "--dtype", "--chunk-sizes", "--seed"])
def test_the_fit_script_has_no_default_for_any_setting(tmp_path, drop):
    argv = fit_argv(tmp_path)
    i = argv.index(drop)
    j = i + 1
    while j < len(argv) and not argv[j].startswith("--"):
        j += 1
    with pytest.raises(SystemExit):
        fit.main(argv[:i] + argv[j:])


def test_an_unknown_stage_name_is_refused(tmp_path, capsys):
    argv = fit_argv(tmp_path)
    argv[argv.index("--only") + 1] = "nope"
    with pytest.raises(SystemExit):
        fit.main(argv)
    assert "not in the stage list" in capsys.readouterr().err
