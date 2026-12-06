"""modal_app.py without Modal: a stub `modal` module records how the functions are declared; the cost guard, staging and the
failure reporting of `main` are exercised directly. Nothing here talks to Modal."""
import importlib
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

PROXY = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def M():
    calls = {}

    def function(**kw):
        def deco(f):
            calls[f.__name__] = kw
            return f
        return deco
    fake = MagicMock()
    fake.App.return_value.function = function
    fake.App.return_value.local_entrypoint = lambda: (lambda f: f)
    saved = sys.modules.get("modal")
    saved_gpu = os.environ.get("GPU_CLASS")
    os.environ["GPU_CLASS"] = "test-gpu-class"  # modal_app.py reads the GPU class from the environment
    sys.modules["modal"] = fake
    sys.modules.pop("modal_app", None)
    mod = importlib.import_module("modal_app")
    mod.DECLARED = calls
    mod.REAL_REUSE_DIFFERENCES = mod._reuse_differences  # the autouse fixture below stubs the attribute
    yield mod
    sys.modules.pop("modal_app", None)
    if saved_gpu is None:
        os.environ.pop("GPU_CLASS", None)
    else:
        os.environ["GPU_CLASS"] = saved_gpu
    if saved is not None:
        sys.modules["modal"] = saved
    else:
        sys.modules.pop("modal", None)


@pytest.fixture(autouse=True)
def guard_settings(monkeypatch):
    """The cost guard has no built-in rate or limit (modal_app.py writes no amount); it takes them from `--gpu-usd-h`, `--max-usd`, `--max-worst-usd`
    or the environment. Unless a test says otherwise: a rate of 1 per hour (so an estimate is simply GPU-hours) and limits far above every estimate here."""
    monkeypatch.setenv("GPU_USD_PER_HOUR", "1")
    monkeypatch.setenv("MAX_USD", "1000")
    monkeypatch.setenv("MAX_WORST_USD", "1000")


@pytest.fixture(autouse=True)
def nothing_on_the_volume(M, monkeypatch):
    """Unless a test says otherwise the Volume holds no finished runs and a finished run is the run asked for (and nothing here reaches Modal)."""
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: set())
    monkeypatch.setattr(M, "_reuse_differences", lambda *a, **k: [])  # identity of finished runs: tests/test_reuse.py


def test_functions_have_timeouts_no_retries_cpu_and_a_container_cap(M):
    run, probe = M.DECLARED["run_arm"], M.DECLARED["probe_job"]
    assert probe["timeout"] == 20 * 60 and run["timeout"] == 75 * 60
    for kw in (run, probe):
        assert kw["retries"] == 0 and kw["cpu"] == 4 and kw["gpu"] == M.GPU_CLASS and kw["max_containers"] >= 1
        assert kw["startup_timeout"] == 15 * 60
    assert run["max_containers"] == 4 and probe["max_containers"] == 1


def test_gpu_class_comes_from_the_environment_and_a_missing_one_stops_the_import(M, monkeypatch):
    assert M.GPU_CLASS == "test-gpu-class"
    assert M.DECLARED["run_arm"]["gpu"] == "test-gpu-class" and M.DECLARED["probe_job"]["gpu"] == "test-gpu-class"
    src = (PROXY / "modal_app.py").read_text()
    assert 'os.environ.get("GPU_CLASS"' in src
    monkeypatch.delenv("GPU_CLASS", raising=False)
    fake = sys.modules["modal"]
    fake.is_local.return_value = True
    sys.modules.pop("modal_app", None)
    with pytest.raises(SystemExit, match="GPU_CLASS"):
        importlib.import_module("modal_app")
    sys.modules["modal_app"] = M  # leave the module the other tests use in place


def test_in_the_container_the_import_works_without_gpu_class(M, monkeypatch):
    """Inside the Modal container `modal.is_local()` is False and the file is imported again; GPU_CLASS may be unset there and must not stop the import."""
    monkeypatch.delenv("GPU_CLASS", raising=False)
    fake = sys.modules["modal"]
    fake.is_local.return_value = False
    sys.modules.pop("modal_app", None)
    try:
        mod = importlib.import_module("modal_app")
        assert mod.GPU_CLASS == "" and str(mod.REPO) == mod.REMOTE_REPO
    finally:
        fake.is_local.return_value = True  # the MagicMock is shared by the other tests
        sys.modules["modal_app"] = M


def test_defaults_are_100m_tokens_two_seeds_eight_arms_and_no_1b(M):
    assert M.DEFAULT_TOKENS == 100_000_000 and M.DEFAULT_SEEDS == "1234,1235"
    assert M.DEFAULT_ARMS.split(",") == ["B0", "Cup", "Mup", "Sup", "Aup", "Eup", "Cdn", "E30C42"]
    src = (PROXY / "modal_app.py").read_text()
    assert "1000000000" not in src and "1,000,000,000" not in src and "1_000_000_000" not in src
    assert not hasattr(M, "GPU_USD_PER_HOUR") and not hasattr(M, "DEFAULT_MAX_USD") and not hasattr(M, "DEFAULT_MAX_WORST_USD")  # no amount in the file


def test_cost_formula_and_refusals(M):
    one_hour = lambda n, tok_s: n * (100e6 / tok_s / 3600 + 0.05)  # GPU-hours of n jobs of 100M tokens: the estimate at a rate of 1 per hour
    assert M.estimate_cost_usd(16, 100e6, 100_000, 1.0) == pytest.approx(one_hour(16, 100_000))
    assert M.estimate_cost_usd(16, 100e6, 100_000, 2.5) == pytest.approx(2.5 * one_hour(16, 100_000))
    with pytest.raises(SystemExit, match="no probe throughput"):
        M.check_budget(16, 100e6, None)
    with pytest.raises(SystemExit, match="no probe throughput"):
        M.check_budget(16, 100e6, 0)
    est = one_hour(16, 100_000)
    with pytest.raises(SystemExit, match="REFUSED.*max-usd"):
        M.check_budget(16, 100e6, 100_000, max_usd=est / 2, usd_per_hour=1.0, max_worst_usd=1000)
    est = one_hour(16, 300_000)
    got, msg = M.check_budget(16, 100e6, 300_000, max_usd=est * 1.1, usd_per_hour=1.0, timeout_min=20, max_worst_usd=16 * 20 / 60 * 1.1)
    assert got == pytest.approx(est) and "worst case" in msg
    got, _ = M.check_budget(16, 100e6, 100_000, max_usd=1000, usd_per_hour=2.0, max_worst_usd=1000)  # the rate is a parameter: scales the estimate
    assert got == pytest.approx(2.0 * one_hour(16, 100_000))
    with pytest.raises(SystemExit, match="longer than --timeout-min"):
        M.check_budget(1, 100e6, 20_000, max_usd=1000, usd_per_hour=1.0, timeout_min=75, max_worst_usd=1000)  # 83 min + overhead > 75


def test_worst_case_guard_and_the_timeout_recommendation(M):
    # 16 jobs, 100M tokens at 300k tok/s: 5.6 + 3 = 8.6 min each -> recommend 2 x 9 + 5 = 23 min (2 x 8.6 + 5 = 22.2, rounded up)
    worst_75 = 16 * 75 / 60  # GPU-hours if every job runs to the default 75 min timeout (rate 1 per hour)
    with pytest.raises(SystemExit) as e:
        M.check_budget(16, 100e6, 300_000, max_usd=1000, usd_per_hour=1.0, max_worst_usd=worst_75 / 2)
    assert f"REFUSED: worst case ${worst_75:.2f} above --max-worst-usd {worst_75 / 2}" in str(e.value) and "recommended --timeout-min 23" in str(e.value)
    worst_23 = 16 * 23 / 60
    est, msg = M.check_budget(16, 100e6, 300_000, max_usd=1000, usd_per_hour=1.0, timeout_min=23, max_worst_usd=worst_23 * 1.01)
    assert "recommended --timeout-min 23 (2 x 9 + 5)" in msg and f"${worst_23:.2f}" in msg
    with pytest.raises(SystemExit, match="worst case"):
        M.check_budget(16, 100e6, 300_000, max_usd=1000, usd_per_hour=1.0, timeout_min=23, max_worst_usd=worst_23 * 0.99)
    assert M.recommended_timeout_min(8.6) == 23 and M.recommended_timeout_min(10) == 25


def test_rate_and_limits_come_from_the_flag_or_the_environment_and_a_missing_one_stops_the_guard(M, monkeypatch):
    args = dict(n_jobs=2, tokens=1e6, tok_s=200_000)
    for env, flag in (("GPU_USD_PER_HOUR", "--gpu-usd-h"), ("MAX_USD", "--max-usd"), ("MAX_WORST_USD", "--max-worst-usd")):
        monkeypatch.delenv(env)
        with pytest.raises(SystemExit) as e:  # neither a flag nor the variable: the guard names both and nothing is launched
            M.check_budget(**args)
        assert env in str(e.value) and flag in str(e.value) and "Nothing was launched" in str(e.value)
        monkeypatch.setenv(env, "not a number")
        with pytest.raises(SystemExit, match=f"{env} must be a number"):
            M.check_budget(**args)
        monkeypatch.setenv(env, "0")
        with pytest.raises(SystemExit, match=f"{env} must be a number greater than 0"):
            M.check_budget(**args)
        monkeypatch.setenv(env, "1000" if env != "GPU_USD_PER_HOUR" else "1")
    monkeypatch.setenv("GPU_USD_PER_HOUR", "3")  # the variable alone is enough ...
    est3, _ = M.check_budget(**args)
    est1, _ = M.check_budget(**args, usd_per_hour=1.0)  # ... and a flag wins over it
    assert est3 == pytest.approx(3 * est1)
    for bad in (-1.0, float("nan"), float("inf")):  # a flag that was given but is not a usable number stops the guard, it does not fall back
        with pytest.raises(SystemExit, match="--gpu-usd-h must be a number greater than 0"):
            M.check_budget(**args, usd_per_hour=bad)


def fake_fn(results):
    fn = MagicMock()
    fn.starmap = lambda jobs, return_exceptions=False: iter(results[:len(jobs)])
    fn.with_options.return_value = fn
    return fn


def test_main_runs_the_guard_first_reports_failures_and_uses_cli_overrides(M, monkeypatch, capsys):
    fn = fake_fn([{"arm": "B0", "seed": 1234, "h1_bpb": 1.0}, RuntimeError("OOM"), {"arm": "Cup", "seed": 1234, "h1_bpb": 1.1}])
    monkeypatch.setattr(M, "run_arm", fn)
    with pytest.raises(SystemExit) as e:  # no throughput known: nothing launched
        monkeypatch.setattr(M, "_latest_probe_tok_s", lambda: None)
        M.main(arms="B0,Cup", seeds="1234,1235", tokens=1_000_000)
    assert "no probe throughput" in str(e.value) and not fn.with_options.called
    with pytest.raises(SystemExit) as e:  # a failed job: reported by name, exit status 1, the others are still printed
        M.main(arms="B0,Cup", seeds="1234", tokens=1_000_000, tok_s=200_000, timeout_min=30, max_containers=2)
    assert e.value.code == 1
    fn.with_options.assert_called_once_with(timeout=30 * 60, max_containers=2, retries=0)
    out = capsys.readouterr().out
    assert "FAILED Cup seed 1234: RuntimeError: OOM" in out
    assert '"h1_bpb": 1.0' in out


def test_main_reports_each_failure(M, monkeypatch, capsys):
    results = [{"arm": "B0", "seed": 1234, "h1_bpb": 1.0}, ValueError("bad shard")]
    monkeypatch.setattr(M, "run_arm", fake_fn(results))
    with pytest.raises(SystemExit):
        M.main(arms="B0,Cup", seeds="1234", tokens=1_000_000, tok_s=200_000)
    out = capsys.readouterr().out
    assert "FAILED Cup seed 1234: ValueError: bad shard" in out and "1 of 2 jobs finished" in out


def test_dry_run_launches_nothing(M, monkeypatch, capsys):
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(tokens=1_000_000, tok_s=200_000, dry_run=True)
    assert not fn.with_options.called and "dry run" in capsys.readouterr().out


def test_finished_runs_on_the_volume_are_skipped_and_the_guard_counts_only_the_rest(M, monkeypatch, capsys):
    done = {("B0", 1234): {"run_manifest.json", "eval/h1_summary.json", "eval/h2_summary.json"},
            ("Cup", 1234): {"run_manifest.json", "eval/h1_summary.json"},  # no H2 output: not complete
            ("Mup", 1234): {"eval/h1_summary.json", "eval/h2_summary.json"}}  # no manifest (killed half way): not complete
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: done.get((arm, seed), set()))
    seen = {}
    real = M.check_budget
    monkeypatch.setattr(M, "check_budget", lambda n, *a, **k: (seen.setdefault("n", n), real(n, *a, **k))[1])
    fn = fake_fn([{"arm": "Cup", "seed": 1234, "h1_bpb": 1.0}, {"arm": "Mup", "seed": 1234, "h1_bpb": 1.0}])
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(arms="B0,Cup,Mup", seeds="1234", tokens=1_000_000, tok_s=200_000)
    out = capsys.readouterr().out
    assert seen["n"] == 2 and "skipped, already complete on the Volume" in out and "['B0 s1234']" in out and "cost guard: 2 jobs" in out
    monkeypatch.setattr(M, "run_arm", fake_fn([{"arm": "Cup", "seed": 1234, "h1_bpb": 1.0}]))
    M.main(arms="B0,Cup", seeds="1234", tokens=1_000_000, tok_s=200_000, no_h2=True)  # without H2 the Cup run is complete too
    assert "['B0 s1234', 'Cup s1234']" in capsys.readouterr().out


def test_nothing_to_launch_when_everything_is_finished_even_without_a_throughput(M, monkeypatch, capsys):
    full = {"run_manifest.json", "eval/h1_summary.json", "eval/h2_summary.json"}
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: full)
    monkeypatch.setattr(M, "_latest_probe_tok_s", lambda: None)
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(arms="B0,Cup", seeds="1234,1235", tokens=1_000_000)
    assert not fn.with_options.called and "nothing to launch" in capsys.readouterr().out


def test_worst_case_refusal_in_main_launches_nothing(M, monkeypatch):
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    monkeypatch.setenv("MAX_WORST_USD", str(16 * 75 / 60 / 2))  # 16 jobs, default 75 min timeout, rate 1 per hour: half of the worst case
    with pytest.raises(SystemExit, match="worst case"):
        M.main(tokens=100_000_000, tok_s=300_000)
    assert not fn.with_options.called


def test_main_without_a_rate_or_limit_launches_nothing(M, monkeypatch):
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    monkeypatch.delenv("GPU_USD_PER_HOUR")
    with pytest.raises(SystemExit, match="GPU_USD_PER_HOUR"):
        M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, gpu_usd_h=1.0, dry_run=True)  # the flag is enough
    assert not fn.with_options.called


def test_run_is_complete_and_volume_run_files(M, monkeypatch):
    assert M.run_is_complete({"run_manifest.json", "eval/h1_summary.json"}, eval_h2=False)
    assert not M.run_is_complete({"run_manifest.json", "eval/h1_summary.json"}, eval_h2=True)
    assert not M.run_is_complete({"eval/h1_summary.json"}, eval_h2=False)
    monkeypatch.undo()  # the autouse stub off: read the Volume stub below
    ents = [SimpleNamespace(path=p) for p in ("runs/B0/s1234/run_manifest.json", "/runs/B0/s1234/eval/h1_summary.json", "eval/h2_summary.json")]
    def listdir(path, recursive=False):
        if path == "/runs/B0/s1234/" and recursive:
            return ents
        if path == "/runs/B0/s9/":
            raise FileNotFoundError(path)
        raise RuntimeError("the Volume cannot be listed")
    monkeypatch.setattr(M, "volume", SimpleNamespace(listdir=listdir))
    assert M._volume_run_files("B0", 1234) == {"run_manifest.json", "eval/h1_summary.json", "eval/h2_summary.json"}
    assert M._volume_run_files("B0", 9) == set()  # a missing folder is "not complete"


def test_a_volume_listing_error_is_not_taken_for_an_empty_folder(M, monkeypatch):
    """Otherwise the reuse check would be skipped and run_arm would hand back an old run made differently."""
    monkeypatch.undo()
    class NotFoundError(Exception):
        pass
    def listdir(path, recursive=False):
        if path == "/runs/B0/s9/":
            raise NotFoundError(path)  # modal's own "not found" error type, by name
        raise RuntimeError("the Volume cannot be listed")
    monkeypatch.setattr(M, "volume", SimpleNamespace(listdir=listdir))
    assert M._volume_run_files("B0", 9) == set()
    with pytest.raises(RuntimeError):
        M._volume_run_files("B0", 1234)


def test_probe_throughput_for_the_guard_is_the_wall_clock_one_with_a_fallback_for_old_probes(M, monkeypatch, capsys):
    results = {"p1": {"tokens_per_s": 400_000, "wall_tokens_per_s": 300_000.0, "selftest": {"pass": True}},
               "p0": {"tokens_per_s": 350_000, "selftest": {"pass": True}}}  # an old probe: compute-only figure
    files = {}
    monkeypatch.setattr(M, "volume", SimpleNamespace(
        listdir=lambda path: [SimpleNamespace(path=f"probe/{n}/") for n in files],
        read_file=lambda path: [json.dumps(results[path.split("/")[2]]).encode()]))
    files["p1"] = 1
    assert M._latest_probe_tok_s() == 300_000.0 and "WARNING" not in capsys.readouterr().out
    files.clear()
    files["p0"] = 1
    assert M._latest_probe_tok_s() == 350_000.0
    out = capsys.readouterr().out
    assert "WARNING" in out and "no wall_tokens_per_s" in out


def test_wall_tokens_per_s_counts_everything_between_the_warmup_row_and_the_last_row(M):
    # 12 logged rows, step i at i x 10 steps; warm-up = first third = 4 rows; elapsed 1 s per step-block of 10 steps + a 6 s startup
    rows = [{"step": 10 * i, "elapsed_s": 6.0 + 1.0 * i, "tokens_per_s": 1e9} for i in range(1, 13)]
    # rows[3] is the last warm-up row (step 40, t 10 s), the last row is step 120 at 18 s: 80 steps x 100 tokens in 8 s = 1,000 tok/s
    assert M.wall_tokens_per_s(rows, 100) == pytest.approx(1000.0)
    assert M.wall_tokens_per_s(rows[:2], 100) == pytest.approx(20 * 100 / 8.0)  # fewer than 3 rows: from the start of the loop


def test_stage_copies_only_the_needed_files(M, tmp_path):
    src, dst = tmp_path / "vol", tmp_path / "local"
    for name in ("a-train-000000.bin", "a-train-000000.idx.npy", "a-train-000000.json", "a-train-000000.docs.parquet",
                 "a-train-000000.quality_report.json", "a-train-000000.dump.md", "a-validation-000000.bin",
                 "a-validation-000000.docs.parquet", "x-train-000000.bin", "x-y-train-000000.bin", "x-y-train-000000.json", "x-y-validation-000000.bin"):
        (src / "deep").mkdir(parents=True, exist_ok=True)
        (src / "deep" / name).write_bytes(b"123")
    r = M.stage(src, dst, ["train"], exclude_packs=["x"])
    # pack `x` is excluded by its exact id: `x-y` (whose files also start with "x-") stays
    assert sorted(p.name for p in dst.iterdir()) == ["a-train-000000.bin", "a-train-000000.idx.npy", "a-train-000000.json",
                                                      "x-y-train-000000.bin", "x-y-train-000000.json"]
    assert r["files"] == 5
    assert M.shard_pack_id("x-y-train-000000.bin", ["train"]) == "x-y" and M.shard_pack_id("x-train-train-000003.idx.npy", ["train"]) == "x-train"
    assert M.shard_pack_id("heldout_v1.jsonl", ["train"]) is None
    M.stage(src, dst, ["validation"])
    assert (dst / "a-validation-000000.docs.parquet").exists()
    h = tmp_path / "heldout"
    h.mkdir()
    (h / "heldout_v1.jsonl").write_text("{}")
    M.stage(h, tmp_path / "hl", None)
    assert (tmp_path / "hl" / "heldout_v1.jsonl").exists()


def test_publish_writes_the_manifest_last(M, monkeypatch, tmp_path):
    local = tmp_path / "run"
    (local / "eval").mkdir(parents=True)
    for rel in ("model.pt", "metrics.jsonl", "eval/h1_docs.csv", "run_manifest.json"):
        (local / rel).write_text("x")
    order = []
    real = M.shutil.copyfile
    monkeypatch.setattr(M.shutil, "copyfile", lambda a, b: (order.append(Path(b).name), real(a, b))[1])
    M.volume.commit = lambda: order.append("commit")
    M._publish(local, tmp_path / "final")
    assert order[-2:] == ["run_manifest.json", "commit"] and "run_manifest.json" not in order[:-2]


def test_the_file_imports_inside_the_container():
    """Modal copies this file to /root/modal_app.py in the container and imports it there (HERE has one parent)."""
    fake = MagicMock()
    fake.is_local.return_value = False
    fake.App.return_value.function = lambda **kw: (lambda f: f)
    fake.App.return_value.local_entrypoint = lambda: (lambda f: f)
    saved = sys.modules.get("modal")
    sys.modules["modal"] = fake
    try:
        g = {"__file__": "/root/modal_app.py", "__name__": "modal_app_in_container"}
        exec(compile((PROXY / "modal_app.py").read_text(), "/root/modal_app.py", "exec"), g)
        assert str(g["REPO"]) == g["REMOTE_REPO"] == "/root/repo"
    finally:
        if saved is not None:
            sys.modules["modal"] = saved
        else:
            sys.modules.pop("modal", None)


SHA = "ab12cd34" + "0" * 56  # sha256 of the weight file on the (fake) Volume


def test_doc_weights_in_main_and_run_arm(M, monkeypatch, capsys):
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: SHA if name == "d5.csv" else None)
    seen = []
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: (seen.append(arm), set())[1])
    fn = fake_fn([{"arm": "B0+d5-ab12cd34", "seed": 1234, "h1_bpb": 1.0}])
    plain = fn.starmap
    fn.starmap = MagicMock(side_effect=plain)  # records the job tuples
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, doc_weights="d5.csv")
    assert seen == ["B0+d5-ab12cd34"]  # its own run folder, named by the file's hash too: a finished plain B0 does not make the D5 run "complete"
    jobs = fn.starmap.call_args[0][0]
    assert jobs == [("B0", 1234, 1_000_000, True, 0, "d5.csv")]
    with pytest.raises(SystemExit, match="not on the Volume"):
        M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, doc_weights="other.csv")
    for bad in ("../x.csv", "a/b.csv", "w.txt"):
        with pytest.raises(SystemExit, match="plain|file name"):
            M.check_doc_weights_name(bad)
    assert M.check_doc_weights_name("") == "" and M.doc_weights_label("B0") == "B0"
    assert M.doc_weights_label("B0", "d5.csv", SHA) == "B0+d5-ab12cd34"
    with pytest.raises(ValueError, match="sha256"):
        M.doc_weights_label("B0", "d5.csv")
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)  # without the option the jobs end in ""
    assert fn.starmap.call_args[0][0] == [("B0", 1234, 1_000_000, True, 0, "")]


def test_stage_copies_train_docs_parquet_only_when_asked(M, tmp_path):
    src = tmp_path / "vol"
    src.mkdir()
    for name in ("a-train-000000.bin", "a-train-000000.docs.parquet", "a-validation-000000.docs.parquet"):
        (src / name).write_bytes(b"1")
    M.stage(src, tmp_path / "off", ["train"])
    assert sorted(p.name for p in (tmp_path / "off").iterdir()) == ["a-train-000000.bin"]
    M.stage(src, tmp_path / "on", ["train"], train_docs=True)
    assert sorted(p.name for p in (tmp_path / "on").iterdir()) == ["a-train-000000.bin", "a-train-000000.docs.parquet"]


def test_run_arm_passes_the_staged_file_to_train_proxy(M, monkeypatch, tmp_path):
    vol, local = tmp_path / "vol", tmp_path / "local"
    (vol / "doc_weights").mkdir(parents=True)
    (vol / "doc_weights" / "d5.csv").write_text("doc_id,weight\n")
    sha8 = hashlib.sha256(b"doc_id,weight\n").hexdigest()[:8]
    monkeypatch.setattr(M, "VOL_PATH", str(vol))
    monkeypatch.setattr(M, "LOCAL", local)
    cmds, prep = [], {}
    monkeypatch.setattr(M, "_run", lambda cmd: cmds.append(cmd))
    monkeypatch.setattr(M, "_prepare", lambda w, v, train_docs=False: prep.update(train_docs=train_docs) or {})
    monkeypatch.setattr(M, "_publish", lambda *a, **k: None)
    monkeypatch.setattr(M, "volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    monkeypatch.setattr(M.json, "loads", lambda s: {"pooled": {"bpb": 1.0}})
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: "x")
    r = M.run_arm("B0", 1234, 1000, True, 0, "d5.csv")
    train = cmds[0]
    assert train[train.index("--doc-weights") + 1] == str(local / "doc_weights" / "d5.csv") and (local / "doc_weights" / "d5.csv").exists()
    assert prep["train_docs"] is True and r["arm"] == f"B0+d5-{sha8}"
    assert str(local / "out" / f"B0+d5-{sha8}" / "s1234") in train
    cmds.clear()
    M.run_arm("B0", 1234, 1000, True, 0)
    assert "--doc-weights" not in cmds[0] and prep["train_docs"] is False


def test_label_and_manifest_arm_agree_and_a_changed_file_is_another_arm(M, tmp_path):
    import common
    f = tmp_path / "d5.csv"
    f.write_text("doc_id,weight\na,0\n")
    sha = common.sha256_file(f)
    assert M.doc_weights_label("B0", "d5.csv", sha) == common.doc_weights_arm("B0", f, sha) == f"B0+d5-{sha[:8]}"
    assert M._sha256_of_file(f) == sha == M._sha256_of_chunks([b"doc_id,weight\n", b"a,0\n"])
    f.write_text("doc_id,weight\na,0.5\n")  # same name, new content
    assert M.doc_weights_label("B0", "d5.csv", common.sha256_file(f)) != M.doc_weights_label("B0", "d5.csv", sha)


def test_a_changed_file_of_the_same_name_does_not_reuse_the_old_results(M, monkeypatch, capsys):
    """The skip looks in the folder of the file's hash: runs finished under the old content are not found."""
    old, new = "11" * 32, "22" * 32
    done = {M.doc_weights_label("B0", "d5.csv", old) + "/s1234"}
    full = {"run_manifest.json", "eval/h1_summary.json", "eval/h2_summary.json"}
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: full if f"{arm}/s{seed}" in done else set())
    fn = fake_fn([{"arm": "x", "seed": 1234, "h1_bpb": 1.0}])
    fn.starmap = MagicMock(side_effect=fn.starmap)
    monkeypatch.setattr(M, "run_arm", fn)
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: old)
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, doc_weights="d5.csv")  # unchanged file: finished, skipped
    assert not fn.starmap.called and "B0+d5-11111111 s1234" in capsys.readouterr().out
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: new)  # re-uploaded under the same name
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, doc_weights="d5.csv")
    assert fn.starmap.call_args[0][0] == [("B0", 1234, 1_000_000, True, 0, "d5.csv")]


def test_upload_doc_weights_refuses_to_overwrite_a_different_file(M, monkeypatch, tmp_path, capsys):
    f = tmp_path / "d5.csv"
    f.write_text("doc_id,weight\na,0\n")
    local = M._sha256_of_file(f)
    puts = []
    batch = MagicMock()
    batch.__enter__.return_value.put_file = lambda src, dst: puts.append((src, dst))
    monkeypatch.setattr(M, "volume", SimpleNamespace(batch_upload=lambda force=False: batch))
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: "33" * 32)  # a different file of that name is on the Volume
    with pytest.raises(SystemExit, match="REFUSED.*different content"):
        M.upload_doc_weights(str(f))
    assert not puts
    M.upload_doc_weights(str(f), force=True)
    assert puts == [(str(f), "/doc_weights/d5.csv")] and "--force: overwriting" in capsys.readouterr().out
    puts.clear()
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: local)  # the same content: nothing to do
    M.upload_doc_weights(str(f))
    assert not puts and "already on the Volume" in capsys.readouterr().out
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: None)  # not there yet: uploaded
    M.upload_doc_weights(str(f))
    assert puts == [(str(f), "/doc_weights/d5.csv")]


def test_volume_doc_weights_sha_reads_the_volume_and_does_not_hide_errors(M, monkeypatch):
    entry = SimpleNamespace(path="doc_weights/d5.csv")
    vol = SimpleNamespace(listdir=lambda p: [entry], read_file=lambda p: iter([b"doc_id,weight\n", b"a,0\n"]))
    monkeypatch.setattr(M, "volume", vol)
    assert M._volume_doc_weights_sha("d5.csv") == hashlib.sha256(b"doc_id,weight\na,0\n").hexdigest()
    assert M._volume_doc_weights_sha("other.csv") is None

    def missing(p):
        raise FileNotFoundError(p)
    monkeypatch.setattr(M, "volume", SimpleNamespace(listdir=missing))
    assert M._volume_doc_weights_sha("d5.csv") is None  # no /doc_weights folder yet

    def broken(p):
        raise RuntimeError("network")
    monkeypatch.setattr(M, "volume", SimpleNamespace(listdir=broken))
    with pytest.raises(RuntimeError, match="network"):
        M._volume_doc_weights_sha("d5.csv")


def test_failed_list_names_the_doc_weights_label(M, monkeypatch, capsys):
    monkeypatch.setattr(M, "_volume_doc_weights_sha", lambda name: SHA)
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: set())
    monkeypatch.setattr(M, "run_arm", fake_fn([RuntimeError("OOM")]))
    with pytest.raises(SystemExit):
        M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000, doc_weights="d5.csv")
    out = capsys.readouterr().out
    assert "FAILED B0+d5-ab12cd34 seed 1234" in out and "failed: [('B0+d5-ab12cd34', 1234)]" in out


# ------------------------------------------------------------------------------------------------ reuse of a finished run (reuse.py)
FULL = {"run_manifest.json", "eval/h1_summary.json", "eval/h2_summary.json"}
H1_SHA, MODEL_SHA = "ab" * 32, "cd" * 32
TRAIN = {"a-train-000000": ("a", "11" * 32), "b-train-000000": ("b", "22" * 32)}
VAL = {"a-validation-000000": ("a", "33" * 32)}


class FakeVolume:
    """The Volume of one finished (arm, seed): reads of the run folder, the shard manifests and heldout_v1; every read is recorded."""

    def __init__(self, M, monkeypatch, arm="B0", seed=1234, tokens=1_000_000, doc_sha="", mutate=None):
        import reuse
        from common import P1536_SHA256
        mix = reuse.mix_identity(PROXY.parent / "weights" / f"{arm}.yaml")
        train = {k: v[1] for k, v in TRAIN.items()}
        steps = tokens // 16384
        self.manifest = {
            "args": {**reuse.TRAIN_DEFAULTS, "seed": seed, "tokens": tokens, "device": "cuda"}, "steps": steps, "step_tokens": 16384,
            "total_tokens": steps * 16384, "code_files_sha256": reuse.local_code_sha256(), "weights_sha256": mix["weights_sha256"],
            "lane_weights": mix["lane_weights"], "exclude_packs": [], "indic_split_sha256": None,
            "doc_weights": {"sha256": doc_sha} if doc_sha else None, "train_shards": len(train), "train_shard_manifests_sha256": train,
            "train_shard_set_sha256": reuse.set_sha256(train), "tokenizer_sha256": P1536_SHA256, "torch": M._torch_pin() + "+cu132",
            "grad_clip": reuse.GRAD_CLIP, "optim_config": reuse.OPTIM_CONFIG, "model_sha256": MODEL_SHA}
        self.h1 = {"eval_file_sha256": H1_SHA, "seq_len": 1024, "checkpoint_sha256": MODEL_SHA}
        val = {k: v[1] for k, v in VAL.items()}
        self.h2 = {"val_shards": len(val), "val_shard_set_sha256": reuse.set_sha256(val), "checkpoint_sha256": MODEL_SHA}
        if mutate:
            mutate(self)
        self.reads = []
        base = f"/runs/{M.doc_weights_label(arm, 'x.csv' if doc_sha else '', doc_sha)}/s{seed}"
        self.files = {f"{base}/run_manifest.json": self.manifest, f"{base}/eval/h1_summary.json": self.h1, f"{base}/eval/h2_summary.json": self.h2}
        monkeypatch.setattr(M, "_volume_read", lambda path: (self.reads.append(path), json.dumps(self.files[path]).encode())[1])
        monkeypatch.setattr(M, "_volume_shard_manifests", lambda: (self.reads.append("/shards"), {"train": dict(TRAIN), "validation": dict(VAL)})[1])
        monkeypatch.setattr(M, "_volume_file_sha256", lambda path: (self.reads.append(path), H1_SHA)[1])


def real_check(M, monkeypatch):
    monkeypatch.setattr(M, "_reuse_differences", M.REAL_REUSE_DIFFERENCES)


def keys(diffs):
    return [k for k, _, _ in diffs]


def test_identical_finished_run_is_reused_and_nothing_is_launched(M, monkeypatch, capsys):
    real_check(M, monkeypatch)
    vol = FakeVolume(M, monkeypatch)
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: FULL)
    assert M._reuse_differences("B0", 1234, 1_000_000, "", "", FULL, True, {}) == []
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)
    out = capsys.readouterr().out
    assert not fn.with_options.called and "skipped, already complete" in out and "same identity" in out and "['B0 s1234']" in out
    assert "/shards" in vol.reads and "/heldout/heldout_v1.jsonl" in vol.reads  # read-only: manifests, summaries, shard manifests, the heldout file


def test_no_manifest_means_run_and_nothing_is_read(M, monkeypatch):
    real_check(M, monkeypatch)
    vol = FakeVolume(M, monkeypatch)
    assert M._reuse_differences("B0", 1234, 1_000_000, "", "", set(), True, {}) == []
    assert M._reuse_differences("B0", 1234, 1_000_000, "", "", {"eval/h1_summary.json", "model.pt"}, True, {}) == []  # killed before the manifest
    assert vol.reads == []


@pytest.mark.parametrize("what,mutate,tokens,expected_keys", [
    ("a code file", lambda v: v.manifest["code_files_sha256"].__setitem__("train_proxy.py", "0" * 64), 1_000_000, ["code.train_proxy.py"]),
    ("a config field", lambda v: v.manifest["args"].__setitem__("autocast", "none"), 1_000_000, ["config.autocast"]),
    ("the mix", lambda v: v.manifest["lane_weights"].__setitem__("code", 0.3), 1_000_000, ["mix.lane_weights.code"]),
    ("a shard", lambda v: v.manifest["train_shard_manifests_sha256"].__setitem__("a-train-000000", "ee" * 32), 1_000_000,
     ["shards.train_shard_manifests_sha256.a-train-000000"]),
    ("the token budget", lambda v: None, 2_000_000, ["config.steps", "config.tokens", "config.total_tokens"]),
    ("heldout_v1", lambda v: v.h1.__setitem__("eval_file_sha256", "ff" * 32), 1_000_000, ["eval.h1_file_sha256"]),
    ("the validation shards", lambda v: v.h2.__setitem__("val_shards", 5), 1_000_000, ["eval.h2_val_shards"])])
def test_a_changed_run_is_refused_with_the_key_named_and_nothing_launched(M, monkeypatch, capsys, what, mutate, tokens, expected_keys):
    real_check(M, monkeypatch)
    FakeVolume(M, monkeypatch, mutate=mutate)
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: FULL)
    monkeypatch.setattr(M, "_latest_probe_tok_s", lambda: None)  # a missing throughput must not be what stops the call: the refusal comes first
    got = M._reuse_differences("B0", 1234, tokens, "", "", FULL, True, {})
    assert sorted(keys(got)) == sorted(expected_keys)
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    with pytest.raises(SystemExit) as e:
        M.main(arms="B0", seeds="1234", tokens=tokens, tok_s=200_000)
    out = capsys.readouterr().out
    assert "REFUSED B0 s1234" in out and expected_keys[0] in out and "nothing on the Volume was changed or deleted" in str(e.value)
    assert not fn.with_options.called and "cost guard" not in out


def test_the_refusal_prints_old_and_new_values_with_short_hashes(M, monkeypatch, capsys):
    real_check(M, monkeypatch)
    FakeVolume(M, monkeypatch, mutate=lambda v: v.manifest["code_files_sha256"].__setitem__("model.py", "0123456789abcdef" * 4))
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: FULL)
    import reuse
    with pytest.raises(SystemExit):
        M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)
    out = capsys.readouterr().out
    assert f"code.model.py: 0123456789ab -> {reuse.local_code_sha256()['model.py'][:12]}" in out and "0123456789abcdef0123" not in out


def test_one_refused_run_stops_the_whole_call(M, monkeypatch, capsys):
    """B0 is fine and Cup was never run: still nothing is launched while any other (arm, seed) is refused."""
    real_check(M, monkeypatch)
    FakeVolume(M, monkeypatch, seed=1235, mutate=lambda v: v.manifest["args"].__setitem__("rows", 8))
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: FULL if (arm, seed) == ("B0", 1235) else set())
    fn = fake_fn([])
    monkeypatch.setattr(M, "run_arm", fn)
    with pytest.raises(SystemExit):
        M.main(arms="B0,Cup", seeds="1234,1235", tokens=1_000_000, tok_s=200_000, dry_run=True)  # even a dry run reports it
    assert "REFUSED B0 s1235" in capsys.readouterr().out and not fn.with_options.called


def test_partial_folder_with_a_manifest_is_checked_and_without_one_runs_as_before(M, monkeypatch, capsys):
    real_check(M, monkeypatch)
    partial = {"run_manifest.json", "eval/h1_summary.json"}  # no H2 summary: not complete
    FakeVolume(M, monkeypatch)
    monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: partial)
    assert M._reuse_differences("B0", 1234, 1_000_000, "", "", partial, True, {}) == []  # same identity: the job runs again, as before
    fn = fake_fn([{"arm": "B0", "seed": 1234, "h1_bpb": 1.0}])
    monkeypatch.setattr(M, "run_arm", fn)
    M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)
    assert fn.with_options.called
    FakeVolume(M, monkeypatch, mutate=lambda v: v.manifest["args"].__setitem__("seq_len", 512))  # manifest of other settings, eval not finished
    got = M._reuse_differences("B0", 1234, 1_000_000, "", "", {"run_manifest.json"}, True, {})
    assert keys(got) == ["config.seq_len"] and "eval.h1_file_sha256" not in keys(got)  # only what is recorded is compared
    with pytest.raises(SystemExit):
        monkeypatch.setattr(M, "_volume_run_files", lambda arm, seed: {"run_manifest.json"})
        M.main(arms="B0", seeds="1234", tokens=1_000_000, tok_s=200_000)


def test_no_h2_run_is_compared_on_h1_only_and_an_unreadable_manifest_is_refused(M, monkeypatch):
    real_check(M, monkeypatch)
    only_h1 = {"run_manifest.json", "eval/h1_summary.json"}
    FakeVolume(M, monkeypatch, mutate=lambda v: v.h2.__setitem__("val_shards", 5))
    assert M._reuse_differences("B0", 1234, 1_000_000, "", "", only_h1, False, {}) == []
    vol = FakeVolume(M, monkeypatch)
    vol.files["/runs/B0/s1234/run_manifest.json"] = "not json {"
    monkeypatch.setattr(M, "_volume_read", lambda path: b"not json {")
    got = M._reuse_differences("B0", 1234, 1_000_000, "", "", FULL, True, {})
    assert keys(got) == ["run_manifest.json"] and "unreadable" in got[0][1]


def test_doc_weights_run_is_compared_with_the_file_hash(M, monkeypatch):
    real_check(M, monkeypatch)
    sha = "5a" * 32
    FakeVolume(M, monkeypatch, doc_sha=sha)
    assert M._reuse_differences("B0", 1234, 1_000_000, "x.csv", sha, FULL, True, {}) == []
    FakeVolume(M, monkeypatch, doc_sha=sha, mutate=lambda v: v.manifest.__setitem__("doc_weights", {"sha256": "6b" * 32}))
    assert keys(M._reuse_differences("B0", 1234, 1_000_000, "x.csv", sha, FULL, True, {})) == ["doc_weights.sha256"]


def test_volume_shard_manifests_reads_only_shard_v1_manifests(M, monkeypatch):
    shard = lambda sid, split: json.dumps({"schema_version": "shard-v1", "shard_id": sid, "pack_id": sid.split("-")[0], "split": split}).encode()  # noqa: E731
    files = {"/shards/x/a-train-000000.json": shard("a-train-000000", "train"), "/shards/x/a-validation-000000.json": shard("a-validation-000000", "validation"),
             "/shards/x/a-train-000000.quality_report.json": b"{}", "/shards/x/a-train-000000.bin": b"\x00", "/shards/notes.json": b'{"x": 1}',
             "/shards/broken.json": b"{{"}
    monkeypatch.setattr(M, "volume", SimpleNamespace(listdir=lambda path, recursive=False: [SimpleNamespace(path=p.lstrip("/")) for p in files],
                                                     read_file=lambda path: iter([files[path]])))
    got = M._volume_shard_manifests()
    assert got == {"train": {"a-train-000000": ("a", hashlib.sha256(files["/shards/x/a-train-000000.json"]).hexdigest())},
                   "validation": {"a-validation-000000": ("a", hashlib.sha256(files["/shards/x/a-validation-000000.json"]).hexdigest())}}
