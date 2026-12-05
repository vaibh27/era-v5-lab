"""Tests for time_writers.py, the timing step for stages.shards.workers: tiny made-up packs, the real run_shards.py and
shard_writer.py with G6's baseline tokenizer (--any-tokenizer), as in test_run_shards.py.

  python -m pytest teams/01-data-a/shards/tests/test_time_writers.py
"""
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_run_shards as trs  # noqa: E402  (its fixtures run4 and table4; also puts shards/ and pipeline/ on the path)
from test_run_shards import fork_children, run4, table4  # noqa: E402,F401  (fixtures)
import time_writers as tw  # noqa: E402


def timing(run, table, work, *extra):
    return tw.main(["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(trs.BASE),
                    *trs.baseline_spec_argv(trs.BASE), "--any-tokenizer", "--pack-table", str(table), "--work-dir", str(work), *extra])


def test_it_prints_tokens_per_second_for_each_number_of_writers_and_the_shards_are_the_same(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    work = tmp_path / "timing"
    assert timing(run4, table4, work, "--workers", "1", "2", "4") == 0
    printed = capsys.readouterr().out
    assert "shards for every count: identical" in printed and "to be taken from it" in printed
    report = json.loads((work / "timing.json").read_text(encoding="utf-8"))
    rows = report["rows"]
    assert [r["workers"] for r in rows] == [1, 2, 4] and report["identical_shards"] is True
    assert {r["tokens"] for r in rows} == {rows[0]["tokens"]} and rows[0]["tokens"] > 0   # 4 packs x 2 train parts x 3 docs
    assert all(r["parts_written"] == 8 and r["exit_code"] == 0 for r in rows)
    for r in rows:
        assert r["tokens_per_second"] == round(r["tokens"] / r["wall_seconds"])
        assert r["tokens_per_second_per_writer"] == round(r["tokens"] / r["wall_seconds"] / r["workers"])
        assert r["peak_bound_mib"] == round(r["workers"] * r["peak_writer_mib"])
    assert [line.split()[0] for line in printed.splitlines() if line.split()[:1] in (["1"], ["2"], ["4"])] == ["1", "2", "4"]
    assert not any(p.is_dir() for p in work.iterdir())     # the shards are deleted once compared


def test_keep_leaves_each_count_in_its_own_folder_and_the_threads_setting_is_restored(run4, table4, tmp_path, monkeypatch):
    monkeypatch.setenv(tw.THREADS, "3")
    work = tmp_path / "timing"
    assert timing(run4, table4, work, "--workers", "1", "2", "--keep", "--pack", "pk-a") == 0
    assert sorted(p.name for p in work.iterdir() if p.is_dir()) == ["w1", "w2"]
    assert all((work / f"w{n}" / "pk-a-train-000000.bin").is_file() for n in (1, 2))
    assert not (work / "w1" / "pk-b-train-000000.bin").exists()      # --pack reached run_shards.py
    assert tw.os.environ[tw.THREADS] == "3"


def test_threads_option_sets_the_variable_for_every_count_and_puts_it_back(run4, table4, tmp_path, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    seen = []
    real = tw.run_shards.main
    monkeypatch.setattr(tw.run_shards, "main", lambda argv: (seen.append(tw.os.environ.get(tw.THREADS)), real(argv))[1])
    assert timing(run4, table4, tmp_path / "t1", "--workers", "1", "2", "--threads", "1", "--pack", "pk-a") == 0
    assert seen == ["1", "1"] and tw.THREADS not in tw.os.environ
    seen.clear()
    assert timing(run4, table4, tmp_path / "t2", "--workers", "2", "--pack", "pk-a") == 0
    assert seen == [None]      # not set: run_shards.py chooses CPUs / workers, as the job does


def test_a_threads_value_in_the_environment_reaches_every_count_with_its_writer_count(run4, table4, tmp_path, monkeypatch):
    monkeypatch.setenv(tw.THREADS, "1")
    seen, real = [], tw.run_shards.main
    monkeypatch.setattr(tw.run_shards, "main",
                        lambda argv: (seen.append((tw.os.environ.get(tw.THREADS), argv[argv.index("--workers") + 1])), real(argv))[1])
    assert timing(run4, table4, tmp_path / "t", "--workers", "1", "2", "--pack", "pk-a") == 0
    assert seen == [("1", "1"), ("1", "2")] and tw.os.environ[tw.THREADS] == "1"


def test_a_folder_that_exists_and_bad_counts_are_refused(run4, table4, tmp_path):
    (tmp_path / "timing" / "w2").mkdir(parents=True)
    with pytest.raises(SystemExit, match="w2 exists already"):
        timing(run4, table4, tmp_path / "timing", "--workers", "1", "2", "--pack", "pk-a")
    for bad in (("--workers", "0"), ("--workers", "2", "2")):
        with pytest.raises(SystemExit, match="different whole numbers"):
            timing(run4, table4, tmp_path / "other", *bad)
    with pytest.raises(SystemExit, match="set by this script"):
        timing(run4, table4, tmp_path / "other", "--workers", "1", "--no-verify")


def test_shards_that_differ_between_counts_make_it_fail(run4, table4, tmp_path, capsys, monkeypatch):
    real = tw.run_shards.main
    calls = []

    def spoil(argv):
        code = real(argv)
        calls.append(code)
        if len(calls) == 2:                                 # the second count's output differs by one byte
            out = Path(argv[argv.index("--out") + 1])
            with (out / "pk-a-train-000000.bin").open("ab") as f:
                f.write(b"\0")
        return code
    monkeypatch.setattr(tw.run_shards, "main", spoil)
    assert timing(run4, table4, tmp_path / "timing", "--workers", "1", "2", "--pack", "pk-a") == 1
    assert "shards for every count: DIFFERENT" in capsys.readouterr().out


def test_a_count_that_writes_nothing_fails(run4, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tw, "cpus", lambda: (None, 4))      # macOS has no sched_getaffinity
    table = tmp_path / "only_pk_b.json"
    table.write_text(json.dumps({"packs": {"pk-b": trs.TABLE4["packs"]["pk-b"]}}), encoding="utf-8")
    assert timing(run4, table, tmp_path / "timing", "--workers", "1", "--pack", "pk-a") == 1     # pk-a has no table row: skipped
    out, err = capsys.readouterr()
    assert "failed or wrote no tokens" in err
    assert "no shards to compare" in out and "identical" not in out      # nothing was written, so nothing was compared
    assert "may use: n/a;" in out and "None" not in out.splitlines()[0]


# TK's points on #1242: how many writers really run, and the container's CPU limit

def jobs_run(summary):
    """The (split folder, pack) jobs run_shards.py really ran: the parts it wrote, left empty or failed, grouped."""
    return {tuple(name.split("/")[:2]) for name, e in summary["parts"].items() if e["status"] not in ("not_sharded", "skipped")}


@pytest.mark.parametrize("extra", [(), ("--pack", "pk-a"), ("--pack", "pk-a", "--pack", "pk-c"), ("--split", "all"),
                                   ("--split", "validation"), ("--split", "all", "--pack", "pk-a"), ("--pack", "pk-zzz")])
def test_the_job_count_is_what_run_shards_really_runs(run4, table4, tmp_path, extra):
    """One job per (split folder, pack): the same number run_shards.py makes, checked against its own summary."""
    passthrough = ["--pack-table", str(table4), *extra]
    code = trs.rs.main(["--input", str(run4 / "final"), "--manifest", str(run4 / "pipeline_manifest.json"), "--tokenizer", str(trs.BASE),
                        *trs.baseline_spec_argv(trs.BASE), "--any-tokenizer", "--out", str(tmp_path / "o"), "--no-verify", *passthrough]) if "pk-zzz" not in extra else None
    if code is None:                                    # nothing to run: run_shards.py exits, there are no jobs
        assert tw.count_jobs(run4 / "final", passthrough) == 0
        return
    summary = json.loads((tmp_path / "o" / "shards_summary.json").read_text(encoding="utf-8"))
    assert tw.count_jobs(run4 / "final", passthrough) == len(jobs_run(summary))


def test_a_pack_with_no_row_in_the_table_gets_no_writer(run4, tmp_path):
    table = tmp_path / "only_b.json"
    table.write_text(json.dumps({"packs": {"pk-b": trs.TABLE4["packs"]["pk-b"]}}), encoding="utf-8")
    assert tw.count_jobs(run4 / "final", ["--pack-table", str(table)]) == 1          # pk-a, pk-c, pk-d are skipped
    assert tw.count_jobs(run4 / "final", ["--pack-table", str(table), "--split", "all"]) == 1


def test_more_writers_than_jobs_is_recorded_as_the_concurrency_and_the_rate_per_writer_divides_by_it(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    work = tmp_path / "timing"
    assert timing(run4, table4, work, "--workers", "2", "8", "16") == 0         # 4 packs, train only: 4 jobs
    out, err = capsys.readouterr()
    report = json.loads((work / "timing.json").read_text(encoding="utf-8"))
    rows = report["rows"]
    assert report["jobs"] == 4 and report["counts_above_jobs"] == [8, 16]
    assert [(r["workers"], r["jobs"], r["concurrency"]) for r in rows] == [(2, 4, 2), (8, 4, 4), (16, 4, 4)]
    for r in rows:                                                              # by the writers that ran, not by N
        assert r["tokens_per_second_per_writer"] == round(r["tokens"] / r["wall_seconds"] / r["concurrency"])
        assert r["peak_bound_mib"] == round(r["concurrency"] * r["peak_writer_mib"])
    assert "WARNING" in err and "at most 4 writer(s)" in err and "8 16" in err and "at least 16 jobs" in err
    assert "WARNING: the rows for workers [8, 16]" in err
    assert sum("<- only 4 job(s)" in l for l in out.splitlines()) == 2        # the rows for 8 and 16
    assert "<- only" not in next(l for l in out.splitlines() if l.split()[:2] == ["2", "2"])      # N = 2 is within the 4 jobs


def test_no_warning_when_every_count_fits_in_the_jobs(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(tw.THREADS, raising=False)
    assert timing(run4, table4, tmp_path / "timing", "--workers", "1", "4", "--split", "all") == 0     # 5 jobs
    out, err = capsys.readouterr()
    assert "WARNING" not in err and "<- only" not in out
    report = json.loads((tmp_path / "timing" / "timing.json").read_text(encoding="utf-8"))
    assert report["jobs"] == 5 and report["counts_above_jobs"] == [] and [r["concurrency"] for r in report["rows"]] == [1, 4]


def test_strict_refuses_before_writing_anything_when_a_count_is_above_the_jobs(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tw.run_shards, "main", lambda argv: pytest.fail("run_shards.py must not run"))
    with pytest.raises(SystemExit) as stop:
        timing(run4, table4, tmp_path / "timing", "--workers", "1", "8", "--pack", "pk-a", "--strict")
    assert stop.value.code == 2 and "WARNING" in capsys.readouterr().err
    assert not (tmp_path / "timing").exists()                                   # nothing was made
    # within the jobs, --strict goes on
    monkeypatch.undo()
    assert timing(run4, table4, tmp_path / "ok", "--workers", "1", "4", "--strict") == 0


def readme_slice_command():
    """The shell lines the job README gives for the slice (the block that starts with RUN=)."""
    text = (HERE.parent.parent / "jobs" / "2026-11-19-first-training" / "README.md").read_text(encoding="utf-8")
    block = text[text.index("RUN=<run"):].split("```")[0]
    return block.replace("<run, as an absolute path>", "${RUN_UNDER_TEST}", 1)


def test_the_slice_the_job_readme_gives_is_one_job_for_each_pack_and_times_with_strict(run4, table4, tmp_path, monkeypatch):
    """Runs the README's own shell lines on a made-up run: the first part of every pack and its sidecar, linked, as --input."""
    import subprocess
    monkeypatch.delenv(tw.THREADS, raising=False)
    work = tmp_path / "w"
    work.mkdir()
    subprocess.run(["bash", "-c", "set -e\n" + readme_slice_command()], cwd=work, check=True,
                   env={**os.environ, "RUN_UNDER_TEST": str(run4.resolve())})
    sliced = work / "slice"
    assert sorted(p.relative_to(sliced).as_posix() for p in sliced.rglob("*") if p.is_symlink()) == \
        sorted(f"{d}/{n}" for d in ("heldout/pk-a", "train/pk-a", "train/pk-b", "train/pk-c", "train/pk-d")
               for n in ("part-00000.parquet", "part-00000.parquet.f2.json"))
    assert tw.count_jobs(sliced, ["--pack-table", str(table4), "--split", "all"]) == 5
    args = ["--input", str(sliced), "--manifest", str(run4 / "pipeline_manifest.json"), "--tokenizer", str(trs.BASE), *trs.baseline_spec_argv(trs.BASE), "--any-tokenizer",
            "--pack-table", str(table4), "--split", "all", "--work-dir", str(tmp_path / "timing"), "--workers", "1", "5", "--strict"]
    assert tw.main(args) == 0
    rows = json.loads((tmp_path / "timing" / "timing.json").read_text(encoding="utf-8"))["rows"]
    assert [(r["concurrency"], r["parts_written"]) for r in rows] == [(1, 5), (5, 5)]


def test_the_job_readme_command_for_the_timing_step_has_no_pack_and_is_strict():
    text = (HERE.parent.parent / "jobs" / "2026-11-19-first-training" / "README.md").read_text(encoding="utf-8")
    command = text[text.index("time_writers.py --input"):].split("```")[0]
    assert "--strict" in command and " --pack " not in command and "--split all" in command


@pytest.mark.parametrize("files, want", [
    ({"cpu.max": "200000 100000\n"}, (2.0, "cpu.max")),
    ({"cpu.max": "150000 100000\n"}, (1.5, "cpu.max")),
    ({"cpu.max": "max 100000\n"}, ("max", "cpu.max")),
    ({"cpu.max": "50000\n"}, (0.5, "cpu.max")),                                   # period left out: the kernel's default 100000
    ({"cpu/cpu.cfs_quota_us": "400000\n", "cpu/cpu.cfs_period_us": "100000\n"}, (4.0, "cpu.cfs_quota_us")),
    ({"cpu,cpuacct/cpu.cfs_quota_us": "-1\n", "cpu,cpuacct/cpu.cfs_period_us": "100000\n"}, ("max", "cpu.cfs_quota_us")),
    ({}, (None, "none found")),
    ({"cpu.max": "garbage\n"}, (None, "cpu.max (unreadable)")),
    ({"cpu/cpu.cfs_quota_us": "x\n", "cpu/cpu.cfs_period_us": "100000\n"}, (None, "cpu.cfs_quota_us (unreadable)")),
])
def test_the_cgroup_cpu_limit_is_read_from_v2_or_v1_files(tmp_path, files, want):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert tw.cgroup_cpu_limit(tmp_path) == want
    assert tw.cgroup_cpu_limit(tmp_path / "missing") == (None, "none found")


def test_the_limit_is_printed_recorded_and_warned_about_when_below_the_cpus(run4, table4, tmp_path, capsys, monkeypatch):
    (tmp_path / "cg").mkdir()
    (tmp_path / "cg" / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    monkeypatch.setattr(tw, "CGROUP_ROOT", tmp_path / "cg")
    monkeypatch.setattr(tw, "cpus", lambda: (64, 64))                           # the host's count, as in a pod
    monkeypatch.delenv(tw.THREADS, raising=False)
    assert timing(run4, table4, tmp_path / "t1", "--workers", "1", "--pack", "pk-a") == 0
    out, err = capsys.readouterr()
    assert "cgroup CPU limit: 2.0 vCPU (cpu.max)" in out.splitlines()[0]
    assert "limited to 2.0 vCPU but reports 64 CPUs" in err and "RAYON_NUM_THREADS or --threads" in err
    report = json.loads((tmp_path / "t1" / "timing.json").read_text(encoding="utf-8"))
    assert report["cgroup_vcpu_limit"] == 2.0 and report["cgroup_limit_source"] == "cpu.max"
    # the variable set by the caller, or --threads: no warning
    monkeypatch.setenv(tw.THREADS, "2")
    assert timing(run4, table4, tmp_path / "t2", "--workers", "1", "--pack", "pk-a") == 0
    assert "limited to" not in capsys.readouterr().err
    monkeypatch.delenv(tw.THREADS)
    assert timing(run4, table4, tmp_path / "t3", "--workers", "1", "--pack", "pk-a", "--threads", "2") == 0
    assert "limited to" not in capsys.readouterr().err


def test_no_limit_and_no_file_say_so_and_do_not_warn(run4, table4, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tw, "cpus", lambda: (8, 8))
    monkeypatch.delenv(tw.THREADS, raising=False)
    for text, line, source in (("max 100000\n", "none (cpu quota is max)", "cpu.max"), (None, "n/a (none found)", None)):
        cg = tmp_path / f"cg{text is None}"
        cg.mkdir()
        if text:
            (cg / "cpu.max").write_text(text, encoding="utf-8")
        monkeypatch.setattr(tw, "CGROUP_ROOT", cg)
        assert timing(run4, table4, tmp_path / f"t{text is None}", "--workers", "1", "--pack", "pk-a") == 0
        out, err = capsys.readouterr()
        assert f"cgroup CPU limit: {line}" in out.splitlines()[0] and "limited to" not in err


def test_the_job_readme_says_to_set_the_threads_explicitly_when_the_quota_is_below_the_cpus():
    text = (HERE.parent.parent / "jobs" / "2026-11-19-first-training" / "README.md").read_text(encoding="utf-8")
    assert "cpu.max" in text and "cpu.cfs_quota_us" in text and "set `RAYON_NUM_THREADS` (or give `--threads`) explicitly" in text


def test_the_warning_does_not_suggest_split_all_when_it_is_given():
    assert tw.split_all(["--split", "all"]) and tw.split_all(["--split=all"])
    assert not tw.split_all(["--split", "train"]) and not tw.split_all([])
