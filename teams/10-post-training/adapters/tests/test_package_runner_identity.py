"""V6-PT-004: the acceptance runner a package ships is the pinned source runner or a launcher into it, never an older copy.

An older copy unioned provenance fields across manifests, so two manifests each missing different mandatory fields gave a false PASS on DATA-06.
Every executable copy in a package is checked against the source by hash, a launcher resolves and verifies the source runner before running it, and
every raw receipt records the runner's own sha256 beside the source commit."""
import hashlib, importlib.util, json, pathlib, shutil, subprocess, sys
import pytest

A = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A))
import launch_checks as lc  # noqa: E402
import run_checks as rc  # noqa: E402


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def _shards(d):
    (d / "one.json").write_text(json.dumps({"schema_version": "shard-v1", "language": "en", "script": "Latn", "domain": "text"}))
    (d / "two.json").write_text(json.dumps({"schema_version": "shard-v1", "translation_provenance": "native", "programming_language": None}))
    return d


def test_two_individually_incomplete_manifests_fail_data_06_from_the_source_runner(tmp_path):
    rc.ARGS.shards = str(_shards(tmp_path))
    try:
        status, evidence = rc.CHECKS["DATA-06"]()
    finally:
        rc.ARGS.shards = None
    assert status == "FAIL" and "one.json" in evidence and "two.json" in evidence


def test_the_same_check_fails_through_the_launcher(tmp_path):
    runner = lc.load_runner(A.parents[2])                                             # the repository root: teams/10-post-training/adapters/run_checks.py
    runner.ARGS.shards = str(_shards(tmp_path))
    try:
        status, _ = runner.CHECKS["DATA-06"]()
    finally:
        runner.ARGS.shards = None
    assert status == "FAIL"


def test_the_launcher_resolves_the_pinned_source_runner_and_names_its_hash():
    runner = lc.load_runner(A.parents[2])
    assert pathlib.Path(runner.__file__).resolve() == (A / "run_checks.py").resolve()
    assert lc.runner_sha256(A.parents[2]) == sha(A / "run_checks.py")
    assert hasattr(runner, "evidence_columns") and hasattr(runner, "receipt")        # the current evidence-level and receipt interface


def test_the_launcher_refuses_a_missing_source_and_a_runner_that_is_not_the_expected_one(tmp_path):
    with pytest.raises(SystemExit, match="source"):
        lc.load_runner(tmp_path)
    with pytest.raises(SystemExit, match="sha256"):
        lc.load_runner(A.parents[2], expect_sha256="0" * 64)
    assert lc.load_runner(A.parents[2], expect_sha256=sha(A / "run_checks.py"))


def test_the_launcher_command_runs_the_source_runner(tmp_path):
    out = subprocess.run([sys.executable, str(A / "launch_checks.py"), "--source", str(A.parents[2]), "--shards", str(_shards(tmp_path)), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "--shards" in out.stdout


def test_every_raw_receipt_records_the_runner_and_helper_hashes():
    r = rc.receipt([{"check_id": "X", "status": "PASS", "evidence": "e", "evidence_level": "helper", "linked_proof": ""}], {}, commit="c" * 40)
    assert r["runner_sha256"] == sha(A / "run_checks.py")
    assert r["helpers_sha256"] == {"post_adapters.py": sha(A / "post_adapters.py"), "build_table.py": sha(A / "build_table.py")}
    assert r["source_commit"] == "c" * 40


def _package(tmp_path, runner_bytes=None, launcher=False):
    pkg = tmp_path / "pkg" / "03_post_training" / "scripts"
    pkg.mkdir(parents=True)
    if launcher:
        shutil.copy(A / "launch_checks.py", pkg / "run_checks.py")
    else:
        (pkg / "run_checks.py").write_bytes(runner_bytes if runner_bytes is not None else (A / "run_checks.py").read_bytes())
    shutil.copy(A / "post_adapters.py", pkg / "post_adapters.py")
    return tmp_path / "pkg"


def test_a_package_with_exact_copies_or_a_launcher_passes(tmp_path):
    assert lc.check_package(_package(tmp_path / "a"), A.parents[2]) == []
    assert lc.check_package(_package(tmp_path / "b", launcher=True), A.parents[2]) == []


def test_a_package_with_a_stale_copy_is_refused_naming_the_file_and_both_hashes(tmp_path):
    stale = (A / "run_checks.py").read_bytes() + b"\n# older copy\n"
    pkg = _package(tmp_path, runner_bytes=stale)
    bad = lc.check_package(pkg, A.parents[2])
    assert len(bad) == 1 and bad[0]["file"].endswith("run_checks.py")
    assert bad[0]["package_sha256"] == hashlib.sha256(stale).hexdigest() and bad[0]["source_sha256"] == sha(A / "run_checks.py")
    r = subprocess.run([sys.executable, str(A / "launch_checks.py"), "--check-package", str(pkg), "--source", str(A.parents[2])], capture_output=True, text=True)
    assert r.returncode == 2 and "run_checks.py" in r.stdout + r.stderr


def test_a_stale_scope_entry_is_still_rejected_and_the_released_table_still_regenerates(tmp_path):
    import build_table as bt
    d = A.parent / "results" / "check_table_70"
    scope = json.loads((d / "evidence_scope.json").read_text())
    scope["entries"][0]["source"] = "missing.csv"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(scope))
    with pytest.raises(ValueError, match="matches no row"):
        bt.build(d / "ERA_V5_POSTTRAINING_ACCEPTANCE_CHECKLIST_2026-12-07.csv", [d / f"checks_{n}_9dec.csv" for n in ("mac", "box", "pilot")], p)
