"""V7-PT-004: the packaged runner copy, its helpers and the top-level evidence aliases are generated from the pinned source, never copied by hand.

`package_assemble.py assemble` writes the runner (an exact copy, or the launcher into the pinned source), the helpers, the builder and the current
table and sidecar aliases from one source snapshot, and a manifest of their hashes. `verify` rejects a package whose copy or alias differs from it."""
import hashlib, json, pathlib, subprocess, sys
import pytest

A = pathlib.Path(__file__).resolve().parents[1]
ROOT = A.parents[2]
sys.path.insert(0, str(A))
import package_assemble as pa  # noqa: E402


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


@pytest.fixture
def current(tmp_path):
    """A current table and a sidecar built by this source's builder (what an assembled package aliases)."""
    table = tmp_path / "CHECK_TABLE_70_CURRENT.csv"
    table.write_text("check_id,status,requirement,evidence,evidence_level,linked_proof,source\nX-1,PASS,r,e,helper,,a.csv\n")
    side = tmp_path / "CHECK_TABLE_70_CURRENT.sidecar.json"
    side.write_text(json.dumps({"schema": "check-table-sidecar/1", "builder_sha256": sha(A / "build_table.py")}))
    return table, side


def test_the_generated_runner_copy_equals_the_pinned_source_runner(tmp_path, current):
    out = tmp_path / "pkg"
    manifest = pa.assemble(ROOT, out, *current)
    assert sha(out / "scripts/run_checks.py") == sha(A / "run_checks.py") == manifest["files"]["scripts/run_checks.py"]
    assert sha(out / "scripts/post_adapters.py") == sha(A / "post_adapters.py")
    assert sha(out / "checks/build_table.py") == sha(A / "build_table.py")


def test_the_top_level_aliases_are_byte_identical_to_the_current_table_and_sidecar(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current)
    assert (out / "CHECK_TABLE_70_EVIDENCE.csv").read_bytes() == current[0].read_bytes()
    assert (out / "CHECK_TABLE_70_EVIDENCE.sidecar.json").read_bytes() == current[1].read_bytes()


def test_the_launcher_variant_resolves_the_pinned_source_runner(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current, launcher=True)
    assert sha(out / "scripts/run_checks.py") == sha(A / "launch_checks.py")
    assert pa.verify(ROOT, out) == []
    r = subprocess.run([sys.executable, str(out / "scripts/run_checks.py"), "--source", str(ROOT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--shards" in r.stdout


def test_a_clean_assembly_verifies(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current)
    assert pa.verify(ROOT, out) == []


def test_verify_rejects_a_stale_runner_a_stale_alias_and_a_stale_helper(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current)
    (out / "scripts/run_checks.py").write_bytes((A / "run_checks.py").read_bytes() + b"\n# older\n")
    (out / "CHECK_TABLE_70_EVIDENCE.csv").write_text("old\n")
    (out / "checks/build_table.py").write_text("# stale\n")
    bad = {m["file"] for m in pa.verify(ROOT, out)}
    assert bad == {"scripts/run_checks.py", "CHECK_TABLE_70_EVIDENCE.csv", "checks/build_table.py"}


def test_verify_rejects_a_missing_file_and_an_unmanifested_runner_copy(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current)
    (out / "scripts/post_adapters.py").unlink()
    (out / "old").mkdir()
    (out / "old/run_checks.py").write_text("# an older copy somewhere else in the package\n")
    bad = {m["file"] for m in pa.verify(ROOT, out)}
    assert "scripts/post_adapters.py" in bad and "old/run_checks.py" in bad


def test_assembly_refuses_a_sidecar_built_by_another_builder(tmp_path, current):
    table, side = current
    side.write_text(json.dumps({"schema": "check-table-sidecar/1", "builder_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="builder"):
        pa.assemble(ROOT, tmp_path / "pkg", table, side)


def test_assembly_refuses_a_table_that_is_not_a_table_and_a_sidecar_without_a_builder_hash(tmp_path, current):
    table, side = current
    side.write_text(json.dumps({"schema": "check-table-sidecar/1"}))
    with pytest.raises(SystemExit, match="builder"):
        pa.assemble(ROOT, tmp_path / "pkg", table, side)


def test_assembly_never_writes_into_an_existing_non_empty_folder(tmp_path, current):
    out = tmp_path / "pkg"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(SystemExit, match="empty"):
        pa.assemble(ROOT, out, *current)
    assert (out / "keep.txt").read_text() == "x"


def test_the_command_line_assembles_and_verifies(tmp_path, current):
    out = tmp_path / "pkg"
    r = subprocess.run([sys.executable, str(A / "package_assemble.py"), "assemble", "--source", str(ROOT), "--out", str(out),
                        "--table", str(current[0]), "--sidecar", str(current[1])], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    v = subprocess.run([sys.executable, str(A / "package_assemble.py"), "verify", "--source", str(ROOT), "--package", str(out)], capture_output=True, text=True)
    assert v.returncode == 0
    (out / "scripts/run_checks.py").write_text("# stale\n")
    v = subprocess.run([sys.executable, str(A / "package_assemble.py"), "verify", "--source", str(ROOT), "--package", str(out)], capture_output=True, text=True)
    assert v.returncode == 2 and "scripts/run_checks.py" in v.stdout
