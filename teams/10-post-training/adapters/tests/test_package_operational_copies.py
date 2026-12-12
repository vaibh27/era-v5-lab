"""V9-PK-004: the operational script copies of a package (08_run_scripts) and their checksum list are GENERATED from the pinned source with an explicit
path mapping, and the assembly gate fails on a stale copy, whether or not the package's own checksum list was rewritten to agree with it.

Four of the eleven declared copies once shipped the previous revision and their own list was consistent with them, so checking the list alone
detected nothing. The source, the package copy and the list are now separate checks."""
import hashlib, json, pathlib, subprocess, sys
import pytest

A = pathlib.Path(__file__).resolve().parents[1]
ROOT = A.parents[2]
sys.path.insert(0, str(A))
import package_assemble as pa  # noqa: E402

MAPPING = json.loads((A / "operational_copies.json").read_text())
COPIES = MAPPING["copies"]
DIR = MAPPING["directory"]


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


@pytest.fixture
def current(tmp_path):
    table = tmp_path / "T.csv"
    table.write_text("check_id,status,requirement,evidence,evidence_level,linked_proof,source\nX-1,PASS,r,e,helper,,a.csv\n")
    side = tmp_path / "T.sidecar.json"
    side.write_text(json.dumps({"schema": "check-table-sidecar/1", "builder_sha256": sha(A / "build_table.py")}))
    return table, side


@pytest.fixture
def pkg(tmp_path, current):
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current)
    return out


def test_the_mapping_names_eleven_unique_copies_and_every_source_exists():
    assert len(COPIES) == 11 and len(set(COPIES)) == 11
    for name, rel in COPIES.items():
        assert (ROOT / rel).is_file() and pathlib.Path(rel).name == name, (name, rel)


def test_assembly_generates_every_copy_byte_for_byte_from_the_pinned_source(pkg):
    for name, rel in COPIES.items():
        assert sha(pkg / DIR / name) == sha(ROOT / rel), name


def test_the_checksum_list_is_generated_from_the_source_and_names_no_branch(pkg):
    text = (pkg / DIR / "HASHES_OF_MAIN_COPIES.txt").read_text()
    lines = [l for l in text.splitlines() if l and not l.startswith("These files")]
    assert sorted(lines) == sorted(f"{sha(ROOT / rel)}  {name}" for name, rel in COPIES.items())
    assert "integration" not in text.lower() and "branch" not in text.lower()


def test_a_clean_package_verifies(pkg):
    assert pa.verify(ROOT, pkg) == []


@pytest.mark.parametrize("name", sorted(COPIES))
def test_a_stale_copy_fails_the_gate_for_each_of_the_eleven(pkg, name):
    (pkg / DIR / name).write_bytes((ROOT / COPIES[name]).read_bytes() + b"\n# previous revision\n")
    bad = pa.verify(ROOT, pkg)
    assert {(m["file"], m["kind"]) for m in bad} >= {(f"{DIR}/{name}", "copy")}
    assert next(m for m in bad if m["file"] == f"{DIR}/{name}")["source_sha256"] == sha(ROOT / COPIES[name])


@pytest.mark.parametrize("name", ["mac_upload_and_readback.sh", "transfer_tools.py", "verify_second_pack.py", "readback_check.py"])
def test_a_stale_copy_with_a_rewritten_consistent_checksum_list_still_fails(pkg, name):
    """The reviewer's case: the package's own list agrees with the stale file, so the list alone says nothing."""
    stale = (ROOT / COPIES[name]).read_bytes() + b"\n# previous revision\n"
    (pkg / DIR / name).write_bytes(stale)
    listing = pkg / DIR / "HASHES_OF_MAIN_COPIES.txt"
    listing.write_text("\n".join(f"{hashlib.sha256(stale).hexdigest() if n == name else sha(ROOT / r)}  {n}" for n, r in sorted(COPIES.items())) + "\n")
    kinds = {(m["file"], m["kind"]) for m in pa.verify(ROOT, pkg)}
    assert (f"{DIR}/{name}", "copy") in kinds and (f"{DIR}/HASHES_OF_MAIN_COPIES.txt", "list") in kinds


def test_a_checksum_list_that_does_not_match_the_source_fails_even_when_every_copy_is_current(pkg):
    (pkg / DIR / "HASHES_OF_MAIN_COPIES.txt").write_text("0" * 64 + "  mac_upload_and_readback.sh\n")
    assert {(m["file"], m["kind"]) for m in pa.verify(ROOT, pkg)} == {(f"{DIR}/HASHES_OF_MAIN_COPIES.txt", "list")}


def test_a_missing_copy_and_a_missing_list_fail(pkg):
    (pkg / DIR / "s3_put.sh").unlink()
    (pkg / DIR / "HASHES_OF_MAIN_COPIES.txt").unlink()
    got = {(m["file"], m["kind"]) for m in pa.verify(ROOT, pkg)}
    assert (f"{DIR}/s3_put.sh", "missing") in got and (f"{DIR}/HASHES_OF_MAIN_COPIES.txt", "missing") in got


def test_the_copied_wrapper_resolves_its_matching_helpers_and_a_stale_sibling_fails_beside_a_current_wrapper(pkg):
    wrapper = (pkg / DIR / "mac_upload_and_readback.sh").read_text()
    for helper in MAPPING["helper_resolution"]["mac_upload_and_readback.sh"]:
        assert helper in wrapper and sha(pkg / DIR / helper) == sha(ROOT / COPIES[helper])      # the sibling the wrapper resolves is the current one
    (pkg / DIR / "transfer_tools.py").write_text("# stale helper\n")
    got = pa.verify(ROOT, pkg)
    assert any(m["file"] == f"{DIR}/transfer_tools.py" and m["kind"] == "copy" for m in got)
    assert any(m["kind"] == "helper" and "mac_upload_and_readback.sh" in m["problem"] for m in got)


def test_an_unmanifested_copy_of_an_operational_script_elsewhere_in_the_package_fails(pkg):
    (pkg / "old").mkdir()
    (pkg / "old" / "verify_second_pack.py").write_text("# an older copy\n")
    assert any(m["file"] == "old/verify_second_pack.py" and m["kind"] == "unmanifested" for m in pa.verify(ROOT, pkg))


def test_assembly_refuses_when_a_mapped_source_file_is_missing(tmp_path, current):
    fake = tmp_path / "src"
    (fake / "teams/10-post-training/adapters").mkdir(parents=True)
    for n in ("run_checks.py", "post_adapters.py", "build_table.py", "launch_checks.py", "operational_copies.json"):
        (fake / "teams/10-post-training/adapters" / n).write_bytes((A / n).read_bytes())
    with pytest.raises(SystemExit, match="source"):
        pa.assemble(fake, tmp_path / "pkg", *current)


def test_the_command_line_assembles_verifies_and_fails_on_a_stale_copy(tmp_path, current):
    out = tmp_path / "pkg"
    cmd = [sys.executable, str(A / "package_assemble.py")]
    r = subprocess.run(cmd + ["assemble", "--source", str(ROOT), "--out", str(out), "--table", str(current[0]), "--sidecar", str(current[1])], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert subprocess.run(cmd + ["verify", "--source", str(ROOT), "--package", str(out)], capture_output=True, text=True).returncode == 0
    (out / DIR / "readback_check.py").write_text("# stale\n")
    v = subprocess.run(cmd + ["verify", "--source", str(ROOT), "--package", str(out)], capture_output=True, text=True)
    assert v.returncode == 2 and "readback_check.py" in v.stdout


def test_v10_ld001_one_package_root_verifies_as_extracted_with_no_file_moved(tmp_path, current):
    """The final archive has ONE root: the manifest at the root, the runner and aliases under 03_post_training, the operational copies in 08_run_scripts. The verifier returns 0 on
    that root as it is, and a stale copy or a missing alias still fails there."""
    out = tmp_path / "root"
    pa.assemble(ROOT, out, *current, checks_dir="03_post_training")
    assert (out / "PACKAGE_MANIFEST.json").is_file() and (out / "03_post_training" / "scripts" / "run_checks.py").is_file() and (out / DIR).is_dir()
    assert pa.verify(ROOT, out) == []
    (out / DIR / "transfer_tools.py").write_text("stale")
    assert any(b["kind"] == "copy" and b["file"].endswith("transfer_tools.py") for b in pa.verify(ROOT, out))
    (out / DIR / "transfer_tools.py").write_bytes((ROOT / COPIES["transfer_tools.py"]).read_bytes())
    (out / "03_post_training" / "CHECK_TABLE_70_EVIDENCE.csv").unlink()
    assert any(b["kind"] == "missing" and "CHECK_TABLE_70_EVIDENCE.csv" in b["file"] for b in pa.verify(ROOT, out))


def test_v10_ld001_a_second_unmanifested_runner_copy_under_the_one_root_is_found(tmp_path, current):
    out = tmp_path / "root"
    pa.assemble(ROOT, out, *current, checks_dir="03_post_training")
    (out / "03_post_training" / "checks").mkdir(exist_ok=True)
    (out / "03_post_training" / "checks" / "run_checks.py").write_text("old")
    assert any(b["kind"] == "unmanifested" for b in pa.verify(ROOT, out))
