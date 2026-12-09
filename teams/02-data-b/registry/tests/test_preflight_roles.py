"""V2-PK-004: the preflight names its scope, checks the role's packages, hashes every dictionary payload and table file, and reports each artifact on its own."""
import hashlib
import json
import os
import pathlib
import stat
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import preflight as pf  # noqa: E402


def _dictionary(root, payload=b"payload"):
    root.mkdir()
    (root / "tables").mkdir()
    (root / "tables" / "a.bin").write_bytes(payload)
    body = {"dictionary_version": "t", "eos_token_id": 1, "files": {"tables/a.bin": {"bytes": len(payload), "sha256": hashlib.sha256(b"payload").hexdigest()}}}
    manifest = dict(body, dictionary_sha256=pf._digest(body))
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return manifest["dictionary_sha256"]


def test_a_manifest_alone_is_not_a_dictionary(tmp_path):
    pin = _dictionary(tmp_path / "d")
    assert pf.dictionary_status(tmp_path / "d", pin) == ("ok", [])
    (tmp_path / "d" / "tables" / "a.bin").unlink()
    st, why = pf.dictionary_status(tmp_path / "d", pin)
    assert st == "changed" and "missing" in why[0]
    (tmp_path / "d" / "tables" / "a.bin").write_bytes(b"other")
    assert "differs" in pf.dictionary_status(tmp_path / "d", pin)[1][0]
    manifest_only = tmp_path / "m"
    manifest_only.mkdir()
    (manifest_only / "MANIFEST.json").write_text(json.dumps({"dictionary_sha256": "e" * 64}))
    st, why = pf.dictionary_status(manifest_only, "e" * 64)
    assert st == "changed" and any("lists no payload files" in w for w in why) and any("not the digest" in w for w in why)


def test_the_byte_table_listing_must_name_files_that_hash_to_it(tmp_path, monkeypatch):
    d = tmp_path / "bt"
    d.mkdir()
    (d / "lengths.u8").write_bytes(b"abc")
    listing = d / "byte_table.sha256"
    listing.write_text(f"rows 3\n{hashlib.sha256(b'abc').hexdigest()}  lengths.u8\n")
    monkeypatch.setattr(pf, "BYTE_TABLE_PIN", pf.sha256(listing))
    assert pf.byte_table_status(d) == ("ok", [])
    (d / "lengths.u8").write_bytes(b"xyz")                       # altered payload, listing untouched
    st, why = pf.byte_table_status(d)
    assert st == "changed" and "lengths.u8" in why[0]
    assert pf.byte_table_status(None)[0] == "not_checked"


def test_the_encoder_needs_the_pinned_bytes_execute_permission_and_this_platform(tmp_path):
    f = tmp_path / "enc"
    f.write_bytes(b"\x7fELF" + b"0" * 8 if sys.platform == "linux" else b"\xcf\xfa\xed\xfe" + b"0" * 8)
    os.chmod(f, 0o644)
    pin = hashlib.sha256(f.read_bytes()).hexdigest()
    st, why = pf.encoder_status(str(f), pin)
    assert st == "changed" and "not executable" in why[0]
    os.chmod(f, 0o755)
    assert pf.encoder_status(str(f), pin) == ("ok", [])
    f.write_bytes(b"#!/bin/sh\n")
    assert any("not a" in w for w in pf.encoder_status(str(f), hashlib.sha256(b"#!/bin/sh\n").hexdigest())[1])


def test_a_role_fails_without_its_artifacts_and_the_scope_is_named(capsys, monkeypatch):
    rc = pf.main(["--role", "cpu-worker"])
    out = json.loads(capsys.readouterr().out)
    assert out["scope"] == "role:cpu-worker" and rc == 1
    assert any("required by role cpu-worker and not given" in p for p in out["artifact_problems"])
    pf.main([])
    assert json.loads(capsys.readouterr().out)["scope"] == "source-scan"


def test_a_missing_third_party_package_fails_the_role(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: None if n == "pyarrow" else real(n, *a, **k))
    assert any("needs pyarrow" in p for p in pf.role_import_problems("cpu-worker"))


def test_v3_pk007_sft_and_rl_need_the_encoder_and_the_import_scan_follows_local_modules(monkeypatch):
    assert "encoder" in pf.ROLES["sft"]["artifacts"] and "encoder" in pf.ROLES["rl"]["artifacts"]
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: None if n == "torch" else real(n, *a, **k))
    problems = pf.role_import_problems("rl")
    assert any("needs torch" in p for p in problems)
    assert len({p.split(":")[0] for p in problems}) > 1       # reported from more than the one entry file: the closure is scanned


# --- V4-PK-008: the sft role holds its learner, and every role has an environment file that names its imports ---

def test_the_sft_role_includes_the_native_learner_and_fails_without_torch(monkeypatch):
    assert "10-post-training/capstone/sft_job_v1.py" in pf.ROLES["sft"]["entries"]
    assert "10-post-training/capstone/sft_g5.py" in pf.ROLES["sft"]["entries"]
    assert "torch" in pf.role_closure("sft")[0]
    import importlib.util as iu
    real = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda n, *a, **k: None if n == "torch" else real(n, *a, **k))
    assert any("needs torch" in p for p in pf.role_import_problems("sft"))


@pytest.mark.parametrize("role", sorted(pf.ROLES))
def test_every_role_has_a_requirements_file_that_names_all_its_imports(role):
    assert pf.requirement_names(role) is not None
    assert pf.role_environment_problems(role) == []


def test_a_role_without_a_requirements_file_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "ENV_DIR", tmp_path)
    assert "not defined" in pf.role_environment_problems("sft")[0]


def test_a_requirements_file_that_omits_an_import_is_reported(monkeypatch, tmp_path):
    (tmp_path / "requirements-sft.txt").write_text("numpy\n")
    monkeypatch.setattr(pf, "ENV_DIR", tmp_path)
    assert any("torch" in p for p in pf.role_environment_problems("sft"))


def test_v5_pk003_the_function_level_import_of_the_cleaner_is_in_the_closure_and_ftfy_is_required(monkeypatch, tmp_path):
    pkgs, _ = pf.role_closure("cpu-worker")
    assert "ftfy" in pkgs, "the active English cleaner imports ftfy inside a function"
    assert pf.role_environment_problems("cpu-worker") == []
    f = tmp_path / "req.txt"
    f.write_text("\n".join(n for n in sorted(pf.requirement_names("cpu-worker")) if n != "ftfy"))
    monkeypatch.setattr(pf, "requirements_file", lambda role: f)
    assert any("ftfy" in p for p in pf.role_environment_problems("cpu-worker"))


def test_v5_pk003_an_import_guarded_by_import_error_is_optional(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("try:\n    import zstandard\nexcept ImportError:\n    zstandard = None\ndef f():\n    import ftfy\n    return ftfy\n")
    assert pf._module_level_imports(p) == ["ftfy"]


def test_v6_pk003_optional_packages_follow_the_selected_capability_in_both_gates(monkeypatch):
    assert pf.role_environment_problems("cpu-worker") == []                                  # dedup off: lean recipe passes
    assert any("pandas" in p for p in pf.role_environment_problems("cpu-worker", ("dedup",)))   # dedup on: its packages are required
    assert pf.role_environment_problems("rl") == []                                           # native samplers need no vllm
    pkgs, _ = pf.role_closure("rl")
    if "vllm" in pkgs:
        assert any("vllm" in p for p in pf.role_environment_problems("rl", ("vllm",)))
    seen = []
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: (seen.append(n), None)[1] if n in ("pandas", "scipy", "pygments", "vllm") else real(n, *a, **k))
    pf.role_import_problems("cpu-worker")
    assert not {"pandas", "scipy", "pygments"} & set(seen)                                    # the import gate skips them too
    pf.role_import_problems("cpu-worker", ("dedup",))
    assert {"pandas", "scipy", "pygments"} <= set(seen)


def test_v6_pk003_the_environment_receipt_records_versions_platform_and_entry_hashes():
    r = pf.environment_receipt("cpu-worker")
    assert r["schema"] == "environment-receipt/1" and r["python"] and r["platform"] and r["entry_sha256"]
    assert not set(r["packages"]) & {"pandas", "scipy", "pygments"}
