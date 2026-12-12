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


def test_v7_pk003_a_typo_or_a_role_mismatch_in_a_capability_is_refused():
    import preflight as pf
    assert pf.capability_problems("cpu-worker", ["dedup"]) == []
    assert any("unknown capability" in p for p in pf.capability_problems("cpu-worker", ["dedupp"]))
    assert any("not available for role" in p for p in pf.capability_problems("cpu-worker", ["vllm"]))
    assert pf.capability_problems("rl", ["vllm"]) == []


def test_v7_pk003_qualification_executes_a_tiny_route_and_the_receipt_says_so():
    import json
    import tempfile
    from pathlib import Path
    import preflight as pf
    ran = pf.qualify("cpu-worker", [])
    assert [n for n, _, _ in ran] == ["parquet write and read", "text fix"]
    assert all(ok for _, ok, _ in ran) or any("ModuleNotFoundError" in d for _, ok, d in ran if not ok)   # a missing package is reported, not hidden
    assert any(n.startswith("dedup") for n, _, _ in pf.qualify("cpu-worker", ["dedup"]))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.json"
        pf.main(["--role", "cpu-worker", "--qualify", "--receipt", str(out)])
        rec = json.loads(out.read_text())
        assert rec["discovery"] and "executed" in rec["qualification"]


# ---- V8-PK-004: the selected entrypoints and artifacts are executed and the final receipt binds the whole run --------------------------------------------
def _role_with(monkeypatch, tmp_path, body):
    import preflight as pf
    entry = tmp_path / "entry.py"
    entry.write_text(body)
    monkeypatch.setitem(pf.ROLES, "cpu-worker", {"entries": [str(entry)], "artifacts": ()})   # an absolute path: TEAMS / absolute is the absolute path
    return pf


def test_v8_pk004_a_deliberately_broken_selected_entrypoint_fails_the_qualification(monkeypatch, tmp_path):
    pf = _role_with(monkeypatch, tmp_path, "import a_module_that_does_not_exist_v8\n")
    ran = pf.entrypoint_checks("cpu-worker")
    assert ran and not ran[0][1] and "a_module_that_does_not_exist_v8" in ran[0][2]


def test_v8_pk004_a_good_entrypoint_loads_as_deployed(monkeypatch, tmp_path):
    pf = _role_with(monkeypatch, tmp_path, "X = 1\nif __name__ == '__main__':\n    raise SystemExit('must not start')\n")
    ran = pf.entrypoint_checks("cpu-worker")
    assert ran[0][1], ran


def test_v8_pk004_a_missing_native_asset_fails_the_role_check():
    import preflight as pf
    checks = pf.artifact_checks("cpu-worker", {"dictionary": ("missing", ["no MANIFEST.json"]), "encoder": ("ok", []), "byte_table": ("not_checked", [])})
    assert [(n, ok) for n, ok, _ in checks] == [("artifact dictionary", False), ("artifact encoder", True), ("artifact byte_table", False)]


def test_v8_pk004_the_final_receipt_of_a_failed_role_says_failed_and_binds_args_and_exit_code(monkeypatch, tmp_path):
    import json
    pf = _role_with(monkeypatch, tmp_path, "raise RuntimeError('broken entrypoint')\n")
    monkeypatch.setattr(pf, "role_import_problems", lambda *a, **k: [])
    monkeypatch.setattr(pf, "role_environment_problems", lambda *a, **k: [])
    monkeypatch.setattr(pf, "environment_receipt", lambda role, caps=(): {"schema": "environment-receipt/1", "role": role})
    out = tmp_path / "receipt.json"
    code = pf.main(["--role", "cpu-worker", "--qualify", "--receipt", str(out)])
    rec = json.loads(out.read_text())
    assert code == 1 and rec["status"] == "failed" and rec["exit_code"] == 1
    assert rec["args"]["role"] == "cpu-worker" and rec["args"]["qualify"] is True
    assert any("broken entrypoint" in c["detail"] for c in rec["qualification"]["executed"] if not c["ok"])
    assert len(rec["receipt_sha256"]) == 64


def test_v9_pk003_a_postponed_annotation_dataclass_entrypoint_loads(monkeypatch, tmp_path):
    """V9-PK-003: the importer registered no module, so a valid @dataclass under postponed annotations failed with AttributeError on sys.modules."""
    src = "from __future__ import annotations\nfrom dataclasses import dataclass\n\n@dataclass\nclass Row:\n    a: int\n    b: str = 'x'\n\nROW = Row(1)\n"
    pf = _role_with(monkeypatch, tmp_path, src)
    ran = pf.entrypoint_checks("cpu-worker")
    assert ran[0][1], ran


def test_v9_pk003_an_entrypoint_inside_a_package_is_loaded_from_its_package_root(monkeypatch, tmp_path):
    """The selected loader imports its sibling package (`dataio`) by name. It is loaded by its dotted name from the first directory that is not a package."""
    top = tmp_path / "proj" / "dataio"
    (top / "mixture").mkdir(parents=True)
    (top / "__init__.py").write_text("VALUE = 7\n")
    (top / "mixture" / "__init__.py").write_text("")
    (top / "mixture" / "loader.py").write_text("from dataio import VALUE\nfrom . import sibling\nassert VALUE == 7 and sibling.OK\n")
    (top / "mixture" / "sibling.py").write_text("OK = True\n")
    entry = top / "mixture" / "loader.py"
    monkeypatch.setitem(pf.ROLES, "cpu-worker", {"entries": [str(entry)], "artifacts": ()})
    ran = pf.entrypoint_checks("cpu-worker")
    assert ran[0][1], ran


def test_v9_pk003_the_trainer_role_names_the_learner_as_well_as_the_loader():
    assert any(e.endswith("train_week2.py") for e in pf.ROLES["trainer"]["entries"])
    assert any(e.endswith("dataio/mixture/loader.py") for e in pf.ROLES["trainer"]["entries"])
