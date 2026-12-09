"""PT-009/D: a reviewed held-out family registry with the key mapping between OCR2's sha256 family keys and the converter's pf: keys, supplied to
real runs with convert --heldout-registry FILE --heldout-registry-sha256 SHA."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heldout_registry as hr  # noqa: E402

spec = importlib.util.spec_from_file_location("g10_convert_registry", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})
pa = convert.post_adapters

K1, K2 = "sha256:" + "1" * 64, "sha256:" + "2" * 64
Q1, Q2, Q3 = "Write add(a, b).", "Write a function that reverses a string.", "Sum two numbers."


def rows(*pairs):
    return [{"problem_family_key": k, "question": q} for k, q in pairs]


def test_each_ocr2_family_maps_to_both_key_forms_of_its_question():
    reg = hr.build(rows((K1, Q1), (K2, Q2)))
    fam = reg["families"]
    assert set(fam) == {K1, K2}
    assert pa.problem_family(Q1) in fam[K1]["keys"] and "sha256:" + convert.source_index.family_sha256(Q1) in fam[K1]["keys"] and K1 in fam[K1]["keys"]
    assert reg["schema"] == hr.SCHEMA and reg["counts"] == {"families": 2, "keys": len(hr.all_keys(reg))}


def test_a_family_with_several_questions_collects_every_form_and_is_deterministic():
    a = hr.build(rows((K1, Q1), (K1, Q3), (K2, Q2)))
    b = hr.build(list(reversed(rows((K1, Q1), (K1, Q3), (K2, Q2)))))
    assert hr.dumps(a) == hr.dumps(b)                                       # row order does not change the bytes
    assert {pa.problem_family(Q1), pa.problem_family(Q3)} <= set(a["families"][K1]["keys"])


def test_one_converter_key_in_two_families_is_refused():
    with pytest.raises(hr.RegistryError, match="two families"):
        hr.build(rows((K1, Q1), (K2, Q1)))


@pytest.mark.parametrize("bad", [{"problem_family_key": "pf:abc", "question": Q1}, {"problem_family_key": K1, "question": ""},
                                 {"problem_family_key": K1}, {"question": Q1}, {"problem_family_key": K1, "question": 5}])
def test_malformed_rows_are_refused(bad):
    with pytest.raises(hr.RegistryError):
        hr.build([bad])


def test_a_reviewed_alias_joins_one_family_and_must_not_collide():
    near = "Write a function add(a, b)."                                     # a near duplicate a hash cannot find; a reviewer joins it
    reg = hr.build(rows((K1, Q1)), aliases=[{"family": K1, "question": near, "reason": "same task, reworded"}])
    assert pa.problem_family(near) in reg["families"][K1]["keys"] and reg["families"][K1]["reviewed_aliases"] == 1
    with pytest.raises(hr.RegistryError, match="not a family of this registry"):
        hr.build(rows((K1, Q1)), aliases=[{"family": K2, "question": near, "reason": "x"}])
    with pytest.raises(hr.RegistryError, match="reason"):
        hr.build(rows((K1, Q1)), aliases=[{"family": K1, "question": near}])


def test_load_checks_the_pinned_sha_the_schema_and_the_key_forms(tmp_path):
    reg = hr.build(rows((K1, Q1)))
    path = tmp_path / "reg.json"
    sha = hr.write(reg, path)
    assert hr.load(path, sha) == frozenset(hr.all_keys(reg))
    with pytest.raises(hr.RegistryError, match="sha256"):
        hr.load(path, "0" * 64)
    with pytest.raises(hr.RegistryError):
        hr.load(path, None)                                                   # the pin is required: that is the review
    bad = dict(reg, schema="other/1")
    p2 = tmp_path / "bad.json"
    s2 = hr.write(bad, p2, check=False)
    with pytest.raises(hr.RegistryError, match="schema"):
        hr.load(p2, s2)
    worse = json.loads(path.read_text()); worse["families"][K1]["keys"].append("main")
    p3 = tmp_path / "worse.json"
    s3 = hr.write(worse, p3, check=False)
    with pytest.raises(hr.RegistryError, match="key"):
        hr.load(p3, s3)


def _row(q):
    return {"commit": "c", "instruction": q, "response": "def add(a, b):\n    return a + b\n"}


def test_convert_skips_a_row_whose_question_is_in_the_registry_and_records_the_registry(tmp_path):
    reg = hr.build(rows((K1, Q1)))
    path = tmp_path / "reg.json"
    sha = hr.write(reg, path)
    keys = hr.load(path, sha)
    lines, manifest = convert.convert("sft-code-commitpackft", [_row(Q1), _row(Q2)], None, None, heldout_families=keys,
                                      heldout_registry_sha256=sha)
    assert len(lines) == 1 and manifest["skipped"] == {"held-out problem family": 1}
    assert manifest["heldout_registry"]["registry_sha256"] == sha and manifest["heldout_registry"]["excluded"] == 1


def test_the_cli_takes_the_registry_with_its_pin_and_refuses_a_wrong_pin(tmp_path):
    reg = hr.build(rows((K1, Q1)))
    path = tmp_path / "reg.json"
    sha = hr.write(reg, path)
    src = tmp_path / "rows.jsonl"
    src.write_text(json.dumps(_row(Q1)) + "\n" + json.dumps(_row(Q2)) + "\n")
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"datasets": {convert.licence_row("sft-code-commitpackft")["source"]: {"sha": "1" * 40}}}))
    base = [sys.executable, str(HERE / "convert.py"), "--set", "sft-code-commitpackft", "--input", str(src), "--revisions-json", str(rev),
            "--out", str(tmp_path / "out.jsonl"), "--heldout-registry", str(path)]
    bad = subprocess.run(base + ["--heldout-registry-sha256", "0" * 64], capture_output=True, text=True)
    assert bad.returncode != 0 and "sha256" in (bad.stderr + bad.stdout)
    missing_pin = subprocess.run(base, capture_output=True, text=True)
    assert missing_pin.returncode != 0 and "--heldout-registry-sha256" in (missing_pin.stderr + missing_pin.stdout)
    ok = subprocess.run(base + ["--heldout-registry-sha256", sha], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 1


def test_the_build_cli_writes_the_registry_and_prints_its_sha(tmp_path):
    inp = tmp_path / "rows.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows((K1, Q1), (K2, Q2))))
    out = tmp_path / "reg.json"
    r = subprocess.run([sys.executable, str(HERE / "heldout_registry.py"), "build", "--rows", str(inp), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    printed = json.loads(r.stdout)
    assert printed["sha256"] == hr.sha256_file(out) and printed["families"] == 2
