"""Tests for the fingerprint set pins (G9): fpset.PINS, verify_set, verify_fpset.py and --expect-set-sha256.

    pytest teams/09-evaluation/decontam/tests/test_pin.py -q

The shipped sets are checked on disk against their pins. The other tests use a small set built here, change it the
way a wrong copy or an edit would, and check that every entry point refuses it.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import check_jsonl as cj
import check_shards as cs
import fpset
import verify_fpset
from fpset import Fingerprints
from lab_canary import LAB_CANARY

HERE = Path(fpset.__file__).resolve().parent
FINGERPRINTS = HERE.parent / "fingerprints"
ITEM = ("the old stone bridge over the quiet river was built by farmers who carried every rock "
        "from the hills above the village")
WRONG = "0" * 64


@pytest.fixture
def toy(tmp_path):
    d = tmp_path / "set"
    fpset.write_benchmark(d, "bench", [("bench:test:0", {"prose": [ITEM]})], {"prose": 13, "code": 20},
                          {"name": "Bench", "tags": ["english"]})
    return d, fpset.write_index(d)


def sha_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- the shipped sets ----

@pytest.mark.parametrize("version", sorted(fpset.PINS))
def test_each_pin_is_the_set_on_disk(version):
    d = FINGERPRINTS / version
    manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["version"] == version
    assert sha_of(d / "SHA256SUMS") == manifest["set_sha256"] == fpset.PINS[version]


def test_every_shipped_set_has_a_pin():
    shipped = {p.parent.name for p in FINGERPRINTS.glob("*/MANIFEST.json")}
    assert shipped == set(fpset.PINS)


def test_production_set_is_v32_and_the_default_stays_v2():
    # Not tied to fpset.VERSION: a later set (v33) can ship without a change to the production pin.
    assert fpset.PRODUCTION_VERSION == "v32"
    assert fpset.PINS["v32"] == "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"
    assert fpset.DEFAULT_VERSION == "v2"


def test_production_set_passes_the_full_check():
    info = fpset.verify_set(FINGERPRINTS / "v32", expect_sha256=fpset.PINS["v32"])
    assert (info["version"], info["benchmarks"], info["normalize_id"]) == ("v32", 39, "g9-v2")
    assert (info["items"], info["item_grams"]) == (235319, 21688927)


def test_v32_holds_v3_unchanged():
    """v3.2 is v3 plus new sets: every v3 benchmark file is in v3.2 with the same sha256. Only not_covered.json
    differs (v3.1 took indicqa out of it)."""
    v3 = (FINGERPRINTS / "v3" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    v32 = set((FINGERPRINTS / "v32" / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert [line for line in v3 if not line.endswith("not_covered.json") and line not in v32] == []


# ---- verify_set on a small set ----

def test_a_good_set_passes(toy):
    d, set_id = toy
    info = fpset.verify_set(d, expect_sha256=set_id)
    assert info["set_sha256"] == set_id and info["benchmarks"] == 1 and info["items"] == 1


def test_a_changed_file_is_refused(toy):
    d, set_id = toy
    shard = next((d / "bench").glob("n13-*.tsv"))
    data = shard.read_bytes()
    shard.write_bytes(data[:-2] + (b"0" if data[-2:-1] != b"0" else b"1") + data[-1:])
    with pytest.raises(ValueError, match="does not match SHA256SUMS"):
        fpset.verify_set(d, expect_sha256=set_id)


def test_a_rebuilt_set_passes_alone_but_not_against_the_pin(toy):
    """An edit with SHA256SUMS and MANIFEST.json written again is a valid set, but not the pinned one."""
    d, set_id = toy
    fpset.write_benchmark(d, "bench", [("bench:test:0", {"prose": [ITEM + " and more"]})],
                          {"prose": 13, "code": 20}, {"name": "Bench", "tags": ["english"]})
    new_id = fpset.write_index(d)
    assert new_id != set_id
    assert fpset.verify_set(d)["set_sha256"] == new_id
    with pytest.raises(ValueError, match="not the pinned"):
        fpset.verify_set(d, expect_sha256=set_id)


def test_a_file_missing_from_sha256sums_is_refused(toy):
    d, _ = toy
    sums = (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(line for line in sums if ".tsv" not in line)
    (d / "SHA256SUMS").write_text(kept, encoding="utf-8", newline="\n")
    manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["set_sha256"] = hashlib.sha256(kept.encode("utf-8")).hexdigest()
    (d / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="files in bench/MANIFEST.json do not match"):
        fpset.verify_set(d)


def test_loader_refuses_another_pin_also_without_verify(toy):
    d, set_id = toy
    assert Fingerprints(d, expect_sha256=set_id).set_sha256 == set_id
    for verify in (True, False):
        with pytest.raises(ValueError, match="not the pinned"):
            Fingerprints(d, verify=verify, expect_sha256=WRONG)


# ---- the command-line tools ----

def test_verify_fpset_prints_pass_or_fail(toy, capsys):
    d, set_id = toy
    assert verify_fpset.main(["--set", str(d), "--expect-set-sha256", set_id]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["result"] == "PASS" and out["set_sha256"] == set_id
    assert verify_fpset.main(["--set", str(d), "--expect-set-sha256", WRONG]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["result"] == "FAIL" and "not the pinned" in out["error"]


def test_verify_fpset_default_is_the_production_pin(capsys):
    assert verify_fpset.main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["version"] == "v32" and out["pinned_set_sha256"] == fpset.PINS["v32"]


def run_script(name, *args):
    return subprocess.run([sys.executable, str(HERE / name), *map(str, args)],
                          capture_output=True, text=True)


def test_decontam_check_refuses_another_pin(toy, tmp_path):
    d, set_id = toy
    doc = tmp_path / "doc.txt"
    doc.write_text(f"A story: {ITEM}.", encoding="utf-8")
    bad = run_script("decontam_check.py", doc, "--fingerprints", d, "--expect-set-sha256", WRONG)
    assert bad.returncode == 2 and "not the pinned" in bad.stderr and bad.stdout == ""
    good = run_script("decontam_check.py", doc, "--fingerprints", d, "--expect-set-sha256", set_id)
    assert good.returncode == 0 and f"set_sha256 {set_id} (full set)" in good.stderr
    assert "bench:test:0" in good.stdout


def test_canary_scan_refuses_another_pin(toy, tmp_path):
    d, set_id = toy
    doc = tmp_path / "doc.txt"
    doc.write_text(f"text {LAB_CANARY} text", encoding="utf-8")
    bad = run_script("canary_scan.py", doc, "--fingerprints", d, "--expect-set-sha256", WRONG)
    assert bad.returncode == 2 and "not the pinned" in bad.stderr
    good = run_script("canary_scan.py", doc, "--fingerprints", d, "--expect-set-sha256", set_id)
    assert good.returncode == 1 and json.loads(good.stdout.splitlines()[0])["canary"] == LAB_CANARY


def test_check_jsonl_passes_the_pin_through_the_chain(toy, tmp_path, capsys):
    d, set_id = toy
    f = tmp_path / "docs.jsonl"
    f.write_text(json.dumps({"id": "d0", "text": f"A story: {ITEM}."}) + "\n"
                 + json.dumps({"id": "d1", "text": "plain words"}) + "\n", encoding="utf-8")
    base = [str(f), "--fingerprints", str(d), "--jobs", "1"]
    with pytest.raises(SystemExit) as e:
        cj.main(base + ["--work", str(tmp_path / "w0"), "--expect-set-sha256", WRONG])
    assert e.value.code == 2 and "not the pinned" in capsys.readouterr().err
    code = cj.main(base + ["--work", str(tmp_path / "w1"), "--expect-set-sha256", set_id])
    out = capsys.readouterr()
    assert code == 1 and set_id in out.out + out.err   # d0 is flagged, under the pinned set


def test_check_shards_refuses_another_pin(toy, tmp_path, capsys):
    d, _ = toy
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}", encoding="utf-8")
    (tmp_path / "shards").mkdir()
    with pytest.raises(SystemExit) as e:
        cs.main([str(tmp_path / "shards"), "--tokenizer", str(tok), "--work", str(tmp_path / "w"),
                 "--fingerprints", str(d), "--expect-set-sha256", WRONG])
    assert e.value.code == 2 and "not the pinned" in capsys.readouterr().err
    assert not (tmp_path / "w").exists()


# ---- edge cases of the pin argument and of canary_scan.py ----

def test_a_pin_in_capitals_is_accepted_and_a_short_pin_is_refused(toy, tmp_path):
    d, set_id = toy
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    upper = run_script("decontam_check.py", doc, "--fingerprints", d, "--expect-set-sha256", set_id.upper())
    assert upper.returncode == 0, upper.stderr
    for script in ("decontam_check.py", "canary_scan.py"):
        short = run_script(script, doc, "--fingerprints", d, "--expect-set-sha256", set_id[:8])
        assert short.returncode == 2 and "not a full sha256" in short.stderr
    with pytest.raises(SystemExit) as e:
        verify_fpset.main(["--set", str(d), "--expect-set-sha256", set_id[:8]])
    assert e.value.code == 2


def test_canary_scan_with_a_pin_checks_the_canary_files(tmp_path):
    """An edited canaries.txt leaves SHA256SUMS as it was. The pin alone does not see it, the full check does."""
    d = tmp_path / "set"
    fpset.write_benchmark(d, "bench", [("bench:test:0", {"prose": [ITEM]})], {"prose": 13, "code": 20},
                          {"name": "Bench", "tags": ["english"]}, canaries={"bench-canary-guid-0001"})
    set_id = fpset.write_index(d)
    doc = tmp_path / "doc.txt"
    doc.write_text("text bench-canary-guid-0001 text", encoding="utf-8")
    good = run_script("canary_scan.py", doc, "--fingerprints", d, "--expect-set-sha256", set_id)
    assert good.returncode == 1 and "bench-canary-guid-0001" in good.stdout
    (d / "bench" / "canaries.txt").write_text("another-string\n", encoding="utf-8")
    bad = run_script("canary_scan.py", doc, "--fingerprints", d, "--expect-set-sha256", set_id)
    assert bad.returncode == 2 and "canaries.txt: sha256 does not match SHA256SUMS" in bad.stderr


def test_canary_scan_refuses_a_pin_with_lab_only(toy, tmp_path):
    d, set_id = toy
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    r = run_script("canary_scan.py", doc, "--lab-only", "--expect-set-sha256", set_id)
    assert r.returncode == 2 and "cannot be used with --lab-only" in r.stderr


def changed_shard_same_manifest(d):
    """Change one hash file and leave SHA256SUMS and MANIFEST.json as they are (a damaged copy)."""
    shard = next((d / "bench").glob("n13-*.tsv"))
    data = shard.read_bytes()
    shard.write_bytes(data[:-2] + (b"0" if data[-2:-1] != b"0" else b"1") + data[-1:])


def test_runners_check_every_file_before_any_work(toy, tmp_path, capsys):
    """The MANIFEST.json still gives the pin, so a check of set_sha256 alone passes. The full check does not."""
    d, set_id = toy
    changed_shard_same_manifest(d)
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}", encoding="utf-8")
    (tmp_path / "shards").mkdir()
    with pytest.raises(SystemExit) as e:
        cs.main([str(tmp_path / "shards"), "--tokenizer", str(tok), "--work", str(tmp_path / "ws"),
                 "--fingerprints", str(d), "--expect-set-sha256", set_id])
    assert e.value.code == 2 and "sha256 does not match SHA256SUMS" in capsys.readouterr().err
    assert not (tmp_path / "ws").exists()
    f = tmp_path / "docs.jsonl"
    f.write_text(json.dumps({"id": "d0", "text": "plain words"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cj.main([str(f), "--fingerprints", str(d), "--jobs", "1", "--work", str(tmp_path / "wj"),
                 "--expect-set-sha256", set_id])
    assert e.value.code == 2 and "sha256 does not match SHA256SUMS" in capsys.readouterr().err
    assert not (tmp_path / "wj").exists()
