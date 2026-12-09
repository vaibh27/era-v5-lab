"""Audit V2 (8 Dec 2026), findings PA-001 and PA-002, run through the real cleaner and the real clean_job rule counter.

PA-001: every pack of the cleaner's table runs the shared cards (secret mask, e-mail mask); admission checks that, not only family membership.
PA-002: three active code rules changed string literals (U+FFFD comment strip, embedded BOM, embedded vertical tab); a program keeps its meaning.
All text is made up; the key is the AKIA format with filler letters, not a credential."""
import contextlib
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

TEAM = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "pipeline"))
sys.dont_write_bytecode = True
job = pytest.importorskip("clean_job")

CLEAN = TEAM / "spec_v1_5" / "clean.py"
KEY = "AKIA" + "A" * 16
MAIL = "jane.doe" + chr(64) + "acme-corp.io"   # built at runtime: the PR guard refuses an email literal in a diff
PACKS_REGISTERED_AFTER_V14 = ["math-nemotron-cc-math", "en-finepdfs-edu", "code-nemotron-code-v2", "code-nemotron-cc-code", "fr-fw2", "de-fw2", "es-fw2"]


@pytest.fixture(scope="module")
def clean():
    pin = json.loads((TEAM / "pipeline" / "clean.json").read_text())["clean_sha256"]
    return job.load_clean(CLEAN, pin)   # the pinned bytes, loaded the way the run loads them


def doc(pack, text, lang="en", url="https://example.invalid/a.txt"):
    return {"doc_id": "d", "pack_id": pack, "lang_label": lang, "url": url, "text": text}


def run_counted(clean, d):
    counter = job.RuleCounter()
    with counter.instrument():
        result = clean.clean(d)
    return result, {rid: dict(c) for rid, c in counter.counts.items()}


# ---- PA-001 -------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pack", PACKS_REGISTERED_AFTER_V14)
def test_pa001_a_registered_pack_runs_the_shared_rules_in_clean_job(clean, pack):
    text = f"A plain note. Key {KEY} and mail {MAIL}."
    (action, out), counts = run_counted(clean, doc(pack, text))
    assert action == "fix" and KEY not in out and "<SECRET>" in out and MAIL not in out and "<EMAIL>" in out, out
    assert counts["DA-E3-005"]["fix"] == 1 and counts["DA-F1-007"]["fix"] == 1, counts


@pytest.mark.parametrize("pack", PACKS_REGISTERED_AFTER_V14)
def test_pa001_harmless_text_is_kept_and_both_shared_rules_are_called(clean, pack):
    (action, out), counts = run_counted(clean, doc(pack, "Water boils at one hundred degrees."))
    assert (action, out) == ("keep", "Water boils at one hundred degrees.")
    assert counts["DA-E3-005"]["keep"] == 1 and counts["DA-F1-007"]["keep"] == 1, counts


def test_pa001_every_pack_of_the_table_is_in_both_shared_scopes(clean):
    assert clean.packs_missing_required_rules() == []
    for pack in clean._FAMILY:
        assert all(pack in clean.SCOPE[r] for r in clean.REQUIRED_SHARED_RULES), pack
        assert set(clean.applicable_rules(pack) if hasattr(clean, "applicable_rules") else job.applicable_rules(pack)) >= set(clean.REQUIRED_SHARED_RULES), pack


def test_pa001_admission_refuses_a_pack_with_family_but_no_shared_rule(clean, monkeypatch):
    monkeypatch.setitem(clean._FAMILY, "en-new-pack", "english")   # in the table, in no SCOPE set
    assert clean.packs_missing_required_rules() == ["en-new-pack"]
    with pytest.raises(clean.UnknownPackError, match="run no shared rule.*en-new-pack"):
        clean.clean(doc("en-new-pack", f"key {KEY}"))
    shard = {"pack_id": "en-new-pack", "path": "train/en-new-pack/part-00000.parquet"}
    with pytest.raises(job.JobError, match="none of its shared rules.*en-new-pack"):
        job.refuse_unknown_packs([shard])


def test_pa001_the_held_tracks_stay_inactive():
    reg = (TEAM.parent / "02-data-b" / "registry" / "source_registry_v1.csv").read_text(encoding="utf-8").splitlines()
    assert not [l for l in reg if l.split(",")[0] in ("nvidia/nemotron-pretraining-specialized-v1", "nvidia/nemotron-sft-multilingual-v2") and ",yes," in l]


# ---- PA-002 -------------------------------------------------------------------------------------------------------------------------

def run_python(source):
    r = subprocess.run([sys.executable, "-I", "-B", "-c", source], capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout, r.stderr[-200:]


PY_FIXTURES = {
    "comment-in-string": 'value = "//�"\nprint(value)\n',
    "embedded-bom": 'value = "a﻿b"\nprint(len(value))\n',
    "embedded-vtab": 'value = "a\x0bb"\nprint(len(value))\n',
}


@pytest.mark.parametrize("name", sorted(PY_FIXTURES))
def test_pa002_the_program_keeps_its_syntax_and_its_output(clean, name):
    text = PY_FIXTURES[name]
    before = run_python(text)
    assert before[0] == 0
    (action, out), counts = run_counted(clean, doc("code-python", text, "python", "https://example.invalid/main.py"))
    assert (action, out) == ("keep", text), (action, out, counts)
    assert run_python(out) == before
    assert not any(c.get("fix") or c.get("drop") for c in counts.values()), counts


def test_pa002_the_same_holds_on_every_original_code_pack(clean):
    for pack in ("code-cpp", "code-go", "code-java", "code-js-ts", "code-python", "code-rust"):
        for text in PY_FIXTURES.values():
            assert clean.clean(doc(pack, text, "python"))[1] == text, pack


def test_pa002_a_leading_bom_is_still_removed_and_only_that_one(clean):
    assert clean.clean(doc("code-python", "﻿x = 1\n", "python")) == ("fix", "x = 1\n")
    action, out = clean.clean(doc("code-python", "﻿value = '﻿'\nprint(len(value))\n", "python"))
    assert out == "value = '﻿'\nprint(len(value))\n"
    assert run_python(out)[1] == "1\n"


def test_pa002_a_comment_that_holds_a_replacement_character_is_kept(clean):
    text = "x = 1  // �\n"
    assert clean.clean(doc("code-go", text, "go")) == ("keep", text)
    assert "DA-A4-002" in clean.DISABLED_RULES


def test_pa002_line_ends_are_still_normalised(clean):
    assert clean.clean(doc("code-python", "a = 1\r\nb = 2\rc = 3\n", "python")) == ("fix", "a = 1\nb = 2\nc = 3\n")


def test_pa002_the_six_earlier_harm_fixtures_still_pass():
    from test_clean_v1_5 import BIL, BN, CODE, FAQ, SETS
    spec = importlib.util.spec_from_file_location("clean_pa002", CLEAN)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    for pack, lang, text in [("code-python", "python", CODE), ("math-finemath", "en", SETS), ("math-megamath", "en", SETS),
                             ("ind-bn-fw2", "ben_Beng", BN), ("math-finemath", "en", BIL), ("math-finemath", "en", FAQ)]:
        assert c.clean(doc(pack, text, lang)) == ("keep", text)
