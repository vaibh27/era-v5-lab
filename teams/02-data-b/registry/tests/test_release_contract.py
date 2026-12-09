"""V2-PK-001 (the part that lives in the repository): one cleaner pin, one budget, one upload helper.
The review package's own wrappers (08_run_scripts, 01_data_list) are generated outside the repository; these checks are what
the generator must satisfy and what every supported in-repo entrypoint is held to."""
import hashlib
import json
import pathlib
import re

TEAMS = pathlib.Path(__file__).resolve().parents[3]
DB = TEAMS / "02-data-b"
OLD_PIN = "5589d8f4"


def test_pins_v1_names_the_cleaner_that_is_on_disk():
    pins = json.loads((DB / "pipeline" / "pins_v1.json").read_text())["pins"]
    on_disk = hashlib.sha256((TEAMS / "01-data-a" / "spec_v1_5" / "clean.py").read_bytes()).hexdigest()
    assert pins["cleaner_sha256"] == on_disk and not on_disk.startswith(OLD_PIN)
    cfg = json.loads((TEAMS / "01-data-a" / "pipeline" / "clean.json").read_text())
    assert cfg.get("clean_sha256") == on_disk


def test_no_supported_entrypoint_presents_the_old_cleaner_pin_or_24T_as_active():
    for p in list((DB / "pipeline").glob("*.sh")) + list((DB / "pipeline" / "upload").glob("*.sh")) + [DB / "registry" / "TEN_T_LEDGER.md"]:
        text = p.read_text(encoding="utf-8")
        assert OLD_PIN not in text, p
        for line in text.splitlines():
            if re.search(r"\b24 ?T\b", line):
                assert re.search(r"supersed|archiv|earlier|no longer|never", line, re.I), (p, line)


def test_the_budget_document_says_10T_total_and_supersedes_24T():
    text = (DB / "registry" / "TEN_T_LEDGER.md").read_text(encoding="utf-8")
    assert "10T total across all stages" in text and "supersedes every 24T setting" in text


def test_the_upload_helper_in_the_repository_does_not_succeed_on_access_denied():
    text = (DB / "pipeline" / "upload" / "mac_upload_and_readback.sh").read_text(encoding="utf-8")
    assert "AccessDenied exits 3" in text
    s3 = (DB / "pipeline" / "upload" / "s3_put.sh").read_text(encoding="utf-8")
    assert "AccessDenied" in s3
