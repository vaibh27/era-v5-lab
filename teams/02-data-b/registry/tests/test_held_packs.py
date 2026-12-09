"""Data A's held-packs list (teams/01-data-a/harmtest/held_packs_v1.csv): the admission gate refuses a held pack, and the registry admits none."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import csv
import json

import pytest

import admission

H = pathlib.Path(__file__).resolve().parents[1]
TEAMS = H.parents[1]
REG_HEAD = ["dataset_id", "decision", "active", "recommended_stage", "packs", "adapter", "status", "blockers",
            "pilot_ceiling_bytes", "pilot_ceiling_tokens", "revision_pin", "licence_note"]
CAPS_HEAD = ["lane", "lane_cap_b", "pack_id", "queued", "cap_tokens_b"]


def write(path, head, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def fixture(tmp_path, pack):
    """A registry row, a caps row and a file row on which admission.build admits `pack` unless it is held."""
    reg = write(tmp_path / "reg.csv", REG_HEAD, [dict(dataset_id="x/y", decision="CORE", active="yes", recommended_stage="D1", packs=pack,
                                                      status="READY", revision_pin=admission.PLACEHOLDER, licence_note="receipt")])
    caps = write(tmp_path / "caps.csv", CAPS_HEAD, [dict(lane="math", lane_cap_b="100", pack_id=pack, queued="yes", cap_tokens_b="1.0")])
    rows = [dict(pack_id=pack, revision="b" * 40, sha256="a" * 64, url="https://example.org/f.parquet", path="f.parquet")]
    return reg, caps, rows


def test_the_gate_refuses_a_held_pack_that_passes_every_other_test(tmp_path):
    reg, caps, rows = fixture(tmp_path, "math-finemath")
    with pytest.raises(admission.AdmissionRefused, match="pack math-finemath: held by Data A: gold harm test over the limit"):
        admission.build(reg, caps, rows)


def test_the_same_fixture_admits_a_pack_that_is_not_held(tmp_path):
    reg, caps, rows = fixture(tmp_path, "math-not-held")
    assert list(admission.build(reg, caps, rows)["packs"]) == ["math-not-held"]


def test_lifting_a_hold_admits_the_pack(tmp_path, monkeypatch):
    held = write(tmp_path / "held.csv", ["pack_id", "reason", "decided_by", "lift_when"],
                 [dict(pack_id="sci-finepdfs", reason="r", decided_by="d", lift_when="l")])
    monkeypatch.setattr(admission, "HELD_PACKS", held)
    reg, caps, rows = fixture(tmp_path, "math-finemath")
    assert list(admission.build(reg, caps, rows)["packs"]) == ["math-finemath"]


def test_a_missing_held_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(admission, "HELD_PACKS", tmp_path / "held_packs_v1.csv")
    reg, caps, rows = fixture(tmp_path, "math-not-held")
    with pytest.raises(admission.AdmissionRefused, match="held-packs list held_packs_v1.csv is missing"):
        admission.build(reg, caps, rows)


def test_a_held_list_without_its_columns_is_refused(tmp_path, monkeypatch):
    bad = tmp_path / "held.csv"
    bad.write_text("pack,why\nmath-finemath,gold\n", encoding="utf-8")
    monkeypatch.setattr(admission, "HELD_PACKS", bad)
    reg, caps, rows = fixture(tmp_path, "math-not-held")
    with pytest.raises(admission.AdmissionRefused, match="no pack_id and reason columns"):
        admission.build(reg, caps, rows)


def test_every_held_pack_is_a_known_pack_with_a_reason_a_decision_and_a_way_to_lift_it():
    with admission.HELD_PACKS.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["pack_id"] for r in rows] == ["math-finemath", "sci-finepdfs"]
    packs = json.loads((TEAMS / "01-data-a" / "shards" / "pack_table.json").read_text(encoding="utf-8"))["packs"]
    for r in rows:
        assert r["pack_id"] in packs
        assert r["reason"].strip() and r["decided_by"].strip() and r["lift_when"].strip()


def test_the_committed_registry_admits_no_held_pack():
    held = admission.held_packs()
    with (H / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    for r in rows.values():
        assert not set(filter(None, r["admitted_packs"].split(";"))) & set(held)
    fm = rows["huggingfacetb/finemath"]
    assert fm["active"] == "no" and "math-finemath: held by Data A" in fm["admission_blockers"]
