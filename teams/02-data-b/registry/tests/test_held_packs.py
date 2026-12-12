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
HELD_HEAD = ["pack_id", "reason", "decided_by", "lift_when"]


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


def hold(tmp_path, monkeypatch, *packs):
    """Point the gate at a held-packs list in tmp_path that holds `packs`, so these tests do not depend on what the committed list holds."""
    held = write(tmp_path / "held.csv", HELD_HEAD,
                 [dict(pack_id=p, reason="gold harm test over the limit", decided_by="d", lift_when="l") for p in packs])
    monkeypatch.setattr(admission, "HELD_PACKS", held)


def test_the_gate_refuses_a_held_pack_that_passes_every_other_test(tmp_path, monkeypatch):
    hold(tmp_path, monkeypatch, "math-finemath")
    reg, caps, rows = fixture(tmp_path, "math-finemath")
    with pytest.raises(admission.AdmissionRefused, match="pack math-finemath: held by Data A: gold harm test over the limit"):
        admission.build(reg, caps, rows)


def test_the_same_fixture_admits_a_pack_that_is_not_held(tmp_path, monkeypatch):
    hold(tmp_path, monkeypatch, "math-finemath")
    reg, caps, rows = fixture(tmp_path, "math-not-held")
    assert list(admission.build(reg, caps, rows)["packs"]) == ["math-not-held"]


def test_lifting_a_hold_admits_the_pack(tmp_path, monkeypatch):
    reg, caps, rows = fixture(tmp_path, "math-finemath")
    hold(tmp_path, monkeypatch, "math-finemath", "sci-finepdfs")
    with pytest.raises(admission.AdmissionRefused, match="pack math-finemath: held by Data A"):
        admission.build(reg, caps, rows)
    hold(tmp_path, monkeypatch, "sci-finepdfs")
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


def test_the_committed_list_has_its_columns_and_every_held_pack_is_known_with_a_reason_a_decision_and_a_way_to_lift_it():
    with admission.HELD_PACKS.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == HELD_HEAD
    packs = json.loads((TEAMS / "01-data-a" / "shards" / "pack_table.json").read_text(encoding="utf-8"))["packs"]
    for r in rows:
        assert r["pack_id"] in packs
        assert r["reason"].strip() and r["decided_by"].strip() and r["lift_when"].strip()


def test_the_committed_registry_agrees_with_the_held_list():
    """No held pack is admitted, and no row still gives a hold that the list no longer has (a lifted hold needs a registry rebuild)."""
    held = set(admission.held_packs())
    with (H / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert not set(filter(None, r["admitted_packs"].split(";"))) & held
        stale = {b.split(":", 1)[0].strip() for b in r["admission_blockers"].split(" | ") if "held by Data A" in b} - held
        assert not stale, f"{r['dataset_id']} still gives a hold for {sorted(stale)}: rebuild the registry (build_registry.py)"


def test_the_9_dec_gold_holds_are_lifted():
    """The holds on math-finemath and sci-finepdfs (TSAI ruling, 9 Dec) are lifted: neither is held, and the registry admits math-finemath again."""
    assert not {"math-finemath", "sci-finepdfs"} & set(admission.held_packs())
    with (H / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        fm = {r["dataset_id"]: r for r in csv.DictReader(f)}["huggingfacetb/finemath"]
    assert fm["active"] == "yes" and fm["admitted_packs"] == "math-finemath" and not fm["admission_blockers"]
