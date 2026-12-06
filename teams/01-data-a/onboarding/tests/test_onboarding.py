import copy
import csv
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b2_onboarding", ROOT / "onboarding.py")
b2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2)


@pytest.fixture
def registry():
    return b2.read_json(ROOT / "examples/sources.fixture.json")


@pytest.fixture
def base():
    return {"packs": {"en-fineweb-edu": {"language": "en", "script": "Latn", "domain": "english", "lane": "english"}}}


def test_empty_registry():
    assert b2.validate_registry(b2.read_json(ROOT / "sources.json")) == {}


@pytest.mark.parametrize("field", b2.FIELDS)
def test_missing_metadata_refused(registry, field):
    registry["sources"][0]["metadata"][field] = None
    with pytest.raises(b2.OnboardingError):
        b2.validate_registry(registry)


@pytest.mark.parametrize("license", ["CC-BY-NC-4.0", "CC-BY-ND-4.0", "unstated"])
def test_lab_licence_policy(registry, license):
    registry["sources"][0]["metadata"]["license"] = license
    assert b2.validate_registry(registry)


def test_invalid_lane(registry):
    registry["sources"][0]["metadata"]["lane"] = "synthetic code"
    with pytest.raises(b2.OnboardingError):
        b2.validate_registry(registry)


def test_invalid_revision(registry):
    registry["sources"][0]["revision"] = "main"
    with pytest.raises(b2.OnboardingError):
        b2.validate_registry(registry)


def test_duplicate_and_unsafe_pack(registry):
    registry["sources"].append(copy.deepcopy(registry["sources"][0]))
    with pytest.raises(b2.OnboardingError):
        b2.validate_registry(registry)
    registry["sources"].pop()
    registry["sources"][0]["pack_id"] = "../bad"
    with pytest.raises(b2.OnboardingError):
        b2.validate_registry(registry)


def test_overlay_preserves_base_and_excludes_fixture(registry, base):
    assert b2.pack_overlay(registry, base) == base
    updated = b2.pack_overlay(registry, base, include_fixtures=True)
    assert len(updated["packs"]) == 2
    assert len(base["packs"]) == 1
    assert set(updated["packs"]["en-b2-fixture"]) == set(b2.FIELDS)


def test_collision_refused(registry, base):
    registry["sources"][0]["pack_id"] = "en-fineweb-edu"
    with pytest.raises(b2.OnboardingError):
        b2.pack_overlay(registry, base)


def test_preflight_never_claims_production_ready(registry, base):
    p = b2.preflight(registry, base, {}, {"R1": {"en-fineweb-edu"}})["sources"][0]
    assert p["reference_scope_rule_ids"] == ["R1"]
    assert p["new_pack_scope_rule_ids"] == []
    assert not p["dedup_licence_present"] and not p["production_ready"]


def test_inspect_scope(tmp_path):
    p = tmp_path / "clean.py"
    p.write_text('SCOPE = {"R1": frozenset({"en-fineweb-edu"})}\nraise RuntimeError("do not execute")\n')
    assert b2.inspect_scope(p, b2.sha256(p)) == {"R1": {"en-fineweb-edu"}}
    with pytest.raises(b2.OnboardingError):
        b2.inspect_scope(p, "0" * 64)


def test_nfc_only_and_preserve_unicode_and_whitespace():
    t = "  cafe\u0301 क्\u200dष\u200c ① ﬁ Ａ x²\n"
    expected = "  café क्\u200dष\u200c ① ﬁ Ａ x²\n\n\nanswer"
    result = b2.extract_text({"a": t, "b": "answer"}, {"fields": ["a", "b"]})
    assert result == expected
    assert unicodedata.is_normalized("NFC", result)
    assert result != unicodedata.normalize("NFKC", result)
    assert b2.extract_text({"a": result}, {"fields": ["a"]}) == result
    with pytest.raises(b2.OnboardingError):
        b2.extract_text({"a": 1}, {"fields": ["a"]})


def test_doc_id_deterministic_and_distinct(registry):
    s = registry["sources"][0]
    h = b2.doc_id(s, "a" * 64, 0)
    assert h == b2.doc_id(s, "a" * 64, 0)
    assert h != b2.doc_id(s, "a" * 64, 1)
    assert h != b2.doc_id(s, "b" * 64, 0)


def test_checksum_and_candidate_refusal(registry, tmp_path):
    s = registry["sources"][0]
    p = ROOT / "examples/sample.jsonl"
    kw = dict(fmt="jsonl", split="train", limit=3, part_rows=2)
    with pytest.raises(b2.OnboardingError, match="not accepted"):
        b2.convert(s, p, b2.sha256(p), tmp_path / "out", **kw)
    with pytest.raises(b2.OnboardingError, match="SHA-256 mismatch"):
        b2.convert(s, p, "0" * 64, tmp_path / "out", allow_fixture=True, **kw)


@pytest.mark.parametrize("pipeline_schema", [False, True])
def test_parquet_roundtrip(registry, tmp_path, pipeline_schema):
    pq = pytest.importorskip("pyarrow.parquet")
    s = registry["sources"][0]
    p = ROOT / "examples/sample.jsonl"
    kw = dict(fmt="jsonl", split="train", limit=3, part_rows=2, pipeline_schema=pipeline_schema, allow_fixture=True)
    a, b = tmp_path / "a", tmp_path / "b"
    assert b2.convert(s, p, b2.sha256(p), a, **kw) == b2.convert(s, p, b2.sha256(p), b, **kw)
    manifest = b2.read_json(a / "manifest.json")
    assert manifest["total_docs"] == 3
    assert len(manifest["shards"]) == 2
    rows = []
    for item in manifest["shards"]:
        assert b2.sha256(a / item["path"]) == item["sha256"]
        table = pq.ParquetFile(a / item["path"]).read()
        assert table.column_names == ["doc_id", "pack_id", "text"] + (["lang_label"] if pipeline_schema else [])
        rows.extend(table.to_pylist())
    assert rows[0]["text"] == rows[2]["text"] and rows[0]["doc_id"] != rows[2]["doc_id"]
    assert not b2.read_json(a / "onboarding_evidence.json")["cleaned"]
    with pytest.raises(b2.OnboardingError, match="output exists"):
        b2.convert(s, p, b2.sha256(p), a, **kw)


def test_bad_row_no_partial_output(registry, tmp_path):
    pytest.importorskip("pyarrow")
    p = tmp_path / "bad.jsonl"
    p.write_text('{"text":"ok"}\n{"text":null}\n')
    out = tmp_path / "out"
    with pytest.raises(b2.OnboardingError):
        b2.convert(registry["sources"][0], p, b2.sha256(p), out, fmt="jsonl", split="train", limit=2, part_rows=1, allow_fixture=True)
    assert not out.exists()


def test_candidate_licence_sources():
    with (ROOT / "candidates.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert len({row["candidate"] for row in rows}) == len(rows)
    for row in rows:
        assert row["status"] == "candidate"
        assert row["license"].strip()
        assert row["license_source"].startswith("https://")
        assert row["license_review"].strip()


@pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
def test_converter_nfc_only_and_joiners(registry, tmp_path, fmt):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    # Decomposed accent, compatibility-only characters, and both Indic joiners.
    raw = "  cafe\u0301 ① ﬁ Ａ x² क्\u200dष क्\u200cष\n"
    expected = "  café ① ﬁ Ａ x² क्\u200dष क्\u200cष\n"
    source = registry["sources"][0]
    path = tmp_path / f"input.{fmt}"
    if fmt == "jsonl":
        path.write_text(json.dumps({"text": raw}, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        pq.write_table(pa.table({"text": [raw]}), path)
    out = tmp_path / "out"
    b2.convert(source, path, b2.sha256(path), out, fmt=fmt, split="train",
               limit=1, part_rows=1, allow_fixture=True)
    manifest = b2.read_json(out / "manifest.json")
    assert manifest["total_docs"] == 1
    part = manifest["shards"][0]
    result = pq.ParquetFile(out / part["path"]).read()["text"].to_pylist()[0]
    assert result == expected
    assert unicodedata.is_normalized("NFC", result)
    assert result != unicodedata.normalize("NFKC", result)
    assert result.count("\u200d") == result.count("\u200c") == 1
    evidence = b2.read_json(out / "onboarding_evidence.json")
    assert evidence["unicode_normalization"] == "NFC"
    assert evidence["cleaned"] is False
    assert evidence["production_ready"] is False


def test_pilot_registry_is_candidate_only(base):
    registry = b2.read_json(ROOT / "pilot_sources.json")
    sources = b2.validate_registry(registry)
    source = sources["math-openwebmath"]
    assert source["status"] == "candidate"
    assert source["cleaning"]["status"] == "proposed"
    base["packs"]["math-megamath"] = dict(source["metadata"])
    assert b2.pack_overlay(registry, base) == base
    assert b2.pack_overlay(registry, base, include_fixtures=True) == base
    assert b2.validate_registry(b2.read_json(ROOT / "sources.json")) == {}
    assert not b2.preflight(registry, base, {})["sources"][0]["production_ready"]


def test_candidate_pilot_guards(tmp_path):
    source = b2.read_json(ROOT / "pilot_sources.json")["sources"][0]
    pin = source["pilot_asset"]["sha256"]
    b2.check_candidate_pilot(source, pin, "parquet", "train", 1000, 100)
    for args in [("0" * 64, "parquet", "train", 1000, 100),
                 (pin, "jsonl", "train", 1000, 100),
                 (pin, "parquet", "heldout", 1000, 100),
                 (pin, "parquet", "train", b2.PILOT_MAX_ROWS + 1, 100),
                 (pin, "parquet", "train", 1000, b2.PILOT_MAX_PART_ROWS + 1)]:
        with pytest.raises(b2.OnboardingError):
            b2.check_candidate_pilot(source, *args)
    with pytest.raises(b2.OnboardingError, match="not accepted"):
        b2.convert(source, tmp_path / "missing", pin, tmp_path / "out", fmt="parquet", split="train", limit=1, part_rows=1)
    with pytest.raises(b2.OnboardingError, match="SHA-256 mismatch"):
        b2.convert(source, tmp_path / "missing", pin, tmp_path / "out", fmt="parquet", split="train", limit=1, part_rows=1, allow_candidate_sample=True)
    source.pop("pilot_asset")
    with pytest.raises(b2.OnboardingError, match="no pinned pilot asset"):
        b2.check_candidate_pilot(source, pin, "parquet", "train", 1, 1)


def test_candidate_sample_roundtrip_and_performance(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    source = b2.read_json(ROOT / "pilot_sources.json")["sources"][0]
    # Synthetic stand-in only; the real pinned SHA is not modified on disk.
    p = tmp_path / "asset.parquet"
    pq.write_table(pa.table({"text": ["cafe\u0301", "math x²", "third"], "url": ["u", "v", "w"]}), p)
    pin = b2.sha256(p)
    source["pilot_asset"]["sha256"] = pin
    out = tmp_path / "pilot"
    result = b2.convert(source, p, pin, out, fmt="parquet", split="train", limit=2, part_rows=1,
                        pipeline_schema=True, allow_candidate_sample=True)
    assert result["rows"] == result["parts"] == 2
    evidence = b2.read_json(out / "onboarding_evidence.json")
    assert evidence["candidate_pilot"] and evidence["sample_only"]
    assert not evidence["cleaned"] and not evidence["production_ready"]
    perf = evidence["performance"]
    assert perf["output_text_utf8_bytes"] == len("café".encode()) + len("math x²".encode())
    assert perf["input_asset_bytes"] == p.stat().st_size
    assert perf["output_parquet_bytes"] == sum(x["bytes"] for x in b2.read_json(out / "manifest.json")["shards"])
    assert perf["elapsed_seconds"] > 0 and perf["rows_per_second"] > 0


def test_candidate_review_columns():
    with (ROOT / "candidates.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        assert all(row[key].strip() for key in ("proposed_classification", "coordination", "proposed_cleaning_reference", "next_gate"))
