"""PT-009 (a): a source with no pinned Hub revision raises in convert; there is no default to main."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_pins", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

SHA = "a" * 40
ROW = {"commit": "c7", "instruction": "Write add(a, b).", "response": "def add(a, b):\n    return a + b\n"}


@pytest.fixture(autouse=True)
def unpinned(monkeypatch):
    monkeypatch.setattr(convert, "REVISIONS", {})


@pytest.mark.parametrize("set_id", sorted(convert.ADAPTERS))
def test_every_registered_adapter_refuses_an_unpinned_source(set_id):
    with pytest.raises(convert.UnpinnedSourceError) as e:
        convert.convert(set_id, [], None, None)
    assert set_id in str(e.value) and convert.licence_row(set_id)["source"] in str(e.value)
    assert "--revisions-json" in str(e.value)


def test_a_pinned_source_converts(monkeypatch):
    monkeypatch.setattr(convert, "REVISIONS", {convert.licence_row("sft-code-commitpackft")["source"]: SHA})
    lines, manifest = convert.convert("sft-code-commitpackft", [ROW], None, None)
    assert manifest["rows"] == 1 and manifest["hub_revision"] == SHA


def test_pinning_another_dataset_does_not_pin_this_one(monkeypatch):
    monkeypatch.setattr(convert, "REVISIONS", {"some/other-dataset": SHA})
    with pytest.raises(convert.UnpinnedSourceError):
        convert.convert("sft-code-commitpackft", [ROW], None, None)


def test_hub_revision_has_no_main_default():
    with pytest.raises(convert.UnpinnedSourceError):
        convert.hub_revision("org/repo")
    convert.REVISIONS["org/repo"] = SHA
    assert convert.hub_revision("org/repo") == SHA


@pytest.mark.parametrize("bad", ["main", "", "abc123", "A" * 40, "g" * 40])
def test_a_pin_must_be_a_full_commit_sha(monkeypatch, bad):
    monkeypatch.setattr(convert, "REVISIONS", {convert.licence_row("sft-code-commitpackft")["source"]: bad})
    with pytest.raises(convert.UnpinnedSourceError):
        convert.convert("sft-code-commitpackft", [ROW], None, None)
