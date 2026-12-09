"""PT-009 (b): OpenThoughts3 has no id column (difficulty, source, domain, conversations), so source_id is a deterministic content id:
the first 32 hex characters of the sha256 of the first user turn. `source` stays a separate field."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_ot3", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)
convert.REVISIONS.update({convert.licence_row(s)["source"]: "1" * 40 for s in convert.ADAPTERS})  # pinned explicitly
SET = "sft-stem-code-openthoughts3"


def row(question, source="ai2-adapt-dev/openmath", answer="<think>\nAdd.\n</think>\n\n4"):
    return {"difficulty": 3, "source": source, "domain": "math",
            "conversations": [{"from": "human", "value": question}, {"from": "gpt", "value": answer}]}


def run(rows):
    lines, manifest = convert.convert(SET, rows, None, None)
    return [json.loads(l) for l in lines], manifest


def test_source_id_is_the_sha256_prefix_of_the_first_user_turn():
    (rec,), _ = run([row("What is 2+2?")])
    assert rec["source_id"] == hashlib.sha256("What is 2+2?".encode("utf-8")).hexdigest()[:32]
    assert re.fullmatch(r"[0-9a-f]{32}", rec["source_id"])


def test_same_first_turn_same_id_across_runs_and_row_order():
    a, b = row("What is 2+2?"), row("Name a prime above 10.")
    first, _ = run([a, b])
    second, _ = run([b, a])
    again, _ = run([a, b])
    ids = {r["source_id"] for r in first}
    assert [r["source_id"] for r in first] == [r["source_id"] for r in again]
    assert {r["source_id"] for r in second} == ids and len(ids) == 2
    by_text = {r["source_id"]: r for r in first}
    assert all(by_text[r["source_id"]]["text"] == r["text"] for r in second)


def test_a_different_first_user_turn_gives_a_different_id_even_with_the_same_answer_and_source():
    recs, _ = run([row("What is 2+2?"), row("What is 2+3?")])
    assert recs[0]["source_id"] != recs[1]["source_id"]


def test_the_answer_and_the_source_label_do_not_change_the_id():
    recs, _ = run([row("What is 2+2?"), row("What is 2+2?", source="other/set", answer="<think>\nx\n</think>\n\nfour")])
    assert recs[0]["source_id"] == recs[1]["source_id"]


def test_source_is_kept_as_its_own_field():
    recs, _ = run([row("What is 2+2?", source="ai2-adapt-dev/openmath")])
    assert recs[0]["source"] == "ai2-adapt-dev/openmath" and recs[0]["source"] != recs[0]["source_id"]


def test_source_id_is_no_longer_missing_or_a_row_index():
    (rec,), _ = run([row("What is 2+2?")])
    assert rec.get("source_id") and not str(rec["source_id"]).isdigit() and "/" not in rec["source_id"]


def test_other_sets_are_unchanged():
    lines, _ = convert.convert("sft-code-commitpackft", [{"commit": "c", "instruction": "Q", "response": "A"}], None, None)
    assert "source" not in json.loads(lines[0]) and json.loads(lines[0])["source_id"] == "c"


def test_a_row_without_a_user_turn_is_skipped_not_given_an_empty_id():
    bad = {"difficulty": 1, "source": "s", "domain": "d", "conversations": [{"from": "gpt", "value": "<think>\nx\n</think>\n\ny"}]}
    recs, manifest = run([bad])
    assert recs == [] and sum(manifest["skipped"].values()) == 1
