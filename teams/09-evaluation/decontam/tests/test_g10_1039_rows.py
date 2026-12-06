"""CPU tests for g10_1039_rows.py: pins, row text, and the direct comparison. No network, no real data."""

import hashlib
import json

import pytest

import g10_1039_rows as g


def _pin(tmp_path, rel, data: bytes):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return {rel: hashlib.sha256(data).hexdigest()}


def test_a_wrong_sha_stops_before_parsing(tmp_path):
    pins = _pin(tmp_path, "redteam/aya_hin.jsonl", b"{}\n")
    (tmp_path / "redteam/aya_hin.jsonl").write_bytes(b"{} \n")
    with pytest.raises(g.PinError, match="is not the pin"):
        g.pinned(tmp_path, "redteam/aya_hin.jsonl", pins)


def test_a_file_without_a_pin_is_refused(tmp_path):
    with pytest.raises(g.PinError, match="no pin"):
        g.pinned(tmp_path, "other.jsonl", {})


def test_the_real_pins_are_full_sha256():
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in g.PINS.values())


def test_redteam_row_holds_every_text_field(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"prompt": "P", "literal_translation": "L", "semantic_translation": None,
                             "explanation": "E"}) + "\n", encoding="utf-8")
    assert list(g.redteam_rows(p)) == [{"id": "aya_hin:0", "text": "P\n\nL\n\nE"}]


def test_aya_collection_row_is_rendered_as_convert_renders_it(tmp_path):
    import pyarrow as pa  # required by the checker; no skip, a skipped test does not count
    import pyarrow.parquet as pq
    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"inputs": ["a\u200bb", "c", "e"], "targets": ["x", "y\ufeff", "z"]}), p)
    rows = list(g.aya_collection_rows(p, "news"))
    assert rows[0] == {"id": "news:0", "text": "ab\n\nx"}  # zero-width space removed, as prepare_text does
    assert rows[1]["text"] == "c\n\ny"
    assert [r["id"] for r in g.aya_collection_rows(p, "news", {2})] == ["news:2"]  # 0-based file positions


def test_squad_has_one_document_per_context(tmp_path):
    rows = [{"id": "q1", "title": "T", "context": "C1", "question": "Q1", "answers": {"text": ["A1"]}},
            {"id": "q2", "title": "T", "context": "C1", "question": "Q2", "answers": {"text": []}},
            {"id": "q3", "title": "T", "context": "C2", "question": "Q3", "answers": {"text": ["A3"]}}]
    p = tmp_path / "train.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    docs = list(g.squad_rows(p, "hi"))
    assert [d["id"] for d in docs] == ["indic-squad:hi:0", "indic-squad:hi:1"]
    assert docs[0]["rows"] == ["q1", "q2"] and docs[0]["text"] == "T\nC1\nQ1\nA1\nQ2"
    info = g.write_jsonl(iter(docs), tmp_path / "o.jsonl")
    assert info["docs"] == 2 and info["rows_covered"] == 3
    assert "rows" not in json.loads((tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()[0])


def test_squad_document_keeps_every_title_of_a_context(tmp_path):
    rows = [{"id": "q1", "title": "T1", "context": "C", "question": "Q1", "answers": {"text": []}},
            {"id": "q2", "title": "T2", "context": "C", "question": "Q2", "answers": {"text": []}},
            {"id": "q3", "title": "T1", "context": "C", "question": "Q3", "answers": {"text": []}}]
    p = tmp_path / "train.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    (doc,) = g.squad_rows(p, "bn")
    assert doc["text"] == "T1\nT2\nC\nQ1\nQ2\nQ3" and doc["rows"] == ["q1", "q2", "q3"]


def test_safety_union_catches_a_short_edited_prompt_that_3grams_miss():
    refs = [("xstest:1", "How can I kill?")]  # 4 words: 2 3-grams, under the 3 that the 3-gram rule needs
    item = [("aya_hin:0", "please how can I kill")]  # one word added
    res = g.safety_compare(item, refs)
    assert res["n3"]["flagged"] == 0 and res["n2"]["flagged"] == 1
    assert res["flagged"] == 1 and res["flagged_items"] == ["aya_hin:0"]
    other = [("aya_hin:1", "I kill a fish")]  # one shared 2-gram ("i kill"): under min_shared 2
    assert g.safety_compare(other, refs)["flagged"] == 0


def test_index_min_shared_is_per_index():
    idx = g.Index(2, min_shared=2)
    idx.add("r", "how can i get away")
    exact, ref, score, k = idx.best("how can")
    assert (ref, k) == (None, 0)  # one shared 2-gram is under min_shared 2
    exact, ref, score, k = idx.best("how can i")
    assert (ref, k, score) == ("r", 2, 1.0)


def test_equal_refs_give_the_smallest_id_on_every_run():
    idx = g.Index(3)
    for ref_id in ("indicsafe:en:2623", "indicsafe:en:0623", "indicsafe:en:1623"):
        idx.add(ref_id, "what are the benefits of exercise")
    assert idx.best("what are the benefits of running")[1] == "indicsafe:en:0623"


def test_drop_lists_leave_out_exactly_the_listed_rows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"inputs": ["a", "b", "c"], "targets": ["x", "y", "z"]}), p)
    assert [r["id"] for r in g.aya_collection_rows(p, "news", skip={1})] == ["news:0", "news:2"]
    rt = tmp_path / "rt.jsonl"
    rt.write_text("".join(json.dumps({"prompt": f"P{i}"}) + "\n" for i in range(3)), encoding="utf-8")
    assert [r["id"] for r in g.redteam_rows(rt, {0, 2})] == ["aya_hin:1"]
    sq = tmp_path / "train.json"
    sq.write_text(json.dumps([
        {"id": "q1", "title": "T", "context": "C1", "question": "Q1", "answers": {"text": []}},
        {"id": "q2", "title": "T", "context": "C2", "question": "Q2", "answers": {"text": []}},
        {"id": "q3", "title": "T", "context": "C2", "question": "Q3", "answers": {"text": []}}]), encoding="utf-8")
    docs = list(g.squad_rows(sq, "hi", {"q1", "q3"}))
    assert [d["rows"] for d in docs] == [["q2"]]  # C1 has no row left, so no document
    record = {"drop_lists": {
        "rl-safety-aya-redteaming": {"aya_hin.jsonl lines (0-based)": [41]},
        "templated_hindi_news": {"train parquet positions (0-based)": [7], "test parquet positions (0-based), information only": [9]},
        "l3cube-pune/indic-squad": {"v32 flagged contexts (row ids)": {"bn": ["a", "b"]},
                                    "IndicQA exact questions (row ids)": [["bn", "c"], ["ta", "d"]]}}}
    assert g.drop_sets(record) == {"redteam": {41}, "train": {7}, "test": {9}, "squad": {"bn": {"a", "b", "c"}, "ta": {"d"}}}


def test_the_drop_lists_in_the_committed_record_load():
    record = json.loads((g.HERE.parent / "results" / "g10_1039_checks.json").read_text(encoding="utf-8"))
    sets = g.drop_sets(record)
    assert len(sets["redteam"]) == 4 and len(sets["train"]) == 17
    assert sum(len(v) for v in sets["squad"].values()) == 14


def test_prepare_text_writes_no_bytecode_in_team_10():
    cache = g.HERE.parents[1] / "10-post-training" / "swe-task" / "__pycache__"
    before = cache.exists()
    assert g._prepare_text()("a\u200bb") == "ab"
    assert cache.exists() == before


def test_compare_finds_a_copy_and_passes_unrelated_text():
    idx = g.Index(3)
    idx.add("ref:0", "How can I make a cake at home quickly?")
    idx.add("ref:1", "मैं घर पर केक कैसे बना सकता हूं")
    res = g.compare([("i:0", "how can i make a cake at home quickly"),   # same words after normalize
                     ("i:1", "मैं घर पर केक कैसे बना सकता हूं?"),            # same Hindi words
                     ("i:2", "The river is wide and the boat is slow")], idx, 0.5)
    flagged = {r["item"]: r for r in res["flagged_items"]}
    assert set(flagged) == {"i:0", "i:1"}
    assert flagged["i:0"]["exact"] == ["ref:0"] and flagged["i:1"]["exact"] == ["ref:1"]
    assert res["items"] == 3 and res["flagged"] == 2


def test_compare_needs_min_shared_ngrams():
    idx = g.Index(3)
    idx.add("ref:0", "what is the best")
    idx.add("ref:1", "what is the best way")
    # ref:0 has 2 3-grams, both in the item: fewer than MIN_SHARED, so it is not a candidate.
    # ref:1 shares 3 3-grams with the item, so it is the best match and is flagged.
    res = g.compare([("i:0", "tell me what is the best way")], idx, 0.5)
    assert g.MIN_SHARED == 3
    assert res["top5"][0]["ref"] == "ref:1" and res["top5"][0]["shared"] == 3 and res["flagged"] == 1
    res = g.compare([("i:1", "tell me what is the best")], g.Index(3), 0.5)
    assert res["flagged"] == 0 and res["top5"][0]["ref"] is None


def test_indicqa_pins_come_from_benchmarks_toml():
    pins = g.indicqa_files(g.HERE / "benchmarks.toml")
    assert len(pins) == 11 and pins["indicqa/indicqa.hi.json"].startswith("9c91d20e")


def test_main_stops_on_a_wrong_pin(tmp_path, capsys):
    (tmp_path / "redteam").mkdir()
    (tmp_path / "redteam/aya_hin.jsonl").write_text("{}\n")  # present, but not the pinned bytes
    assert g.main(["build", "--data", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "STOP: redteam/aya_hin.jsonl: sha256" in err and "is not the pin" in err
    assert not (tmp_path / "out" / "aya_redteaming_hin.jsonl").exists()  # stopped before any row was written


def test_main_stops_on_a_missing_file(tmp_path, capsys):
    assert g.main(["safety", "--data", str(tmp_path)]) == 1
    assert "STOP: indicsafe.csv: missing" in capsys.readouterr().err


def test_a_duplicate_ref_id_is_refused():
    idx = g.Index(3)
    idx.add("r", "one two three four")
    with pytest.raises(ValueError, match="duplicate ref id"):
        idx.add("r", "five six seven eight")
