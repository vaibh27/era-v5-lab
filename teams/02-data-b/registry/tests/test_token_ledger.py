import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import hashlib
import json
import pytest
import token_ledger as tl
from exposure_ledger import ExposureLedger, ExposureRefused
H = pathlib.Path(__file__).resolve().parents[1]


def commit(store, part, shards, tokens=None):
    """Write shard manifests and a done receipt that lists them (the committed layout). shards: [(sid, pack, lang, tokens, docs, split)]."""
    outs, total = [], 0
    for sid, pack, lang, tok, docs, split in shards:
        key = f"out/{part}/a/{split}/{sid}.json"
        f = store / key
        f.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"shard_id": sid, "pack_id": pack, "language": lang, "split": split, "token_count": tok, "doc_count": docs}).encode()
        f.write_bytes(raw)
        outs.append({"key": key, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        total += tok
    (store / "done").mkdir(exist_ok=True)
    (store / "done" / f"{part}.json").write_text(json.dumps({"part": part, "outputs": outs, "counts": {"tokens": total if tokens is None else tokens}}))


def stray(store, name, sid, pack, tokens, split="train"):
    """A manifest on disk that no done receipt lists (a loser attempt, a stray copy)."""
    (store / "out" / "loser").mkdir(parents=True, exist_ok=True)
    (store / "out" / "loser" / name).write_text(json.dumps({"shard_id": sid, "pack_id": pack, "language": "en", "split": split,
                                                            "token_count": tokens, "doc_count": 1}))


def test_ledger_counts_only_what_a_receipt_commits_and_keeps_splits_apart(tmp_path, capsys):
    store = tmp_path / "s"
    commit(store, "p1", [("a-1", "en-fineweb-edu", "en", 1000, 10, "train"), ("a-2", "en-fineweb-edu", "en", 500, 5, "train")])
    commit(store, "p2", [("b-1", "math-finemath", "en", 250, 2, "train"), ("b-v", "math-finemath", "en", 90, 1, "validation")])
    commit(store, "p3", [("c-1", "ind-xx", "hi", 100, 1, "train")])
    stray(store, "loser.json", "z-9", "en-fineweb-edu", 5000)                       # unreceipted: the intended winner is what counts
    (store / "other.json").write_text('{"x": 1}', encoding="utf-8")
    cons = tmp_path / "c.csv"
    cons.write_text("pack,tokens\nen-fineweb-edu,3000\n", encoding="utf-8")
    out = tmp_path / "l.json"
    assert tl.main(["--store", str(store), "--ledger", str(H / "TEN_T_LEDGER.md"), "--registry", str(H / "source_registry_v1.csv"),
                    "--consumed-csv", str(cons), "--json-out", str(out)]) == 0
    led = json.loads(out.read_text())
    assert led["total_tokens"] == 1850 and led["total_records"] == 18 and led["unique_documents"] is None
    assert led["splits"]["validation"]["tokens"] == 90 and led["splits"]["train"]["tokens"] == 1850
    assert led["languages"] == {"en": 1750, "hi": 100}
    rows = {r["pack"]: r for r in led["packs"]}
    assert rows["en-fineweb-edu"]["tokens"] == 1500 and rows["en-fineweb-edu"]["repeat_exposure"] == 2.0
    assert abs(led["fraction_of_10T_supply"] - 1850 / 10e12) < 1e-18
    assert "Supply as a fraction of the 10T cap" in capsys.readouterr().out


def test_a_duplicate_shard_id_in_two_receipts_is_refused(tmp_path):
    store = tmp_path / "s"
    commit(store, "p1", [("a-1", "x", "en", 10, 1, "train")])
    commit(store, "p2", [("a-1", "x", "en", 99, 1, "train")])
    with pytest.raises(tl.LedgerError, match="committed by two receipts"):
        tl.read_manifests(store)
    assert tl.main(["--store", str(store), "--json-out", str(tmp_path / "o.json")]) == 2


def test_the_same_shard_id_in_train_and_validation_is_two_shards(tmp_path):
    store = tmp_path / "s"
    commit(store, "p1", [("a-1", "x", "en", 10, 1, "train"), ("a-1", "x", "en", 4, 1, "validation")])
    assert sorted((m["split"], m["token_count"]) for m in tl.read_manifests(store)) == [("train", 10), ("validation", 4)]


def test_a_receipt_whose_tokens_or_objects_disagree_is_refused(tmp_path):
    store = tmp_path / "s"
    commit(store, "p1", [("a-1", "x", "en", 10, 1, "train")], tokens=11)
    with pytest.raises(tl.LedgerError, match="the receipt says 11"):
        tl.read_manifests(store)
    store2 = tmp_path / "s2"
    commit(store2, "p1", [("a-1", "x", "en", 10, 1, "train")])
    (store2 / "out/p1/a/train/a-1.json").write_text(json.dumps({"shard_id": "a-1", "pack_id": "x", "token_count": 12}))
    with pytest.raises(tl.LedgerError):
        tl.read_manifests(store2)


def test_a_repeated_consumption_row_is_refused(tmp_path):
    c = tmp_path / "c.csv"
    c.write_text("pack,tokens\np,10\np,20\n", encoding="utf-8")
    with pytest.raises(tl.LedgerError, match="two rows"):
        tl.read_consumed(c)


def test_stage_ids_are_words_not_slash_splits():
    assert tl.stage_ids("D1/D2 Indic and French; length-qualified D3 only") == ["D1", "D2", "D3"]
    assert tl.stage_ids("D2/SFT") == ["D2", "Post-training"]
    assert tl.stage_ids("D1") == ["D1"] and tl.stage_ids("") == [] and tl.stage_ids("D10 notes") == []


def test_stage_ceilings_read_from_the_ledger():
    c = tl.stage_ceilings(H / "TEN_T_LEDGER.md")
    assert c["D1"] == 8.3e12 and c["D2"] == 1.5e12 and c["Total"] == 10e12


def ev(i, **kw):
    base = dict(event_id=i, stage="D1", source="s", language="en", loaded=100, processed=90, padding=10, supervised_targets=0, tst_members=30, aux_targets=270)
    return dict(base, **kw)


def test_exposure_ledger_end_to_end_reconciles_and_refuses_the_next_overshoot(tmp_path):
    L = ExposureLedger(tmp_path / "e.jsonl", cap=300, stage_caps={"D1": 250})
    assert L.record(**ev("u1")) and L.record(**ev("u2", language="hi", source="t"))
    assert L.record(**ev("u2", language="hi", source="t")) is False                  # delivered twice: once
    with pytest.raises(ExposureRefused, match="other numbers"):
        L.record(**ev("u2", processed=80, padding=20, language="hi", source="t"))
    L.commit(["u1"])
    L.record(**ev("u3", stage="SFT", supervised_targets=40))                           # an attempt after rollback has its own id: counted again
    t = ExposureLedger(tmp_path / "e.jsonl", cap=300, stage_caps={"D1": 250}).totals()   # a fresh process: same counters (resume)
    assert (t["processed"], t["committed"], t["padding"], t["loaded"]) == (270, 90, 30, 300)
    assert (t["supervised_targets"], t["tst_members"], t["aux_targets"]) == (40, 90, 810)
    assert t["by_stage"] == {"D1": 180, "SFT": 90} and t["by_language"] == {"en": 180, "hi": 90}
    with pytest.raises(ExposureRefused, match="pass the cap"):                          # 270 + 90 > 300
        L.record(**ev("u4", stage="SFT"))
    assert L.totals()["processed"] == 270
    with pytest.raises(ExposureRefused, match="loaded"):
        L.record(**ev("u5", loaded=95))
    with pytest.raises(ExposureRefused, match="unknown event"):
        L.commit(["nope"])


def test_the_stage_ceiling_stops_before_the_global_cap(tmp_path):
    L = ExposureLedger(tmp_path / "e.jsonl", cap=10_000, stage_caps={"D1": 100})
    L.record(**ev("a"))
    with pytest.raises(ExposureRefused, match="stage D1"):
        L.record(**ev("b"))


def test_the_report_gives_processed_exposure_beside_supply(tmp_path, capsys):
    store = tmp_path / "s"
    commit(store, "p1", [("a-1", "en-x", "en", 1000, 10, "train")])
    L = ExposureLedger(tmp_path / "e.jsonl", cap=10**13)
    L.record(**ev("u1"))
    assert tl.main(["--store", str(store), "--exposure-log", str(tmp_path / "e.jsonl"), "--json-out", str(tmp_path / "o.json")]) == 0
    assert "Processed learner exposure: 90 of 10,000,000,000,000" in capsys.readouterr().out
    assert json.loads((tmp_path / "o.json").read_text())["exposure"]["tst_members"] == 30
