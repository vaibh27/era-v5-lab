"""leak_check.py: train shards against validation shards. Most tests write small shards directly with G6's baseline
tokenizer, so a leak can be planted; the last two run the pipeline with split all and its leak stage.

  python -m pytest teams/01-data-a/shards/tests/test_leak_check.py
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from synthetic_run import baseline_spec_config, make_run  # noqa: E402  (also puts shards/ and pipeline/ on the path)
import run_pipeline as rp  # noqa: E402
import run_shards  # noqa: E402,F401  (puts G6's folder on the path)
import leak_check as lc  # noqa: E402
from dataio.tokenizer import BrahmicTokenizer  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

BASE = BrahmicTokenizer().path
TOK = Tokenizer.from_file(str(BASE))
EOS_ID = 130_822
WATER = "The water cycle moves water between the sea, the air and the land.\n"
GO = "package main\n\nfunc area(r float64) float64 {\n\treturn 3.14159 * r * r\n}\n"
HINDI = "पानी समुद्र, हवा और ज़मीन के बीच घूमता है।\n"
STARS = "Stars form in clouds of gas and dust that collapse under their own gravity.\n"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_shard(folder, sid, docs, split=None, pack=None, tokenizer_sha=None):
    """One shard-v1 shard in folder: docs = [(doc_id, text)]. Returns its manifest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pack, number = sid.rsplit("-", 2)[0], sid.rsplit("-", 1)[1]
    split = split or sid.rsplit("-", 2)[1]
    ids, starts = [], [0]
    for _, text in docs:
        ids += TOK.encode(text, add_special_tokens=False).ids + [EOS_ID]
        starts.append(len(ids))
    header = np.zeros(256, dtype="<i4")
    header[:3] = (lc.MAGIC, lc.VERSION, len(ids))
    (folder / f"{sid}.bin").write_bytes(header.tobytes() + np.array(ids, dtype="<u4").tobytes())
    np.save(folder / f"{sid}.idx.npy", np.array(starts, dtype=np.int64))
    pq.write_table(pa.table({"doc_id": [d for d, _ in docs], "n_tokens": np.diff(starts).tolist()}), folder / f"{sid}.docs.parquet")
    m = {"schema_version": "shard-v1", "dataset_version": "test", "shard_id": sid, "pack_id": pack, "split": split,
         "payload_uri": f"{sid}.bin", "payload_sha256": sha(folder / f"{sid}.bin"), "payload_bytes": 1024 + 4 * len(ids),
         "index_uri": f"{sid}.idx.npy", "index_sha256": sha(folder / f"{sid}.idx.npy"),
         "sample_metadata_uri": f"{sid}.docs.parquet", "sample_metadata_sha256": sha(folder / f"{sid}.docs.parquet"),
         "doc_count": len(docs), "token_count": len(ids), "eos_token_id": EOS_ID, "tokenizer_sha256": tokenizer_sha or sha(BASE)}
    assert number.isdigit()
    (folder / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")
    return m


def run(tmp_path, train, validation, workers=1, out="leak"):
    """leak_check.main on the folders; returns (exit code, summary or None, leaks.csv rows or None)."""
    out = tmp_path / out
    code = lc.main(["--train", *map(str, train), "--validation", *map(str, validation), "--tokenizer", str(BASE),
                    "--out", str(out), "--workers", str(workers)])
    if not (out / lc.SUMMARY_OUT).is_file():
        return code, None, None
    with (out / lc.LEAKS_OUT).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == lc.LEAKS_HEADER
    return code, json.loads((out / lc.SUMMARY_OUT).read_text(encoding="utf-8")), rows[1:]


def test_no_shared_doc_passes_with_the_shard_list_hashes(tmp_path):
    t = write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", WATER), ("a1", GO)])
    v = write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", HINDI), ("h1", STARS)])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 0 and s["passed"] and rows == [] and s["leaks"]["pairs"] == 0
    assert s["sets"]["train"]["shard_list_sha256"] == hashlib.sha256(f"{t['payload_sha256']}  pk-a-train-000000\n".encode()).hexdigest()
    assert s["sets"]["validation"]["shard_list_sha256"] == hashlib.sha256(f"{v['payload_sha256']}  pk-a-validation-000000\n".encode()).hexdigest()
    assert (s["sets"]["train"]["docs"], s["sets"]["validation"]["docs"]) == (2, 2)
    assert s["sets"]["train"]["tokens"] == t["token_count"] and s["sets"]["train"]["dataset_versions"] == ["test"]
    assert s["shards"]["pk-a-train-000000"] == {"set": "train", "payload_sha256": t["payload_sha256"], "dataset_version": "test",
                                                 "docs": 2, "tokens": t["token_count"]}
    assert s["settings"]["tokenizer_sha256"] == sha(BASE) and s["settings"]["levels"] == ["doc_id", "tokens", "h1"]


def test_the_same_doc_in_train_and_validation_is_a_leak_at_every_level(tmp_path):
    write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", WATER), ("a1", GO)])
    write_shard(tmp_path / "tr", "pk-b-train-000000", [("b0", STARS)])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", HINDI), ("a1", GO)])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 1 and not s["passed"]
    assert rows == [["doc_id+tokens+h1", "pk-a-validation-000000", "1", "a1", "pk-a", "pk-a-train-000000", "1", "a1", "pk-a"]]
    assert s["leaks"] == {"pairs": 1, "validation_docs": 1, "train_docs": 1,
                          "by_level": {x: {"pairs": 1, "validation_docs": 1, "train_docs": 1} for x in lc.LEVELS}}


def test_a_case_and_spacing_variant_from_another_pack_is_an_h1_leak_only(tmp_path):
    write_shard(tmp_path / "tr", "pk-b-train-000000", [("b0", "the WATER cycle   moves water between the sea,\tthe air and the land.\n")])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", WATER)])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 1 and [r[0] for r in rows] == ["h1"] and rows[0][4] == "pk-a" and rows[0][8] == "pk-b"
    assert s["leaks"]["by_level"]["tokens"]["pairs"] == 0 and s["leaks"]["by_level"]["h1"]["pairs"] == 1


def test_the_same_doc_id_with_another_text_is_a_doc_id_leak_only(tmp_path):
    write_shard(tmp_path / "tr", "pk-a-train-000000", [("x1", WATER)])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("x1", STARS)])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 1 and [r[0] for r in rows] == ["doc_id"]


def test_docs_with_an_empty_h1_key_are_counted_not_matched(tmp_path):
    write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", WATER), ("a1", "   \n")])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", "​\n")])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 0 and rows == [] and s["empty_h1_keys"] == {"validation": 1, "train": 1}


def test_the_same_doc_in_two_validation_shards_is_counted_not_a_leak(tmp_path):
    write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", WATER)])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", STARS)])
    write_shard(tmp_path / "va", "pk-b-validation-000000", [("g0", STARS), ("g1", HINDI)])
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert code == 0 and s["passed"] and s["validation_docs_sharing_a_key"] == {"doc_id": 0, "tokens": 2, "h1": 2}


def test_one_folder_for_both_sets_gives_each_shard_to_its_split(tmp_path):
    write_shard(tmp_path / "all", "pk-a-train-000000", [("a0", WATER), ("a1", GO)])
    write_shard(tmp_path / "all", "pk-a-validation-000000", [("h0", GO)])
    for name in ("shards_summary.json", "cleaning_pipeline.json"):  # run files next to the shards are not shards
        (tmp_path / "all" / name).write_text("{}", encoding="utf-8")
    (tmp_path / "all" / "pk-a-train-000000.quality_report.json").write_text("{}", encoding="utf-8")
    code, s, rows = run(tmp_path, [tmp_path / "all"], [tmp_path / "all"])
    assert code == 1 and (s["sets"]["train"]["shards"], s["sets"]["validation"]["shards"]) == (1, 1)
    assert [r[0] for r in rows] == ["tokens+h1"]


def refuse_case(tmp_path, case):
    tr, va = tmp_path / "tr", tmp_path / "va"
    write_shard(tr, "pk-a-train-000000", [("a0", WATER)])
    write_shard(va, "pk-a-validation-000000", [("h0", STARS)])
    if case == "split":
        write_shard(va, "pk-b-train-000000", [("b0", GO)])
    elif case == "no-validation":
        shutil.rmtree(va)
        va.mkdir()
    elif case == "twice":
        write_shard(tmp_path / "tr2", "pk-a-train-000000", [("a0", WATER)])
        return [tr, tmp_path / "tr2"], [va]
    elif case == "two-tokenizers":
        write_shard(va, "pk-b-validation-000000", [("g0", GO)], tokenizer_sha="f" * 64)
    elif case == "tokenizer-file":
        for f in (tr / "pk-a-train-000000.json", va / "pk-a-validation-000000.json"):
            m = json.loads(f.read_text(encoding="utf-8"))
            f.write_text(json.dumps({**m, "tokenizer_sha256": "e" * 64}), encoding="utf-8")
    elif case == "payload":
        b = tr / "pk-a-train-000000.bin"
        data = bytearray(b.read_bytes())
        data[-5] ^= 1
        b.write_bytes(bytes(data))
    elif case == "orphan-bin":
        (tr / "pk-z-train-000000.bin").write_bytes(b"")
    elif case == "not-a-manifest":
        (tr / "notes.json").write_text('{"a": 1}', encoding="utf-8")
    return [tr], [va]


@pytest.mark.parametrize("case, says", [
    ("split", "a train shard in"), ("no-validation", "no validation shard"), ("twice", "pk-a-train-000000: in"),
    ("two-tokenizers", "2 tokenizers"), ("tokenizer-file", "the shards' tokenizer_sha256 is"),
    ("payload", "sha256 is not the manifest's payload_sha256"), ("orphan-bin", "no shard manifest next to it"),
    ("not-a-manifest", "not a shard manifest"),
])
def test_refused_inputs_write_nothing_and_remove_an_earlier_result(tmp_path, capsys, case, says):
    (tmp_path / "leak").mkdir()
    for name in (lc.SUMMARY_OUT, lc.LEAKS_OUT):
        (tmp_path / "leak" / name).write_text("old", encoding="utf-8")
    train, validation = refuse_case(tmp_path, case)
    code, s, rows = run(tmp_path, train, validation)
    assert code == 2 and s is None and not (tmp_path / "leak" / lc.LEAKS_OUT).exists()
    assert says in capsys.readouterr().err


def test_a_token_hash_collision_is_confirmed_and_dropped(tmp_path, monkeypatch):
    write_shard(tmp_path / "tr", "pk-a-train-000000", [("a0", WATER)])
    write_shard(tmp_path / "va", "pk-a-validation-000000", [("h0", STARS)])
    monkeypatch.setattr(lc, "key_of", lambda data: b"\0" * lc.KEY_BYTES)  # every key the same (in this process)
    code, s, rows = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"])
    assert s["hash_collisions"] == 1 and [r[0] for r in rows] == ["h1"]  # the h1 keys collide too, and have no second check
    assert s["leaks"]["by_level"]["tokens"]["pairs"] == 0


def test_the_outputs_are_the_same_with_one_and_three_workers(tmp_path):
    for p in ("pk-a", "pk-b", "pk-c"):
        write_shard(tmp_path / "tr", f"{p}-train-000000", [(f"{p}0", WATER), (f"{p}1", f"{p} {STARS}")])
        write_shard(tmp_path / "va", f"{p}-validation-000000", [(f"{p}h", f"{p} {GO}"), (f"{p}w", WATER.upper())])
    one = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"], workers=1, out="one")
    three = run(tmp_path, [tmp_path / "tr"], [tmp_path / "va"], workers=3, out="three")
    assert one[0] == three[0] == 1 and len(one[2]) == 9  # each of 3 upper-case validation docs against 3 train copies
    for name in (lc.SUMMARY_OUT, lc.LEAKS_OUT):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "three" / name).read_bytes()


def pipeline_run(tmp_path, monkeypatch, heldout_texts, leak=None):
    """A synthetic pipeline run of pk-a with split all, reconcile and stages.leak (default {}); the train part holds WATER
    and GO, the held-out part heldout_texts. Dedup removes nothing, so a held-out text that is also a train text leaks."""
    rows = lambda tag, texts: [{"doc_id": f"{tag}{k}", "text": t, "url": "", "lang_label": "en", "pack_id": "pk-a"}  # noqa: E731
                               for k, t in enumerate(texts)]
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    parts = {("train", "pk-a/part-00000.parquet"): rows("a_", [WATER, GO]), ("heldout", "pk-a/part-00000.parquet"): rows("h_", heldout_texts)}
    return make_run(tmp_path / "pipeline", monkeypatch, parts, reconcile=True, leak={} if leak is None else leak,
                    shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table), "split": "all"})


def test_the_leak_stage_ends_a_pipeline_run_and_is_recorded(tmp_path, monkeypatch):
    run_dir = pipeline_run(tmp_path, monkeypatch, [HINDI, STARS], leak={"workers": 2})
    m = json.loads((run_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
    rec = m["stages"][-1]
    assert [s["stage"] for s in m["stages"]][-3:] == ["shards", "reconcile", "leak"] and all(c["ok"] for c in m["checks"])
    s = json.loads((run_dir / "leak" / lc.SUMMARY_OUT).read_text(encoding="utf-8"))
    assert s["passed"] and rec["counts"] == {"train_shards": 1, "train_docs": 2, "train_tokens": s["sets"]["train"]["tokens"],
                                             "validation_shards": 1, "validation_docs": 2,
                                             "validation_tokens": s["sets"]["validation"]["tokens"],
                                             "leak_pairs": 0, "doc_id_pairs": 0, "tokens_pairs": 0, "h1_pairs": 0}
    assert rec["shard_list_sha256"] == {n: s["sets"][n]["shard_list_sha256"] for n in ("validation", "train")}
    assert rec["code_sha256"] == sha(Path(lc.__file__)) and rec["command"][-1] == "2" and rec["output"] == "leak"
    assert {c["check"] for c in rec["checks"]} == {"leak: it checked every shard the shard stage wrote",
                                                     "leak: no validation document is in a train shard (doc_id, tokens, H1 key of the decoded text)"}
    again = rp.run(run_dir.parents[1] / "pipeline.json", start="leak")  # resumed at the leak stage: the same record
    assert again["stages"][-1]["digest"] == rec["digest"] and again["stages"][-1]["counts"] == rec["counts"]


def test_a_leak_stops_the_pipeline_run_after_writing_the_leaks(tmp_path, monkeypatch):
    with pytest.raises(rp.Stop, match="leak: no validation document is in a train shard .*: 2 leaking pair"):
        pipeline_run(tmp_path, monkeypatch, [WATER, GO])
    run_dir = tmp_path / "pipeline" / "runs" / "test-run"
    with (run_dir / "leak" / lc.LEAKS_OUT).open(encoding="utf-8", newline="") as f:
        found = list(csv.reader(f))[1:]
    assert sorted((r[0], r[3], r[7]) for r in found) == [("tokens+h1", "h_0", "a_0"), ("tokens+h1", "h_1", "a_1")]
    m = json.loads((run_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert [s["stage"] for s in m["stages"]][-1] == "reconcile"  # the stage that stopped the run is not recorded
