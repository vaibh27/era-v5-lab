"""run_pipeline.py through its shard stage with the real run_shards.py and shard_writer.py (G6's baseline tokenizer with
any_tokenizer, as in test_shard_writer.py), on a synthetic run. The runner's own tests (pipeline/tests) use a stand-in.

  python -m pytest teams/01-data-a/shards/tests/test_pipeline_shards.py
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from synthetic_run import baseline_spec_config, make_run, sha  # noqa: E402
import run_pipeline as rp  # noqa: E402  (synthetic_run put pipeline/ on the path)
import run_shards  # noqa: E402,F401  (puts G6's folder on the path)
from dataio.tokenizer import BrahmicTokenizer  # noqa: E402

BASE = BrahmicTokenizer().path
TEXTS = ["The water cycle moves water between the sea, the air and the land.\n",
         "package main\n\nfunc area(r float64) float64 {\n\treturn 3.14159 * r * r\n}\n"]


def rows(pack, tag):
    return [{"doc_id": f"{tag}{k}", "text": t, "url": "", "lang_label": "en", "pack_id": pack} for k, t in enumerate(TEXTS)]


def test_the_pipeline_runs_through_the_shard_stage(tmp_path, monkeypatch):
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    parts = {("train", "pk-a/part-00000.parquet"): rows("pk-a", "a_"), ("heldout", "pk-a/part-00000.parquet"): rows("pk-a", "h_")}
    run = make_run(tmp_path / "pipeline", monkeypatch, parts,
                   shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table)})
    manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
    stage = manifest["stages"][-1]
    assert stage["stage"] == "shards" and manifest["totals"]["shards_written"] == 1 and all(c["ok"] for c in manifest["checks"])
    assert stage["counts"]["written"] == 1 and stage["counts"]["not_sharded"] == 1 and stage["counts"]["failed"] == 0
    out = run / "shards"
    shard = json.loads((out / "pk-a-train-000000.json").read_text(encoding="utf-8"))
    assert shard["doc_count"] == 2 and shard["cleaning_pipeline_sha256"] == sha(run / "cleaning_pipeline.json") == stage["cleaning_pipeline_sha256"]
    assert (out / "cleaning_pipeline.json").read_bytes() == (run / "cleaning_pipeline.json").read_bytes()
    summary = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == "test-run" and summary["cleaning_pipeline_sha256"] == shard["cleaning_pipeline_sha256"]
    assert not list(out.glob("*heldout*")) and (run / "logs" / "shards.log").is_file()
    assert [c for c in manifest["checks"] if c["check"].startswith("shards: the shard files on disk verify") and c["ok"]]
    assert stage["digest"] == rp.digest(out)[0]  # the digest from the verification's hashes is the one a full read gives


def test_split_all_gives_validation_shards_that_reconcile_with_the_ledger(tmp_path, monkeypatch):
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    parts = {("train", "pk-a/part-00000.parquet"): rows("pk-a", "a_"), ("heldout", "pk-a/part-00000.parquet"): rows("pk-a", "h_")}
    run = make_run(tmp_path / "pipeline", monkeypatch, parts, reconcile=True,
                   shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table), "split": "all"})
    manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert all(c["ok"] for c in manifest["checks"])
    stage = next(s for s in manifest["stages"] if s["stage"] == "shards")
    assert stage["counts"]["written"] == 2 and stage["counts"]["not_sharded"] == 0 and "--split" in stage["command"]
    shard = json.loads((run / "shards" / "pk-a-validation-000000.json").read_text(encoding="utf-8"))
    assert shard["split"] == "validation" and shard["doc_count"] == 2
    rec = manifest["stages"][-1]
    assert rec["stage"] == "reconcile" and rec["counts"]["kept"] == rec["counts"]["in_shard"] == 4 and "not_sharded" not in rec["counts"]


def test_a_validation_slice_reconciles_its_left_out_docs(tmp_path, monkeypatch):
    from shard_writer import in_slice
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    parts = {("train", "pk-a/part-00000.parquet"): rows("pk-a", "a_"), ("heldout", "pk-a/part-00000.parquet"): rows("pk-a", "h_")}
    seed = next(n for n in range(100) if [in_slice(n, "pk-a", d, 0.5) for d in ("h_0", "h_1")] == [True, False])
    run = make_run(tmp_path / "pipeline", monkeypatch, parts, reconcile=True,
                   shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table), "split": "all",
                           "validation_fraction": 0.5, "validation_seed": seed})
    manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert all(c["ok"] for c in manifest["checks"])
    stage = next(s for s in manifest["stages"] if s["stage"] == "shards")
    assert stage["command"][-5:-1] == ["--validation-fraction", 0.5, "--validation-seed", seed]
    rec = manifest["stages"][-1]
    assert rec["counts"]["kept"] == 4 and rec["counts"]["in_shard"] == 3 and rec["counts"]["left_out:not_in_slice"] == 1, rec["counts"]
    assert any(c["check"].startswith("reconcile: the validation shards hold only documents of the validation slice") and c["ok"]
               for c in manifest["checks"])
    import reconcile_shards as rc  # a writer count that is not the slice recomputed fails the reconciliation
    summary_path = run / "shards" / "shards_summary.json"
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    s["parts"]["heldout/pk-a/part-00000.parquet"]["left_out"]["not_in_slice"] = 0
    summary_path.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(rc.Stop, match="the writer counted 0, recomputed 1"):
        rc.reconcile(run / "ledger", run / "shards", tmp_path / "rec")


def test_shards_damaged_after_run_shards_finished_stop_the_pipeline(tmp_path, monkeypatch):
    """run_shards.py verified its own output and found it good; the runner checks again, on its own."""
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    parts = {("train", "pk-a/part-00000.parquet"): rows("pk-a", "a_")}
    real = rp.run_script

    def run_script(script, args, stage, log):
        rc = real(script, args, stage, log)
        if stage == "shards":
            out = Path(args[args.index("--out") + 1])
            data = bytearray((out / "pk-a-train-000000.bin").read_bytes())
            data[1030] ^= 1
            (out / "pk-a-train-000000.bin").write_bytes(bytes(data))
        return rc
    monkeypatch.setattr(rp, "run_script", run_script)
    with pytest.raises(rp.Stop, match="the shard files on disk verify.*pk-a-train-000000.bin: sha256"):
        make_run(tmp_path / "pipeline", monkeypatch, parts, shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table)})
    manifest = json.loads((tmp_path / "pipeline" / "runs" / "test-run" / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert "shards" not in [s["stage"] for s in manifest["stages"]]


def test_url_and_source_stay_in_every_stage_up_to_the_shard_stage(tmp_path, monkeypatch):
    """Corpus-v2 staging keeps url and source in the parts (TSAI, 29 Nov): apply (its filter path, on a part dedup removed a row
    from), F2 and the final folder keep them row for row, a null url and source stay null, and the shard stage, which reads only
    doc_id, text and lang_label, still writes its shards."""
    import pyarrow.parquet as pq
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps({"packs": {"pk-a": {"language": "en", "script": "Latn", "domain": "web", "lane": "english"}}}), encoding="utf-8")
    attributed = lambda pack, tag: [dict(r, url=f"https://example.org/{r['doc_id']}", source="made-up-source") for r in rows(pack, tag)]
    attributed_rows = {("train", "pk-a/part-00000.parquet"): attributed("pk-a", "a_") + attributed("pk-a", "n_")[:1],
                       ("heldout", "pk-a/part-00000.parquet"): attributed("pk-a", "h_") + [dict(rows("pk-a", "m_")[0], url=None, source=None)]}
    run = make_run(tmp_path / "pipeline", monkeypatch, attributed_rows, f2_drop=["a_1"], removed=[("train", "pk-a/part-00000.parquet", 2)],
                   shards={"tokenizer": str(BASE), **baseline_spec_config(BASE), "any_tokenizer": True, "pack_table": str(table)})
    manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert all(c["ok"] for c in manifest["checks"]) and manifest["totals"]["shards_written"] == 1
    for (split, part), before in attributed_rows.items():
        final = pq.read_table(run / "final" / split / part)
        assert final.schema.names == list(before[0])                    # the input's columns, url and source among them
        kept = {r["doc_id"]: (r["url"], r["source"]) for r in final.to_pylist()}
        assert all(kept[r["doc_id"]] == (r["url"], r["source"]) for r in before if r["doc_id"] in kept)
        assert len(kept) == len(before) - 2 * (split == "train")        # dedup removed n_0 and F2 dropped a_1, nothing else
    heldout = pq.read_table(run / "final" / "heldout" / "pk-a/part-00000.parquet").to_pylist()
    assert (None, None) in {(r["url"], r["source"]) for r in heldout}   # a null url and source stay null
