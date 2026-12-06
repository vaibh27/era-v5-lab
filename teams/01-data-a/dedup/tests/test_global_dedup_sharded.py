"""R2b: global_dedup_sharded.py gives global_dedup.py's drop list, sharded, in TSAI's scope of 5 Dec (H2 within each lane,
H1 across lanes), on made-up data.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_global_dedup_sharded.py -q
"""
import csv
import json
import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pygments")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dedup  # noqa: E402
import global_dedup as gd  # noqa: E402
import global_dedup_sharded as gs  # noqa: E402
from h1_sha256 import write_csv  # noqa: E402
from test_global_dedup import gd_config, read_csv, run_gd, sign_all, stream_store  # noqa: E402
from test_minhash_overlap import edit, prose, sample, write  # noqa: E402

PACKS = ["code-go", "en-a", "en-b", "math-x", "en-c"]
LANES = {"en-a": "web", "en-b": "web", "math-x": "math", "code-go": "code", "en-c": "science"}


def lanes_sample():
    """sample()'s parts, plus a pack in another lane holding an exact copy of a web document (one H1 across lanes), a
    near copy of another web document (H2 across lanes: not in the scope) and a near pair of its own (H2 in its lane)."""
    parts = sample()
    rng = random.Random(11)
    a = parts["train/en-a/part-00000.parquet"][0][1]
    c = parts["train/en-a/part-00000.parquet"][2][1]
    x = prose(rng)
    parts["train/en-c/part-00000.parquet"] = [("c1", a), ("c2", edit(rng, c, 1)), ("c3", x), ("c4", edit(rng, x, 1)),
                                              ("c5", prose(rng))]
    return parts


def build(root, parts, lanes=LANES, store="store", caps=None):
    """Signed parts in a streamed store whose queue gives each part its lane (and cap)."""
    write(root, parts)
    sign_all(root, parts)
    s = stream_store(root, parts, store=store)
    q = s / "queue.jsonl"
    entries = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    for e in entries:
        lane = lanes[e["part"].split("--")[0]]
        e["lane"] = lane
        if caps and lane in caps:
            e["lane_cap_b"] = caps[lane]
    q.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return s


def gs_config(root, **over):
    p = root / "gs.json"
    p.write_text(json.dumps({"store": "store", "queue": "store/queue.jsonl", "out": "out/gs", "pack_order": PACKS,
                             "default_licence_usable": True, **over}))
    return p


def run_gs(monkeypatch, root, cfg_path):
    monkeypatch.setattr(gs, "REPO", root)
    monkeypatch.setattr(gd, "REPO", root)
    monkeypatch.setattr(dedup, "REPO", root)
    return gs.run(gs.load_config(cfg_path))


def stream_gd(monkeypatch, root, store, out):
    return run_gd(monkeypatch, root, gd_config(root, signatures=None, allow_no_manifest=False, store=store,
                                               queue=f"{store}/queue.jsonl", inputs="", out=out, pack_order=PACKS))


def reference(monkeypatch, root, parts, lanes=LANES):
    """The single-machine path in R2b's scope: global_dedup.py on each lane's parts alone for H2, its H1 over all parts,
    both through one dedup.py run, then global_dedup.py's drop list."""
    stream_gd(monkeypatch, root, "store", "out/ref_all")
    allv = root / "out/ref_all/overlap"
    docs = pq.read_table(allv / "overlap_docs.parquet").to_pylist()
    row_of = {(d["split"], d["part"], d["row_in_part"]): d["row"] for d in docs}
    pack_of = {d["row"]: d["pack"] for d in docs}
    h1 = [r for r in read_csv(allv / "overlap_matches.csv") if r["rule"] == "H1"]
    word, code = [], []
    for lane in sorted(set(lanes.values())):
        lp = {k: v for k, v in parts.items() if lanes[k.split("/")[1]] == lane}
        stream_store(root, lp, store=f"store_{lane}")
        stream_gd(monkeypatch, root, f"store_{lane}", f"out/ref_{lane}")
        lv = root / f"out/ref_{lane}/overlap"
        ld = {d["row"]: d for d in pq.read_table(lv / "overlap_docs.parquet").to_pylist()}
        for r in read_csv(lv / "overlap_matches.csv"):
            if r["rule"] != "H2":
                continue
            a = row_of[(ld[int(r["row_a"])]["split"], ld[int(r["row_a"])]["part"], ld[int(r["row_a"])]["row_in_part"])]
            b = row_of[(ld[int(r["row_b"])]["split"], ld[int(r["row_b"])]["part"], ld[int(r["row_b"])]["row_in_part"])]
            (word if r["word_jaccard"] != "" else code).append((a, b, r["word_jaccard"], r["code_jaccard"]))
    rows = [(int(r["row_a"]), int(r["row_b"]), "H1", r["word_jaccard"], r["code_jaccard"]) for r in h1]
    rows += [(a, b, "H2", w, c) for a, b, w, c in sorted(word)] + [(a, b, "H2", w, c) for a, b, w, c in sorted(code)]
    out = root / "out/ref"
    ov = out / "overlap"
    ov.mkdir(parents=True, exist_ok=True)
    (ov / "overlap_docs.parquet").write_bytes((allv / "overlap_docs.parquet").read_bytes())
    write_csv(ov / "overlap_matches.csv", ["row_a", "row_b", "rule", "stage", "pack_a", "pack_b", "word_jaccard",
                                           "code_jaccard"],
              ([a, b, rule, "within_pack" if pack_of[a] == pack_of[b] else "cross_pack", pack_of[a], pack_of[b], w, c]
               for a, b, rule, w, c in rows))
    files = {f: {"sha256": gd.sha256_file(ov / f)} for f in ("overlap_matches.csv", "overlap_docs.parquet")}
    (ov / "overlap_summary.json").write_text(json.dumps({"status": "complete", "outputs": files}))
    dedup.run({**dedup.DEFAULTS, "results": "out/ref/overlap", "inputs": "", "out": "out/ref/dedup", "pack_order": PACKS,
               "default_licence_usable": True},
              urls_of=lambda d: ({r: "" for r in d}, len({(x["split"], x["part"]) for x in d.values()}),
                                 len({(x["split"], x["part"]) for x in d.values()})))
    gd.drop_list_from_dedup(out)
    return out / "drop_list.csv"


def test_one_lane_with_every_part_gives_global_dedups_drop_list(tmp_path, monkeypatch):
    parts = sample()
    build(tmp_path, parts, lanes={k: "all" for k in LANES})
    one = stream_gd(monkeypatch, tmp_path, "store", "out/gd")
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=3, parts_per_job=2))
    for f in ("drop_list.csv", "dedup/remove_list.csv", "dedup/dedup_log.jsonl"):
        assert (tmp_path / "out/gs" / f).read_bytes() == (tmp_path / "out/gd" / f).read_bytes(), f
    assert s["documents_dropped"] == one["documents_dropped"] > 0
    assert s["qualifying_pairs_by_rule"] == one["qualifying_pairs_by_rule"]
    assert s["status"] == "complete" and all(s["invariants"].values())


@pytest.mark.parametrize("over", [{"max_bucket": 1}, {"bands": 21, "rows_per_band": 6}])
def test_star_buckets_and_21x6_match_global_dedup_too(tmp_path, monkeypatch, over):
    parts = sample()
    build(tmp_path, parts, lanes={k: "all" for k in LANES})
    run_gd(monkeypatch, tmp_path, gd_config(tmp_path, signatures=None, allow_no_manifest=False, store="store",
                                            queue="store/queue.jsonl", inputs="", out="out/gd", pack_order=PACKS, **over))
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=2, **over))
    assert (tmp_path / "out/gs/drop_list.csv").read_bytes() == (tmp_path / "out/gd/drop_list.csv").read_bytes()
    if "max_bucket" in over:
        assert sum(v["lsh"]["word"].get("star_buckets", 0) for v in s["per_lane"].values()) > 0


def test_several_lanes_give_the_single_machine_drop_list_in_tsais_scope(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts)
    ref = reference(monkeypatch, tmp_path, parts)
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=2, parts_per_job=1))
    assert (tmp_path / "out/gs/drop_list.csv").read_bytes() == ref.read_bytes()
    drops = {(d["pack_id"], d["doc_id"]): d for d in read_csv(tmp_path / "out/gs/drop_list.csv")}
    # the exact copy across lanes goes once (H1); the near copy across lanes stays; the near pair inside a lane goes
    assert ("en-c", "c1") in drops and drops[("en-c", "c1")]["reason"] == "H1"
    assert ("en-c", "c2") not in drops
    assert {("en-c", "c3"), ("en-c", "c4")} & set(drops)
    assert sorted(s["per_lane"]) == ["code", "math", "science", "web"]
    assert sum(v["dropped"] for v in s["per_lane"].values()) == s["documents_dropped"]
    assert s["invariants"]["h2_pairs_within_one_lane"]


def test_bucket_counts_job_sizes_and_workers_do_not_change_the_drop_list(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts)
    run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=1, parts_per_job=16))
    first = (tmp_path / "out/gs/drop_list.csv").read_bytes()
    for i, over in enumerate(({"buckets": 4, "parts_per_job": 1}, {"buckets": 2, "workers": 2}, {"bands": 16})):
        run_gs(monkeypatch, tmp_path, gs_config(tmp_path, out=f"out/gs{i}", **over))
        assert (tmp_path / f"out/gs{i}/drop_list.csv").read_bytes() == first, over


def test_a_stopped_run_resumes_and_another_runs_work_folder_is_refused(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts)
    run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=2))
    first = (tmp_path / "out/gs/drop_list.csv").read_bytes()
    work = tmp_path / "out/gs/work"
    done = sorted(work.rglob("*.done"))
    for f in done[::3]:           # as if the run had stopped before these jobs finished
        f.unlink()
    (work / "h1" / "h1" / "h1.done").unlink(missing_ok=True)
    run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=2))
    assert (tmp_path / "out/gs/drop_list.csv").read_bytes() == first
    # the same work folder with other lanes is another run
    q = tmp_path / "store/queue.jsonl"
    q.write_text(q.read_text().replace('"lane": "science"', '"lane": "web"'))
    with pytest.raises(gd.Fatal, match="another run"):
        run_gs(monkeypatch, tmp_path, gs_config(tmp_path, buckets=2))


def test_the_lanes_and_caps_come_from_the_queue(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts, caps={"web": 220, "math": 100})
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, expected_lanes=["web", "math", "code", "science"]))
    assert s["per_lane"]["web"]["cap_b"] == 220 and s["per_lane"]["code"]["cap_b"] is None
    assert s["per_lane"]["web"]["documents"] == sum(len(v) for k, v in parts.items() if LANES[k.split("/")[1]] == "web")
    q = tmp_path / "store/queue.jsonl"
    lines = q.read_text().splitlines()
    e = json.loads(lines[0]); del e["lane"]
    q.write_text("\n".join([json.dumps(e)] + lines[1:]) + "\n")
    with pytest.raises(gd.Fatal, match="no lane"):
        run_gs(monkeypatch, tmp_path, gs_config(tmp_path, out="out/gs2"))
    e["lane"] = "web"; e["lane_cap_b"] = 5
    q.write_text("\n".join([json.dumps(e)] + lines[1:]) + "\n")
    with pytest.raises(gd.Fatal, match="two caps"):
        run_gs(monkeypatch, tmp_path, gs_config(tmp_path, out="out/gs3"))
    q.write_text("\n".join(lines) + "\n")
    with pytest.raises(gd.Fatal, match="expected_lanes"):
        run_gs(monkeypatch, tmp_path, gs_config(tmp_path, out="out/gs4", expected_lanes=["web"]))


def test_the_summary_is_one_reconcile_reads(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts)
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path))
    summary = json.loads((tmp_path / "out/gs/global_dedup_summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["outputs"]["drop_list.csv"]["sha256"] == gd.sha256_file(tmp_path / "out/gs/drop_list.csv")
    assert {p["part"] for p in summary["signature_parts"]} == set(parts)
    for k in ("same_as_single_machine_path", "mixed_code_text_pairs_unresolved", "text_reread", "not_applied", "scope"):
        assert k in summary
    with open(tmp_path / "out/gs/drop_list.csv", newline="") as f:
        assert next(csv.reader(f)) == ["pack_id", "split", "part", "row_in_part", "doc_id", "reason", "priority_rule",
                                       "similarity", "stage", "kept_pack_id", "kept_split", "kept_part",
                                       "kept_row_in_part", "kept_doc_id"]
    for step in ("h1_map", "h1_reduce"):
        assert summary["jobs"][step]["jobs"] >= 1
    assert all(v["jobs"]["verify"]["jobs"] >= 1 for v in s["per_lane"].values())


def test_a_pack_with_an_unusable_licence_loses_every_train_document(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts)
    stream_gd(monkeypatch, tmp_path, "store", "out/gd")
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, licence_usable={"en-c": False}))
    drops = read_csv(tmp_path / "out/gs/drop_list.csv")
    assert {d["doc_id"] for d in drops if d["pack_id"] == "en-c"} == {d for d, _ in parts["train/en-c/part-00000.parquet"]}
    assert s["dropped_by_reason"].get("licence", 0) >= 1


def caps_table(root, rows, name="caps.csv"):
    """A caps table in #1406's layout (pack_id, lane, lane_cap_b), plus a lane the queue does not use."""
    lines = ["lane,lane_cap_b,pack_id,queued"] + [f"{lane},{cap},{pack},yes" for pack, lane, cap in rows]
    (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return name


TABLE = [("en-a", "web", "220.000"), ("en-b", "web", "220.000"), ("math-x", "math", "100.000"),
         ("code-go", "code", "350.000"), ("en-c", "science", ""), ("sci-y", "science", ""),
         ("ind-hi-x", "indic-hi", "12.400")]


def test_the_queue_is_checked_against_the_approved_caps_table(tmp_path, monkeypatch):
    parts = lanes_sample()
    build(tmp_path, parts, caps={"web": 220, "math": 100, "code": 350})
    s = run_gs(monkeypatch, tmp_path, gs_config(tmp_path, lanes_file=caps_table(tmp_path, TABLE)))
    # a queue holding only some of the table's lanes (no indic-hi) passes; the summary names the table
    assert s["lanes_file"]["path"] == "caps.csv" and "indic-hi" in s["lanes_file"]["lanes"]
    assert len(s["lanes_file"]["sha256"]) == 64 and sorted(s["per_lane"]) == ["code", "math", "science", "web"]
    refused = [
        ("a lane missing", [r for r in TABLE if r[1] != "science"], "not in caps"),
        ("a pack in another lane", [(p, "web" if p == "en-c" else ln, "220.000" if p == "en-c" else c)
                                    for p, ln, c in TABLE], "is in lane web"),
        ("another cap", [(p, ln, "200.000" if ln == "web" else c) for p, ln, c in TABLE], "lane_cap_b 220"),
        ("a blank cap where the queue has one", [(p, ln, "" if ln == "math" else c) for p, ln, c in TABLE],
         "lane_cap_b 100"),
    ]
    for i, (why, rows, match) in enumerate(refused):
        with pytest.raises(gd.Fatal, match=match):
            run_gs(monkeypatch, tmp_path, gs_config(tmp_path, out=f"out/gs_r{i}",
                                                    lanes_file=caps_table(tmp_path, rows, f"caps{i}.csv")))


@pytest.mark.parametrize("rows, match", [
    ([("en-a", "web", "nan")], "finite"),
    ([("en-a", "web", "-1")], "finite"),
    ([("en-a", "web", "x")], "finite"),
    ([("en-a", "web", "220"), ("en-a", "math", "100")], "two lanes"),
    ([("en-a", "web", "220"), ("en-b", "web", "")], "two caps"),
    ([("en-a", "a/b", "1")], "without /"),
])
def test_a_bad_caps_table_is_refused(tmp_path, rows, match):
    with pytest.raises(gd.Fatal, match=match):
        gs.read_lanes_file(tmp_path / caps_table(tmp_path, rows))


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1])
def test_a_nan_or_negative_cap_in_the_queue_is_refused(tmp_path, cap):
    q = tmp_path / "queue.jsonl"
    q.write_text(json.dumps({"part": "en-a--part-00000", "lane": "web", "lane_cap_b": cap}) + "\n")
    with pytest.raises(gd.Fatal, match="finite"):
        gs.read_lanes(q)
