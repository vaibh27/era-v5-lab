"""Per-document drop list (dataio/mixture/droplist.py) on the synthetic shard-v1 corpus, with a toy remove list in
Team 1's format (pack_id, split, part, row_in_part, doc_id). CPU only, no download. Needs pyarrow (docs.parquet).

Each fixture shard gets a docs.parquet as Team 1's shard writer writes it: doc_id (sha256 of the doc's tokens here)
and input_part `train/<pack>/part-<n>.parquet` per document, in shard order.
"""
from __future__ import annotations

import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dataio.mixture import loader as ml
from dataio.mixture import shards as shards_mod
from test_mixture_loader import Corpus, Fixed, check_pieces

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

FIELDS = ["pack_id", "split", "part", "row_in_part", "doc_id"]


def add_docs_parquet(c: Corpus, sha_in_manifest=True, skip=()):
    """Write <shard_id>.docs.parquet for every train shard of the corpus; returns {pack: [(input_part, doc_id)]} in
    DocTable order. One part per shard; doc_id = sha256 of the doc's token bytes."""
    keys = {}
    for man in sorted(c.root.glob("*-train-*.json")):
        m = json.loads(man.read_text())
        pack, sid = m["pack_id"], m["shard_id"]
        if pack in skip:
            continue
        num = int(sid.rsplit("-", 1)[1])
        before = sum(json.loads(p.read_text())["doc_count"]
                     for p in sorted(c.root.glob(f"{pack}-train-*.json")) if p.name < man.name)
        docs = c.docs[pack][before:before + m["doc_count"]]
        part = f"train/{pack}/part-{num:05d}.parquet"
        ids = [hashlib.sha256(d.tobytes()).hexdigest() for d in docs]
        path = c.root / f"{sid}.docs.parquet"
        pq.write_table(pa.table({"doc_id": ids, "input_part": [part] * len(ids),
                                 "input_row": list(range(len(ids))),
                                 "n_tokens": [len(d) for d in docs]}), path)
        m["sample_metadata_uri"] = path.name
        if sha_in_manifest:
            m["sample_metadata_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        man.write_text(json.dumps(m, indent=1))
        keys.setdefault(pack, []).extend((part, i) for i in ids)
    return keys


def write_list(path, rows):
    """A remove_list.csv: rows of (pack_id, input_part, doc_id[, row_in_part]). row_in_part only counts copies of
    one document (distinct values); 999 when not given."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for pack, input_part, doc_id, *row in rows:
            split, part = input_part.split("/", 1)
            w.writerow([pack, split, part, row[0] if row else 999, doc_id])
    return path


def docs_read(loader, c: Corpus, batches: int) -> dict:
    """pack -> set of doc indexes (in the corpus's full doc list) placed in batches 0..batches-1, found from the
    tokens themselves (every non-EOS id is unique to one doc), so a dropped doc cannot hide behind index shifts."""
    seen = {}
    for n in range(batches):
        b = loader.global_batch(n)
        ids = b[:, 1].numpy().ravel()
        ids = ids[(ids > 0) & (ids < len(c.lut))]
        hit = c.lut[ids]
        hit = hit[hit[:, 0] >= 0]
        for pi, d in {(int(a), int(b_)) for a, b_, _ in hit}:
            seen.setdefault(c.names[pi], set()).add(d)
    return seen


@pytest.fixture
def toy(tmp_path):
    """Corpus with docs.parquet and a toy drop list: 3 docs of code-py, 2 of en-web (one in each shard),
    1 of ind-hi-fw2 (always-on Indic), and 2 rows for a pack that is not in the shard set."""
    c = Corpus(tmp_path / "c")
    keys = add_docs_parquet(c)
    drop = {"code-py": [0, 5, 59], "en-web": [3, 41], "ind-hi-fw2": [7]}
    rows = [(p, *keys[p][i]) for p, ix in drop.items() for i in ix]
    rows += [("not-in-run", "train/not-in-run/part-00000.parquet", "ab" * 32),
             ("not-in-run", "train/not-in-run/part-00000.parquet", "cd" * 32)]
    path = write_list(tmp_path / "remove_list.csv", rows)
    return c, keys, drop, path


def cfg_with(c, path, **kw):
    cfg = c.config(**kw)
    cfg["drop_list"] = {"file": str(path)}
    return cfg


def test_listed_docs_are_never_read_and_all_others_are(toy):
    """Over enough batches to read every pack more than once, no dropped doc appears; every kept doc does; every
    piece still follows the #890 rules against its stored doc."""
    c, _, drop, path = toy
    L = ml.MixtureLoader(cfg_with(c, path))
    kept = SimpleNamespace(docs={p: [d for i, d in enumerate(c.docs[p]) if i not in drop.get(p, [])]
                                 for p in c.names})       # the doc table's order after the drop
    for n in range(3):
        check_pieces(kept, L.global_batch(n), L, n)
    seen = docs_read(L, c, 200)
    for pack, ix in drop.items():
        assert not set(ix) & seen.get(pack, set()), pack
    for pack in c.names:
        want = set(range(len(c.docs[pack]))) - set(drop.get(pack, []))
        assert seen.get(pack, set()) == want, pack


def test_supply_report_and_fingerprint(toy):
    """Supply falls by exactly the dropped docs' tokens; the header reports per-pack counts and the rows for packs
    not in the run; the fingerprint carries the drop list."""
    c, _, drop, path = toy
    base = ml.MixtureLoader(c.config())
    L = ml.MixtureLoader(cfg_with(c, path))
    for pack in c.names:
        gone = sum(len(c.docs[pack][i]) for i in drop.get(pack, []))
        assert L.supply[pack] == base.supply[pack] - gone, pack
        assert L.tables[pack].docs == base.tables[pack].docs - len(drop.get(pack, [])), pack
    rep = L.header()["drop_list"]
    assert rep["rows"] == 8 and rep["docs_dropped"] == 6 and rep["not_in_shards"] == 2 and rep["unmatched"] == 0
    assert rep["other_split"] == 0
    assert {p: v["docs_dropped"] for p, v in rep["packs"].items()} == {p: len(ix) for p, ix in drop.items()}
    assert rep["tokens_dropped"] == sum(len(c.docs[p][i]) for p, ix in drop.items() for i in ix)
    assert "drop_list_sha256" in L.config and L.config_sha256 != base.config_sha256
    assert any("drop list remove_list.csv: 6 docs" in note for note in L.notes)


def test_no_drop_list_keeps_the_fingerprint_and_batches(toy, tmp_path):
    """Without a drop list, or with one that drops nothing (only packs not in the run), the fingerprint, header
    keys and batches are those of a run without the key (existing runs resume unchanged)."""
    c, _, _, _ = toy
    base = ml.MixtureLoader(c.config())
    empty = write_list(tmp_path / "other_packs.csv",
                       [("not-in-run", "train/not-in-run/part-00000.parquet", "ef" * 32)])
    L = ml.MixtureLoader(cfg_with(c, empty))
    assert L.config_sha256 == base.config_sha256 and "drop_list_sha256" not in L.config
    assert "drop_list" not in base.header()
    for n in range(4):
        assert ml.batch_sha256(L.global_batch(n)) == ml.batch_sha256(base.global_batch(n))


def test_resume_same_list_is_exact_other_list_refused(toy, tmp_path):
    """Kill at batch 5 and resume with the same list: the same batches. Resume with another list, or with none:
    refused, naming the drop list."""
    c, keys, _, path = toy
    cfg = cfg_with(c, path)
    a = ml.MixtureLoader(cfg)
    want = [ml.batch_sha256(a.global_batch(n)) for n in range(5, 9)]
    for _ in range(5):
        a.next()
    st = json.loads(json.dumps(a.state_dict()))
    b = ml.MixtureLoader(cfg)
    b.load_state_dict(st)
    assert [ml.batch_sha256(b.global_batch(n)) for n in range(5, 9)] == want
    other = write_list(tmp_path / "other.csv", [("code-py", *keys["code-py"][1])])
    with pytest.raises(ValueError, match="drop list"):
        ml.MixtureLoader(cfg_with(c, other)).load_state_dict(st)
    with pytest.raises(ValueError, match="drop list"):
        ml.MixtureLoader(c.config()).load_state_dict(st)


def test_ranks_give_the_global_batch(toy):
    """dp_world 2: rank rows interleave to the single-process global batch (the drop list is applied the same on
    every rank)."""
    c, _, _, path = toy
    cfg = cfg_with(c, path)
    one = ml.MixtureLoader(cfg)
    ranks = [ml.MixtureLoader(cfg, dp_rank=r, dp_world=2) for r in range(2)]
    for n in range(3):
        g = one.global_batch(n)
        rows = [ranks[k % 2].batch(n)[k // 2] for k in range(g.shape[0])]
        assert all((rows[k] == g[k]).all() for k in range(g.shape[0]))


def test_index_cache_reuses_the_mask(toy, tmp_path):
    """With an index cache, the second start reads the saved keep mask (no parquet read) and gives the same
    batches."""
    c, _, _, path = toy
    cfg = cfg_with(c, path)
    cfg["runtime"]["index_cache_dir"] = str(tmp_path / "cache")
    a = ml.MixtureLoader(cfg)
    want = [ml.batch_sha256(a.global_batch(n)) for n in range(3)]
    assert len(list((tmp_path / "cache" / "drops").glob("*.keep.npy"))) == 3
    import dataio.mixture.droplist as dl
    orig, dl._docs_meta = dl._docs_meta, lambda s: pytest.fail("parquet read on a cached start")
    try:
        b = ml.MixtureLoader(cfg)
    finally:
        dl._docs_meta = orig
    assert [ml.batch_sha256(b.global_batch(n)) for n in range(3)] == want


@pytest.mark.parametrize("sha_in_manifest", [True, False], ids=["manifest-sha", "file-stat"])
def test_index_cache_follows_a_rewritten_docs_parquet(tmp_path, sha_in_manifest):
    """docs.parquet rewritten (two doc ids swapped; .bin and .idx unchanged): a cached start drops what a fresh
    read drops, not the old mask, and the fingerprint follows."""
    c = Corpus(tmp_path / "c")
    keys = add_docs_parquet(c, sha_in_manifest=sha_in_manifest)
    path = write_list(tmp_path / "rl.csv", [("code-py", *keys["code-py"][0])])
    cfg = cfg_with(c, path)
    cfg["runtime"]["index_cache_dir"] = str(tmp_path / "cache")
    first = ml.MixtureLoader(cfg)
    p = c.root / "code-py-train-000000.docs.parquet"
    t = pq.read_table(p).to_pydict()
    t["doc_id"][0], t["doc_id"][1] = t["doc_id"][1], t["doc_id"][0]
    pq.write_table(pa.table(t), p)
    if sha_in_manifest:
        man = c.root / "code-py-train-000000.json"
        m = json.loads(man.read_text())
        m["sample_metadata_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        man.write_text(json.dumps(m))
    cached = ml.MixtureLoader(cfg)
    fresh_cfg = json.loads(json.dumps(cfg))
    fresh_cfg["runtime"]["index_cache_dir"] = None
    fresh = ml.MixtureLoader(fresh_cfg)
    assert (cached.tables["code-py"].start == fresh.tables["code-py"].start).all()
    assert (cached.tables["code-py"].start != first.tables["code-py"].start).any()
    assert cached.config_sha256 == fresh.config_sha256 != first.config_sha256


def test_index_cache_epoch_orders_follow_what_is_dropped(tmp_path):
    """The rewritten docs.parquet makes the same list drop other docs with the same count and the same tokens (5 + 15
    tokens before, 10 + 10 after). The epoch orders cached for the old drop must not be reused: their shapes and
    token total still fit, and a stale order made the packing loop never finish. The doc table's key follows the
    kept documents (checked first, so a regression fails fast), and the batches equal a fresh start's."""
    c = Corpus(tmp_path / "c", rng=Fixed([4, 14, 9, 9, 23, 7, 31, 12]))
    assert [len(d) for d in c.docs["code-py"][:4]] == [5, 15, 10, 10]
    keys = add_docs_parquet(c)
    path = write_list(tmp_path / "rl.csv", [("code-py", *keys["code-py"][0]), ("code-py", *keys["code-py"][1])])
    cfg = cfg_with(c, path)
    cfg["runtime"]["index_cache_dir"] = str(tmp_path / "cache")
    first = ml.MixtureLoader(cfg)
    for _ in range(10):
        first.next()                                      # epoch orders cached for the first drop
    p = c.root / "code-py-train-000000.docs.parquet"
    t = pq.read_table(p).to_pydict()
    ids = t["doc_id"]
    ids[0], ids[2], ids[1], ids[3] = ids[2], ids[0], ids[3], ids[1]   # the listed ids now name docs 2 and 3
    pq.write_table(pa.table(t), p)
    man = c.root / "code-py-train-000000.json"
    m = json.loads(man.read_text())
    m["sample_metadata_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    man.write_text(json.dumps(m))
    cached = ml.MixtureLoader(cfg)
    assert cached.supply["code-py"] == first.supply["code-py"]
    assert cached.tables["code-py"].docs == first.tables["code-py"].docs
    assert cached.tables["code-py"].key != first.tables["code-py"].key
    fresh_cfg = json.loads(json.dumps(cfg))
    fresh_cfg["runtime"]["index_cache_dir"] = None
    fresh = ml.MixtureLoader(fresh_cfg)
    assert [ml.batch_sha256(cached.global_batch(n)) for n in range(10)] == \
           [ml.batch_sha256(fresh.global_batch(n)) for n in range(10)]


def _rewrite_ids(c, shard_id, ids, with_sha=True):
    """Write a shard's docs.parquet doc_id column as `ids` (and its manifest sha256, unless with_sha is False)."""
    p = c.root / f"{shard_id}.docs.parquet"
    t = pq.read_table(p).to_pydict()
    t["doc_id"] = list(ids)
    pq.write_table(pa.table(t), p)
    man = c.root / f"{shard_id}.json"
    m = json.loads(man.read_text())
    if with_sha:
        m["sample_metadata_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        m.pop("sample_metadata_sha256", None)
    man.write_text(json.dumps(m))


def test_cached_start_equals_fresh_start_under_random_changes(tmp_path):
    """Differential check of every cache the drop list touches (keep masks, kept tables, epoch orders): after each
    random change of the drop list and of the docs.parquet ids (doc lengths drawn from 3 values, so different
    drops often keep the same count and tokens), a start from the shared index cache gives the same doc tables,
    epoch orders, fingerprint and batches as a start without a cache. Epoch arrays are compared before any batch,
    so a stale cache fails here instead of hanging the packing loop."""
    rng = np.random.default_rng(20261204)
    c = Corpus(tmp_path / "c", rng=Fixed([4, 9, 14, 9, 4, 14, 9]))       # docs of 5, 10, 15 tokens
    keys = add_docs_parquet(c)
    packs = ["code-py", "en-web", "sci-pdf", "ind-hi-fw2"]
    shard_ids = {p: sorted(x.stem for x in c.root.glob(f"{p}-train-*.json")) for p in packs}
    ids_now = {s: pq.read_table(c.root / f"{s}.docs.parquet")["doc_id"].to_pylist()
               for p in packs for s in shard_ids[p]}
    cache = tmp_path / "cache"
    for trial in range(15):
        if trial % 3 == 0:                               # a new drop list
            rows = [(p, *keys[p][i]) for p in packs
                    for i in rng.choice(len(keys[p]), size=int(rng.integers(1, 5)), replace=False)]
            path = write_list(tmp_path / f"rl{trial}.csv", rows)
        else:                                            # the same list; one shard's ids rewritten: other documents
            p = packs[rng.integers(len(packs))]
            s = shard_ids[p][rng.integers(len(shard_ids[p]))]
            ids_now[s] = list(rng.permutation(ids_now[s]))
            _rewrite_ids(c, s, ids_now[s], with_sha=bool(trial % 2))
        cached_cfg = cfg_with(c, path)
        cached_cfg["runtime"]["index_cache_dir"] = str(cache)
        fresh_cfg = cfg_with(c, path)
        # reads what earlier trials cached; tables and epoch orders are compared before any batch is laid out
        cached, fresh = ml.MixtureLoader(cached_cfg), ml.MixtureLoader(fresh_cfg)
        assert cached.config_sha256 == fresh.config_sha256, trial
        for p in packs:
            for name in ("shard", "start", "length"):
                assert (getattr(cached.tables[p], name) == getattr(fresh.tables[p], name)).all(), (trial, p, name)
            for e in (0, 1):
                (o1, c1), (o2, c2) = cached._epoch(p, e), fresh._epoch(p, e)
                assert (o1 == o2).all() and (c1 == c2).all(), (trial, p, e)
        assert [ml.batch_sha256(cached.global_batch(n)) for n in range(3)] == \
               [ml.batch_sha256(fresh.global_batch(n)) for n in range(3)], trial


def test_kept_tables_are_memory_mapped_with_a_cache(toy, tmp_path):
    """With an index cache the kept-document tables are memory-mapped (shared by the ranks of a node), as the base
    tables are; without one they are plain arrays."""
    c, _, drop, path = toy
    cfg = cfg_with(c, path)
    cfg["runtime"]["index_cache_dir"] = str(tmp_path / "cache")
    L = ml.MixtureLoader(cfg)
    for p in drop:
        assert all(isinstance(getattr(L.tables[p], n), np.memmap) for n in ("shard", "start", "length")), p
    assert len(list((tmp_path / "cache" / "tables").glob("*.npy"))) == 3 * (len(c.names) + len(drop))


def test_fingerprint_does_not_depend_on_the_code(toy, monkeypatch):
    """The drop list's part of config_sha256 is the kept-document masks only: a loader code change (which changes
    every cache key) must not refuse a resume by itself."""
    c, _, _, path = toy
    before = ml.MixtureLoader(cfg_with(c, path))
    monkeypatch.setattr(shards_mod, "CODE_SHA", "other code")
    after = ml.MixtureLoader(cfg_with(c, path))
    assert after.config_sha256 == before.config_sha256
    assert after.tables["code-py"].key != before.tables["code-py"].key


def test_rows_of_another_split_are_counted_not_unmatched(toy, tmp_path):
    """Held-out rows (pipeline split heldout) in a train run are counted as other_split, never matched or refused."""
    c, keys, _, _ = toy
    part, doc = keys["code-py"][2]
    path = write_list(tmp_path / "split.csv", [("code-py", part, doc),
                                               ("code-py", part.replace("train/", "heldout/", 1), doc)])
    rep = ml.MixtureLoader(cfg_with(c, path)).header()["drop_list"]
    assert rep["docs_dropped"] == 1 and rep["other_split"] == 1 and rep["unmatched"] == 0


def test_global_dedup_drop_list_format(toy, tmp_path):
    """global_dedup.py's drop_list.csv (#1298): the exact 13-column header, with reason and kept copy. The same
    docs are dropped as with the 5-column remove list, and the reasons are counted in the report."""
    c, keys, drop, path = toy
    header = ["pack_id", "split", "part", "row_in_part", "doc_id", "reason", "priority_rule", "similarity", "stage",
              "kept_pack_id", "kept_part", "kept_row_in_part", "kept_doc_id"]
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    new = tmp_path / "drop_list.csv"
    with new.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, r in enumerate(rows):
            reason = ("H1", "H2", "licence")[i % 3]
            kept = ["", "", "", ""] if reason == "licence" else [r["pack_id"], r["part"], 0, "ee" * 32]
            w.writerow([r["pack_id"], r["split"], r["part"], r["row_in_part"], r["doc_id"], reason, 3, "0.85",
                        "within_pack", *kept])
    old, L = ml.MixtureLoader(cfg_with(c, path)), ml.MixtureLoader(cfg_with(c, new))
    assert L.config_sha256 == old.config_sha256
    assert all((L.tables[p].start == old.tables[p].start).all() for p in c.names)
    rep = L.header()["drop_list"]
    assert rep["docs_dropped"] == 6 and rep["rows_by_reason"] == {"H1": 3, "H2": 3, "licence": 2}
    assert old.header()["drop_list"]["rows_by_reason"] is None
    assert any("list rows by reason" in note for note in L.notes)


def test_unmatched_rows_error_or_warn(toy, tmp_path):
    """A row of a pack in the run that matches no doc (wrong part, or unknown doc_id) stops the start by default;
    with unmatched: warn it is counted and noted."""
    c, keys, _, _ = toy
    part, doc = keys["code-py"][2]
    rows = [("code-py", part, doc), ("code-py", "train/code-py/part-00009.parquet", doc),
            ("code-py", part, "00" * 32)]
    path = write_list(tmp_path / "bad.csv", rows)
    with pytest.raises(ValueError, match="2 row.s. of packs in this run match no document"):
        ml.MixtureLoader(cfg_with(c, path))
    cfg = cfg_with(c, path)
    cfg["drop_list"]["unmatched"] = "warn"
    L = ml.MixtureLoader(cfg)
    rep = L.header()["drop_list"]
    assert rep["docs_dropped"] == 1 and rep["unmatched"] == 2 and rep["packs"]["code-py"]["unmatched"] == 2
    assert any("unmatched rows per pack" in note for note in L.notes)


def _same_text(c, shard_id, docs, part=None):
    """Give docs (indexes in the shard) of a shard's docs.parquet one doc_id, as copies of one text have (Team 1's
    doc_id is sha256 of the original text), and optionally another input_part; manifest sha256 updated."""
    p = c.root / f"{shard_id}.docs.parquet"
    t = pq.read_table(p).to_pydict()
    for i in docs:
        t["doc_id"][i] = "copy-of-one-text"
        if part:
            t["input_part"][i] = part
    pq.write_table(pa.table(t), p)
    man = c.root / f"{shard_id}.json"
    m = json.loads(man.read_text())
    m["sample_metadata_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    man.write_text(json.dumps(m))
    return t["input_part"][docs[0]]


@pytest.mark.parametrize("listed, dropped, kept, unmatched", [(1, [3], 2, 0), (2, [3, 4], 1, 0), (3, [3, 4, 5], 0, 0),
                                                              (4, [3, 4, 5], 0, 1)])
def test_copies_of_one_text_drop_as_many_as_listed(tmp_path, listed, dropped, kept, unmatched):
    """A part holds 3 copies of one text (docs 3, 4, 5: one doc_id). The list names `listed` of them (distinct
    row_in_part): the first min(listed, 3) in shard order are dropped, the rest kept, extra rows unmatched. The H1
    case: dedup keeps one copy and lists the others, and the kept copy must stay."""
    c = Corpus(tmp_path / "c")
    add_docs_parquet(c)
    part = _same_text(c, "code-py-train-000000", [3, 4, 5])
    path = write_list(tmp_path / "rl.csv", [("code-py", part, "copy-of-one-text", r) for r in range(listed)])
    cfg = cfg_with(c, path)
    cfg["drop_list"]["unmatched"] = "warn"
    base, L = ml.MixtureLoader(c.config()), ml.MixtureLoader(cfg)
    gone = set(base.tables["code-py"].start.tolist()) - set(L.tables["code-py"].start.tolist())
    assert sorted(gone) == [int(base.tables["code-py"].start[i]) for i in dropped]
    rep = L.header()["drop_list"]["packs"]["code-py"]
    assert rep == {"rows": listed, "docs_dropped": len(dropped), "copies_kept": kept, "unmatched": unmatched,
                   "tokens_dropped": sum(len(c.docs["code-py"][i]) for i in dropped)}


def test_copies_across_shards_and_repeated_lines(tmp_path):
    """One part spanning two shards with a copy in each (the last doc of shard 0, the first of shard 1): one listed
    row drops the copy in shard 0 and keeps the other. A line repeated with the same row_in_part counts once."""
    c = Corpus(tmp_path / "c")
    add_docs_parquet(c)
    part = _same_text(c, "en-web-train-000000", [39])
    _same_text(c, "en-web-train-000001", [0], part=part)
    path = write_list(tmp_path / "rl.csv", [("en-web", part, "copy-of-one-text", 7)] * 2)
    base, L = ml.MixtureLoader(c.config()), ml.MixtureLoader(cfg_with(c, path))
    t0, t1 = base.tables["en-web"], L.tables["en-web"]
    assert t1.docs == t0.docs - 1
    gone = {(int(s), int(x)) for s, x in zip(t0.shard, t0.start)} - {(int(s), int(x)) for s, x in zip(t1.shard, t1.start)}
    assert gone == {(0, int(t0.start[39]))}
    rep = L.header()["drop_list"]
    assert rep["rows"] == 2 and rep["packs"]["en-web"] == {"rows": 1, "docs_dropped": 1, "copies_kept": 1,
                                                           "unmatched": 0, "tokens_dropped": len(c.docs["en-web"][39])}


def test_refusals(toy, tmp_path):
    """Missing docs.parquet for a listed pack, a changed docs.parquet, a list without the needed columns, a bad
    option, and a list that empties a pack: each stops the start with a clear message."""
    c, keys, _, path = toy
    p = c.root / "code-go-train-000000.docs.parquet"
    raw = p.read_bytes()
    p.unlink()
    go = write_list(tmp_path / "go.csv", [("code-go", *keys["code-go"][0])])
    with pytest.raises(ValueError, match="docs.parquet.*not next to the manifest"):
        ml.MixtureLoader(cfg_with(c, go))
    p.write_bytes(raw[:-8] + b"\0" * 8)
    with pytest.raises(ValueError, match="sha256 differs from sample_metadata_sha256"):
        ml.MixtureLoader(cfg_with(c, go))
    p.write_bytes(raw)
    t = pq.read_table(p).to_pydict()
    t["input_part"][3] = None                             # a document that could not be matched
    pq.write_table(pa.table(t), p)
    m = json.loads((c.root / "code-go-train-000000.json").read_text())
    m["sample_metadata_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (c.root / "code-go-train-000000.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="1 document.s. with no input_part"):
        ml.MixtureLoader(cfg_with(c, go))
    cols = tmp_path / "cols.csv"
    cols.write_text("pack_id,doc_id\ncode-go,abc\n")
    with pytest.raises(ValueError, match="missing \\['split', 'part'\\]"):
        ml.MixtureLoader(cfg_with(c, cols))
    cfg = cfg_with(c, path)
    cfg["drop_list"]["unmatched"] = "ignore"
    with pytest.raises(ValueError, match="unmatched"):
        ml.MixtureLoader(cfg)
    cfg = cfg_with(c, path)
    cfg["drop_list"]["extra"] = 1
    with pytest.raises(ValueError, match="drop_list"):
        ml.MixtureLoader(cfg)
    cfg["drop_list"] = {}                                 # an empty block is refused, not ignored
    with pytest.raises(ValueError, match="drop_list"):
        ml.MixtureLoader(cfg)
    every = write_list(tmp_path / "all.csv", [("sci-pdf", *k) for k in keys["sci-pdf"]])
    with pytest.raises(ValueError, match="removes every document of pack sci-pdf"):
        ml.MixtureLoader(cfg_with(c, every))
