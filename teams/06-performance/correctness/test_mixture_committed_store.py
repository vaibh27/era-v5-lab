"""V2-LD-004: the loader and the token ledger read a synced store through its committed attempt folders only. CPU only, no download.

A store has done/<part>.json naming the committed out/<part>/<attempt>/ folder. A losing or partial attempt sits next to it. Pointing the
loader at the store root used to find both attempts and stop on a duplicate shard_id (or, with a partial attempt, read uncommitted output).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from dataio.mixture import shards as sh
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

TEAMS = Path(__file__).resolve().parents[2]
WIN, LOSE = "aaaaaaaaaaaa-000", "bbbbbbbbbbbb-001"
PART = "ind-xx-fw2--p0"


def _ledger():
    spec = importlib.util.spec_from_file_location("token_ledger_t", TEAMS / "02-data-b" / "registry" / "token_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_store(tmp_path, with_loser=True, partial_loser=False):
    store = tmp_path / "store"
    win = store / "out" / PART / WIN
    Corpus(win, seed=1)
    if with_loser:
        lose = store / "out" / PART / LOSE
        Corpus(lose, seed=2)
        if partial_loser:                                           # a worker killed after some of its files
            for p in sorted(lose.glob("*.bin"))[1:]:
                p.unlink()
    (store / "done").mkdir()
    outs = [{"key": f"out/{PART}/{WIN}/{p.name}", "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(win.iterdir()) if p.is_file()]
    (store / "done" / f"{PART}.json").write_text(json.dumps({"part": PART, "outputs": outs}))
    return store, win


def read(root):
    return sh.read_shards(root, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)


def test_the_store_root_loads_exactly_the_committed_winner(tmp_path):
    store, win = make_store(tmp_path)
    got = read(store)
    assert got and all(s.bin_path.parent == win for s in got)
    assert [s.shard_id for s in got] == [s.shard_id for s in read(win)]


def test_a_partial_losing_attempt_is_not_read(tmp_path):
    store, win = make_store(tmp_path, partial_loser=True)
    assert all(s.bin_path.parent == win for s in read(store))


def test_the_old_behaviour_would_have_found_both_attempts(tmp_path):
    store, win = make_store(tmp_path)
    assert len(list((store / "out").rglob("*-train-*.json"))) == 2 * len(list(win.glob("*-train-*.json")))   # what rglob over the root sees
    assert len(sh.find_manifests(store)) == len(list(win.glob("*.json")))                                       # what find_manifests returns now


def test_a_raw_attempt_tree_without_done_markers_is_refused_with_instructions(tmp_path):
    store, _ = make_store(tmp_path)
    for p in (store / "done").glob("*.json"):
        p.unlink()
    with pytest.raises(ValueError) as e:
        read(store)
    assert "attempt folders" in str(e.value) and "store_roots" in str(e.value)
    with pytest.raises(ValueError):
        read(store / "out")


def test_a_committed_folder_given_directly_still_loads(tmp_path):
    store, win = make_store(tmp_path)
    assert read(win)


def test_a_store_whose_committed_folder_is_missing_is_refused(tmp_path):
    store, win = make_store(tmp_path)
    import shutil
    shutil.rmtree(win)
    with pytest.raises(ValueError) as e:
        read(store)
    assert "not in the store" in str(e.value)


def test_the_loader_and_the_ledger_use_the_same_catalog_digest_and_the_same_shards(tmp_path):
    store, win = make_store(tmp_path)
    tl = _ledger()
    led = tl.build(store, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")
    assert led["catalog_sha256"] == sh.catalog_of_roots(store) and len(led["catalog_sha256"]) == 64


def test_the_ledger_counts_only_the_committed_winner_and_nothing_from_a_raw_tree(tmp_path):
    store, win = make_store(tmp_path)
    tl = _ledger()
    led = tl.build(store, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")
    assert led["total_tokens"] == sum(s.token_count for s in read(win)) and led["total_tokens"] > 0
    for p in (store / "done").glob("*.json"):
        p.unlink()
    raw = tl.build(store, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")
    assert raw["total_tokens"] == 0 and raw["catalog_sha256"] is None      # the losing and the winning attempt are both unselected


def test_the_catalog_digest_changes_when_a_committed_object_changes(tmp_path):
    store, _ = make_store(tmp_path)
    before = sh.catalog_of_roots(store)
    m = store / "done" / f"{PART}.json"
    d = json.loads(m.read_text())
    d["outputs"][0]["sha256"] = "1" * 64
    m.write_text(json.dumps(d))
    assert sh.catalog_of_roots(store) != before


# ---- V3-LD-002: the committed store resolver is strict -----------------------------------------------------------------------------

def _marker(store):
    return store / "done" / f"{PART}.json"


def _rewrite(store, fn):
    d = json.loads(_marker(store).read_text())
    fn(d)
    _marker(store).write_text(json.dumps(d))


@pytest.mark.parametrize("case", ["invalid_json", "missing_outputs", "empty_outputs", "outputs_not_a_list", "output_without_sha"])
def test_v3_ld002_a_malformed_done_marker_refuses_and_never_reopens_the_attempts(tmp_path, case):
    store, _ = make_store(tmp_path)                                  # winner and loser both under out/<part>/
    if case == "invalid_json":
        _marker(store).write_text("{not json")
    elif case == "missing_outputs":
        _rewrite(store, lambda d: d.pop("outputs"))
    elif case == "empty_outputs":
        _rewrite(store, lambda d: d.update(outputs=[]))
    elif case == "outputs_not_a_list":
        _rewrite(store, lambda d: d.update(outputs="x"))
    else:
        _rewrite(store, lambda d: d["outputs"][0].pop("sha256"))
    with pytest.raises(ValueError):
        sh.find_manifests(store)
    with pytest.raises(ValueError):
        read(store)
    with pytest.raises(ValueError):
        sh.catalog_of_roots(store)                                   # not the digest of zero entries


def test_v3_ld002_the_ledger_and_the_helpers_refuse_the_same_markers(tmp_path):
    store, _ = make_store(tmp_path)
    _rewrite(store, lambda d: d.update(outputs=[]))
    sl = sh._store_layout()
    with pytest.raises(sl.StoreLayoutError):
        sl.upload_dir_strict(store, PART)
    assert sl.upload_dir(store, PART)[2]                              # the permissive form reports problems and gives no layout
    with pytest.raises(sl.StoreLayoutError):
        sl.committed_catalog_sha256(store)


def test_v3_ld002_a_valid_legacy_layout_is_recognised_from_its_keys(tmp_path):
    store = tmp_path / "store"
    Corpus(store / "out" / PART, seed=1)
    (store / "done").mkdir()
    folder = store / "out" / PART
    outs = [{"key": f"out/{PART}/{p.name}", "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(folder.iterdir()) if p.is_file()]
    _marker(store).write_text(json.dumps({"part": PART, "outputs": outs}))
    sl = sh._store_layout()
    assert sl.upload_dir(store, PART)[1] == "legacy" and read(store)


def test_v3_ld002_an_unlisted_manifest_in_the_winning_folder_is_not_admitted(tmp_path):
    store, win = make_store(tmp_path)
    listed = sorted(sh.find_manifests(store))
    extra = win / "zz-train-000009.json"
    extra.write_text(json.dumps({"shard_id": "zz-train-000009"}))
    assert sorted(sh.find_manifests(store)) == listed and extra not in listed
    assert all(s.bin_path.parent == win and s.shard_id != "zz-train-000009" for s in read(store))


def test_v3_ld002_missing_object_wrong_size_and_manifest_digest_refuse(tmp_path):
    store, win = make_store(tmp_path)
    man = sorted(win.glob("*-train-*.json"))[0]
    raw = man.read_bytes()
    man.write_bytes(raw.replace(b"shard-v1", b"shard-v2", 1))        # same size, other content: the receipt's sha256 no longer matches
    with pytest.raises(ValueError, match="sha256"):
        sh.find_manifests(store)
    man.write_bytes(raw)
    assert sh.find_manifests(store)
    idx = sorted(win.glob("*.idx.npy"))[0]
    idx_raw = idx.read_bytes()
    idx.write_bytes(idx_raw + b"x")
    with pytest.raises(ValueError, match="bytes"):
        sh.find_manifests(store)
    idx.unlink()
    with pytest.raises(ValueError, match="not in the store"):
        sh.find_manifests(store)


def test_v3_ld002_a_manifest_payload_digest_that_the_marker_does_not_list_refuses(tmp_path):
    store, win = make_store(tmp_path)
    man = sorted(win.glob("*-train-*.json"))[0]
    m = json.loads(man.read_text())
    m["payload_sha256"] = "0" * 64
    man.write_text(json.dumps(m))
    _rewrite(store, lambda d: [o.update(bytes=man.stat().st_size, sha256=hashlib.sha256(man.read_bytes()).hexdigest()) for o in d["outputs"] if o["key"].endswith(man.name)])
    with pytest.raises(ValueError, match="payload"):
        sh.find_manifests(store)


def test_v3_ld002_mixed_prefixes_refuse(tmp_path):
    store, win = make_store(tmp_path)
    _rewrite(store, lambda d: d["outputs"][0].update(key=d["outputs"][0]["key"].replace(WIN, LOSE)))
    with pytest.raises(ValueError, match="more than one prefix"):
        sh.find_manifests(store)


def test_v3_ld002_loader_and_ledger_resolve_the_same_manifests(tmp_path):
    store, win = make_store(tmp_path)
    (win / "zz-train-000009.json").write_text(json.dumps({"shard_id": "zz-train-000009", "pack_id": "zz", "token_count": 1}))   # unlisted
    tl = _ledger()
    ledger_ids = sorted(m["shard_id"] for m in tl.read_manifests(store))
    loader_ids = sorted(json.loads(p.read_text())["shard_id"] for p in sh.find_manifests(store))
    assert ledger_ids == loader_ids and "zz-train-000009" not in loader_ids


# ---- V4-LD-002: the index of a shard is a required, listed dependency of its manifest ---------------------------------------------------
def _marker(store):
    return store / "done" / f"{PART}.json"


def test_v4_ld002_a_valid_receipt_with_binary_manifest_and_index_loads(tmp_path):
    store, win = make_store(tmp_path)
    assert read(store)


def test_v4_ld002_an_index_the_receipt_does_not_list_refuses_before_the_loader(tmp_path):
    store, win = make_store(tmp_path)
    _rewrite(store, lambda d: d.update(outputs=[o for o in d["outputs"] if not o["key"].endswith(".idx.npy")]))
    with pytest.raises(ValueError, match="index"):
        sh.find_manifests(store)
    with pytest.raises(ValueError, match="index"):
        read(store)


def test_v4_ld002_a_conflicting_index_hash_refuses(tmp_path):
    store, win = make_store(tmp_path)
    _rewrite(store, lambda d: [o.update(sha256="0" * 64) for o in d["outputs"] if o["key"].endswith(".idx.npy")])
    with pytest.raises(ValueError, match="sha256"):
        sh.find_manifests(store)


def test_v4_ld002_an_index_outside_the_committed_attempt_refuses(tmp_path):
    store, win = make_store(tmp_path)
    man = sorted(win.glob("*-train-*.json"))[0]
    m = json.loads(man.read_text())
    m["index_uri"] = f"../{LOSE}/{m['shard_id']}.idx.npy"
    man.write_text(json.dumps(m))
    _rewrite(store, lambda d: [o.update(bytes=man.stat().st_size, sha256=hashlib.sha256(man.read_bytes()).hexdigest()) for o in d["outputs"] if o["key"].endswith(man.name)])
    with pytest.raises(ValueError, match="outside"):
        sh.find_manifests(store)


def test_v4_ld002_a_fresh_mirror_copied_only_from_the_receipt_objects_loads_the_same_documents(tmp_path):
    import shutil
    store, win = make_store(tmp_path)
    mirror = tmp_path / "mirror"
    (mirror / "done").mkdir(parents=True)
    shutil.copy(_marker(store), mirror / "done" / _marker(store).name)
    for o in json.loads(_marker(store).read_text())["outputs"]:      # only what the receipt lists
        dst = mirror / o["key"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(store / o["key"], dst)
    a, b = read(store), read(mirror)
    assert [s.shard_id for s in a] == [s.shard_id for s in b] and a
    assert [(s.token_count, s.doc_count) for s in a] == [(s.token_count, s.doc_count) for s in b]
