"""part_invariants.py --store (Capstone 6): the R3 balances for a streamed run, read from what each part uploaded.

A store is laid out as stream_v1.py leaves it: out/<part id>/ holds the shards stage's output (run_shards.py in streaming
mode: shards, shards_summary.json, the part manifest, the MinHash files), done/<part id>.json the done marker that
stream_v1.done_record() makes from it, and queue.jsonl names every part with its raw file's sha256. The clean job is the
stand-in of test_streaming_provenance.py, with its cleaning report; the shard writer, verify_shards.py and done_record are
real. Made-up documents only.

  python -m pytest teams/01-data-a/shards/tests/test_store_invariants.py
"""
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_streaming_provenance import (cfg, dictionary, raw_sha, rows, run, sha, shards, shards_no_f2, stream_part,  # noqa: E402,F401
                                       table)
import part_invariants as pi  # noqa: E402  (synthetic_run put pipeline/ on the path)

_spec = importlib.util.spec_from_file_location("stream_v1", HERE.parents[2] / "02-data-b" / "pipeline" / "stream_v1.py")
stream_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stream_v1)

COMMIT = "a" * 40
PARTS = (("pk-a", "a", ("a1",)), ("pk-b", "b", ()))  # (pack, doc tag, F2 drops)


def part_id(pack):
    return f"train--{pack}--part-00000"


def add_part(store, work_root, cfg, table, dictionary, pack, tag, f2_drop=(), no_f2=False, docs=None):
    """Stream one part into the store: the worker's stages, its upload out/<id>/, its done marker and its queue line."""
    pid, name = part_id(pack), f"train/{pack}/part-00000.parquet"
    work = work_root / pid
    stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", docs or rows(pack, tag), f2_drop=() if no_f2 else f2_drop)
    report = work / "00-clean" / "reports" / f"{name}.json"  # the cleaner's drops by rule (the stand-in drops one row)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"rule_counts": {"DA-E1-001": {"drop": 1, "keep": 3}, "DA-C3-002": {"drop": 0, "keep": 3}}}),
                      encoding="utf-8")
    out = store / "out" / pid
    assert (shards_no_f2 if no_f2 else shards)(work, cfg, table, out, dictionary) == 0
    (store / "done").mkdir(parents=True, exist_ok=True)
    outputs = [{"key": f"out/{pid}/{f.relative_to(out).as_posix()}", "bytes": f.stat().st_size, "sha256": sha(f)}  # stream_v1's list
               for f in sorted(out.rglob("*")) if f.is_file()]
    (store / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outputs, **stream_v1.done_record(out, COMMIT)}),
                                                encoding="utf-8")
    with open(store / "queue.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"part": pid, "files": [{"name": "part-00000.parquet", "sha256": raw_sha(name)}], "worker": "shared"}) + "\n")
    return out


@pytest.fixture
def store(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    for pack, tag, drop in PARTS:
        add_part(store, tmp_path / "work", cfg, table, dictionary, pack, tag, drop)
    return store


def check(store, **kw):
    return pi.check_store(store, store / "queue.jsonl", **kw)


def edit(path, change):
    d = json.loads(path.read_text(encoding="utf-8"))
    change(d)
    path.write_text(json.dumps(d), encoding="utf-8")


def part_manifest(store, pack):
    return store / "out" / part_id(pack) / "parts" / "train" / pack / "part-00000.parquet.json"


def test_a_streamed_store_balances_with_every_reason_named(store):
    r = check(store)
    assert r["ok"], r["problems"]
    a = r["parts"]["train/pk-a/part-00000.parquet"]
    assert a["rows_in"] == 4 and a["written_docs"] == 2 and a["dropped"] == {"clean:DA-E1-001": 1, "f2:dropped": 1}
    b = r["parts"]["train/pk-b/part-00000.parquet"]
    assert b["rows_in"] == 4 and b["written_docs"] == 3 and b["dropped"] == {"clean:DA-E1-001": 1}
    t = r["totals"]
    assert t["parts"] == 2 and t["shards"] == 2 and t["rows_in_equals_written_plus_dropped_plus_excluded"]
    assert r["run"]["mode"] == "store" and r["run"]["files_hashed"] and r["run"]["pins"]["f2"] == "run"
    assert r["run"]["pins"]["script_commit"] == COMMIT


def test_a_no_f2_store_balances_too(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    for pack, tag, _ in PARTS:
        add_part(store, tmp_path / "work", cfg, table, dictionary, pack, tag, no_f2=True)
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["run"]["pins"]["f2"] == "not run by decision" and r["run"]["pins"]["f2_set_sha256"] == ""
    assert r["parts"]["train/pk-a/part-00000.parquet"]["dropped"] == {"clean:DA-E1-001": 1}


def test_a_store_that_mixes_f2_modes_fails(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-a", "a", ("a1",))
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-b", "b", no_f2=True)
    r = check(store)
    assert not r["ok"] and any("more than one f2" in p for p in r["problems"])


def test_a_queued_part_not_done_and_an_upload_not_queued_fail(store):
    (store / "done" / f"{part_id('pk-b')}.json").unlink()
    shutil.copytree(store / "out" / part_id("pk-a"), store / "out" / "train--pk-z--part-00000")
    r = check(store)
    assert not r["ok"]
    assert f"{part_id('pk-b')}: not done" in r["problems"]
    assert "out/train--pk-z--part-00000: uploaded but not queued" in r["problems"]


def test_a_payload_bit_flip_is_caught_by_hashing_the_upload(store):
    out = store / "out" / part_id("pk-a")
    bin_path = next(out.glob("*.bin"))
    data = bytearray(bin_path.read_bytes())
    data[-1] ^= 1  # same size, same header: only the sha256 differs
    bin_path.write_bytes(bytes(data))
    assert check(store, hash_files=False)["ok"]  # the balances alone do not see it
    r = check(store)
    assert not r["ok"] and any("sha256 differs from the manifest" in p for p in r["problems"])


def test_a_changed_signature_file_is_caught(store):
    sig = next((store / "out" / part_id("pk-a") / "minhash").rglob("*.sig.npy"))
    sig.write_bytes(b"other bytes")
    r = check(store)
    assert not r["ok"] and any("signature file" in p for p in r["problems"])


def test_done_marker_counts_must_be_the_uploads(store):
    edit(store / "done" / f"{part_id('pk-a')}.json", lambda d: d["counts"].update(docs=99))
    r = check(store)
    assert not r["ok"] and any("done marker's counts" in p and "docs" in p for p in r["problems"])


def test_the_raw_sha256_must_be_the_queued_files(store):
    lines = (store / "queue.jsonl").read_text(encoding="utf-8").splitlines()
    q = json.loads(lines[0])
    q["files"][0]["sha256"] = "0" * 64
    (store / "queue.jsonl").write_text("\n".join([json.dumps(q)] + lines[1:]) + "\n", encoding="utf-8")
    r = check(store)
    assert not r["ok"] and any("raw sha256 is not one of the queue entry's files" in p for p in r["problems"])


def test_rows_that_do_not_add_up_fail(store):
    edit(part_manifest(store, "pk-a"), lambda d: d["final"].update(rows=1))
    r = check(store)
    assert not r["ok"] and any("final rows 1 != clean output_rows 3 - F2 drops 1" in p for p in r["problems"])


def test_drops_not_named_by_rule_fail(store):
    edit(part_manifest(store, "pk-b"), lambda d: d["clean"]["summary"].pop("rule_drops"))
    r = check(store)
    assert not r["ok"] and any("not named by rule" in p for p in r["problems"])


def test_a_shard_id_in_two_uploads_fails(store):
    src, dst = store / "out" / part_id("pk-a"), store / "out" / part_id("pk-b")
    for f in src.glob("pk-a-train-000000*"):
        shutil.copy(f, dst / f.name)
    shutil.copytree(src, store / "out" / "train--pk-a--part-00001")
    lines = (store / "queue.jsonl").read_text(encoding="utf-8").splitlines()
    q = json.loads(lines[0])
    q["part"] = "train--pk-a--part-00001"
    (store / "queue.jsonl").write_text("\n".join(lines + [json.dumps(q)]) + "\n", encoding="utf-8")
    shutil.copy(store / "done" / f"{part_id('pk-a')}.json", store / "done" / "train--pk-a--part-00001.json")
    r = check(store)
    assert not r["ok"] and any("is also in out/" in p for p in r["problems"])


def drop_list(path, rows_):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pack_id", "split", "part", "row_in_part", "doc_id", "reason"])
        w.writerows(rows_)
    return path


def test_the_drop_list_is_a_second_balance(store, tmp_path):
    dl = drop_list(tmp_path / "drop_list.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    r = check(store, drop_list=dl)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-b/part-00000.parquet"]["served_docs"] == 2 and r["totals"]["served_docs"] == 4
    assert r["run"]["part_manifests_not_stamped"] == 2  # reconcile_drop_list.py --stamp has not run on this store
    bad = drop_list(tmp_path / "bad.csv", [["pk-a", "train", "pk-a/part-00000.parquet", "1", "a1", "H1"]])  # a1: F2 dropped it
    assert any("the loader's unmatched" in p for p in check(store, drop_list=bad)["problems"])


def test_the_cli(store, tmp_path, capsys):
    assert pi.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--out", str(tmp_path / "rep")]) == 0
    assert json.loads((tmp_path / "rep" / "part_invariants.json").read_text(encoding="utf-8"))["ok"]
    with pytest.raises(SystemExit):
        pi.main(["--store", str(store), "--out", str(tmp_path / "rep")])
    with pytest.raises(SystemExit):
        pi.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--run", str(tmp_path), "--out", str(tmp_path / "r")])


# --- s3_readback.py --store: every part's upload read back from S3 ---------------------------------------------------------

import s3_readback as s3r  # noqa: E402

PREFIX = "s3://made-up-bucket/corpus/shared/run"


class FakeS3:
    """get_object over an in-memory bucket holding a store's files, as boto3's client returns them."""
    def __init__(self, store):
        self.objects = {("made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}"): p.read_bytes()
                        for p in store.rglob("*") if p.is_file()}

    def put_object(self, Bucket, Key, Body, ChecksumSHA256=None):
        import base64
        import hashlib
        assert ChecksumSHA256 is None or base64.b64decode(ChecksumSHA256) == hashlib.sha256(Body).digest()
        self.objects[(Bucket, Key)] = Body
        self.put = getattr(self, "put", []) + [Key]

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(f"NoSuchKey {Key}")
        data = self.objects[(Bucket, Key)]
        return {"Body": type("Body", (), {"iter_chunks": lambda self, n: (data[i:i + n] for i in range(0, len(data), n)),
                                          "read": lambda self: data})()}


def test_the_store_reads_back_part_by_part(store):
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert r["verified"] and r["problems"] == [] and r["queue_parts"] == 2 and r["raw_deletion_allowed"] is False
    assert r["counts"]["parts"] == 2 and r["counts"]["failed"] == 0 and r["counts"]["ok"] == r["counts"]["objects"]
    assert all(o["key"].startswith("corpus/shared/run/out/") or o["key"].startswith("corpus/shared/run/done/") for o in r["objects"])


def test_a_changed_object_in_s3_is_not_verified(store):
    s3 = FakeS3(store)
    key = next(k for k in s3.objects if k[1].endswith(".bin"))
    s3.objects[key] = s3.objects[key][:-1] + bytes([s3.objects[key][-1] ^ 1])
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)
    assert not r["verified"] and any(key[1] in p for p in r["problems"])


def test_a_part_missing_from_s3_is_not_verified(store):
    s3 = FakeS3(store)
    s3.objects = {k: v for k, v in s3.objects.items() if f"/out/{part_id('pk-b')}/" not in k[1]}
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)
    assert not r["verified"] and any(f"/out/{part_id('pk-b')}/" in p for p in r["problems"])


def test_the_store_cli_dry_run(store, tmp_path):
    out = tmp_path / "receipt.json"
    assert s3r.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--s3", PREFIX, "--out", str(out), "--dry-run"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["mode"] == "store"
    with pytest.raises(SystemExit):
        s3r.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--out", str(out)])


def test_the_store_reads_back_from_s3_through_boto3(store, monkeypatch):
    """The real client path (boto3, streamed get_object) against moto's S3, where moto is installed (as in T07's CI, #1404)."""
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    for k, v in (("AWS_ACCESS_KEY_ID", "testing"), ("AWS_SECRET_ACCESS_KEY", "testing"), ("AWS_DEFAULT_REGION", "us-east-1")):
        monkeypatch.setenv(k, v)  # moto's made-up credentials
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="made-up-bucket")
        for p in store.rglob("*"):
            if p.is_file():
                s3.upload_file(str(p), "made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}")
        r = s3r.verify_store(store, store / "queue.jsonl", PREFIX)
        assert r["verified"] and r["counts"]["failed"] == 0 and r["counts"]["ok"] == r["counts"]["objects"] > 0
        s3.put_object(Bucket="made-up-bucket", Key=f"corpus/shared/run/out/{part_id('pk-a')}/pk-a-train-000000.idx.npy", Body=b"x")
        assert not s3r.verify_store(store, store / "queue.jsonl", PREFIX)["verified"]



# --- review of #1445 (patilvijay23) -----------------------------------------------------------------------------------------

def done_path(store, pack):
    return store / "done" / f"{part_id(pack)}.json"


@pytest.mark.parametrize("pin, value", [("tokenizer_sha256", None), ("cleaner_sha256", "x"), ("script_commit", "a" * 39),
                                        ("f2_set_sha256", "")])
def test_point_1_a_missing_or_malformed_pin_fails(store, pin, value):
    edit(done_path(store, "pk-a"), lambda d: d["pins"].pop(pin) if value is None else d["pins"].update({pin: value}))
    r = check(store)
    assert not r["ok"] and any(f"pin {pin} is missing or malformed" in p for p in r["problems"])


def test_point_1_a_pin_the_manifests_do_not_record_fails_even_when_every_marker_agrees(store):
    for pack in ("pk-a", "pk-b"):
        edit(done_path(store, pack), lambda d: d["pins"].update(cleaner_config_sha256="e" * 64))
    r = check(store)
    assert not r["ok"] and not any("more than one" in p for p in r["problems"])
    assert sum("pin cleaner_config_sha256" in p and "not what the uploaded manifests record" in p for p in r["problems"]) == 2


def test_point_1_a_consistently_wrong_run_is_caught_by_the_approved_pins(store, cfg, tmp_path):
    good = pi.expected_pins(run_of_record=cfg.parent.parent)
    assert check(store, expect=good)["ok"] and good["cleaner_config_sha256"] == sha(cfg)
    wrong = tmp_path / "pins.json"
    wrong.write_text(json.dumps({"tokenizer_sha256": "e" * 64}), encoding="utf-8")
    r = check(store, expect=pi.expected_pins(wrong))
    assert not r["ok"] and sum("not the approved run's" in p for p in r["problems"]) == 2
    assert r["run"]["expected_pins"] == {"tokenizer_sha256": "e" * 64}
    wrong.write_text(json.dumps({"cleaner_sha256": "e" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the run of record's"):
        pi.expected_pins(wrong, cfg.parent.parent)


def test_point_3_drop_list_rows_of_a_part_with_no_written_document_fail(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-a", "a")
    special = [{"doc_id": "z0", "text": "<|endoftext|>", "url": "", "lang_label": "en", "pack_id": "pk-b"}]
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-b", "z", docs=special)
    assert check(store)["parts"]["train/pk-b/part-00000.parquet"]["written_docs"] == 0
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "z0", "H1"]])
    r = check(store, drop_list=dl)
    assert not r["ok"] and any("no written document" in p for p in r["problems"])


def stamp(store, dl, packs=("pk-a", "pk-b")):
    for pack in packs:
        edit(part_manifest(store, pack), lambda d: d.update(drop_list={"sha256": sha(dl), "status": "applied"}))


def test_point_3_pre_reconcile_and_post_stamp_checks(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    r = check(store, drop_list=dl)
    assert r["ok"] and r["run"]["drop_list_check"] == "pre-reconcile"
    r = check(store, drop_list=dl, stamped_list=True)
    assert not r["ok"] and sum("after the reconcile stamp" in p for p in r["problems"]) == 2
    stamp(store, dl, ("pk-a",))
    assert sum("after the reconcile stamp" in p for p in check(store, drop_list=dl, stamped_list=True)["problems"]) == 1
    stamp(store, dl)
    r = check(store, drop_list=dl, stamped_list=True)
    assert r["ok"] and r["run"]["drop_list_check"] == "post-stamp" and r["run"]["part_manifests_stamped_with_this_list"] == 2
    other = drop_list(tmp_path / "other.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "1", "b1", "H1"]])
    assert any("names another drop list" in p for p in check(store, drop_list=other)["problems"])


def test_point_2_the_read_back_covers_part_manifests_signatures_and_the_done_marker(store):
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    files = {o["file"] for o in r["objects"]}
    assert r["verified"] and r["counts"]["parts"] == 2
    for pid, pack in ((part_id("pk-a"), "pk-a"), (part_id("pk-b"), "pk-b")):
        assert f"done/{pid}.json" in files and f"out/{pid}/parts/train/{pack}/part-00000.parquet.json" in files
        assert any(f.startswith(f"out/{pid}/minhash/") and f.endswith(".sig.npy") for f in files)
        assert files >= {o["key"] for o in json.loads(done_path(store, pack).read_text(encoding="utf-8"))["outputs"]}


def stamped_key(store, pack):
    """The stamped copy's key under PREFIX: <committed folder>/stamped/<drop list sha256>/parts/... (#1588 review)."""
    dl_sha = json.loads(part_manifest(store, pack).read_text(encoding="utf-8"))["drop_list"]["sha256"]
    return f"corpus/shared/run/out/{part_id(pack)}/stamped/{dl_sha}/parts/train/{pack}/part-00000.parquet.json"


def test_point_2_a_restamped_part_manifest_reads_back_once_it_is_synced_up(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    s3 = FakeS3(store)   # S3 as the workers uploaded it
    stamp(store, dl, ("pk-b",))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)  # stamped here, not synced up
    assert not r["verified"] and r["counts"]["restamped"] == 1
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["verified"] and r["counts"]["restamped"] == 1


def test_point_2_the_upload_list_must_hold_every_local_file_and_be_there(store):
    out = store / "out" / part_id("pk-a")
    (out / "extra.json").write_text("{}", encoding="utf-8")
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("not on the done marker's upload list" in p for p in r["problems"])
    (out / "extra.json").unlink()
    edit(done_path(store, "pk-b"), lambda d: d.pop("outputs"))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("has no upload list" in p for p in r["problems"])


def test_point_2_an_upload_list_that_disagrees_with_a_manifest_fails(store):
    def change(d):
        o = next(o for o in d["outputs"] if o["key"].endswith(".sig.npy"))
        o["sha256"] = "0" * 64
    edit(done_path(store, "pk-a"), change)
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("is not the upload list's" in p or "not the manifest's" in p for p in r["problems"])



# --- --sync-stamped: the stamped part manifests go back up, then everything is read back (#1546 review) -------------------

def test_sync_uploads_only_the_stamped_manifests_then_reads_everything_back(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    s3 = FakeS3(store)  # S3 as the workers uploaded it, before the stamp
    stamp(store, dl)
    assert not s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)["verified"]  # not synced yet
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["verified"] and r["counts"]["synced"] == 2 == r["counts"]["restamped"]
    assert sorted(s3.put) == sorted(stamped_key(store, p) for p in ("pk-a", "pk-b"))   # new keys: no committed object is overwritten
    assert [o["sha256"] for o in r["sync"]["objects"]] == [sha(part_manifest(store, p)) for p in ("pk-a", "pk-b")]


def test_sync_leaves_a_changed_manifest_that_is_not_stamped(store):
    edit(part_manifest(store, "pk-a"), lambda d: d.update(note="changed by hand"))
    s3 = FakeS3(store)
    s3.objects = {k: v for k, v in s3.objects.items()}  # S3 has the changed bytes too; the upload list does not
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["counts"]["synced"] == 0 and not getattr(s3, "put", []) and not r["verified"]
    assert any("is not the upload list's" in p for p in r["problems"])


def test_sync_with_dry_run_only_lists_what_it_would_upload(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    stamp(store, dl, ("pk-b",))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, dry_run=True, sync=True)
    assert r["sync"]["objects"] == [{"key": stamped_key(store, "pk-b")[len("corpus/shared/run/"):],
                                     "manifest": f"out/{part_id('pk-b')}/parts/train/pk-b/part-00000.parquet.json", "would_sync": True}]
    assert r["counts"]["synced"] == 1 and r["verified"] is False


def test_sync_through_boto3_against_moto(store, tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    for k, v in (("AWS_ACCESS_KEY_ID", "testing"), ("AWS_SECRET_ACCESS_KEY", "testing"), ("AWS_DEFAULT_REGION", "us-east-1")):
        monkeypatch.setenv(k, v)  # moto's made-up credentials
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    with moto.mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket="made-up-bucket")
        for p in store.rglob("*"):
            if p.is_file():
                c.upload_file(str(p), "made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}")
        stamp(store, dl)
        r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, sync=True)
        assert r["verified"] and r["counts"]["synced"] == 2 == r["counts"]["restamped"]
