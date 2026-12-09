"""R3 (TSAI, 3 Dec): read back every shard from S3 and compare sha256 before raw data is deleted.

  python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://<bucket>/<prefix> --out <receipt.json>
         [--dry-run] [--layout flat|pack-split] [--workers 8] [--no-check-local]
  python -I teams/01-data-a/pipeline/s3_readback.py --store <local store> --queue <queue.jsonl> --s3 s3://<bucket>/<store prefix>
         --out <receipt.json> [--sync-stamped] [--dry-run] [--workers 8]   # a streamed run: each part's upload list (Capstone 6)
  python -I teams/01-data-a/pipeline/s3_readback.py --gate <receipt.json> --invariants <part_invariants.json>
         --inventory <expected_inventory.json> --shards <run>/shards --s3 s3://<bucket>/<prefix> [--layout ...]
         [--cleared-out <cleared.json>]                                                               # before deleting raw

WHAT IS READ BACK
  For every shard that shards_summary.json lists as written: its manifest (<shard_id>.json, compared with the local file's
  sha256) and the four files the manifest hashes: payload .bin (payload_sha256, payload_bytes), index .idx.npy
  (index_sha256), sample metadata .docs.parquet (sample_metadata_sha256) and quality report (quality_report_sha256). Plus
  shards_summary.json and cleaning_pipeline.json themselves. Each object is streamed from S3 and hashed in memory: nothing
  is written to disk. The expected hashes come from the local shard folder the writer made, not from S3.
KEYS
  --layout flat (default): <prefix>/<file>, the writer's own relative URIs. pack-split: <prefix>/<pack>/<split>/<file>, the
  layout of shard_manifest_v1.template.json. A manifest URI that is already s3://... is used as it is.
LOCAL CHECK (on by default; --no-check-local turns it off): every local file of every written shard is hashed and
  compared with its manifest's sha256 before anything is read from S3. It is the only check that catches a payload bit
  flip that leaves the .bin size and header unchanged in the local copy (part_invariants.py reads only the header and
  the index). The receipt records "check_local", and --gate refuses a receipt made without it.
RECEIPT (--out, JSON): every object (key, expected and read sha256, bytes, status), the counts, the sha256 of the local
  shards_summary.json and of the manifest list, and "verified": true only when this was not a dry run, every written
  shard is covered, and every object read back with the expected sha256 and size. A receipt never allows deletion on its
  own: its "raw_deletion_allowed" is always false, and only --gate, which also needs the invariants PASS, can say true.
  It is written to <out>.tmp, flushed to disk and renamed over <out>, so a half-written receipt never exists under its
  name: a read-back that is killed leaves the old receipt or none.
GATE (--gate): the step that deletes raw data runs this first. It re-reads the local shard folder and refuses unless
  - --s3 and --layout are the receipt's: a verified read-back of another prefix (a rehearsal bucket) does not clear
    these shards;
  - the invariants report (part_invariants.py --inventory) is a PASS of every part, made from this shard folder
    (same shards_summary.json sha256, manifest-list sha256 and shard set) and this expected inventory (sha256), and
    names every inventory part: a part that failed, was skipped or is missing blocks deletion;
  - the receipt is a verified real read-back, made with the local check, that still describes these shards (same summary and manifest-list
    sha256, same shard set), and records, for every object of the plan, status ok with read sha256 and read bytes equal
    to the expected ones; an object missing from the receipt or listed twice blocks deletion.
CLEARED PARTS (R3 follow-up): a PASS clears the shards, not every raw part. The gate lists the raw parts it clears: a part
  whose rows are all written to the verified shards or dropped by the pipeline. A part with excluded rows (shard:not_sharded,
  the held-out parts with --split train; shard:not_in_slice) has no verified copy of those rows, so it is listed as not
  cleared, with why. The step that deletes raw data deletes only "raw_parts_cleared" (--cleared-out writes the lists).
DRY RUN (--dry-run): no network and no AWS library needed. It builds the same plan (keys, expected sha256, bytes to read),
  checks the local folder (every written shard has its manifest; unless --no-check-local, every local file's sha256 is
  the manifest's), writes the receipt with "dry_run": true and "raw_deletion_allowed": false, and exits 0 if the plan is sound.
CREDENTIALS: boto3's default chain (role, environment or profile). No keys are read or written by this file.
EXIT: 0 verified (or a sound dry-run plan; or the gate allows deletion), 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from store_layout import committed_prefix  # noqa: E402  (the upload folder comes from the done marker's keys, #1604)

CHUNK = 8 * 1024 * 1024
FILES = (("payload_uri", "payload_sha256", "payload_bytes"), ("index_uri", "index_sha256", None),
         ("sample_metadata_uri", "sample_metadata_sha256", None), ("quality_report_uri", "quality_report_sha256", None))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _manifest_sha(items):
    return hashlib.sha256("\n".join(f"{sid} {sha}" for sid, sha in sorted(items)).encode()).hexdigest()


def shard_identity(shards_dir):
    """What binds a receipt and an invariants report to one shard folder: the sha256 of shards_summary.json, the sha256
    of the list "<shard_id> <manifest sha256>" over the written shards' manifests, and the written shard ids."""
    shards_dir = Path(shards_dir)
    summary_path = shards_dir / "shards_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    written = sorted({x["shard_id"] for e in summary["parts"].values() if e.get("status") == "written" for x in e["shards"]})
    manifests = []
    for sid in written:
        mpath = shards_dir / f"{sid}.json"
        if mpath.is_file() and json.loads(mpath.read_text(encoding="utf-8")).get("shard_id") == sid:
            manifests.append((sid, sha256_file(mpath)))
    return {"shards_summary_sha256": sha256_file(summary_path), "manifest_list_sha256": _manifest_sha(manifests),
            "shards": written}


def plan(shards_dir, s3, layout="flat", check_local=False):
    """The objects to read back, with their expected sha256 and size; and the problems with the local folder."""
    shards_dir = Path(shards_dir)
    parsed = urlparse(s3)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("--s3 must be s3://<bucket>/<prefix>")
    bucket, prefix = parsed.netloc, parsed.path.strip("/")
    summary_path = shards_dir / "shards_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    written = {x["shard_id"]: name for name, e in summary["parts"].items() if e.get("status") == "written" for x in e["shards"]}
    problems, objects = [], []

    def key_for(uri, pack, split):
        if uri.startswith("s3://"):
            u = urlparse(uri)
            return u.netloc, u.path.lstrip("/")
        name = Path(uri).name
        parts = [prefix] + ([pack, split] if layout == "pack-split" else []) + [name]
        return bucket, "/".join(p for p in parts if p)

    for sid in sorted(written):
        mpath = shards_dir / f"{sid}.json"
        if not mpath.is_file():
            problems.append(f"shard {sid}: listed as written but has no local manifest")
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("shard_id") != sid:
            problems.append(f"shard {sid}: manifest names shard {m.get('shard_id')}")
            continue
        msha = sha256_file(mpath)
        b, k = key_for(mpath.name, m.get("pack_id"), m.get("split"))
        objects.append({"shard_id": sid, "file": mpath.name, "bucket": b, "key": k, "sha256": msha,
                        "bytes": mpath.stat().st_size})
        for uri_field, sha_field, bytes_field in FILES:
            uri, sha = m.get(uri_field), m.get(sha_field)
            if not uri or not sha:
                problems.append(f"shard {sid}: manifest lacks {uri_field} or {sha_field}")
                continue
            local = shards_dir / Path(uri).name
            size = m.get(bytes_field) if bytes_field else (local.stat().st_size if local.is_file() else None)
            b, k = key_for(uri, m.get("pack_id"), m.get("split"))
            objects.append({"shard_id": sid, "file": Path(uri).name, "bucket": b, "key": k, "sha256": sha, "bytes": size})
            if check_local:
                if not local.is_file():
                    problems.append(f"shard {sid}: local {local.name} missing")
                elif sha256_file(local) != sha:
                    problems.append(f"shard {sid}: local {local.name} sha256 differs from the manifest")
    for extra in ("shards_summary.json", "cleaning_pipeline.json"):
        path = shards_dir / extra
        if path.is_file():
            b, k = key_for(extra, None, None)
            objects.append({"shard_id": None, "file": extra, "bucket": b, "key": k, "sha256": sha256_file(path),
                            "bytes": path.stat().st_size})
        elif extra == "cleaning_pipeline.json":
            problems.append("local cleaning_pipeline.json missing")
    on_disk = {p.name[:-5] for p in shards_dir.glob("*.json")
               if p.name not in ("shards_summary.json", "cleaning_pipeline.json") and not p.name.endswith(".quality_report.json")}
    if on_disk - set(written):
        problems.append(f"manifests on disk not listed as written in shards_summary.json: {sorted(on_disk - set(written))}")
    return objects, shard_identity(shards_dir), problems


def read_back(obj, client):
    """Stream one object and hash it in memory."""
    try:
        body = client.get_object(Bucket=obj["bucket"], Key=obj["key"])["Body"]
        h, n = hashlib.sha256(), 0
        for chunk in body.iter_chunks(CHUNK):
            h.update(chunk)
            n += len(chunk)
    except Exception as e:  # missing object, access denied, network: recorded per object, never fatal for the others
        return dict(obj, read_sha256=None, read_bytes=None, status=f"error: {type(e).__name__}: {str(e)[:160]}")
    ok = h.hexdigest() == obj["sha256"] and (obj["bytes"] is None or n == obj["bytes"])
    status = "ok" if ok else ("sha256 mismatch" if h.hexdigest() != obj["sha256"] else "size mismatch")
    return dict(obj, read_sha256=h.hexdigest(), read_bytes=n, status=status)


def verify(shards_dir, s3, *, client=None, dry_run=False, layout="flat", workers=8, check_local=True):
    objects, identity, problems = plan(shards_dir, s3, layout, check_local)
    if dry_run:
        results = [dict(o, read_sha256=None, read_bytes=None, status="planned") for o in objects]
    else:
        if client is None:
            client = _client(workers)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(lambda o: read_back(o, client), objects))
        problems += [f"{r['bucket']}/{r['key']}: {r['status']}" for r in results if r["status"] != "ok"]
    covered = {r["shard_id"] for r in results if r["shard_id"]}
    missing = sorted(set(identity["shards"]) - covered)
    if missing:
        problems.append(f"written shards not covered: {missing}")
    verified = not dry_run and not problems and all(r["status"] == "ok" for r in results)
    return {"tool": "s3_readback.py", "code_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "s3": s3, "layout": layout, "dry_run": dry_run, "check_local": bool(check_local), **identity,
            "counts": {"shards": len(identity["shards"]), "objects": len(results),
                       "ok": sum(r["status"] == "ok" for r in results),
                       "failed": sum(r["status"] not in ("ok", "planned") for r in results),
                       "bytes": sum(r["bytes"] or 0 for r in results)},
            "verified": verified, "raw_deletion_allowed": False,  # only --gate decides, with the invariants PASS
            "problems": problems, "objects": results}


def _client(workers):
    import boto3  # only for a real run; the dry run and the tests need no AWS library
    from botocore.config import Config  # one connection per worker, and botocore's standard retries
    return boto3.client("s3", config=Config(max_pool_connections=max(10, workers), retries={"max_attempts": 5, "mode": "standard"}))


def store_plan(store, queue, s3, check_local=True):
    """(objects, problems) for verify_store. Per queued part the objects are every entry of its done marker's upload list
    ("outputs": stream_v1.py's own record of each uploaded key, bytes and sha256) and the done marker itself. Checked
    before anything is read: every local file of out/<part id>/ is on that list with the same sha256 (check_local), and
    the list holds every file the shard manifests (plan) and the part manifests' MinHash entries hash, with those sha256.
    A part manifest the reconcile stamped after the upload (drop_list status "applied") is expected twice: at its own key
    with the done marker's bytes (the stamp never overwrites a committed object, so the marker stays true and stream_v1.py
    can reuse the part), and at its stamped key (stamped_rel) with the local stamped bytes, marked "restamped" and bound
    to the original key and sha256, the done marker's sha256 and the drop list's sha256. The part's folder is the one the done marker's keys name (committed_prefix:
    out/<part id>/<attempt>/ of the winning attempt, or out/<part id>/ in a store written before #1604); another attempt's folder
    is a stale worker's orphan and is neither read nor counted."""
    parsed = urlparse(s3)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("--s3 must be s3://<bucket>/<prefix>")
    bucket, prefix = parsed.netloc, parsed.path.strip("/")
    key_of = lambda rel: "/".join(x for x in (prefix, rel) if x)  # noqa: E731
    ids = [json.loads(line)["part"] for line in Path(queue).read_text(encoding="utf-8").splitlines() if line.strip()]
    objects, problems = [], []
    if not ids or len(ids) != len(set(ids)):
        problems.append("the queue names no part, or a part twice")
    for pid in ids:
        done_path = Path(store) / "done" / f"{pid}.json"
        outputs = json.loads(done_path.read_text(encoding="utf-8")).get("outputs") if done_path.is_file() else None
        up_prefix, layout, key_problems = committed_prefix(pid, outputs)  # the keys come from the done marker, not from out/<pid>/
        up = Path(store) / (up_prefix or f"out/{pid}")
        problems += key_problems
        if not done_path.is_file() or not (up / "shards_summary.json").is_file():
            problems.append(f"{pid}: no local done/{pid}.json or {up_prefix or f'out/{pid}'}/shards_summary.json")
            continue
        if not isinstance(outputs, list) or not outputs:
            problems.append(f"{pid}: the done marker has no upload list (outputs)")
            outputs = []
        listed = {o.get("key"): o for o in outputs if isinstance(o, dict)}
        expected = {k: o.get("sha256") for k, o in listed.items()}
        restamped = {}
        for f in sorted(x for x in up.rglob("*") if x.is_file()):
            rel = f"{up_prefix}/{f.relative_to(up).as_posix()}"
            if rel.startswith(f"{up_prefix}/{STAMPED_DIR}/"):
                continue   # a stamped copy synced back down: Team 1's own publication, not a worker output
            if rel not in listed:
                problems.append(f"{rel}: a local file that is not on the done marker's upload list")
            elif check_local and sha256_file(f) != listed[rel].get("sha256"):
                dl = (json.loads(f.read_text(encoding="utf-8")).get("drop_list") or {}) if rel.startswith(f"{up_prefix}/parts/") else {}
                if dl.get("status") == "applied":
                    restamped[rel] = (f, dl.get("sha256"))
                else:
                    problems.append(f"{rel}: the local file's sha256 is not the upload list's")
        shard_objects, _, plan_problems = plan(up, "s3://x/y", check_local=check_local)
        problems += [f"{pid}: {x}" for x in plan_problems]
        hashed = {f"{up_prefix}/{o['file']}": o["sha256"] for o in shard_objects}
        for m in sorted((up / "parts").rglob("*.json")):
            mh = json.loads(m.read_text(encoding="utf-8")).get("minhash") or {}
            hashed.update({f"{up_prefix}/{mh.get('path')}{suffix}": sha for suffix, sha in (mh.get("files") or {}).items()})
        for rel, sha in sorted(hashed.items()):
            if rel not in listed:
                problems.append(f"{rel}: a manifest hashes it, but it is not on the done marker's upload list")
            elif rel not in restamped and listed[rel].get("sha256") != sha:
                problems.append(f"{rel}: the upload list's sha256 is not the manifest's")
        for rel, o in sorted(listed.items()):
            objects.append({"part": pid, "file": rel, "bucket": bucket, "key": key_of(rel), "sha256": expected[rel], "layout": layout,
                            "bytes": o.get("bytes")})
        for rel, (f, dl_sha) in sorted(restamped.items()):
            if not dl_sha:
                problems.append(f"{rel}: stamped (status applied) but names no drop list sha256")
                continue
            srel = stamped_rel(up_prefix, rel, dl_sha)
            objects.append({"part": pid, "file": srel, "bucket": bucket, "key": key_of(srel), "sha256": sha256_file(f),
                            "bytes": f.stat().st_size, "layout": layout, "restamped": True, "manifest": key_of(rel),
                            "manifest_sha256": listed[rel].get("sha256"), "done_marker_sha256": sha256_file(done_path),
                            "drop_list_sha256": dl_sha})
        objects.append({"part": pid, "file": f"done/{pid}.json", "bucket": bucket, "key": key_of(f"done/{pid}.json"),
                        "sha256": sha256_file(done_path), "bytes": done_path.stat().st_size})
    return objects, problems, ids


STAMPED_DIR = "stamped"


def stamped_rel(up_prefix, rel, drop_list_sha256):
    """Where a stamped part manifest is published: <committed folder>/stamped/<drop list sha256>/<its path in the folder>,
    e.g. out/<part>/<attempt>/stamped/<sha>/parts/train/<pack>/part-00000.parquet.json. Never the committed key itself:
    the done marker lists that key with the bytes stream_v1.py uploaded, and must stay true (stream_v1.done_problems)."""
    return f"{up_prefix}/{STAMPED_DIR}/{drop_list_sha256}/{rel[len(up_prefix) + 1:]}"


def stamped_changes(store, queue):
    """[(part id, its key under the store prefix, local path, stamped key, drop list sha256, done marker)] of the part manifests the reconcile stamped after the upload:
    <the committed upload folder>/parts/**.json whose drop_list status is "applied" and whose bytes are not the done
    marker's upload list's. These, and nothing else, go up after the stamp, each to its stamped key
    (<committed folder>/stamped/<drop list sha256>/parts/..., never over the committed manifest). The folder
    is the one the done marker's keys name (committed_prefix, #1604: out/<part id>/<attempt>/, or out/<part id>/ in the
    legacy layout), so a stale attempt's manifests, stamped or not, are never synced; a marker whose keys give no one
    prefix contributes nothing (store_plan reports it, and the sync is skipped)."""
    changes = []   # (part id, the manifest's committed key, local path, its stamped key, drop list sha256, done marker path)
    for pid in [json.loads(line)["part"] for line in Path(queue).read_text(encoding="utf-8").splitlines() if line.strip()]:
        done = Path(store) / "done" / f"{pid}.json"
        if not done.is_file():
            continue
        outputs = json.loads(done.read_text(encoding="utf-8")).get("outputs") or []
        prefix, _, _ = committed_prefix(pid, outputs)
        if prefix is None:
            continue
        up = Path(store) / prefix
        listed = {o.get("key"): o.get("sha256") for o in outputs if isinstance(o, dict)}
        for f in sorted((up / "parts").rglob("*.json")):
            rel = f"{prefix}/{f.relative_to(up).as_posix()}"
            dl = json.loads(f.read_text(encoding="utf-8")).get("drop_list") or {}
            if rel in listed and sha256_file(f) != listed[rel] and dl.get("status") == "applied" and dl.get("sha256"):
                changes.append((pid, rel, f, stamped_rel(prefix, rel, dl["sha256"]), dl["sha256"], done))
    return changes


def sync_stamped(store, queue, s3, client):
    """Upload the part manifests stamped_changes names to <s3>/<their stamped key> (stamped_rel: a new key, the committed
    manifest stays as the done marker lists it), each with its sha256 given to S3 to check (ChecksumSHA256). Returns
    ([{key, sha256, bytes, part, manifest, manifest_sha256, done_marker_sha256, drop_list_sha256}], problems): each stamped
    copy bound to the committed manifest it stamps, the done marker that commits it and the drop list it names."""
    import base64
    parsed = urlparse(s3)
    bucket, prefix = parsed.netloc, parsed.path.strip("/")
    synced, problems = [], []
    for pid, rel, f, srel, dl_sha, done in stamped_changes(store, queue):
        data, key = f.read_bytes(), "/".join(x for x in (prefix, srel) if x)
        digest = hashlib.sha256(data)
        listed = {o.get("key"): o for o in json.loads(done.read_text(encoding="utf-8")).get("outputs") or [] if isinstance(o, dict)}
        try:   # a new key: the committed manifest the done marker lists is never overwritten
            client.put_object(Bucket=bucket, Key=key, Body=data, ChecksumSHA256=base64.b64encode(digest.digest()).decode())
            synced.append({"key": key, "sha256": digest.hexdigest(), "bytes": len(data), "part": pid,
                           "manifest": "/".join(x for x in (prefix, rel) if x), "manifest_sha256": listed[rel].get("sha256"),
                           "done_marker_sha256": sha256_file(done), "drop_list_sha256": dl_sha})
        except Exception as e:  # recorded; the read-back then finds the manifest not synced
            problems.append(f"{bucket}/{key}: upload failed: {type(e).__name__}: {str(e)[:160]}")
    return synced, problems


def verify_store(store, queue, s3, *, client=None, dry_run=False, workers=8, check_local=True, sync=False):
    """A streamed run (stream_v1.py, Capstone 6): every queued part's uploads read back from the store prefix `s3`: each
    object of its done marker's upload list (shards, shards_summary.json, cleaning_pipeline.json, quality reports, part
    manifests, MinHash files) and the done marker itself, against the sha256 store_plan expects. "verified" only when
    every object of every queued part reads back as expected and store_plan found nothing wrong.
    sync: upload the part manifests the reconcile stamped (sync_stamped), so the read-back checks that they reached S3;
    with dry_run they are only listed. store_plan checks the local store first, and the sync writes to S3 only when it
    found nothing wrong: a store that fails its checks gets no remote write at all (sync "skipped" with why)."""
    objects, problems, ids = store_plan(store, queue, s3, check_local)
    synced, sync_problems, sync_skipped = [], [], None
    if sync and problems:
        sync_skipped = f"the local store failed its checks ({len(problems)} problem(s)): nothing was written to S3"
    elif sync and not dry_run:
        client = client or _client(workers)
        synced, sync_problems = sync_stamped(store, queue, s3, client)
    elif sync:
        synced = [{"key": srel, "manifest": rel, "would_sync": True} for _, rel, _, srel, _, _ in stamped_changes(store, queue)]
    problems = sync_problems + problems
    if dry_run:
        results = [dict(o, read_sha256=None, read_bytes=None, status="planned") for o in objects]
    else:
        if client is None:
            client = _client(workers)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(lambda o: read_back(o, client), objects))
        problems += [f"{r['bucket']}/{r['key']}: {r['status']}" for r in results if r["status"] != "ok"]
    return {"tool": "s3_readback.py", "mode": "store", "s3": s3, "queue_sha256": sha256_file(queue), "queue_parts": len(ids),
            "dry_run": dry_run, "check_local": bool(check_local),
            "counts": {"parts": len({o["part"] for o in objects}), "objects": len(results),
                       "ok": sum(r["status"] == "ok" for r in results),
                       "failed": sum(r["status"] not in ("ok", "planned") for r in results),
                       "restamped": sum(bool(r.get("restamped")) for r in results), "bytes": sum(r["bytes"] or 0 for r in results),
                       "synced": len(synced)},
            "sync": {"asked": bool(sync), "objects": synced, **({"skipped": sync_skipped} if sync_skipped else {})},
            "verified": not dry_run and not problems and bool(results) and all(r["status"] == "ok" for r in results),
            "raw_deletion_allowed": False,  # a streamed run's raw files are the Hub's; stream_v1.py deletes the worker's copy
            "problems": problems, "objects": results}


def raw_parts(invariants_path):
    """(cleared, not_cleared): the raw parts a PASS lets the deletion step delete, and the others with why."""
    report = json.loads(Path(invariants_path).read_text(encoding="utf-8"))
    cleared, not_cleared = [], []
    for key, p in sorted((report.get("parts") or {}).items()):
        if p.get("status") != "PASS":
            not_cleared.append({"part": key, "why": "did not pass the invariants"})
        elif p.get("excluded_total"):
            not_cleared.append({"part": key, "why": f"{p['excluded_total']} row(s) excluded from the shards "
                                                    f"({', '.join(sorted(p.get('excluded') or {}))}): no verified copy of them"})
        else:
            cleared.append(key)
    return cleared, not_cleared


def gate(receipt_path, shards_dir, invariants_path, inventory_path, *, s3, layout="flat"):
    """Problems that forbid deleting raw data; an empty list allows it. Deletion needs both a PASS of
    part_invariants.py and a full S3 read-back, bound to the same local shard folder and expected inventory."""
    problems = []
    r = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if (r.get("s3"), r.get("layout", "flat")) != (s3, layout):
        problems.append(f"the receipt is a read-back of {r.get('s3')} (layout {r.get('layout', 'flat')}), not of {s3} "
                        f"(layout {layout})")
    objects, identity, local_problems = plan(shards_dir, s3, layout)
    problems += [f"local shard folder: {p}" for p in local_problems]
    # the invariants: a PASS of every part, of this shard folder and this inventory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import inventory_check
    try:
        inv = inventory_check.load(inventory_path)
    except inventory_check.Stop as e:
        inv = None
        problems.append(f"inventory: {e}")
    try:
        report = json.loads(Path(invariants_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        report = {}
        problems.append(f"invariants report cannot be read ({type(e).__name__})")
    run = report.get("run") or {}
    if report and (report.get("tool") != "part_invariants.py" or report.get("ok") is not True
                   or (report.get("totals") or {}).get("parts_failed") != 0):
        problems.append("the invariants report is not a PASS of part_invariants.py")
    parts = report.get("parts") or {}
    failed = sorted(k for k, p in parts.items() if p.get("status") != "PASS")
    if failed:
        problems.append(f"{len(failed)} part(s) did not pass the invariants, e.g. {failed[:3]}")
    for field in ("shards_summary_sha256", "manifest_list_sha256", "shards"):
        if run.get(field) != identity[field]:
            problems.append(f"the invariants report was not made from this shard folder (its {field} differs)")
    if inv is not None:
        if not run.get("inventory_sha256"):
            problems.append("the invariants were checked without the expected inventory")
        elif run["inventory_sha256"] != inv["sha256"]:
            problems.append("the invariants report was checked against another inventory (sha256 differs)")
        missing = sorted(set(inv["parts"]) - set(parts))
        if missing:
            problems.append(f"{len(missing)} inventory part(s) missing from the invariants report, e.g. {missing[:3]}")
    # the receipt: a real, complete read-back of this shard folder
    if r.get("dry_run"):
        problems.append("the receipt is from a dry run")
    if r.get("verified") is not True or r.get("problems"):
        problems.append("the receipt is not a verified read-back")
    if r.get("check_local") is not True:
        problems.append("the read-back did not hash the local shard files against their manifests (made with --no-check-local)")
    for field in ("shards_summary_sha256", "manifest_list_sha256", "shards"):
        if r.get(field) != identity[field]:
            problems.append(f"the receipt's {field} is not the local shard folder's: the shards changed after the read-back")
    got = {}
    for o in r.get("objects", []):
        k = (o.get("bucket"), o.get("key"))
        if k in got:
            problems.append(f"the receipt lists {k[0]}/{k[1]} twice")
        got[k] = o
    unread, bad = [], []
    for o in objects:
        x = got.get((o["bucket"], o["key"]))
        if x is None:
            unread.append(o["key"])
        elif not (x.get("status") == "ok" and x.get("sha256") == o["sha256"] and x.get("read_sha256") == o["sha256"]
                  and o["bytes"] is not None and x.get("read_bytes") == o["bytes"]):
            bad.append(o["key"])
    if unread:
        problems.append(f"{len(unread)} object(s) not in the receipt, e.g. {unread[:3]}")
    if bad:
        problems.append(f"{len(bad)} object(s) not read back with the expected sha256 and size, e.g. {bad[:3]}")
    return problems


def write_receipt(receipt, out):
    """The receipt as JSON, written to <out>.tmp, flushed to disk and renamed over <out>: never half-written under its name."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(receipt, f, indent=1, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, help="the local shard folder run_shards.py wrote")
    ap.add_argument("--store", type=Path, help="a streamed run instead: the local copy of its store (out/<part id>/, done/); with "
                                               "--queue, and --s3 the store prefix: every object on each part's done-marker "
                                               "upload list, and the done marker, is read back (verify_store)")
    ap.add_argument("--queue", type=Path, help="with --store: the stream's queue.jsonl")
    ap.add_argument("--sync-stamped", action="store_true",
                    help="with --store: first upload the part manifests the reconcile stamped after the upload (only those), "
                         "then read everything back; with --dry-run they are only listed")
    ap.add_argument("--s3", help="s3://<bucket>/<prefix> the shards were uploaded to")
    ap.add_argument("--out", type=Path, help="the receipt (JSON)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--layout", choices=("flat", "pack-split"), default="flat")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-local", action=argparse.BooleanOptionalAction, default=True,
                    help="hash every local file against its manifest (default on; --gate refuses a receipt made without it)")
    ap.add_argument("--gate", type=Path, help="a receipt: check it allows deleting the raw data of these shards")
    ap.add_argument("--invariants", type=Path, help="with --gate: part_invariants.json of the same run")
    ap.add_argument("--inventory", type=Path, help="with --gate: the run's expected inventory")
    ap.add_argument("--cleared-out", type=Path, help="with --gate: write the raw parts it clears and does not clear (JSON)")
    a = ap.parse_args(argv)
    if a.store or a.queue:
        if not (a.store and a.queue and a.s3 and a.out) or a.shards or a.gate:
            ap.error("--store needs --queue, --s3 and --out, and goes with neither --shards nor --gate")
        receipt = verify_store(a.store, a.queue, a.s3, dry_run=a.dry_run, workers=a.workers, check_local=a.check_local,
                               sync=a.sync_stamped)
        write_receipt(receipt, a.out)
        print(json.dumps({k: receipt[k] for k in ("s3", "queue_parts", "dry_run", "counts", "verified")}, indent=1))
        for p in receipt["problems"][:50]:
            print("FAIL", p, file=sys.stderr)
        return 0 if (receipt["verified"] or (a.dry_run and not receipt["problems"])) else 1
    if not a.shards:
        ap.error("--shards is required (or --store and --queue for a streamed run)")
    if a.gate:
        if not (a.invariants and a.inventory):
            ap.error("--gate needs --invariants and --inventory: deletion needs the invariants PASS too")
        if not a.s3:
            ap.error("--gate needs --s3: the prefix whose read-back clears these shards")
        problems = gate(a.gate, a.shards, a.invariants, a.inventory, s3=a.s3, layout=a.layout)
        cleared, not_cleared = raw_parts(a.invariants) if not problems else ([], [])
        result = {"raw_deletion_allowed": not problems, "problems": problems, "raw_parts_cleared": cleared,
                  "raw_parts_not_cleared": not_cleared}
        if a.cleared_out:
            write_receipt(result, a.cleared_out)
        print(json.dumps({**result, "raw_parts_cleared": len(cleared)}, indent=1))
        return 0 if not problems else 1
    if not (a.s3 and a.out):
        ap.error("--s3 and --out are required (or --gate)")
    receipt = verify(a.shards, a.s3, dry_run=a.dry_run, layout=a.layout, workers=a.workers, check_local=a.check_local)
    write_receipt(receipt, a.out)
    print(json.dumps({k: receipt[k] for k in ("s3", "dry_run", "counts", "verified", "raw_deletion_allowed")}, indent=1))
    for p in receipt["problems"][:50]:
        print("FAIL", p, file=sys.stderr)
    return 0 if (receipt["verified"] or (a.dry_run and not receipt["problems"])) else 1


if __name__ == "__main__":
    sys.exit(main())
