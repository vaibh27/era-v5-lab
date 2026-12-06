#!/usr/bin/env python3
"""stream_v1.py - T02 R1: a streaming orchestrator for the data pipeline (TSAI's production-readiness task 1, 3 Dec).

A part is one or more files with known bytes and sha256 (one raw Hub file, or one shard's three files). For each part:

  queue     the parts come from a JSON-lines file, one part per line: {"part": id, "files": [{"name", "url", "bytes",
            "sha256"}]}. The file is read again whenever the parts in hand are done, so parts can be added while it runs.
            `make_queue` builds it from T02 R2's file list (source_list_v1_files.csv) or from a folder with SHA256SUMS.
            Every line carries its worker class ("worker": shared or tsai-only), taken from the `worker` column of
            source_list_v1.csv (T02 R9). With --lanes <caps file>, every line also carries its pack's "lane" and the
            lane's "lane_cap_b" (billions of tokens), which the sharded global dedup (#1456) reads.
  guard    (T02 R9) `run --worker-class shared|tsai-only` refuses to start, before it reads or writes the store, unless
            the store prefix is the class's (/corpus/shared/ or /corpus/private/), every queue line has that class,
            and every line's pack is in the repository's source_list_v1.csv with that class; the queue is checked again
            each time the loop reads it. --dry-run checks the same.
  claim     claims/<part>.json: a worker claims a part with a conditional put (If-None-Match) before it downloads, so two
            workers do not process the same part, as long as every worker's claim stays live: it has an expiry (--claim-ttl),
            is renewed at each phase and by a heartbeat every ttl/4 s, and is released when the part fails for good. A
            part claimed by another worker is skipped and looked at again later. One --work folder per worker: its
            .worker-id is the default worker id, so a restart on the same folder takes back its own claims.
  state     state/<part>.json in the store: status (downloaded, processed, uploaded, failed), attempt, outputs, error.
            done/<part>.json is written last, after every output is uploaded and verified. A part with a done marker is
            skipped, so a restart, or a second run over the same queue, redoes nothing that finished: idempotent. A part
            without one is done again from the download on.
  pins      (T02 R1, TSAI's condition 2 on #1297) the done marker also holds the part's pins (the cleaner and its
            config, the cleaning record, the F2 set or "not run by decision", the tokenizer, the commit of the code)
            and counts (rows into and out of the cleaner, shards, documents, tokens). done_record() reads them from the
            last stage's shard and part manifests right after the stages, before any upload; a part whose outputs
            lack a pin, or (Lab 6) record a cleaner or tokenizer other than pins_v1.json's, fails there, with nothing
            uploaded and no done marker.
  download  part N+1 is downloaded, and its files' bytes and sha256 checked, in a background thread while part N is
            processed. An http(s) download resumes with an HTTP Range request after an error or a restart, and retries
            with a growing wait; a part whose download still fails is marked failed and the run goes on (--part-retries
            puts it back for another try later in the run; a failing stage is not tried again).
  process   the stages: commands from a JSON file, run in order in the part's work folder, with {in} (the folder of
            the downloaded files, or of the previous stage's output), {out} (this stage's output folder), {part},
            {python} and {here} (this folder) filled in. Team 1's stages are commands like any other
            (stages_team1_template.json).
  upload    the files of the last stage's output whose names match the stages file's `upload` list (T02 R9) go to
            out/<part>/<relative path> in the store, then are read back: the upload counts only when the stored
            object's bytes and sha256 are the file's. A file that matches the `skip` list instead is left out (listed
            in the log and the state); any other file, a symlink, or a file to upload with the sha256 of one of the
            part's downloaded files fails the part before anything is uploaded: no downloaded file reaches the store
            as it was downloaded.
  delete    the downloaded raw files and the local outputs are deleted after every upload of the part is verified, and
            when the part is given up (failed for good, T02 R9; its stage logs stay) or found done; they are kept only
            while the part may be retried.
  idle      when no part is left to do for --idle-shutdown seconds, the run stops, and runs --on-idle (for example a
            shutdown command) if one is given.

Store: a local folder, or s3://bucket/prefix (boto3; credentials come from the environment, never from files or
arguments). --dry-run prints the plan (parts, downloads, stages, store keys) and reads or writes nothing in the store.

Usage:
    python3 -I stream_v1.py make-queue --sha256sums <folder with SHA256SUMS> --worker-class shared --out queue.jsonl
        (only the shards of that class; the other class's shards go in another queue, for a worker of that class)
    python3 -I stream_v1.py make-queue --source-list ../supply/source_list_v1_files.csv --pack ind-pa-fw2 --out q.jsonl
        [--lanes ../supply/source_list_v1_caps_1t.csv]   (each line gets its pack's lane and lane_cap_b)
    python3 -I stream_v1.py run --queue queue.jsonl --stages stages_sample1pct.json --worker-class shared \
        --store <dir or s3://b/p with /corpus/shared/ in it> --work <scratch dir> [--idle-shutdown 300] [--poll 30] [--on-idle "<command>"] [--dry-run] \
        [--worker-id <id>] [--claim-ttl 240] [--download-attempts 8] [--part-retries 2] [--script-commit <40 hex>]
    (run from a clean git checkout: the done marker pins its commit; --script-commit names it where there is no .git)
"""
import argparse
import csv
import fnmatch
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK = 1 << 20
SINGLE_PUT_LIMIT = 5 * 1024 ** 3  # S3's largest single PUT


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


# ---- stores -------------------------------------------------------------------------------------------------------
class LocalStore:
    """The store in a local folder (tests and rehearsals). Keys are relative paths."""

    def __init__(self, root):
        self.root = Path(root)
        self.spec = str(root)

    def _p(self, key):
        return self.root / key

    def exists(self, key):
        return self._p(key).exists()

    def get_json(self, key):
        return json.loads(self._p(key).read_text(encoding="utf-8"))

    def put_json(self, key, obj):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
        tmp.replace(p)  # a reader sees the old or the new file, never half of one

    def put_file(self, key, path, sha256):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, p)

    def stat(self, key):
        """(bytes, sha256) of the stored object, read back from the store itself."""
        p = self._p(key)
        return p.stat().st_size, sha256_file(p)

    # conditional writes, for the part claims. The etag of an object is the sha256 of its stored bytes. put_json_if_absent
    # and replace_json_if return the new etag (a non-empty string) when they wrote, and False when the condition failed.
    def get_json_etag(self, key):
        """(object, etag), or (None, None) when the key is missing."""
        try:
            raw = self._p(key).read_bytes()
        except FileNotFoundError:
            return None, None
        return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()

    def _write_tmp(self, p, obj):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex}.tmp")
        data = json.dumps(obj, sort_keys=True).encode("utf-8")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp, hashlib.sha256(data).hexdigest()

    def put_json_if_absent(self, key, obj):
        """Create the object only if the key does not exist; its etag if this call created it, else False. The file is
        written in full first and then linked into place, which fails if the key exists, so no reader sees half a file."""
        p = self._p(key)
        tmp, etag = self._write_tmp(p, obj)
        try:
            os.link(tmp, p)
            return etag
        except FileExistsError:
            return False
        finally:
            tmp.unlink()

    def replace_json_if(self, key, obj, etag):
        """Replace the object only if its etag is still `etag`; the new etag if replaced, else False. One contender
        wins: the check and the swap are done under a file lock."""
        import fcntl
        p = self._p(key)
        lock = p.with_name(p.name + ".lock")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                raw = p.read_bytes()
            except FileNotFoundError:
                return False
            if hashlib.sha256(raw).hexdigest() != etag:
                return False
            tmp, new = self._write_tmp(p, obj)
            tmp.replace(p)
            return new


class S3Store:
    """The store in s3://bucket/prefix. Uploads carry the file's sha256 as S3's own checksum (ChecksumSHA256), and
    stat() reads it back with head_object, so a verified upload is S3's checksum, not a value this program keeps."""

    def __init__(self, url, client=None):
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket, self.prefix = bucket, prefix.strip("/")
        self.spec = url
        claims_client = None
        if client is None:
            import boto3  # only when an S3 store is used
            from botocore.config import Config
            client = boto3.client("s3")
            claims_client = boto3.client("s3", config=Config(connect_timeout=5, read_timeout=15,
                                                             retries={"mode": "standard", "max_attempts": 2}))
        self.s3 = client
        self.claims_s3 = claims_client or client  # short timeouts for the claim calls: 3 attempts in all (botocore counts max_attempts=2 as 2 retries), so a stuck call ends within about a minute
        meta = getattr(client, "meta", None)  # a stub client has none: nothing to check
        if meta is not None:
            members = meta.service_model.operation_model("PutObject").input_shape.members
            if "IfMatch" not in members or "IfNoneMatch" not in members:
                raise RuntimeError("this boto3/botocore cannot send conditional writes (IfMatch, IfNoneMatch on "
                                   "PutObject), which the part claims need: upgrade to botocore >= 1.35.69")

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception as e:  # botocore's ClientError: 404 means missing; anything else is a real error
            if getattr(e, "response", {}).get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def get_json(self, key):
        return json.loads(self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read().decode("utf-8"))

    def put_json(self, key, obj):
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=json.dumps(obj, sort_keys=True).encode("utf-8"))

    def put_file(self, key, path, sha256):
        import base64
        if os.path.getsize(path) > SINGLE_PUT_LIMIT:
            raise ValueError(f"{path}: over 5 GiB, more than one S3 PUT takes; write smaller outputs (multipart upload "
                             "is not implemented here, because its checksum is not the file's sha256)")
        with open(path, "rb") as f:
            self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=f,
                               ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode("ascii"))

    def stat(self, key):
        import base64
        h = self.s3.head_object(Bucket=self.bucket, Key=self._k(key), ChecksumMode="ENABLED")
        checksum = h.get("ChecksumSHA256") or ""
        return int(h["ContentLength"]), (base64.b64decode(checksum).hex() if checksum else "")

    # conditional writes, for the part claims (S3 conditional writes: If-None-Match and If-Match on a PUT)
    @staticmethod
    def _code(e):
        return getattr(e, "response", {}).get("Error", {}).get("Code")

    def get_json_etag(self, key):
        """(object, etag), or (None, None) when the key is missing. HEAD or GET on a missing key needs s3:ListBucket."""
        try:
            r = self.claims_s3.get_object(Bucket=self.bucket, Key=self._k(key))
        except Exception as e:
            if self._code(e) in ("404", "NoSuchKey", "NotFound"):
                return None, None
            raise
        return json.loads(r["Body"].read().decode("utf-8")), r["ETag"]

    def _put_conditional(self, key, obj, **cond):
        """The new etag (or True, if the client did not return one) if written. False if the condition failed: 412 PreconditionFailed, 404 NoSuchKey (an IfMatch on a key
        that is gone) or, after one retry, 409 ConditionalRequestConflict (another write to the key is in flight)."""
        for attempt in (0, 1):
            try:
                resp = self.claims_s3.put_object(Bucket=self.bucket, Key=self._k(key),
                                                 Body=json.dumps(obj, sort_keys=True).encode("utf-8"), **cond)
                return (resp.get("ETag") if isinstance(resp, dict) else None) or True
            except Exception as e:
                code = self._code(e)
                if code in ("ConditionalRequestConflict", "409") and "IfMatch" in cond and attempt == 0:
                    continue  # the racing write has finished by now: the etag test says who is right
                if code in ("PreconditionFailed", "ConditionalRequestConflict", "412", "409", "NoSuchKey", "404"):
                    return False
                raise
        return False

    def put_json_if_absent(self, key, obj):
        return self._put_conditional(key, obj, IfNoneMatch="*")

    def replace_json_if(self, key, obj, etag):
        return self._put_conditional(key, obj, IfMatch=etag)


def open_store(spec):
    return S3Store(spec) if spec.startswith("s3://") else LocalStore(spec)


# ---- worker class (T02 R9) ----------------------------------------------------------------------------------------
# A source's `worker` in source_list_v1.csv: `shared` may go to the shared store, `tsai-only` only to TSAI's private
# store. The store prefix says which store it is.
WORKER_CLASSES = {"shared": "/corpus/shared/", "tsai-only": "/corpus/private/"}


DEFAULT_SOURCES = HERE.parent / "supply" / "source_list_v1.csv"


class QueueRefused(ValueError):
    """The queue, the --worker-class and the store do not agree, or the queue is malformed: nothing is read or
    written."""


class WorkerClassError(QueueRefused):
    """A part, the worker and the store are not all of one worker class."""


def store_class(spec):
    """The worker class of a store: the one of /corpus/shared/ and /corpus/private/ that its key prefix (the part of
    s3://bucket/prefix after the bucket, or a local folder as a resolved absolute path) contains. A prefix with neither
    or both, or an S3 prefix with an empty, "." or ".." segment, is refused."""
    s = str(spec)
    if s.startswith("s3://"):
        segs = s[len("s3://"):].partition("/")[2].rstrip("/").split("/")
        if any(x in ("", ".", "..") for x in segs):
            raise WorkerClassError(f"the store {spec}: an S3 prefix with an empty, \".\" or \"..\" segment is refused")
        s = "/" + "/".join(segs) + "/"
    else:
        s = Path(s).resolve().as_posix().rstrip("/") + "/"
    found = [c for c, seg in WORKER_CLASSES.items() if seg in s]
    if len(found) != 1:
        raise WorkerClassError(f"the store {spec} must have exactly one of {' or '.join(WORKER_CLASSES.values())} in "
                               "its prefix (shared sources go to /corpus/shared/, tsai-only ones to /corpus/private/)")
    return found[0]


_SHARD_ID = re.compile(r"^(.+)-[a-z]+-\d{6}$")  # <pack>-<split>-<6 digits>, a --sha256sums part id


def _pack_of(pid):
    """The pack of a part id: <pack>--<file> (make-queue --source-list) or <pack>-<split>-<6 digits> (a shard)."""
    if "--" in pid:
        return pid.split("--", 1)[0]
    m = _SHARD_ID.match(pid)
    return m.group(1) if m else None


def known_workers():
    """{pack: worker class} from the repository's source list, or {} where the file is not there."""
    return source_workers(DEFAULT_SOURCES) if DEFAULT_SOURCES.is_file() else {}


def check_part_ids(queue):
    """Every part id is a non-empty file name (no "/", not "." or "..") and appears once: the work folder is
    <work>/<part>, and it is deleted when the part is done or given up."""
    seen = set()
    for p in queue:
        pid = p.get("part")
        if not isinstance(pid, str) or pid in ("", ".", "..") or any(ch in pid for ch in "/\\\0"):
            raise QueueRefused(f"bad part id {pid!r}: it must be a file name (no \"/\", not \".\" or \"..\")")
        if pid in seen:
            raise QueueRefused(f"part {pid} is twice in the queue")
        seen.add(pid)


def check_worker_class(queue, worker_class, store_spec, known=None):
    """Refuse (QueueRefused) unless the part ids are sound, the store is worker_class's, every queue part has
    worker_class, and, when `known` (the repository's source list) is given, every part's pack is in it with that
    class (a queue whose tag was changed, or made from another list, is refused too). Without `known`, only the tag."""
    check_part_ids(queue)
    if worker_class not in WORKER_CLASSES:
        raise WorkerClassError(f"--worker-class must be one of {', '.join(WORKER_CLASSES)}, not {worker_class!r}")
    have = store_class(store_spec)
    if have != worker_class:
        raise WorkerClassError(f"--worker-class {worker_class} needs a store under "
                               f"{WORKER_CLASSES[worker_class]}, but {store_spec} is a {have} store")
    bad = [p for p in queue if p.get("worker") != worker_class]
    if bad:
        kinds = sorted({str(p.get("worker") or "no worker class") for p in bad})
        raise WorkerClassError(f"{len(bad)} of {len(queue)} queue parts are not {worker_class} "
                               f"({', '.join(kinds)}; first: {bad[0].get('part')}); a {worker_class} worker writes "
                               f"only to {WORKER_CLASSES[worker_class]}. Run these parts on a worker of their class, "
                               "or rebuild the queue with make-queue")
    for p in queue:
        pack = _pack_of(p["part"])
        if known and pack not in known:  # no class to check the tag against (also a part id of neither form)
            raise WorkerClassError(f"part {p['part']}: its pack {pack or '(none: the id is not <pack>--<file> or a shard id)'} "
                                   f"is not in {DEFAULT_SOURCES.name}, so its worker class is unknown. Add the pack to the "
                                   "source list, or take the part out of the queue")
        if known and known[pack] != p["worker"]:
            raise WorkerClassError(f"part {p['part']} says {p['worker']}, but its pack {pack} is {known[pack]} in "
                                   f"{DEFAULT_SOURCES.name}")


def source_workers(sources_csv):
    """{pack_id: worker class} from source_list_v1.csv's `worker` column."""
    out = {}
    with open(sources_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = (r.get("worker") or "").strip()
            if w not in WORKER_CLASSES:
                raise WorkerClassError(f"{sources_csv}: pack {r.get('pack_id')} has worker {w!r}, not one of "
                                       f"{', '.join(WORKER_CLASSES)}")
            if r["pack_id"] in out and out[r["pack_id"]] != w:
                raise WorkerClassError(f"{sources_csv}: pack {r['pack_id']} is listed twice with different workers "
                                       f"({out[r['pack_id']]} and {w})")
            out[r["pack_id"]] = w
    return out


# ---- queue --------------------------------------------------------------------------------------------------------
def read_queue(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def queue_from_sha256sums(folder, worker, left_out=None, known=None):
    """One part per shard of the worker class `worker`: the files of a folder's SHA256SUMS ('<sha256>  <relative
    path>'), grouped by the shard id (the file name before its first '.'). Each file's url is its local path. A shard's
    class is its pack's in `known` (default: the repository's source list; the pack is the shard id before
    -<split>-<6 digits>); a shard of the other class is left out (its id appended to `left_out`). The source list must
    be there, and a shard whose pack is not in it is refused (the first one is named), never given `worker`.
    sample-1pct holds both classes, so it is queued once per class."""
    if worker not in WORKER_CLASSES:
        raise WorkerClassError(f"worker class must be one of {', '.join(WORKER_CLASSES)}, not {worker!r}")
    if known is None:
        if not DEFAULT_SOURCES.is_file():
            raise WorkerClassError(f"the repository's source list {DEFAULT_SOURCES} is not there, so the shards' worker "
                                   "classes are unknown (run make-queue from the repository, or pass the list)")
        known = known_workers()
    folder = Path(folder).resolve()
    parts = defaultdict(list)
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = folder / rel
        if p.parent == folder:  # README, manifest: not part of a shard
            continue
        parts[p.name.split(".")[0]].append({"name": p.name, "url": str(p), "bytes": p.stat().st_size, "sha256": sha})
    out = []
    for k, v in sorted(parts.items()):
        pack = _pack_of(k)
        if pack not in known:
            raise WorkerClassError(f"shard {k}: its pack {pack} is not in the source list ({DEFAULT_SOURCES.name}), so "
                                   "its worker class is unknown")
        if known[pack] != worker:
            if left_out is not None:
                left_out.append(k)
            continue
        out.append({"part": k, "worker": worker, "files": sorted(v, key=lambda f: f["name"])})
    return assign_first_shards(out)


SHARD_BLOCK = 64  # TSAI, 5 Dec (was 16; Team 1 review: 21 of 33 FineWeb-2 files need more): every queue part gets a block of 64 shard numbers, so two parts of one pack never clash
SHARD_NUMBER_LIMIT = 10 ** 6  # the loader reads <pack>-<split>-<6 digits>.json only


def pack_block(n_parts, block=SHARD_BLOCK):
    """The block of shard numbers of every part of a pack with n_parts parts: `block` (64), or the largest power of two
    below it that still fits six digits (a pack of 27,938 small files gets 32). A pack of more than SHARD_NUMBER_LIMIT parts
    is refused."""
    if n_parts > SHARD_NUMBER_LIMIT:
        raise QueueRefused(f"pack with {n_parts} parts: its shard numbers would pass {SHARD_NUMBER_LIMIT - 1} (the loader reads "
                           "six digits). Make the parts bigger.")
    while block > 1 and n_parts * block > SHARD_NUMBER_LIMIT:
        block //= 2
    return block


def assign_first_shards(queue, place=None):
    """Give every part its `first_shard` and `max_shards`. The stage command gets them as {first_shard} and {max_shards}; the
    writer refuses a part that needs more than max_shards shards. `place` maps a part name to (position in its pack, parts in
    its pack): the position in the WHOLE pack, over every sibling file list (queue_from_source_list), so it does not depend on
    --pack or on the queue order. Without it the position is the part's place in this queue."""
    seen, totals = {}, {}
    if place is None:
        for p in queue:
            pack = _pack_of(p["part"])
            totals[pack] = totals.get(pack, 0) + 1
    for p in queue:
        pack = _pack_of(p["part"])
        if place is None:
            pos, total = seen.get(pack, 0), totals[pack]
            seen[pack] = pos + 1
        else:
            pos, total = place[p["part"]]
        block = pack_block(total)
        p["first_shard"], p["max_shards"] = pos * block, block
    return queue


def _pack_places(csv_path):
    """(position in the pack, parts in the pack) of every file of every sibling source_list_v1_files*.csv, in file-name order
    and then row order: a pack that spans several lists (en-dclm over five) is numbered once, not from 0 in each list."""
    order, sizes = {}, {}
    for f in sorted({*Path(csv_path).parent.glob("source_list_v1_files*.csv"), Path(csv_path)}):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                pack, name = r["pack_id"], f"{r['pack_id']}--{r['path'].replace('/', '__')}"
                if name not in order:
                    order[name] = sizes.get(pack, 0)
                    sizes[pack] = sizes.get(pack, 0) + 1
    return {name: (pos, sizes[name.split("--", 1)[0]]) for name, pos in order.items()}


def queue_from_source_list(csv_path, packs=None, sources=None):
    """One part per file of a T02 R2 file list (source_list_v1_files*.csv), downloaded from the row's `url` (a Hub file
    at its pinned revision, or a file of a source that is not on the Hub, such as HPLT). A list without `url` (#1295)
    gives the Hub URL from hub_id, revision and path. Each part's worker class is its pack's `worker` in `sources`
    (default: source_list_v1.csv next to the file list); a pack that is not there is refused."""
    workers = source_workers(sources or Path(csv_path).with_name("source_list_v1.csv"))
    out = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if packs and r["pack_id"] not in packs:
                continue
            if r["pack_id"] not in workers:
                raise WorkerClassError(f"{csv_path}: pack {r['pack_id']} is not in the source list, so its worker class "
                                       "is unknown")
            url = r.get("url") or f"https://huggingface.co/datasets/{r['hub_id']}/resolve/{r['revision']}/{r['path']}"
            name = r["path"].replace("/", "__")
            out.append({"part": f"{r['pack_id']}--{name}", "worker": workers[r["pack_id"]], "files": [
                {"name": Path(r["path"]).name, "url": url, "bytes": int(r["bytes"]), "sha256": r["sha256"]}]})
    return assign_first_shards(out, _pack_places(csv_path))


# ---- lanes (TSAI's follow-up on #1456: the sharded global dedup reads each part's lane, and the lane's cap, from the
# queue, and refuses a queue entry without a lane) ------------------------------------------------------------------
def source_lanes(csv_path):
    """{pack_id: (lane, lane_cap_b or None)} from a source list's `lane` and `lane_cap_b` columns (the first-1T caps file
    of #1406). A row with an empty lane gives its pack no lane. A lane name has no "/" or "\\" (the dedup's rule); a cap is
    a number >= 0 in billions of tokens, or blank; every row of one lane has the same cap. Anything else is refused."""
    out, caps = {}, {}
    with open(csv_path, encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            lane, cell = (r.get("lane") or "").strip(), (r.get("lane_cap_b") or "").strip()
            if not lane:
                continue
            if "/" in lane or "\\" in lane:
                raise QueueRefused(f"{csv_path}: line {n}: lane {lane!r} has a \"/\" or \"\\\"")
            try:
                cap = float(cell) if cell else None
            except ValueError:
                cap = float("nan")
            if cap is not None and not 0 <= cap < float("inf"):  # nan fails both comparisons
                raise QueueRefused(f"{csv_path}: line {n}: lane_cap_b {cell!r} is not a number >= 0 (billions of tokens)")
            if lane in caps and caps[lane] != cap:
                raise QueueRefused(f"{csv_path}: lane {lane} has two caps ({caps[lane]} and {cap})")
            if r["pack_id"] in out and out[r["pack_id"]] != (lane, cap):
                raise QueueRefused(f"{csv_path}: pack {r['pack_id']} is in two lanes ({out[r['pack_id']][0]} and {lane})")
            caps[lane] = cap
            out[r["pack_id"]] = (lane, cap)
    return out


def add_lanes(queue, lanes):
    """Give every part its pack's "lane", and "lane_cap_b" when the lane has a cap. A part whose pack has no lane is
    refused (the first one is named), so a queue made with --lanes has a lane on every entry."""
    missing = [p["part"] for p in queue if _pack_of(p["part"]) not in lanes]
    if missing:
        raise QueueRefused(f"{len(missing)} parts have no lane in the --lanes list (first: {missing[0]}); every queue "
                           "entry needs one")
    for p in queue:
        lane, cap = lanes[_pack_of(p["part"])]
        p["lane"] = lane
        if cap is not None:
            p["lane_cap_b"] = cap
    return queue


# ---- one part -----------------------------------------------------------------------------------------------------
USER_AGENT = "era-v5-data-b-stream"


def fetch(url, dest):
    """Copy a local path, or download an http(s) url, to dest (one request, no resume: see fetch_resumable)."""
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, CHUNK)
    else:
        shutil.copyfile(url[len("file://"):] if url.startswith("file://") else url, dest)


class _Retry(Exception):
    """One attempt of a download ended early (a restart of the file, or a short body); try again."""


class _DiskError(Exception):
    """A write to dest failed (full disk, permission): not a network error, so not retried."""


def _http_attempt(url, dest, size, expected, timeout, opener):
    """One request: from byte `size` on (a Range request), appended to dest. Returns when the body ends or dest holds
    `expected` bytes; True if the server says the file on disk is the whole file. Network errors propagate; so do disk
    errors (they are not retried)."""
    headers = {"User-Agent": USER_AGENT}
    if size:
        headers["Range"] = f"bytes={size}-"
    try:
        r = opener(urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            if e.code == 416 and size:
                m = re.match(r"bytes \*/(\d+)", e.headers.get("Content-Range", "") if e.headers else "")
                if m and int(m.group(1)) == size:
                    return True  # the server says the file is exactly what is on disk: complete (the caller checks)
                dest.unlink()  # the file on disk is not a prefix of what the server has: start again
                raise _Retry("HTTP 416 for a partial file") from e
            raise
        finally:
            e.close()  # free the connection
    with r:
        status = getattr(r, "status", None) or r.getcode()
        if status == 206:
            m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range", "") or "")
            if not m or int(m.group(1)) != size:
                dest.unlink(missing_ok=True)
                raise _Retry(f"206 with Content-Range {r.headers.get('Content-Range')!r}, asked for byte {size}")
            mode = "ab"
        elif status == 200:
            mode, size = "wb", 0  # the server ignored Range: the body is the whole file
        else:
            raise _Retry(f"HTTP {status}")
        try:
            f = open(dest, mode)
        except OSError as e:
            raise _DiskError() from e
        try:
            while size < expected:
                chunk = r.read(min(CHUNK, expected - size))  # any error here is a network error: it propagates
                if not chunk:
                    return
                try:
                    f.write(chunk)
                except OSError as e:
                    raise _DiskError() from e
                size += len(chunk)
        finally:
            try:
                f.close()
            except OSError as e:
                raise _DiskError() from e


def fetch_resumable(url, dest, expected_bytes, *, attempts=8, backoff=2.0, max_backoff=60, timeout=120,
                    sleep=time.sleep, opener=urllib.request.urlopen, log=None):
    """Download an http(s) url to dest, resuming from the bytes already in dest with an HTTP Range request (a partial
    file from an earlier attempt or process is continued, not restarted). Any network error, a 5xx or 429, or a short
    body is retried after a wait that doubles from `backoff` up to `max_backoff` seconds. `attempts` counts only
    consecutive tries that added no bytes: a try that wrote bytes resets the count, so a very large file over a bad
    link still finishes. A 4xx other than 416 and 429 raises at once. A server that ignores Range (200) is written from
    byte 0; a 206 whose Content-Range does not start where asked, or a 416 for a partial file, restarts the file.
    Returns True if dest held bytes at the start or any request resumed it (so a checksum failure may be a splice of
    two versions of the file), else False. A local path is copied as fetch() does."""
    dest = Path(dest)
    if not url.startswith(("http://", "https://")):
        fetch(url, dest)
        return False
    expected = int(expected_bytes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = dest.stat().st_size if dest.exists() else 0
    if size > expected:
        dest.unlink()
        size = 0
    resumed = size > 0
    if expected == 0:
        dest.touch()
    failures = 0
    while size < expected:
        before, err = size, None
        try:
            if _http_attempt(url, dest, size, expected, timeout, opener):
                break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise  # 404, 403 and the like: retrying will not help
            err = e
        except _DiskError as e:
            raise e.__cause__
        except (_Retry, OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets, IncompleteRead...
            err = e
        size = dest.stat().st_size if dest.exists() else 0
        if size >= expected:
            break
        failures = 0 if size > before else failures + 1
        if failures >= attempts:
            raise RuntimeError(f"{url}: no progress in {attempts} tries at {size} of {expected} bytes; last error: "
                               f"{err or 'the body ended early'}")
        wait = min(backoff * 2 ** max(failures - 1, 0), max_backoff)
        if log:
            log(f"download of {dest.name}: {err or 'body ended early'}; {size}/{expected} bytes; retry in {wait:g} s")
        sleep(wait)
        resumed = resumed or size > 0  # the next request is a Range request
    return resumed


def download(part, folder, fetcher=fetch, **dl):
    """The part's files in folder, each checked against its bytes and sha256 (ValueError on a mismatch); a file whose
    source publishes no sha256 (empty: HPLT, Nemotron-CC, gated Hub files) is checked against its bytes only. An http(s)
    file is fetched with fetch_resumable (`dl`: its attempts, backoff, sleep, opener, log), so a partial file already in
    folder is continued; a file already complete with the right sha256 is not fetched again. If a file that was
    resumed fails its check, it is deleted and fetched once more from byte 0 before the error is raised."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in part["files"]:
        dest = folder / f["name"]
        want = int(f["bytes"])
        if dest.exists() and dest.stat().st_size == want:
            if not f["sha256"] or sha256_file(dest) == f["sha256"]:
                continue  # an earlier run finished this file
            dest.unlink()  # the right size and the wrong content: not worth resuming
        remote = fetcher is fetch and f["url"].startswith(("http://", "https://"))
        for rnd in (0, 1):
            if remote:
                resumed = fetch_resumable(f["url"], dest, want, **dl)
            else:
                fetcher(f["url"], dest)
                resumed = False
            size, sha = dest.stat().st_size, sha256_file(dest)
            if size == want and (not f["sha256"] or sha == f["sha256"]):
                break
            if rnd == 0 and remote and resumed:
                dest.unlink()  # a resumed file may splice two versions of the file at the server: once more from zero
                continue
            raise ValueError(f"{part['part']}/{f['name']}: got {size} bytes, sha256 {sha[:12]}; expected "
                             f"{f['bytes']} bytes, sha256 {f['sha256'][:12]}")
    return folder


def fill(arg, subs):
    """Replace only the named placeholders, so a command may hold other braces (a dict in an inline script)."""
    for k, v in subs.items():
        arg = arg.replace(k, v)
    return arg


def run_stages(part, raw, work, stages, python=sys.executable):
    """Run the stages in order; returns the last stage's output folder."""
    src = raw
    for i, st in enumerate(stages):
        out = work / f"{i:02d}-{st['name']}"
        out.mkdir(parents=True, exist_ok=True)
        if "first_shard" not in part and any("{first_shard}" in x for x in st["cmd"]):
            raise QueueRefused(f"{part['part']} has no first_shard: this queue was made before shard-number blocks. Make the queue again.")
        cmd = [fill(a, {"{in}": str(src), "{out}": str(out), "{part}": part["part"], "{python}": python,
                        "{first_shard}": str(part["first_shard"]) if "first_shard" in part else "0", "{max_shards}": str(part.get("max_shards", SHARD_BLOCK)), "{here}": str(HERE)}) for a in st["cmd"]]
        with open(work / f"{i:02d}-{st['name']}.log", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"{part['part']}: stage {st['name']} exited {r.returncode} (log {log.name})")
        src = out
    return src


class RawBytesRefused(ValueError):
    """An output file has the sha256 of one of the part's downloaded files."""


class UploadListError(ValueError):
    """The stages file's `upload` or `skip` list is missing or not sound."""


def check_upload_allow(patterns, name="upload", required=True):
    """The stages file's `upload` list (or its `skip` list, name="skip", which may be empty): file-name patterns such
    as "*.bin" or "*.idx.npy". Each is a fixed name, or "*" followed by a fixed ending; a pattern that matches any name
    ("*", "*.*") would make the list no list."""
    if patterns is None and not required:
        return []
    if not isinstance(patterns, list) or (required and not patterns) or not all(isinstance(x, str) for x in patterns):
        raise UploadListError(f"the stages file needs \"{name}\": a" + (" non-empty" if required else "") +
                              " list of output file-name patterns, such as [\"*.bin\", \"*.idx.npy\", \"*.json\"] "
                              "(T02 R9: an output is uploaded only if it matches \"upload\", left out only if it "
                              "matches \"skip\", and fails its part if it matches neither)")
    for x in patterns:
        rest = x[1:] if x.startswith("*") else x
        if not rest or rest == "." or any(ch in rest for ch in "*?[]") or any(ch.isspace() for ch in x):
            raise UploadListError(f"{name} pattern {x!r}: use a fixed name or \"*\" and a fixed ending such as "
                                  "\"*.bin\"")
    return patterns


def input_sha256s(part, raw):
    """The sha256 of each downloaded file of the part (from the queue, or computed when the source publishes none).
    Taken right after the download, before any stage runs."""
    return {f["sha256"] or sha256_file(Path(raw) / f["name"]) for f in part["files"]}


def upload_verified(part, out, store, keep_going=None, *, allow, inputs, skip=()):
    """Upload the files of out whose names match `allow`, then read each back from the store; returns (outputs, left
    out). A file that matches `skip` and not `allow` is left out (listed); a file that matches neither, a symlink or
    anything that is not a regular file, no file to upload, or a file to upload with a sha256 in `inputs` (the
    downloaded files': raw bytes) fails the part before anything is uploaded (ValueError; RawBytesRefused for the
    last). `keep_going()` is asked before each upload: when it says False (the part's claim is lost), ClaimLost stops
    the upload."""
    entries = sorted(out.rglob("*"))
    odd = [x.relative_to(out).as_posix() for x in entries if x.is_symlink() or not (x.is_file() or x.is_dir())]
    if odd:
        raise ValueError(f"{part['part']}: the output holds a symlink or a file that is not a regular file: "
                         f"{', '.join(odd[:5])}; nothing of this part was uploaded")
    files = [x for x in entries if x.is_file()]
    chosen = [p for p in files if any(fnmatch.fnmatchcase(p.name, pat) for pat in allow)]
    left = [p.relative_to(out).as_posix() for p in files if p not in chosen]
    unknown = [r for r in left if not any(fnmatch.fnmatchcase(r.rsplit("/", 1)[-1], pat) for pat in skip)]
    if unknown:
        raise ValueError(f"{part['part']}: output {', '.join(unknown[:5])} matches neither the upload list {list(allow)} "
                         f"nor the skip list {list(skip)}; add it to one of them in the stages file. Nothing of this "
                         "part was uploaded")
    if not chosen:
        raise ValueError(f"{part['part']}: no output file matches the upload list {list(allow)} (the last stage wrote "
                         f"{len(files)} file(s)" + (f": {', '.join(left[:5])}" if left else "") + ")")
    sha = {p: sha256_file(p) for p in chosen}
    same = [p.relative_to(out).as_posix() for p in chosen if sha[p] in inputs]
    if same:
        raise RawBytesRefused(f"{part['part']}: refused to upload {', '.join(same)}: the same bytes (sha256) as a "
                              "downloaded file; a downloaded file must not reach the store. Nothing of this part was "
                              "uploaded")
    outputs = []
    for p in chosen:
        rel = p.relative_to(out).as_posix()
        size = p.stat().st_size
        key = f"out/{part['part']}/{rel}"
        if keep_going is not None and not keep_going():
            raise ClaimLost(f"the claim on {part['part']} was lost before the upload of {key}")
        store.put_file(key, p, sha[p])
        got = store.stat(key)
        if got != (size, sha[p]):
            raise ValueError(f"{key}: stored {got[0]} bytes, sha256 {got[1][:12]}; local {size}, {sha[p][:12]}")
        outputs.append({"key": key, "bytes": size, "sha256": sha[p]})
    return outputs, left


# ---- the done marker's pins and counts (T02 R1, TSAI's condition 2 on #1297) --------------------------------------
class PinsMissing(ValueError):
    """The part's outputs do not give every pin and count the done marker needs; the part is not marked done."""


class ScriptCommitError(ValueError):
    """The commit of the code that runs cannot be named: not a git checkout, or tracked files with changes."""


HEX64, HEX40 = re.compile(r"[0-9a-f]{64}"), re.compile(r"[0-9a-f]{40}")
F2_NOT_RUN = "not run by decision"  # Team 1's provenance.F2_NOT_RUN: no F2 in the production run (TSAI, 4 Dec; #1392)
PINS_FILE = HERE / "pins_v1.json"  # Lab 6: the value every part must record for these pins (cleaner 1.3, tokenizer p1536)
REQUIRED_PINS = ("cleaner_sha256", "tokenizer_sha256")  # a pins file without one of them would switch its check off


def expected_pins(path):
    """{pin: sha256} from the "pins" of pins_v1.json. PinsMissing if a value is not a full sha256 (64 lowercase hex), or
    if cleaner_sha256 or tokenizer_sha256 is not there: an empty or partial pins file must not turn the check off."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pins = data.get("pins") if isinstance(data, dict) else None
    if not isinstance(pins, dict):
        raise PinsMissing(f'{Path(path).name}: no "pins" object')
    bad = sorted(k for k in set(pins) | set(REQUIRED_PINS)
                 if not (isinstance(pins.get(k), str) and HEX64.fullmatch(pins[k])))
    if bad:
        raise PinsMissing(f"{Path(path).name}: {', '.join(bad)} must be a full sha256 (64 lowercase hex); "
                          f"{' and '.join(REQUIRED_PINS)} are required")
    return pins


class StorePinsRefused(ValueError):
    """The store holds a done marker made with other pins than this run's. One store per pinned configuration."""


def done_pins_differ(marker, expected):
    """The pins of `expected` that a done marker records with another value or not at all, as text ("" when none)."""
    have = (marker.get("pins") if isinstance(marker, dict) else None) or {}
    bad = []
    for pin, want in sorted(expected.items()):
        got = have.get(pin)
        if got != want:
            bad.append(f"{pin} {got[:12] if isinstance(got, str) else 'not recorded'}, the run pins {want[:12]}")
    return "; ".join(bad)


def done_record(out, script_commit, expected=None):
    """{"pins", "counts"} for a part's done marker, read from the last stage's output `out` (before anything is uploaded):
    its shard manifests (schema_version "shard-v1") and Team 1's part manifests (schema "part-provenance-v1", written by
    run_shards.py in streaming mode, parts/<split>/<pack>/<part>.json).

    pins, each the same in every manifest that holds it:
      tokenizer_sha256          the dictionary the shards were made with
      cleaning_pipeline_sha256  the processing record every shard names
      f2                        "run" or "not run by decision" (Team 1's no-F2 mode, #1392)
      f2_set_sha256             the fingerprint set that F2 ran with; "" only when every part manifest says F2 was not
                                run by decision and every shard names an empty set
      cleaner_sha256            the clean.py that ran (part manifest clean.clean_py_sha256)  } needed when a part
      cleaner_config_sha256     the config it ran with (clean.config_sha256)                 } manifest is there
      script_commit             the commit of this repository's code (40 hex), from the caller
    counts: shards, docs and tokens (the shard manifests' doc_count and token_count; 0 when every document of the part
    was dropped) and, from the part manifests, rows_raw (rows into the cleaner) and rows_clean (rows out of it).
    piece_sha256 (#1511, TSAI): when the part manifests' clean.claim records one (a byte-range piece of a .txt file, from
    teams/04-ke2/txt_pieces/txt_to_part.py), the sha256 of the piece's own bytes as downloaded; every part manifest must
    give the key and the same 64 lowercase hex (a null, a number, a list or an object fails the part). A part whose claim has
    no such key (a parquet Hub file) gets none.

    PinsMissing, naming each problem, when the output holds no manifest of either kind, a pin is missing, malformed or
    not the same in two manifests, a count is not a whole number, a piece_sha256 is malformed or not the same in every
    part manifest, or script_commit is not 40 hex. With `expected`
    ({pin: value}, main() passes pins_v1.json's), also when the part records another value, or none, for one of them."""
    shards, parts = [], []
    for p in sorted(Path(out).rglob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # not a manifest
        if isinstance(d, dict) and d.get("schema_version") == "shard-v1":
            shards.append(d)
        elif isinstance(d, dict) and d.get("schema") == "part-provenance-v1":
            parts.append(d)
    if not shards and not parts:
        raise PinsMissing("the last stage's output has no shard manifest (shard-v1) and no part manifest "
                          "(part-provenance-v1): the done marker would have no pins")
    seen = defaultdict(set)  # pin -> every value found for it
    for d in shards:
        seen["tokenizer_sha256"].add(d.get("tokenizer_sha256"))
        seen["cleaning_pipeline_sha256"].add(d.get("cleaning_pipeline_sha256"))
        seen["f2_set_sha256"].add(d.get("decontam_set_sha256"))
    for d in parts:
        clean, f2 = d.get("clean") or {}, d.get("f2") or {}
        seen["tokenizer_sha256"].add(d.get("tokenizer_sha256"))
        seen["cleaning_pipeline_sha256"].add(d.get("cleaning_pipeline_sha256"))
        seen["f2_set_sha256"].add(f2.get("set_sha256"))
        seen["f2"].add(F2_NOT_RUN if f2.get("status") == F2_NOT_RUN else "run")
        seen["cleaner_sha256"].add(clean.get("clean_py_sha256"))
        seen["cleaner_config_sha256"].add(clean.get("config_sha256"))
    pins, bad = {}, []
    not_run = seen.pop("f2", {"run"}) == {F2_NOT_RUN}  # every part manifest says F2 was not run by decision
    for pin in sorted(seen):
        vals = seen[pin]
        v = next(iter(vals))
        if len(vals) == 1 and isinstance(v, str) and (HEX64.fullmatch(v) or (pin == "f2_set_sha256" and v == "" and not_run)):
            pins[pin] = v
        else:  # missing (None), not 64 hex, or two different values
            bad.append(f"{pin} {sorted(map(str, vals))}")
    for pin, want in sorted((expected or {}).items()):  # Lab 6: the run's value, not only a well-formed one
        if pin not in seen:
            bad.append(f"{pin}: not recorded, the run pins {want[:12]} ({PINS_FILE.name})")
        elif pin in pins and pins[pin] != want:  # (a malformed or missing value is named above)
            bad.append(f"{pin} {pins[pin][:12]}, but the run pins {want[:12]} ({PINS_FILE.name})")
    pins["f2"] = F2_NOT_RUN if not_run else "run"
    if isinstance(script_commit, str) and HEX40.fullmatch(script_commit):
        pins["script_commit"] = script_commit
    else:
        bad.append(f"script_commit {script_commit!r}")
    counts = {"shards": len(shards)}
    for name, values in (("docs", [d.get("doc_count") for d in shards]), ("tokens", [d.get("token_count") for d in shards]),
                         ("rows_raw", [((d.get("clean") or {}).get("summary") or {}).get("input_rows") for d in parts]),
                         ("rows_clean", [((d.get("clean") or {}).get("summary") or {}).get("output_rows") for d in parts])):
        if name.startswith("rows") and not parts:
            continue
        if all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in values):
            counts[name] = sum(values)
        else:
            bad.append(f"count {name} {values[:5]}")
    extra = {}  # #1511 (TSAI): a .txt piece's own sha256, from the claim the clean job recorded in the part manifest
    claims = [(d.get("clean") or {}).get("claim") for d in parts]
    given = [isinstance(c, dict) and "piece_sha256" in c for c in claims]
    if any(given):  # a .txt part: every part manifest gives the key, and one well-formed value (types checked first)
        vals = [c["piece_sha256"] if g else None for c, g in zip(claims, given, strict=True)]
        if all(isinstance(v, str) and HEX64.fullmatch(v) for v in vals) and len(set(vals)) == 1:
            extra["piece_sha256"] = vals[0]
        else:  # null, not a string, not 64 lowercase hex, in one part manifest and not in another, or two values
            bad.append(f"piece_sha256 {[repr(v)[:20] if g else 'missing' for v, g in zip(vals, given, strict=True)]}")
    if bad:
        raise PinsMissing("no done marker: the last stage's manifests do not give " + "; ".join(bad))
    return {"pins": pins, "counts": counts, **extra}


def script_commit_of(folder=HERE):
    """The commit of the git checkout that holds `folder`, for the done marker. ScriptCommitError when it is not a git
    checkout, or when a tracked file has changes that are not committed: the commit would not name the code that ran."""
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
        except FileNotFoundError:
            raise ScriptCommitError("git is not installed: give --script-commit") from None
        if r.returncode != 0:  # not a git checkout, or git itself does not run
            raise ScriptCommitError(f"git {args[0]} failed in {folder} ({r.stderr.strip()[:160]}): give --script-commit")
        return r.stdout.strip()
    head = git("rev-parse", "HEAD")
    changed = git("status", "--porcelain", "--untracked-files=no").splitlines()
    if changed:
        raise ScriptCommitError(f"{len(changed)} tracked file(s) have changes that are not committed (first: "
                                f"{changed[0].strip()}): the done marker would pin commit {head[:12]}, which is not the "
                                "code that runs. Commit or stash them, or give --script-commit")
    return head


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- claims -------------------------------------------------------------------------------------------------------
class ClaimedElsewhere(Exception):
    """Another worker holds this part's claim."""


class ClaimLost(Exception):
    """This worker's claim ran out and another worker took the part: stop working on it."""


class PartDone(Exception):
    """The part's done marker appeared while it was being claimed."""


class Counts(dict):
    """The run's counts (done, failed, skipped, claimed_elsewhere), plus `.held`: {part: (worker, expires)} for the parts
    left held by other workers when the run stopped."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.held = {}


class Claims:
    """Claims by conditional put: claims/<part>.json = {"part", "worker", "run", "at", "expires" (epoch seconds),
    "status": "claimed" | "released"}. `run` is a random id of this process, so a claim can be told to be ours even if
    the worker id is shared. A part is taken with put-if-absent. An existing claim is taken over, with a put that
    carries its etag (so one contender wins), when it is released, expired, or this worker's own id (a restarted
    worker). The claim is renewed between the phases of a part, and by a Heartbeat every ttl/4 seconds, so it stays live
    while this process runs. One lock per part keeps the Heartbeat's and the loop's renewals, and forget(), from
    racing; the lock order is always the part's lock, then self.lock.

    The store's put_json_if_absent and replace_json_if return the new etag (a string), or True when the store cannot
    say it (then the claim is read back), or False when the condition failed."""

    def __init__(self, store, worker, ttl, wall=time.time, log=None):
        self.store, self.worker, self.ttl, self.wall, self.log = store, worker, float(ttl), wall, log or (lambda m: None)
        self.run = uuid.uuid4().hex
        self.held = {}  # part -> etag of this worker's claim object
        self.lock = threading.Lock()
        self.plocks = {}

    @staticmethod
    def _key(pid):
        return f"claims/{pid}.json"

    def _plock(self, pid):
        with self.lock:
            return self.plocks.setdefault(pid, threading.Lock())

    def _obj(self, pid, status="claimed"):
        return {"part": pid, "worker": self.worker, "run": self.run, "at": now(), "status": status,
                "expires": self.wall() + self.ttl if status == "claimed" else 0}

    def _mine(self, cur):
        return bool(cur) and cur.get("worker") == self.worker and cur.get("run") == self.run \
            and cur.get("status") == "claimed"

    def _hold(self, pid, written):
        """After a write of ours: keep the etag the store gave, or read the claim back for it. False if the claim is
        not ours any more."""
        if isinstance(written, str):
            with self.lock:
                self.held[pid] = written
            return True
        cur, etag = self.store.get_json_etag(self._key(pid))
        with self.lock:
            if not self._mine(cur):
                self.held.pop(pid, None)
                return False
            self.held[pid] = etag
        return True

    def acquire(self, pid):
        key, mine = self._key(pid), self._obj(pid)
        with self._plock(pid):
            for _ in range(2):  # twice: the claim may be deleted between the failed create and the read
                written = self.store.put_json_if_absent(key, mine)
                if written:
                    return self._hold(pid, written)
                cur, etag = self.store.get_json_etag(key)
                if cur is None:
                    continue
                live = cur.get("status") != "released" and float(cur.get("expires", 0)) >= self.wall()
                if live and cur.get("worker") != self.worker:
                    return False
                if live and pid not in self.held:
                    self.log(f"warning: taking over a live claim on {pid} that has this worker's own id "
                             f"({self.worker[:8]}...): a restart of this worker, or a second process with the same id")
                written = self.store.replace_json_if(key, mine, etag)
                return bool(written) and self._hold(pid, written)
        return False

    def renew(self, pid, heartbeat=False):
        """Push the expiry forward. False if the claim is no longer ours (another worker took it over). From the
        Heartbeat (heartbeat=True) a part that is not held any more is not an error. A refused or failed put is not
        taken to mean "lost": our own earlier write may have applied while its answer was lost, so the claim is read,
        and if it is ours (worker, run and status) the put is tried once more with the etag read."""
        with self._plock(pid):
            with self.lock:
                etag = self.held.get(pid)
            if etag is None:
                return heartbeat
            key, obj = self._key(pid), self._obj(pid)
            try:
                written = self.store.replace_json_if(key, obj, etag)
            except Exception:
                written = False  # the put may or may not have applied: look at the claim
            if not written:
                cur, cur_etag = self.store.get_json_etag(key)  # a failure here is raised: the claim is unknown
                if self._mine(cur):
                    written = self.store.replace_json_if(key, obj, cur_etag)
                if not written:
                    with self.lock:
                        self.held.pop(pid, None)
                    return False
            return self._hold(pid, written)

    def release(self, pid):
        """Mark the claim released so another worker can take the part. Does nothing if we do not hold it."""
        with self._plock(pid):
            with self.lock:
                etag = self.held.pop(pid, None)
            if etag is not None:
                self.store.replace_json_if(self._key(pid), self._obj(pid, "released"), etag)

    def forget(self, pid):
        """The part is done: stop renewing its claim, and leave the claim as it is (the done marker governs). Takes the
        part's lock, so a renewal in progress finishes first and cannot put the part back into `held` afterwards."""
        with self._plock(pid), self.lock:
            self.held.pop(pid, None)


class Heartbeat:
    """A background thread that renews every claim this worker holds, every `interval` seconds, until the with-block
    ends. It keeps a claim live through a long download or stage, so the claim's ttl need not cover the longest phase,
    only a gap in the heartbeat (a store outage). A renewal that fails is logged; the loop finds the claim lost at its
    next renewal. Nothing in a beat, not even the log call, can end the thread."""

    def __init__(self, claims, interval, log=print):
        self.claims, self.interval, self.log = claims, max(float(interval), 0.01), log
        self.stop, self.thread = threading.Event(), None

    def __enter__(self):
        self.thread = threading.Thread(target=self._loop, name="claim-heartbeat", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def _say(self, msg):
        try:
            self.log(msg)
        except Exception:
            pass

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:
                with self.claims.lock:
                    pids = list(self.claims.held)
                for pid in pids:
                    try:
                        if not self.claims.renew(pid, heartbeat=True):
                            self._say(f"heartbeat: the claim on {pid} is no longer ours")
                    except Exception as e:  # a store error: try again at the next beat
                        self._say(f"heartbeat: could not renew the claim on {pid}: {e}")
            except Exception:
                pass


# ---- the loop -----------------------------------------------------------------------------------------------------
DEFAULT_CLAIM_TTL = 240  # s; the heartbeat renews every 60 s, and a dead worker's parts free up before the idle shutdown
DEFAULT_IDLE_SHUTDOWN = 300  # s
CLAIM_ERROR_LIMIT = 3  # passes in which the claim step of one part may fail before the run stops asking for it


def run(queue_path, store, stages, work, *, worker_class, upload, record, skip=None, fetcher=fetch,
        idle_shutdown=DEFAULT_IDLE_SHUTDOWN, poll=30, on_idle=None, clock=time.monotonic, sleep=time.sleep, log=print,
        worker_id=None, claim_ttl=DEFAULT_CLAIM_TTL, part_retries=2, download_attempts=8, download_opts=None,
        expected=None):
    """Process every part of the queue that has no done marker, then wait for new parts; stop after idle_shutdown
    seconds with nothing to do. A part is claimed (claims/<part>.json) before its download; a part claimed by another
    worker is skipped and looked at again on the next pass. A part whose download fails is put back and tried again
    after the other parts, up to part_retries more times, then counted failed (its claim released); a part whose stage
    or upload fails is counted failed at once. `worker_id` defaults to an id kept in <work>/.worker-id (one work folder
    per worker). Returns {"done", "failed", "skipped", "claimed_elsewhere"}; the last is the parts that are not done
    and not failed when the run stops and are held by other workers (also logged, with the claim's expiry). A part whose
    claim step failed in CLAIM_ERROR_LIMIT passes is counted failed (no state is written for it).

    T02 R9: `worker_class` (shared or tsai-only) must be the store's (store.spec has /corpus/shared/ or /corpus/private/)
    and every queue part's, checked before the store is touched and again each time the loop reads the queue
    (QueueRefused; on a refusal during the run, the claims it holds are released and the error is raised, without
    --on-idle); only the last stage's files that match `upload` are uploaded, a file that matches `skip` is left out,
    any other file fails the part, and no file with the bytes of a downloaded file is uploaded; a part given up has its
    raw files and stage outputs deleted (the stage logs stay, for the error message).

    T02 R1 condition 2: `record(out)` gives the done marker's {"pins", "counts"} from the last stage's output (main()
    passes done_record with the script commit). It runs right after the stages: when it raises (PinsMissing), the part
    fails before anything is uploaded, and no done marker is written.

    #1502 follow-up: with `expected` ({pin: value}, main() passes pins_v1.json's), a part with a done marker is skipped
    only when the marker records the same value for each of those pins. A marker with another value, or none, stops the
    run (StorePinsRefused; main() exits 2) before this pass claims anything, its held claims released: a store holds
    the parts of one pinned configuration, so a new cleaner or tokenizer needs a new store."""
    work = Path(work)
    missing = [m for m in ("get_json_etag", "put_json_if_absent", "replace_json_if") if not hasattr(store, m)]
    if missing:
        raise TypeError(f"the store ({type(store).__name__}) needs the claim methods {', '.join(missing)}: "
                        "get_json_etag(key) -> (obj, etag), put_json_if_absent(key, obj), replace_json_if(key, obj, etag)")
    if float(claim_ttl) <= 0:
        raise ValueError("claim_ttl must be more than 0 seconds")
    upload, skip = check_upload_allow(upload), check_upload_allow(skip, "skip", required=False)
    spec = getattr(store, "spec", None)
    if spec is None:
        raise TypeError(f"the store ({type(store).__name__}) needs a `spec` (its folder or s3:// prefix) for the "
                        "worker-class check")
    known = known_workers()
    if not known:
        log(f"warning: {DEFAULT_SOURCES} is not there: the parts' worker class is checked against the queue tag only")
    check_worker_class(read_queue(queue_path), worker_class, spec, known)  # before the store is read or written
    claims = Claims(store, worker_id or _work_worker_id(work), claim_ttl, log=log)
    dl = dict(download_opts or {}, attempts=download_attempts)
    dl.setdefault("log", log)
    counts = Counts(done=0, failed=0, claimed_elsewhere=0,
                    skipped=sum(1 for p in read_queue(queue_path) if store.exists(f"done/{p['part']}.json")))
    failed, tries, claim_errors = set(), {}, {}
    pins_ok = set()  # parts whose done marker has the expected pins (read once)
    idle_since = None
    with Heartbeat(claims, claims.ttl / 4, log), ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            queue = read_queue(queue_path)
            try:
                check_worker_class(queue, worker_class, spec, known)  # a line added while the run goes on, too
            except QueueRefused:
                for held in list(claims.held):  # parts waiting for a download retry: free them for other workers
                    _release(claims, held, log)
                raise
            todo, stale = [], []
            for p in queue:
                if p["part"] in failed:
                    continue
                if store.exists(f"done/{p['part']}.json"):
                    if expected and p["part"] not in pins_ok:  # #1502 follow-up: done with this run's pins?
                        bad = done_pins_differ(store.get_json(f"done/{p['part']}.json"), expected)
                        if bad:
                            stale.append(f"{p['part']} ({bad})")
                        else:
                            pins_ok.add(p["part"])
                    shutil.rmtree(work / p["part"], ignore_errors=True)  # done by any worker: a leftover raw goes
                    continue
                todo.append(p)
            if stale:
                for held in list(claims.held):  # parts waiting for a download retry: free them for other workers
                    _release(claims, held, log)
                raise StorePinsRefused(
                    f"{len(stale)} done marker(s) made with other pins than {PINS_FILE.name}: {'; '.join(stale[:3])}"
                    + (f"; and {len(stale) - 3} more" if len(stale) > 3 else "")
                    + ". A store holds one pinned configuration: give this run a new store")
            worked = False  # did this pass do any part itself, or was every part left to another worker?
            if todo:
                nxt = pool.submit(_download_state, todo[0], work, store, fetcher, claims, dl)
            for i, part in enumerate(todo):
                pid, pwork = part["part"], work / part["part"]
                try:
                    raw = nxt.result()
                except Exception as e:
                    raw = e
                if i + 1 < len(todo):  # part N+1 downloads while part N is processed
                    nxt = pool.submit(_download_state, todo[i + 1], work, store, fetcher, claims, dl)
                if isinstance(raw, (ClaimedElsewhere, ClaimLost, PartDone)):
                    if isinstance(raw, PartDone):
                        counts["skipped"] += 1
                        shutil.rmtree(pwork, ignore_errors=True)  # a raw file of an earlier run is not needed
                    else:
                        worked = worked or isinstance(raw, ClaimLost)
                    if isinstance(raw, ClaimLost):
                        shutil.rmtree(pwork, ignore_errors=True)  # the part is another worker's now: free the disk
                    log(f"left to another worker: {pid} ({raw})")
                    continue
                if isinstance(raw, Exception) and pid not in claims.held:
                    # the claim step itself failed (a store error): nothing was claimed, so no state is written; it is
                    # asked for again next pass, and counts as failed after CLAIM_ERROR_LIMIT passes
                    claim_errors[pid] = claim_errors.get(pid, 0) + 1
                    if claim_errors[pid] >= CLAIM_ERROR_LIMIT:
                        failed.add(pid)
                        counts["failed"] += 1
                        _give_up(pwork)  # given up: a raw file of an earlier try goes too
                        log(f"FAILED to claim {pid} ({claim_errors[pid]} passes): {raw}")
                    else:
                        log(f"could not claim {pid} (try {claim_errors[pid]} of {CLAIM_ERROR_LIMIT}): {raw}")
                    continue
                worked = True
                state = _state(store, pid)
                try:
                    if isinstance(raw, Exception):
                        raise raw
                    _renew(claims, pid, "start")  # the part may have waited in the prefetch slot behind another
                    inputs = input_sha256s(part, raw)  # before the stages, which could change their {in}
                    out = run_stages(part, raw, pwork, stages)
                    pins = record(out)  # condition 2: a part whose outputs lack a pin fails here, before any upload
                    _renew(claims, pid, "processed, before upload")
                    store.put_json(f"state/{pid}.json", dict(state, status="processed", updated=now()))
                    outputs, left = upload_verified(part, out, store, lambda: pid in claims.held, allow=upload,
                                                    inputs=inputs, skip=skip)
                    if left:
                        log(f"{pid}: not uploaded (on the skip list): {', '.join(left[:10])}"
                            + (f" and {len(left) - 10} more" if len(left) > 10 else ""))
                    store.put_json(f"state/{pid}.json", dict(state, status="uploaded", outputs=outputs, left_out=left,
                                                             updated=now()))
                    shutil.rmtree(pwork)  # raw data and local outputs go only after every upload is verified
                    _renew(claims, pid, "uploaded")
                    store.put_json(f"done/{pid}.json", {"part": pid, "outputs": outputs, "at": now(), **pins})
                    claims.forget(pid)
                    counts["done"] += 1
                    log(f"done {pid}: {len(outputs)} files uploaded and verified")
                except ClaimLost as e:  # no done marker: the part is the other worker's now (its outputs, if any were
                    # uploaded, are the same bytes that the other worker will write)
                    shutil.rmtree(pwork, ignore_errors=True)
                    log(f"stopped {pid}: {e}")
                except Exception as e:
                    store.put_json(f"state/{pid}.json", dict(state, status="failed", error=str(e)[:500], updated=now()))
                    tries[pid] = tries.get(pid, 0) + 1
                    if not isinstance(raw, Exception) or tries[pid] > part_retries:
                        # a failing stage or upload is not tried again in this run; a failing download is, part_retries times
                        failed.add(pid)
                        counts["failed"] += 1
                        _give_up(pwork)  # given up: its raw files and outputs go (kept only while the part may
                        # be retried: a download retry resumes from them); the stage logs stay
                        _release(claims, pid, log)
                        log(f"FAILED {pid}: {e} (its raw files and outputs are deleted)")
                    else:
                        log(f"failed {pid} (try {tries[pid]} of {part_retries + 1}), will retry after the other parts: {e}")
            if worked:
                idle_since = None
                continue
            idle_since = idle_since if idle_since is not None else clock()
            if clock() - idle_since >= idle_shutdown:
                log(f"idle for {idle_shutdown} s: stopping")
                _held_by_others(queue_path, store, claims, failed, counts, log)
                if on_idle:
                    subprocess.run(shlex.split(on_idle))
                return counts
            sleep(poll)


def _give_up(pwork):
    """A part given up: delete its raw files and stage outputs, keep its stage logs (<NN>-<stage>.log, named in the
    error), and remove the folder if nothing is left."""
    if not pwork.exists():
        return
    for child in pwork.iterdir():
        if child.is_file() and not child.is_symlink() and child.suffix == ".log":
            continue
        try:
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() and not child.is_symlink() else child.unlink()
        except OSError:  # a file that cannot be deleted must not end the run
            pass
    try:
        pwork.rmdir()
    except OSError:  # logs are left
        pass


def _held_by_others(queue_path, store, claims, failed, counts, log):
    """The parts that are not done and not failed and whose claim belongs to another worker: logged with the claim's
    expiry, and counted as claimed_elsewhere."""
    held = {}
    for p in read_queue(queue_path):
        pid = p["part"]
        if pid in failed or store.exists(f"done/{pid}.json"):
            continue
        cur, _ = store.get_json_etag(f"claims/{pid}.json")
        if cur and cur.get("status") == "claimed" and cur.get("worker") != claims.worker:
            held[pid] = (cur.get("worker"), float(cur.get("expires", 0)))
    counts["claimed_elsewhere"], counts.held = len(held), held
    for pid, (worker, exp) in held.items():
        left = exp - claims.wall()
        log(f"not done, held by another worker: {pid} (worker {str(worker)[:8]}..., claim expires "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(exp))}, " +
            (f"in {left:.0f} s)" if left > 0 else "already expired: a worker that runs on takes it)"))


def _work_worker_id(work):
    """This work folder's worker id: made once, kept in <work>/.worker-id, so a restart on the same folder takes back
    its own claims at once. One work folder per worker."""
    p = Path(work) / ".worker-id"
    try:
        wid = p.read_text(encoding="utf-8").strip()
        if wid:
            return wid
    except FileNotFoundError:
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    wid = uuid.uuid4().hex
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:  # made by another process meanwhile (or a crash left it empty)
        return p.read_text(encoding="utf-8").strip() or _rewrite_worker_id(p, wid)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(wid)
    return wid


def _rewrite_worker_id(p, wid):
    p.write_text(wid, encoding="utf-8")
    return wid


def _renew(claims, pid, phase):
    if not claims.renew(pid):
        raise ClaimLost(f"the claim on {pid} was taken by another worker (seen at {phase}); no done marker is "
                        "written for it")


def _release(claims, pid, log):
    try:
        claims.release(pid)
    except Exception as e:  # a failed release only delays another worker until the claim expires
        log(f"could not release the claim on {pid}: {e}")


def _state(store, pid):
    key = f"state/{pid}.json"
    return store.get_json(key) if store.exists(key) else {"part": pid, "attempt": 0}


def _download_state(part, work, store, fetcher, claims=None, dl=None):
    pid = part["part"]
    if claims is not None:
        if store.exists(f"done/{pid}.json"):
            raise PartDone(f"{pid} is done")
        if not claims.acquire(pid):
            raise ClaimedElsewhere(f"claims/{pid}.json is held by another worker")
        if store.exists(f"done/{pid}.json"):  # finished by another worker between the check and the claim
            raise PartDone(f"{pid} is done")
    state = _state(store, pid)
    state = dict(state, attempt=int(state.get("attempt", 0)) + 1, status="downloading", started=now(), error=None)
    store.put_json(f"state/{pid}.json", state)
    pwork = work / pid
    if pwork.exists():  # a leftover of an interrupted attempt: keep raw/ (a partial download resumes), drop the rest
        for child in pwork.iterdir():
            if child.name != "raw":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    keep = {f["name"] for f in part["files"]}
    if (pwork / "raw").is_dir():  # a file of an earlier queue entry for this part id must not reach the stages
        for child in (pwork / "raw").iterdir():
            if child.name not in keep:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    raw = download(part, pwork / "raw", fetcher, **(dl or {}))
    if claims is not None:
        _renew(claims, pid, "downloaded")
    store.put_json(f"state/{pid}.json", dict(state, status="downloaded", downloaded=now()))
    return raw


def dry_run(queue_path, stages, store_spec, log=print, *, worker_class, upload, skip=None):
    """The plan, without reading or writing the store; refused (QueueRefused, UploadListError) as run() would be."""
    queue = read_queue(queue_path)
    upload, skip = check_upload_allow(upload), check_upload_allow(skip, "skip", required=False)
    check_worker_class(queue, worker_class, store_spec, known_workers())
    log(f"dry run: {len(queue)} parts, {len(stages)} stages, store {store_spec} ({worker_class}), "
        f"upload only {', '.join(upload)}; leave out {', '.join(skip) or 'nothing'}; any other output fails its part")
    for p in queue:
        log(f"part {p['part']}: download {len(p['files'])} file(s), {sum(int(f['bytes']) for f in p['files'])} bytes, "
            f"each checked against its sha256 (resumed with a Range request after an error); "
            f"claim claims/{p['part']}.json first (conditional put, If-None-Match); "
            f"stages {', '.join(s['name'] for s in stages)}; "
            f"upload the files that match the upload list to out/{p['part']}/<path> (none with a downloaded file's "
            f"sha256), verify, delete local, then done/{p['part']}.json")
    return len(queue)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("make-queue")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--sha256sums", help="a folder with a SHA256SUMS file (sample-1pct)")
    g.add_argument("--source-list", help="T02 R2's source_list_v1_files.csv")
    q.add_argument("--pack", action="append", help="only these packs (with --source-list)")
    q.add_argument("--sources", help="the source list whose `worker` column gives each pack's worker class (with "
                   "--source-list; default: source_list_v1.csv next to it)")
    q.add_argument("--worker-class", choices=sorted(WORKER_CLASSES), help="the parts' worker class (with --sha256sums, "
                   "which has no source list)")
    q.add_argument("--lanes", help="a source list with `lane` and `lane_cap_b` columns (#1406's first-1T caps file): "
                   "every part gets its pack's lane and cap, and a pack with no lane there is refused. Without it the "
                   "entries have no lane (the sharded global dedup refuses such a queue)")
    q.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--queue", required=True)
    r.add_argument("--stages", required=True)
    r.add_argument("--store", required=True, help="a local folder or s3://bucket/prefix, with /corpus/shared/ (for "
                   "--worker-class shared) or /corpus/private/ (tsai-only) in it")
    r.add_argument("--worker-class", required=True, choices=sorted(WORKER_CLASSES), help="the class of this worker "
                   "and store: every queue part must have it, or the run is refused")
    r.add_argument("--work", required=True, help="local scratch folder for downloads and stage outputs")
    r.add_argument("--idle-shutdown", type=float, default=DEFAULT_IDLE_SHUTDOWN)
    r.add_argument("--poll", type=float, default=30)
    r.add_argument("--on-idle", help="command to run when the run stops idle, e.g. a shutdown command")
    r.add_argument("--worker-id", help="this worker's id in the part claims (default: a random id made once and kept in "
                   "<work>/.worker-id, so use one --work folder per worker); give each worker slot a stable id so that "
                   "a worker restarted, even on a new machine or folder, takes back its own claims")
    r.add_argument("--claim-ttl", type=float, default=DEFAULT_CLAIM_TTL, help="seconds a claim lasts without renewal (default 240); "
                   "a background heartbeat renews it every ttl/4 s (60 s) while the worker runs; --idle-shutdown should "
                   "be longer than this, so a dead worker's parts are taken over before the others stop")
    r.add_argument("--download-attempts", type=int, default=8, help="consecutive download tries that add no bytes "
                   "before the download fails (default 8; a try that adds bytes resets the count)")
    r.add_argument("--part-retries", type=int, default=2, help="how many more times a failed part is tried, after the "
                   "other parts, before it counts as failed (default 2)")
    r.add_argument("--script-commit", help="the commit of the code that runs (40 hex), pinned in each done marker "
                   "(default: this git checkout's HEAD; refused when a tracked file has changes that are not committed)")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "make-queue":
        if a.sha256sums and not a.worker_class:
            ap.error("--sha256sums needs --worker-class")
        if a.source_list and a.worker_class:
            ap.error("--worker-class is for --sha256sums; with --source-list each pack's class comes from the source list")
        try:
            other = []
            parts = (queue_from_sha256sums(a.sha256sums, a.worker_class, other) if a.sha256sums else
                     queue_from_source_list(a.source_list, a.pack, a.sources))
            if a.lanes:
                add_lanes(parts, source_lanes(a.lanes))
        except QueueRefused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, sort_keys=True) + "\n" for p in parts)
        by = defaultdict(int)
        for p in parts:
            by[p["worker"]] += 1
        print(f"wrote {a.out}: {len(parts)} parts, {sum(len(p['files']) for p in parts)} files; worker class: "
              + (", ".join(f"{k} {v}" for k, v in sorted(by.items())) or "none")
              + (f"; left out {len(other)} shards of the other class (queue them with the other --worker-class)"
                 if other else "")
              + (f"; lanes: {', '.join(sorted({p['lane'] for p in parts}))}" if a.lanes else ""))
        return 0
    if a.claim_ttl <= 0:
        ap.error("--claim-ttl must be more than 0 seconds")
    spec_file = json.loads(Path(a.stages).read_text(encoding="utf-8"))
    stages = spec_file["stages"]
    try:
        upload = check_upload_allow(spec_file.get("upload"))
        skip = check_upload_allow(spec_file.get("skip"), "skip", required=False)
        check_worker_class(read_queue(a.queue), a.worker_class, a.store, known_workers())  # before the store is opened
        commit = a.script_commit or script_commit_of()  # the done markers pin it (T02 R1 condition 2)
        if not HEX40.fullmatch(commit):
            raise ScriptCommitError(f"--script-commit {commit!r} is not a 40-character lowercase hex commit")
        expected = expected_pins(PINS_FILE)  # Lab 6: a part that records another cleaner or tokenizer gets no done marker
    except (QueueRefused, UploadListError, ScriptCommitError, PinsMissing) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        dry_run(a.queue, stages, a.store, worker_class=a.worker_class, upload=upload, skip=skip)
        print(f"done markers pin script_commit {commit}, and the tokenizer, cleaner, cleaner config, cleaning record and "
              f"F2 set from each part's manifests, with its row, document and token counts; {', '.join(sorted(expected))} "
              f"must be the values in {PINS_FILE.name}")
        return 0
    if a.idle_shutdown <= a.claim_ttl:
        print(f"warning: --idle-shutdown {a.idle_shutdown:g} s is not longer than --claim-ttl {a.claim_ttl:g} s: if another "
              "worker dies, the parts it held stay claimed for up to the ttl, and this worker may stop before they "
              "can be taken over. (A longer idle shutdown is needed but not enough: if the last holder dies late in this "
              "worker's idle window, its parts are listed in the summary as claimed by another worker, and a worker "
              "must be run again.)", file=sys.stderr)
    t0 = time.time()
    try:
        c = run(a.queue, open_store(a.store), stages, a.work, worker_class=a.worker_class, upload=upload, skip=skip,
                record=lambda out: done_record(out, commit, expected), idle_shutdown=a.idle_shutdown, poll=a.poll, on_idle=a.on_idle, worker_id=a.worker_id,
                claim_ttl=a.claim_ttl, part_retries=a.part_retries, download_attempts=a.download_attempts,
                expected=expected)
    except (QueueRefused, StorePinsRefused) as e:  # a queue line of another class, or a done marker of other pins
        print(f"refused: {e}", file=sys.stderr)
        return 2
    held = ""
    if c.held:
        first = min(exp for _, exp in c.held.values())
        held = f" (the first claim expires {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(first))})"
    print(f"done {c['done']}, failed {c['failed']}, skipped (already done) {c['skipped']}, claimed by another worker "
          f"{c['claimed_elsewhere']}{held}; {time.time() - t0:.1f} s")
    return 1 if c["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
