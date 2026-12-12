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
            done/<part>.json is written last, after every output is uploaded and verified, with put-if-absent: one
            attempt wins, a stale worker's attempt stays unreferenced. A part with a done marker is skipped, so a
            restart, or a second run over the same queue, redoes nothing that finished: idempotent. A part without one is
            done again from the download on.
  identity  (LD-002) the done marker carries the part's fingerprint: the queue entry (source URL with its revision, sha256,
            row groups), the stages (commands, and the content of the scripts, configs and dictionary folders they name;
            speed-only flags such as --threads do not count), the upload lists and the pins. A marker is reused only
            with the same fingerprint and with every listed object present at its size and sha256; otherwise the run stops
            (StoreIdentityRefused, exit 2: use a new store). Markers written before this have no fingerprint and are
            refused unless --accept-unfingerprinted-done.
  lock      (LD-001) one live process per --work folder (<work>/.worker.lock; WorkerBusy, exit 2), and a claim whose
            worker id is a live process's on this host is not taken over before it expires.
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
            {claim} (a part-claim-v1 JSON file written for the part when a stage uses it: see make_claim),
            {python} and {here} (this folder) filled in. Team 1's stages are commands like any other
            (stages_team1_template.json).
  upload    the files of the last stage's output whose names match the stages file's `upload` list (T02 R9) go to
            out/<part>/<attempt>/<relative path> in the store (the attempt is unique to this process and try: nothing an
            earlier completion refers to is ever overwritten), then are read back: the upload counts only when the stored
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
import contextlib
import csv
import fnmatch
import hashlib
import http.client
import io
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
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

    def names(self, prefix):
        """The file names directly under `prefix` (a folder key such as 'done/'); [] if there is none."""
        d = self._p(prefix)
        return sorted(p.name for p in d.iterdir() if p.is_file()) if d.is_dir() else []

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

    def identity(self, key):
        """A cheap strong identity of the stored file (no read of its bytes): it changes when the file is replaced or touched
        (V2-LD-010 receipts). FileNotFoundError when the key is gone."""
        st = self._p(key).stat()
        return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]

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

    def names(self, prefix):
        """The object names directly under `prefix` (a folder key such as 'done/')."""
        out, token = [], None
        while True:
            kw = dict(Bucket=self.bucket, Prefix=self._k(prefix), Delimiter="/", **({"ContinuationToken": token} if token else {}))
            r = self.s3.list_objects_v2(**kw)
            out += [o["Key"].rsplit("/", 1)[-1] for o in r.get("Contents", [])]
            token = r.get("NextContinuationToken")
            if not token:
                return sorted(out)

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

    def identity(self, key):
        """None: S3 has no free identity (a HEAD is the request stat() makes). Objects are written once under their own attempt prefix and
        never replaced, so a receipt is trusted for its ttl (V2-LD-010)."""
        return None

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


HELDOUT_NAMES = ("test", "validation", "valid", "heldout")


def split_of_path(path):
    """The pipeline split (train or heldout) a source file belongs to, from the folder names of its path (.../train/..., .../test/...); None when the path does not say."""
    for comp in reversed(Path(path).parts[:-1]):
        if comp == "train":
            return "train"
        if comp in HELDOUT_NAMES:
            return "heldout"
    return None


SUBPART_RULE = "row groups of one parquet file, in order, at most max_bytes of compressed data per sub-part (a single row group above max_bytes stays one sub-part)"


def split_row_groups(groups, max_bytes):
    """groups: [(compressed_bytes, rows)] of one parquet file, in file order. Returns [(first, last, compressed_bytes, rows)]: consecutive row
    groups, greedily, each sub-part at most max_bytes (a sub-part is never empty: one row group above max_bytes is a sub-part of its own)."""
    out, first, size, rows = [], 0, 0, 0
    for i, (b, r) in enumerate(groups):
        if i > first and size + b > max_bytes:
            out.append((first, i - 1, size, rows))
            first, size, rows = i, 0, 0
        size += b
        rows += r
    if groups:
        out.append((first, len(groups) - 1, size, rows))
    return out


# ---- Hugging Face token for gated datasets (V3-PK-008 pilot) ---------------------------------------------------------
_HF_HOSTS = ("huggingface.co", "hf.co")


def hf_auth_headers(url, env=None):
    """{"Authorization": "Bearer <token>"} for a huggingface.co / hf.co url when HF_TOKEN is set, else {}. The token goes to those hosts only
    (never to a mirror, a local path or a CDN) and is never logged."""
    token = (os.environ if env is None else env).get("HF_TOKEN", "").strip()
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if token and (host in _HF_HOSTS or host.endswith(".huggingface.co")) and url.startswith("https://"):
        return {"Authorization": f"Bearer {token}"}
    return {}


class _DropAuthOnOtherHost(urllib.request.HTTPRedirectHandler):
    """A redirect to another host (the signed CDN url of a Hub file) must not carry the Hub token."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        a, b = urllib.parse.urlparse(req.full_url), urllib.parse.urlparse(newurl)
        if new is not None and (b.scheme, b.hostname, b.port) != (a.scheme, a.hostname, a.port):   # https, same host, same port only
            new.remove_header("Authorization")
        return new


_HF_OPENER = urllib.request.build_opener(_DropAuthOnOtherHost)


def hf_urlopen(req, timeout=120):
    """urllib.request.urlopen with the redirect rule above (the default opener of the downloads)."""
    return _HF_OPENER.open(req, timeout=timeout)


class RangeFile(io.RawIOBase):
    """A read-only seekable view of an http(s) file that reads only the byte ranges asked for (HTTP Range), with a small block cache:
    pyarrow reads a parquet footer and then only the row groups it needs. A local path uses open_source() instead."""
    BLOCK = 1 << 20

    def __init__(self, url, size, opener=hf_urlopen, timeout=120):
        self.url, self.size, self.pos, self.opener, self.timeout, self.cache = url, int(size), 0, opener, timeout, {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def _range(self, a, b):
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": USER_AGENT, **hf_auth_headers(self.url)})
                with self.opener(req, timeout=self.timeout) as r:
                    data = r.read()
                if len(data) == b - a + 1:
                    return data
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pass
            time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"{self.url}: could not read bytes {a}-{b}")

    def readinto(self, buf):
        n = min(len(buf), max(self.size - self.pos, 0))
        if n == 0:
            return 0
        out, p = bytearray(), self.pos
        while len(out) < n:
            blk = p // self.BLOCK
            if blk not in self.cache:
                a = blk * self.BLOCK
                self.cache = dict(list(self.cache.items())[-8:])   # a few blocks only: memory stays small
                self.cache[blk] = self._range(a, min(a + self.BLOCK, self.size) - 1)
            data = self.cache[blk]
            off = p - blk * self.BLOCK
            take = data[off:off + (n - len(out))]
            out += take
            p += len(take)
        buf[:n] = out
        self.pos += n
        return n


def open_source(url, size):
    """A seekable binary file for a source file: a local path (tests, local stores) or an http(s) url read with Range requests."""
    return RangeFile(url, size) if url.startswith(("http://", "https://")) else open(url, "rb")


def parquet_row_groups(url, size):
    """[(compressed_bytes, rows)] of the row groups of a parquet file, read from its footer (an http(s) file: a few Range requests, not the whole file)."""
    import pyarrow.parquet as pq
    with open_source(url, size) as f:
        md = pq.ParquetFile(f).metadata
        return [(sum(md.row_group(i).column(j).total_compressed_size for j in range(md.num_columns)), md.row_group(i).num_rows) for i in range(md.num_row_groups)]


def subpart_name(name, first, last):
    """'<flat>.parquet' -> '<flat>__rg<first>-<last>.parquet' (four digits: file order is name order; no dot before rg: the signature files are named by the file name up to its first dot)."""
    assert name.endswith(".parquet"), name
    return f"{name[:-len('.parquet')]}__rg{first:04d}-{last:04d}.parquet"   # no dot: part_signature.py names the signature files by the file name up to its first dot


def extract_subpart(f, dest):
    """Write the row groups f['row_groups'] = [first, last] of the source file f['url'] as a standalone parquet file at dest (a temp file, then a rename:
    a file at dest is always complete). Only those row groups are read from the source."""
    import pyarrow.parquet as pq
    first, last = f["row_groups"]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    # V5-PA-001: the selected row groups are streamed into the output file ONE AT A TIME, so the decoded memory is one row group, not the whole selection
    rows = 0
    with open_source(f["url"], f["bytes"]) as src:
        pf = pq.ParquetFile(src)
        if pf.metadata.num_row_groups <= last:
            raise ValueError(f"{f['url']}: has {pf.metadata.num_row_groups} row groups, the queue asks for {first}-{last}")
        writer = pq.ParquetWriter(tmp, pf.schema_arrow, compression="zstd")
        try:
            for i in range(first, last + 1):
                group = pf.read_row_group(i)
                rows += group.num_rows
                writer.write_table(group)
                del group
        finally:
            writer.close()
    if f.get("rows") is not None and rows != f["rows"]:
        Path(tmp).unlink(missing_ok=True)
        raise ValueError(f"{f['url']}: row groups {first}-{last} hold {rows} rows, the queue says {f['rows']}")
    os.replace(tmp, dest)


PIECE_EXTS = (".txt", ".jsonl")   # plain text files that are cut at line ends; .zst and .gz are not range-splittable (stream pieces, a later step)
PIECE_RULE = "byte pieces of one text file: piece i owns the lines whose first byte lies in [i*max_bytes, (i+1)*max_bytes); it starts at the first line start at or after i*max_bytes"


def piece_count(size, max_bytes):
    return max(1, -(-int(size) // int(max_bytes)))


def piece_name(name, i):
    """'hi-3.txt' -> 'hi-3__pc000012.txt' (six digits; no dot before pc: the signature files are named by the file name up to its first dot)."""
    stem, ext = os.path.splitext(name)
    return f"{stem}__pc{i:06d}{ext}"


def _line_start(f, p, size):
    """The first line start at or after byte p of the file f (a seekable binary file of `size` bytes): p itself when the byte before it is a newline, else the byte after the next newline; size when there is none."""
    if p <= 0:
        return 0
    if p >= size:
        return size
    f.seek(p - 1)
    pos = p - 1
    while pos < size:
        data = f.read(1 << 20)
        if not data:
            break
        j = data.find(b"\n")
        if j >= 0:
            return min(pos + j + 1, size)
        pos += len(data)
    return size


def piece_bounds(f, size, index, max_bytes):
    """[a, b) of piece `index`: a = first line start >= index*max_bytes, b = the first line start >= (index+1)*max_bytes (the file end for the last piece). Pieces tile the file exactly; a line is never cut. A line longer than max_bytes makes the pieces it spans empty."""
    n = piece_count(size, max_bytes)
    a = _line_start(f, index * max_bytes, size)
    b = size if index >= n - 1 else _line_start(f, (index + 1) * max_bytes, size)
    return a, max(a, b)


def extract_piece(f, dest):
    """Write the byte piece f['byte_range'] = [lo, hi) nominal of the source file f['url'] as a standalone file at dest (a temp file, then a rename), and piece.json next to it
    (source path, piece index, the real byte range, source sha256). Only that range is read from the source (HTTP Range for an http(s) url)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, mx, idx = int(f["bytes"]), int(f["piece_max_bytes"]), int(f["piece_index"])
    tmp = dest.with_name(dest.name + ".tmp")
    with open_source(f["url"], size) as src:
        a, b = piece_bounds(src, size, idx, mx)
        src.seek(a)
        left = b - a
        with open(tmp, "wb") as out:
            while left > 0:
                data = src.read(min(left, 8 << 20))
                if not data:
                    raise ValueError(f"{f['url']}: ended at byte {b - left} before byte {b}")
                out.write(data)
                left -= len(data)
    os.replace(tmp, dest)
    (dest.parent / "piece.json").write_text(json.dumps({"source_path": f.get("source_path", ""), "piece_index": idx, "piece_max_bytes": mx, "source_bytes": size,
                                                         "source_sha256": f.get("sha256", ""), "start": a, "end": b}, sort_keys=True) + "\n", encoding="utf-8")


def queue_report(csv_path, packs=None, max_bytes=0):
    """What the source list holds that a splitter cannot cut, from the list alone (no network): per pack, the files that are not parquet, with
    their extension, count and the largest file (a part that cannot be split is lost whole when a worker is interrupted), and the parquet
    files above max_bytes (those are split at queue time when --split-bytes is given)."""
    seen = {}
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if packs and r["pack_id"] not in packs:
                continue
            path, n = r["path"], int(r["bytes"])
            kind = "parquet" if path.endswith(".parquet") else ("".join(Path(path).suffixes[-2:]) or "(none)")
            e = seen.setdefault((r["pack_id"], kind), {"pack": r["pack_id"], "kind": kind, "files": 0, "max_bytes": 0, "max_path": "", "above_max": 0})
            e["files"] += 1
            e["above_max"] += bool(max_bytes and n > max_bytes)
            if n > e["max_bytes"]:
                e["max_bytes"], e["max_path"] = n, path
    return sorted(seen.values(), key=lambda e: (e["kind"] == "parquet", -e["max_bytes"]))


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


def _hub_url(r):
    return r.get("url") or f"https://huggingface.co/datasets/{r['hub_id']}/resolve/{r['revision']}/{r['path']}"


_SHARED_PLANS = {}   # V5-PF-001: one footer-plan cache per footer reader for the whole process, shared by canonical and selected planning


def _plan_cache(footers):
    key = (id(getattr(footers, "__self__", None)), id(getattr(footers, "__func__", footers)))   # a bound method is a new object on every access
    plans = _SHARED_PLANS.setdefault(key, {"__reader__": footers})   # the reader is held here so its id cannot be reused by another object
    return plans


_DISK = {}   # path -> [data, dirty]: the disk cache is read once per process and written once per planning call


def _disk_plans():
    """V5-PF-001: the footer plans of earlier processes. FOOTER_PLAN_CACHE names a JSON file; a plan is keyed by the source url, bytes, sha256 and the
    split policy, so a changed source or policy is a different key and is read again. An unreadable or foreign file is ignored (the footers are read)."""
    path = os.environ.get("FOOTER_PLAN_CACHE")
    if not path:
        return None, {}
    if path not in _DISK:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            _DISK[path] = [data if isinstance(data, dict) else {}, False]
        except (OSError, ValueError):
            _DISK[path] = [{}, False]
    return path, _DISK[path][0]


def _flush_disk_plans():
    """Write the disk cache once, if a plan was added (merged with what another build wrote meanwhile, an atomic rename)."""
    for path, (data, dirty) in list(_DISK.items()):
        if not dirty:
            continue
        try:
            current = json.loads(Path(path).read_text(encoding="utf-8"))
            current = current if isinstance(current, dict) else {}
        except (OSError, ValueError):
            current = {}
        current.update(data)
        tmp = Path(path).with_name(Path(path).name + f".tmp{os.getpid()}")
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(current, sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)
            _DISK[path] = [current, False]
        except OSError:
            tmp.unlink(missing_ok=True)


PLAN_POLICY = "plan-v3"   # bump when split_row_groups or the envelope changes: older cached plans are then a different key and are read again


def _plan_envelope(plan):
    """The disk form of a plan: the ranges plus what a truncated or shifted plan cannot match (row group count, total rows, total compressed bytes) and a digest of
    all of it (V8-PF-001)."""
    body = {"v": PLAN_POLICY, "ranges": [list(map(int, x)) for x in plan], "groups": int(plan[-1][1]) + 1, "rows": sum(int(x[3]) for x in plan),
            "bytes": sum(int(x[2]) for x in plan)}
    body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_plan(entry):
    """The plan [(first, last, compressed_bytes, rows)] of a cached envelope, or None when it cannot be proven whole (the footer is then read again): exact integer
    fields, a first range that starts at row group 0, contiguous ranges with no gap or overlap, the last range ending at the recorded group count, rows and bytes
    adding up to the recorded totals, and a matching digest. A legacy list entry has no envelope and is read again once."""
    try:
        if not isinstance(entry, dict) or entry.get("v") != PLAN_POLICY:
            return None
        body = {k: entry[k] for k in ("v", "ranges", "groups", "rows", "bytes")}
        if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != entry.get("digest"):
            return None
        ranges = entry["ranges"]
        if not ranges or not all(isinstance(x, list) and len(x) == 4 and all(_is_int(v) for v in x) for x in ranges):
            return None
        out = [tuple(x) for x in ranges]
        if out[0][0] != 0 or any(x[1] < x[0] or x[2] < 0 or x[3] < 0 for x in out):
            return None
        if any(out[i][0] != out[i - 1][1] + 1 for i in range(1, len(out))):
            return None
        if not (_is_int(entry["groups"]) and out[-1][1] + 1 == entry["groups"] and sum(x[3] for x in out) == entry["rows"] and sum(x[2] for x in out) == entry["bytes"]):
            return None
        return out
    except (KeyError, TypeError, ValueError):
        return None


def _split_plan(r, split_bytes, footers, plans):
    """The sub-part plan [(first, last, compressed_bytes, rows)] of the source row r when it is a parquet file above split_bytes and has more
    than one run of row groups, else None. The footers are read once per file: `plans` caches them by url and split policy for the process, and
    FOOTER_PLAN_CACHE keeps them across processes (keyed by url, bytes, sha256 and split_bytes; V5-PF-001)."""
    if not (split_bytes and r["path"].endswith(".parquet") and int(r["bytes"]) > split_bytes):
        return None
    url = _hub_url(r)
    sha = r.get("sha256") or ""
    key = (url, int(r["bytes"]), sha, int(split_bytes), PLAN_POLICY)   # V7-PF-001: the same identity in memory and on disk, the source hash included
    if key not in plans:
        dkey = f"{PLAN_POLICY}|{url}|{int(r['bytes'])}|{sha}|{int(split_bytes)}"
        path, disk = _disk_plans()
        cached = _valid_plan(disk.get(dkey)) if sha else None
        if cached is not None:
            plans[key] = cached
        else:
            plans[key] = split_row_groups(footers(url, int(r["bytes"])), split_bytes)
            if path and sha:
                disk[dkey] = _plan_envelope(plans[key])
                _DISK[path][1] = True
    return plans[key] if len(plans[key]) > 1 else None


def canonical_lists(catalog):
    """The canonical source catalog as a list of file lists: a folder (every source_list_v1_files*.csv in it, in name order) or one csv file."""
    catalog = Path(catalog)
    return sorted(catalog.glob("source_list_v1_files*.csv")) if catalog.is_dir() else [catalog]


def _pack_places(csv_path, packs=None, split_bytes=0, footers=None, plans=None, piece_bytes=0, lists=None):
    """(position in the pack, parts in the pack) of every part of every sibling source_list_v1_files*.csv, in file-name order
    and then row order: a pack that spans several lists (en-dclm over five) is numbered once, not from 0 in each list. With
    split_bytes a big parquet file counts as its sub-parts (each its own place, so its own block of shard numbers): the footers of every
    such file of the pack, in every sibling list, are read for that (once; `plans` caches them)."""
    footers = footers or parquet_row_groups
    plans = _plan_cache(footers) if plans is None else plans
    order, sizes = {}, {}
    for f in (sorted(lists) if lists is not None else sorted({*Path(csv_path).parent.glob("source_list_v1_files*.csv"), Path(csv_path)})):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                pack, name = r["pack_id"], f"{r['pack_id']}--{r['path'].replace('/', '__')}"
                if packs and pack not in packs:
                    continue
                plan = _split_plan(r, split_bytes, footers, plans)
                npc = piece_count(r["bytes"], piece_bytes) if (piece_bytes and r["path"].endswith(PIECE_EXTS) and int(r["bytes"]) > piece_bytes) else 0
                for part in ([f"{name}--rg{a:04d}-{b:04d}" for a, b, _, _ in plan] if plan else [f"{name}--pc{k:06d}" for k in range(npc)] if npc > 1 else [name]):
                    if part not in order:
                        order[part] = sizes.get(pack, 0)
                        sizes[pack] = sizes.get(pack, 0) + 1
    _flush_disk_plans()   # V5-PF-001: new footer plans are written once per planning call
    return {name: (pos, sizes[name.split("--", 1)[0]]) for name, pos in order.items()}


def queue_from_source_list(csv_path, packs=None, sources=None, split_bytes=0, footers=None, piece_bytes=0, places=None):
    """One part per file of a T02 R2 file list (source_list_v1_files*.csv), downloaded from the row's `url` (a Hub file
    at its pinned revision, or a file of a source that is not on the Hub, such as HPLT). A list without `url` (#1295)
    gives the Hub URL from hub_id, revision and path. Each part's worker class is its pack's `worker` in `sources`
    (default: source_list_v1.csv next to the file list); a pack that is not there is refused.

    piece_bytes (default 0 = never): a .txt or .jsonl file above piece_bytes is cut into byte pieces at line ends (PIECE_RULE), ids `<file id>--pc<NNNNNN>`,
    each piece its own part with its own block of shard numbers; no network is read for this (the piece count comes from the size in the list).

    split_bytes (default 0 = never split): a PARQUET file above split_bytes is cut into sub-parts of consecutive row groups, each at most
    split_bytes of compressed data (SUBPART_RULE), so that an interrupted worker loses at most one sub-part. The footer of such a file is read
    with footers(url, bytes) (default parquet_row_groups: a few HTTP Range requests; tests pass a local reader). A file at or below split_bytes, a
    file that is not parquet and a file with one row group stay one part with the ids they always had. A sub-part's id is the file's id plus
    `--rg<first>-<last>`; its claim_file is the flat source name with `__rg<first>-<last>` before `.parquet`; it gets its own block of shard numbers.

    places (V3-PK-003): {part: (position, parts in pack)} from the CANONICAL catalog (canonical_places), so a queue cut from the catalog (a
    registry cut, a bounded subset, another output folder or file name) keeps the shard range of every part. A part that the catalog does not
    number is refused. Default (None): number from the sibling lists of csv_path (samples and tests only)."""
    workers = source_workers(sources or Path(csv_path).with_name("source_list_v1.csv"))
    footers = footers or parquet_row_groups
    plans = _plan_cache(footers)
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
            f = {"name": Path(r["path"]).name, "url": url, "bytes": int(r["bytes"]), "sha256": r["sha256"]}
            plan = _split_plan(r, split_bytes, footers, plans)
            npc = piece_count(f["bytes"], piece_bytes) if (piece_bytes and r["path"].endswith(PIECE_EXTS) and f["bytes"] > piece_bytes) else 0
            if npc > 1:
                base, split = f"{r['pack_id']}--{name}", r.get("split") or split_of_path(r["path"])
                for k in range(npc):
                    sub = dict(f, name=piece_name(f["name"], k), piece_index=k, piece_max_bytes=piece_bytes, source_path=r["path"])
                    entry = {"part": f"{base}--pc{k:06d}", "worker": workers[r["pack_id"]], "files": [sub], "pack": r["pack_id"], "claim_file": piece_name(name, k),
                             "piece": {"index": k, "of": npc, "max_bytes": piece_bytes, "rule": PIECE_RULE}}
                    if split:
                        entry["split"] = split
                    out.append(entry)
                continue
            if True:
                if plan:
                    base = f"{r['pack_id']}--{name}"
                    split = r.get("split") or split_of_path(r["path"])
                    for first, last, csize, rws in plan:
                        sub = dict(f, name=subpart_name(f["name"], first, last), row_groups=[first, last], rows=rws, compressed_bytes=csize)
                        entry = {"part": f"{base}--rg{first:04d}-{last:04d}", "worker": workers[r["pack_id"]], "files": [sub], "pack": r["pack_id"], "claim_file": subpart_name(name, first, last),
                                 "split_rule": {"max_bytes": split_bytes, "rule": SUBPART_RULE}}
                        if split:
                            entry["split"] = split
                        out.append(entry)
                    continue
            entry = {"part": f"{r['pack_id']}--{name}", "worker": workers[r["pack_id"]], "files": [f], "pack": r["pack_id"], "claim_file": name}
            split = r.get("split") or split_of_path(r["path"])
            if split:
                entry["split"] = split
            out.append(entry)
    if places is None:
        places = _pack_places(csv_path, packs, split_bytes, footers, plans, piece_bytes)
    missing = [p["part"] for p in out if p["part"] not in places]
    if missing:
        raise QueueRefused(f"{len(missing)} part(s) are not in the canonical allocation catalog, so they have no stable shard range (first: {missing[0]}); "
                           "the catalog is the committed source_list_v1_files*.csv (or --allocation-catalog), and the splitter policy must be the one it was numbered with")
    _flush_disk_plans()
    return assign_first_shards(out, places)


def canonical_places(catalog, packs, split_bytes=0, piece_bytes=0, footers=None):
    """{part: (position in its pack, parts in the pack)} over the whole canonical catalog (a folder or file), for `packs`. It does not depend on
    the queue's folder, file name, selection or order."""
    return _pack_places(None, packs, split_bytes, footers, None, piece_bytes, lists=canonical_lists(catalog))


ALLOCATION_RULE = "alloc-v1: position of the part in its pack over the canonical catalog files in name order; block = pack_block(parts in pack)"


def allocation_identity(places, packs, split_bytes, piece_bytes):
    """The allocation record that admission binds: the splitter policy and the sha256 of every canonical (part, position, parts in pack) of the queue's packs.
    A changed splitter policy or catalog gives another identity before anything is encoded."""
    import hashlib
    packs = set(packs)
    rows = sorted((n, pos, tot) for n, (pos, tot) in places.items() if _pack_of(n) in packs)
    policy = {"rule": ALLOCATION_RULE, "split_bytes": split_bytes, "piece_bytes": piece_bytes, "shard_block": SHARD_BLOCK,
              "subpart_rule": SUBPART_RULE, "piece_rule": PIECE_RULE}
    per_pack = {}
    for pk in sorted(packs):   # V4-PK-009: one identity per pack, independent of which other packs or files the queue holds
        prows = [r for r in rows if _pack_of(r[0]) == pk]
        per_pack[pk] = dict(policy, pack=pk, parts_in_catalog=len(prows),
                            catalog_sha256=hashlib.sha256(json.dumps(prows, separators=(",", ":")).encode()).hexdigest())
    return dict(policy, packs=sorted(packs), parts_in_catalog=len(rows), per_pack=per_pack,
                catalog_sha256=hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest())


class StoreAllocationRefused(ValueError):
    """The store already holds parts numbered under another allocation (splitter policy or catalog) for the same pack (V4-PK-009)."""


def bind_allocation_namespace(store, manifest, adopt=False):
    """V4-PK-009: bind each pack's immutable allocation identity to the OUTPUT STORE before any claim or stage. The first run writes
    allocation/<pack>.json (put-if-absent); a later run with another identity for that pack is refused, because the two numberings would
    put different parts on the same canonical shard ids. Same policy and catalog, any queue subset, share the record and resume as before."""
    alloc = (manifest or {}).get("allocation") or {}
    per_pack = alloc.get("per_pack") or {}
    # V5-PK-002: an admission record without the complete per-pack allocation identity (an older admission-v2 queue) is refused before any claim or stage
    need = sorted(set((manifest or {}).get("packs") or alloc.get("packs") or []) | set(per_pack))
    keys = ("rule", "split_bytes", "piece_bytes", "shard_block", "catalog_sha256", "parts_in_catalog")
    bad = [p for p in need if not isinstance(per_pack.get(p), dict) or any(k not in per_pack[p] for k in keys)]
    if bad or not need:
        raise StoreAllocationRefused(
            "the queue's admission record has no complete allocation identity for pack(s) " + (", ".join(bad) if bad else "(none listed)") +
            ": it was sealed before the per-pack allocation fence, so its shard numbering cannot be checked against the store. Rebuild the queue with "
            "second_pack_queue.sh (it derives the identity from the pinned catalog), or migrate it explicitly against its pinned inputs and the existing store")
    for pack in sorted(per_pack):
        key = f"allocation/{pack}.json"
        mine = per_pack[pack]
        names = getattr(store, "names", None)
        if names is not None and not store.exists(key) and not adopt:
            # a store from before this fence: its parts were numbered under an unknown policy, so the first run must not just write its own identity
            old = [n for n in names("done/") if n.startswith(f"{pack}--") and n.endswith(".json")]
            if old:
                raise StoreAllocationRefused(
                    f"the store holds {len(old)} finished part(s) of pack {pack} (first: {old[0][:-5]}) but no allocation record: it was made before the allocation "
                    "fence, so the policy that numbered those parts is not known. Use a new store, or, when the operator has checked that they were numbered "
                    "with this queue's splitter policy and catalog, run once with --adopt-allocation")
        if store.put_json_if_absent(key, mine):
            continue
        got = store.get_json(key)
        if got != mine:
            diff = sorted(k for k in set(got) | set(mine) if got.get(k) != mine.get(k))
            raise StoreAllocationRefused(f"the store already numbers pack {pack} under another allocation (differs in: {', '.join(diff)}): "
                                         "a changed splitter policy or catalog needs a NEW store (corpus generation), or the original policy")


def apply_registry(source_list, registry_csv, packs, sources, out, caps_csv=None, pilot_ledger=None):
    """PK-009/V2-PK-005/V2-PK-006: write the source list cut to the registry's pilot ceilings next to `out` (<out>.cut.csv),
    print one line per pack and return (the cut list, the sources list, the UNSEALED admission manifest, registry/admission.py); make-queue seals it
    over the compiled queue and writes <out>.admission.json (V3-PK-002). A pack that is not admitted (registry, caps file, file pins) is refused;
    a PILOT dataset is reserved in the durable `pilot_ledger`, shared by every queue build."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
    import admission
    import limits
    if not caps_csv:
        raise QueueRefused("admission needs the caps file (--lanes source_list_v1_caps_1t.csv): a pack with no queued=yes row and a nonzero cap is not admitted")
    with open(source_list, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        head, rows = rd.fieldnames, [r for r in rd if not packs or r["pack_id"] in packs]
    try:
        admission.build(registry_csv, caps_csv, rows, pilot_ledger_id="precheck")  # refuse before anything is reserved in the pilot ledger
        kept, report = limits.cut_rows(rows, registry_csv, pilot_ledger)
        import pilot_ledger as pl
        manifest = admission.build(registry_csv, caps_csv, kept, {p: v["ceiling"] for p, v in report.items()},
                                   pilot_ledger_id=pl.ledger_id(pilot_ledger) if pilot_ledger else None)
    except (limits.PackRefused, admission.AdmissionRefused) as e:
        raise QueueRefused(str(e))
    for p, v in report.items():
        print(f"registry: pack {p}: kept {v['files']} file(s), {v['bytes']:,} bytes, ceiling "
              + (f"{v['ceiling']:,} bytes" if v["ceiling"] is not None else "none (CORE)"))
    cut = Path(str(out) + ".cut.csv")
    cut.parent.mkdir(parents=True, exist_ok=True)
    with open(cut, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(kept)
    return cut, sources or Path(source_list).with_name("source_list_v1.csv"), manifest


def _pilot_info(admission, pilot_ledger, pid):
    pk = (admission or {}).get("packs", {}).get(_pack_of(pid))
    if not pk or (pk.get("decision") != "PILOT" and pk.get("ceiling_tokens") is None):   # V4-PK-001: a CORE pack with an explicit pilot cap is bounded too
        return None
    if not pilot_ledger:
        raise QueueRefused(f"part {pid} is a {pk.get('decision')} part with a pilot token ceiling: run it with --pilot-ledger (its ceilings are shared)")
    return pk


def _pilot_attempt(admission, pilot_ledger, part):
    pk = _pilot_info(admission, pilot_ledger, part["part"])
    if pk:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
        import pilot_ledger as pl
        for f in part["files"]:
            pl.attempt(pilot_ledger, pk["dataset_id"], f"{f.get('name')}:{f.get('sha256')}")


def _pilot_identity(part, pins):
    """What a charge is for: the source files and the pins (cleaner, dictionary, encoder, tokenizer) the tokens were made with."""
    return hashlib.sha256(json.dumps({"pins": pins.get("pins"), "files": sorted(str(f.get("sha256")) for f in part["files"])}, sort_keys=True).encode()).hexdigest()


def _charge_pilot(admission, pilot_ledger, part, pins):
    pid = part["part"]
    pk = _pilot_info(admission, pilot_ledger, pid)
    if pk:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
        import pilot_ledger as pl
        pl.charge_tokens(pilot_ledger, pk["dataset_id"], pid, pins["counts"].get("tokens", 0), pk.get("ceiling_tokens"), _pilot_identity(part, pins))


CHARGED_MARK = ".charged.json"


def _tree_digest(out):
    """sha256 over (relative path, file sha256) of every file under `out`, in path order: the content of a stage output folder."""
    h = hashlib.sha256()
    out = Path(out)
    for p in sorted(x for x in out.rglob("*") if x.is_file()):
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 22), b""):
                fh.update(c)
        h.update(f"{p.relative_to(out).as_posix()}\0{fh.hexdigest()}\n".encode())
    return h.hexdigest()


def _mark_charged(pwork, out, inputs, pins, fingerprint=None, components=None):
    """V5-PK-001, V6-PK-001: after the pilot charge, record which verified output folder carries it AND the complete computation identity it was made
    under: the part fingerprint (stages, configurations, code, native assets, allocation and split identity), its components and the digest of the output
    bytes. A later run reuses the output only when all of them are equal to the current ones."""
    tmp = pwork / (CHARGED_MARK + ".tmp")
    tmp.write_text(json.dumps({"out": str(out), "inputs": inputs, "pins": pins, "fingerprint": fingerprint, "components": components,
                               "out_digest": _tree_digest(out)}, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, pwork / CHARGED_MARK)


RETAIN_MAX_BYTES = int(os.environ.get("STREAM_RETAIN_MAX_BYTES", str(64 << 30)))   # V8-PK-005: a completed output kept for a publication retry may not exceed this


def _retain_ok(pwork, limit=None):
    """V8-PK-005: bounded disk retention. A completed, not yet published output stays for the restart only while its folder is within the bound."""
    total = sum(f.stat().st_size for f in Path(pwork).rglob("*") if f.is_file())
    return total <= (RETAIN_MAX_BYTES if limit is None else limit)


def _reuse_charged_output(pwork, record, inputs, fingerprint=None, components=None):
    """(out, pins) of a charged output that survived a publication-only failure, when its folder is still there, the part's inputs are the same, the
    COMPLETE processing identity (fingerprint and components) is the current one, the output bytes still have the recorded digest and the pins read
    from the files equal the recorded ones; else (None, None) and the stages run again from a clean folder. Old bytes are never stamped with a new identity."""
    mark = pwork / CHARGED_MARK
    if not mark.is_file():
        return None, None
    try:
        m = json.loads(mark.read_text(encoding="utf-8"))
        out = Path(m["out"])
        if (out.is_dir() and m["inputs"] == json.loads(json.dumps(inputs, default=str))
                and fingerprint is not None and m.get("fingerprint") == fingerprint
                and m.get("components") == json.loads(json.dumps(components, default=str))
                and m.get("out_digest") == _tree_digest(out)):
            pins = record(out)
            if json.loads(json.dumps(pins, sort_keys=True, default=str)) == m["pins"]:
                return out, pins
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for child in list(pwork.iterdir()):   # not reusable: the stages run again from a clean folder (raw and the stage logs stay)
        if child.name != "raw" and child.suffix != ".log":
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink()
    return None, None


def _pilot_exhausted(admission, pilot_ledger, pid):
    """True when this part belongs to a PILOT dataset whose token ceiling is already used: it is not downloaded or encoded (V3-PK-004)."""
    pk = _pilot_info(admission, pilot_ledger, pid)
    if not pk or pk.get("ceiling_tokens") is None:
        return False
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
    import pilot_ledger as pl
    if pl.owns_charge(pilot_ledger, pk["dataset_id"], pid):
        return False   # V5-PK-001: the part that already owns a charge may finish its publication; new work stays stopped
    return pl.exhausted(pilot_ledger, pk["dataset_id"], pk["ceiling_tokens"])


def check_admission(queue, manifest):
    """V2-PK-005: every queue entry carries the manifest's digest and names an admitted pack (QueueRefused otherwise)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
    import admission
    try:
        admission.check_queue(queue, manifest, _pack_of)
    except admission.AdmissionRefused as e:
        raise QueueRefused(str(e))


def write_queue_with_manifest(out, parts, manifest=None):
    """Write the queue and its admission sidecar (<out>.admission.json) together: the sidecar first, each by a temp file and a rename; a queue made without a
    manifest (--allow-unadmitted) removes any sidecar left by an older queue of the same name."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    side = Path(str(out) + ".admission.json")
    def put(path, text):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    if manifest is not None:
        put(side, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    else:
        side.unlink(missing_ok=True)
    put(out, "".join(json.dumps(p, sort_keys=True) + "\n" for p in parts))


def bind_pilot_ledger(manifest, pilot_ledger):
    """V3-PK-004: a manifest with a PILOT pack names the shared pilot ledger by id; the worker's --pilot-ledger must be that ledger (before any download)."""
    pilots = [p for p, v in manifest["packs"].items() if v.get("decision") == "PILOT" or v.get("ceiling_tokens") is not None]
    if not pilots:
        return
    if not manifest.get("pilot_ledger_id"):
        raise QueueRefused(f"PILOT pack(s) {', '.join(sorted(pilots))} but the manifest names no pilot ledger id: make the queue again")
    if not pilot_ledger:
        raise QueueRefused(f"PILOT pack(s) {', '.join(sorted(pilots))}: run with --pilot-ledger (the ledger the queue was made with)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
    import pilot_ledger as pl
    try:
        pl.bind(pilot_ledger, manifest["pilot_ledger_id"])
    except pl.PilotNamespaceMismatch as e:
        raise QueueRefused(f"--pilot-ledger {pilot_ledger}: {e}")


DEFAULT_ALLOCATION_CATALOG = HERE.parent / "supply"
DISK_BYTES_FACTOR = 9  # per part: raw + part + clean + text + tokens in the store, about 9 bytes per parquet byte (second pack estimate, 7 Dec)


def select_parts(parts, free_kb=None, headroom_gb=10.0, max_parts=0, min_bytes=0, pick_smallest=False, factor=DISK_BYTES_FACTOR):
    """The bounded queue: (kept parts, message). Parts below min_bytes are dropped; pick_smallest sorts by size first; parts are kept in order
    while factor * bytes fits free space minus the headroom (a text piece counts as at most its piece size) and max_parts is not reached."""
    size = lambda r: sum(f["bytes"] for f in r["files"])
    rows = [r for r in parts if size(r) >= min_bytes]
    if pick_smallest:
        rows.sort(key=size)
    budget = None if free_kb is None else free_kb * 1024 - headroom_gb * 1024 ** 3
    keep, used = [], 0
    for r in rows:
        need = factor * sum(min(f["bytes"], f.get("piece_max_bytes", f["bytes"])) for f in r["files"])
        if (budget is not None and used + need > budget) or (max_parts and len(keep) >= max_parts):
            break
        keep.append(r)
        used += need
    msg = (f"disk: free {'unbounded' if free_kb is None else f'{free_kb * 1024 / 1e9:.1f} GB'}, headroom {headroom_gb} GB, parts in queue {len(rows)}, "
           f"parts that fit {len(keep)}, estimated need {used / 1e9:.1f} GB")
    return keep, msg


def load_admission(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
    import admission
    try:
        return admission.load(path)
    except (admission.AdmissionRefused, OSError, ValueError) as e:
        raise QueueRefused(f"admission manifest {path}: {e}")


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
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **hf_auth_headers(url)})
        with hf_urlopen(req, timeout=120) as r, open(dest, "wb") as f:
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
    headers = {"User-Agent": USER_AGENT, **hf_auth_headers(url)}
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
                    sleep=time.sleep, opener=hf_urlopen, log=None):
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
        if f.get("piece_index") is not None:   # a byte piece of a text file: only its range is read; the file is complete or absent (extract_piece renames)
            if not dest.exists():
                extract_piece(f, dest)
            continue
        if f.get("row_groups"):   # a sub-part: only its row groups are read from the source, and the file is complete or absent (extract_subpart renames)
            if not dest.exists():
                extract_subpart(f, dest)
            continue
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


CLAIM_SCHEMA = "part-claim-v1"   # Team 1's clean_job.py --claim file


def make_claim(part, raw, work):
    """Write <work>/claim.json for the one source file of this part and return its path: {"schema": "part-claim-v1", "part": "<train|heldout>/<pack>/<file>.parquet", "sha256", "bytes", "rows"}.
    sha256 and bytes are the queue entry's (the download already checked the file against them); rows is the parquet footer's row count. The file name is the queue's claim_file (the source path with / as __),
    unique within a split and pack even when two folders of one pack hold a file of the same name. A part of more than one file (--part-bytes above 0) is refused: a claim names one file."""
    files = part["files"]
    if len(files) != 1:
        raise RuntimeError(f"{part['part']}: --claim names ONE source file, this part has {len(files)} (make the queue with --part-bytes 0)")
    f = files[0]; pack, split, name = part.get("pack"), part.get("split"), part.get("claim_file")
    if not (pack and split and name):
        raise RuntimeError(f"{part['part']}: the queue entry has no pack, split and claim_file (make the queue again with this stream_v1; a source path without a train or test folder has no split)")
    import pyarrow.parquet as pq   # only a stage that uses {claim} needs pyarrow here
    local = Path(raw) / f["name"]
    rows = pq.ParquetFile(str(local)).metadata.num_rows
    if f.get("row_groups") or f.get("piece_index") is not None:   # a sub-part or a byte piece: the claim is of the file as extracted (its own sha256 and bytes); the source file's identity stays in the queue
        sha, size = sha256_file(local), local.stat().st_size
    else:
        if not f.get("sha256"):
            raise RuntimeError(f"{part['part']}: a claim needs the source file's sha256, the queue has none")
        sha, size = f["sha256"], f["bytes"]
    claim = {"schema": CLAIM_SCHEMA, "part": f"{split}/{pack}/{name}", "sha256": sha, "bytes": size, "rows": rows}
    path = Path(work) / "claim.json"
    Path(work).mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("claim.json.tmp")
    tmp.write_text(json.dumps(claim, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def stage_env(part):
    """The environment of a stage: the source revision of the part's file (the Hub URL's /resolve/<revision>/), which the
    converters keep in their claim (PA-005), so the part manifest names the revision after the raw file is deleted."""
    env = dict(os.environ)
    m = re.search(r"/resolve/([^/]+)/", (part.get("files") or [{}])[0].get("url") or "")
    if m:
        env["AXIOM_SOURCE_REVISION"] = m.group(1)
    return env


class StageTimeout(RuntimeError):
    """A stage ran past its deadline, or made no progress for the stall limit. Its whole process group was ended."""


DEFAULT_STAGE_MIN_S = 7200          # a stage may always run this long (V2-LD-009)
DEFAULT_STAGE_MIN_BYTES_PER_S = 20_000   # the slowest rate a healthy stage keeps: the deadline grows with the part's input bytes
DEFAULT_STAGE_STALL_S = 1800        # no growth of the stage's log or output folder for this long: the stage is blocked
STAGE_GRACE_S = 10                  # SIGTERM first, SIGKILL after this many seconds
_LIVE_GROUPS = set()                # process groups of running stages: the worker's SIGTERM handler ends them
_LIVE_GROUPS_LOCK = threading.Lock()


# V5-LD-002: no Python callback runs between fork and exec (a `preexec_fn` in a multithreaded worker can block on a lock another thread holds, before the
# watchdog and the guardian exist). On Linux the stage is started through a tiny EXECUTED launcher: a fresh interpreter, so no inherited lock, that sets
# PR_SET_PDEATHSIG (SIGTERM) and then execs the real command. Popen itself returns as soon as the launcher is executed, so the guardian and the deadline
# start at once. If the worker died before the launcher ran, the launcher leaves without starting the stage. It reaches the stage process alone; the
# guardian (below) is what ends the stage's descendants (V3-LD-003).
_LAUNCHER_SRC = (
    "import os, sys\n"
    "try:\n"
    "    import ctypes\n"
    "    ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, 15)\n"
    "except Exception:\n"
    "    pass\n"
    "if os.getppid() != int(sys.argv[1]):\n"
    "    sys.exit(97)\n"
    "os.execvp(sys.argv[2], sys.argv[2:])\n")


def _launch_cmd(cmd):
    """The command to Popen: on Linux the launcher in front of `cmd`; elsewhere `cmd` itself."""
    if sys.platform.startswith("linux"):
        return [sys.executable, "-I", "-c", _LAUNCHER_SRC, str(os.getpid())] + list(cmd)
    return list(cmd)


GUARDIAN_MARK = "axiom-stage-guardian"
# V3-LD-003. The guardian is a small process of its own session that the worker holds a pipe to. When the worker ends by any means
# (SIGKILL, OOM kill, crash) the pipe closes without the "done" line, and the guardian ends the stage's whole process group and every process
# of its session (SIGTERM, then SIGKILL after the grace time), the encoder child included. V4-LD-001: a normal end and a timeout do the same:
# the worker writes "done" and the guardian still ends every group or session member that is alive (a child that changed its process group stays
# in the session), and acknowledges by leaving only when none is left. It also leaves when its group is gone. It does not depend on a signal
# reaching the stage. A descendant that starts a NEW session (setsid) is still out of reach: that needs a host cgroup (stated, not claimed).
_GUARDIAN_SRC = """
import os, signal, sys, threading, time
pgid, grace = int(sys.argv[1]), float(sys.argv[2])
def members():
    out = set()
    try:
        names = os.listdir('/proc')
    except OSError:
        names = []
    for d in names:
        if d.isdigit():
            try:
                st = open('/proc/%s/stat' % d).read()
                f = st[st.rindex(')') + 2:].split()
                if int(f[2]) == pgid or int(f[3]) == pgid:
                    out.add(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return out
def group_alive():
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
def alive():
    return group_alive() or any(m != os.getpid() for m in members())
def send(sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    for m in members():
        if m != os.getpid():
            try:
                os.kill(m, sig)
            except (ProcessLookupError, PermissionError):
                pass
def watch():
    while True:
        time.sleep(0.5)
        if not alive():
            os._exit(0)
threading.Thread(target=watch, daemon=True).start()
sys.stdout.write("ready\\n")      # V8-LD-001: the worker waits for this line before it trusts the guardian
sys.stdout.flush()
data = sys.stdin.buffer.read()
# V4-LD-001: a normal end ("done"), a timeout and the loss of the worker all end the same way: every member of the stage's group AND session still
# alive is ended (TERM, then KILL), and only when none is left does the guardian leave. "done" is not proof that no descendant remains.
for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5)):
    if not alive():
        break
    send(sig)
    end = time.monotonic() + wait
    while time.monotonic() < end and alive():
        time.sleep(0.05)
"""


def _owned_pids(pgid):
    """Pids whose process group or session is pgid (the stage's own), found through /proc; empty where /proc is missing. A child that moved to
    another process group keeps the stage's session and is found here (V7-LD-001). One that starts a new session needs a host cgroup."""
    out = set()
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for d in names:
        if d.isdigit():
            try:
                st = open(f"/proc/{d}/stat").read()
                f = st[st.rindex(")") + 2:].split()
                if int(f[2]) == pgid or int(f[3]) == pgid:
                    out.add(int(d))
            except (OSError, ValueError, IndexError):
                pass
    out.discard(os.getpid())
    return out


def end_owned(pgid, grace=STAGE_GRACE_S):
    """End every process of the stage's group AND session: SIGTERM, wait up to `grace` s, then SIGKILL. Returns when none is left (or after the
    KILL wait). This is the guardian's rule, used when the guardian itself cannot be created (V7-LD-001)."""
    import signal

    def alive():
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            pass
        except PermissionError:
            return True
        return bool(_owned_pids(pgid))

    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5)):
        if not alive():
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
        for m in _owned_pids(pgid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(m, sig)
        end = time.monotonic() + wait
        while time.monotonic() < end and alive():
            time.sleep(0.05)


GUARDIAN_READY_S = 15.0   # how long a new guardian may take to say it is ready
GUARDIAN_RELEASE_S = 15.0   # V9-LD-001: how long past the stage grace a guardian may take to acknowledge the release


class GuardianLost(RuntimeError):
    """The guardian of a live stage ended before the stage did: nothing supervises the stage any more."""


def _start_guardian(pgid, grace):
    """The guardian of a stage's process group (see _GUARDIAN_SRC); the returned Popen's stdin is the worker's end of the pipe. V8-LD-001: it is returned only
    after it has said "ready" (bounded wait); one that exits or stays silent is ended and an OSError is raised, and the caller ends the stage."""
    g = subprocess.Popen([sys.executable, "-I", "-c", _GUARDIAN_SRC, str(pgid), str(grace), GUARDIAN_MARK], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    g.grace = float(grace)
    line = []
    reader = threading.Thread(target=lambda: line.append(g.stdout.readline()), daemon=True)
    reader.start()
    reader.join(GUARDIAN_READY_S)
    if not line or line[0].strip() != b"ready":
        with contextlib.suppress(Exception):
            g.kill()
            g.wait(timeout=5)
        raise OSError(f"the guardian of group {pgid} did not become ready (exit {g.poll()})")
    return g


def _release_guardian(g):
    """The stage ended (normally, by timeout or by an error): tell the guardian, which then ends any group or session member still alive (V4-LD-001),
    and wait for its acknowledgement that none is left. V9-LD-001: returns True only when the guardian left with exit code 0 within its bounded wait; a
    guardian that exited abnormally, did not answer in time or could not be told is not an acknowledgement and returns False (the caller then ends the
    stage's group and session itself). A guardian that already left with 0 because its group was gone before "done" arrived is an acknowledgement."""
    try:
        g.stdin.write(b"done\n")
        g.stdin.close()
    except OSError:
        pass   # the pipe may be broken because the guardian already left; its exit code below decides
    try:
        return g.wait(timeout=getattr(g, "grace", 0) + GUARDIAN_RELEASE_S) == 0
    except subprocess.TimeoutExpired:
        g.kill()
        g.wait()
        return False


def kill_group(pgid, grace=STAGE_GRACE_S):
    """End every process of a process group: SIGTERM, wait up to `grace` s, then SIGKILL. Returns when the group is gone."""
    import signal
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return
        end = time.monotonic() + wait
        while time.monotonic() < end:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.05)


def kill_live_groups():
    with _LIVE_GROUPS_LOCK:
        groups = list(_LIVE_GROUPS)
    for g in groups:
        kill_group(g, grace=3)


def _tree_bytes(path):
    n = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def _input_bytes(raw):
    raw = Path(raw)
    return raw.stat().st_size if raw.is_file() else _tree_bytes(raw) if raw.exists() else 0


def stage_limits(stage, input_bytes, limits=None):
    """(deadline_s, stall_s) of one stage. A stage entry may set timeout_s and stall_s; else `limits` ({min_s, min_bytes_per_s, stall_s}),
    else the defaults: max(min_s, input_bytes / min_bytes_per_s) and the stall limit."""
    lim = {**dict(min_s=DEFAULT_STAGE_MIN_S, min_bytes_per_s=DEFAULT_STAGE_MIN_BYTES_PER_S, stall_s=DEFAULT_STAGE_STALL_S), **(limits or {})}
    deadline = float(stage["timeout_s"]) if stage.get("timeout_s") else max(float(lim["min_s"]), input_bytes / float(lim["min_bytes_per_s"]))
    return deadline, float(stage.get("stall_s") or lim["stall_s"])


def run_stage_process(cmd, log_path, out, env, deadline_s, stall_s, name="stage", poll=0.2, grace=STAGE_GRACE_S):
    """Run one stage command in its own process group, with a deadline and a no-progress watchdog. On a timeout the whole
    group (the stage and every descendant) is ended, SIGTERM then SIGKILL, and StageTimeout is raised. Returns the exit code."""
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(_launch_cmd(cmd), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        pgid = proc.pid
        # V6-LD-002: the new stage is owned from this line on. If the guardian cannot be created, the stage and its descendants are ended and reaped
        # BEFORE the error leaves this function; the log closes (the with block) and the live registry never holds a group nobody supervises.
        guardian = None
        try:
            guardian = _start_guardian(pgid, grace)   # V3-LD-003: ends the whole group if this worker dies without cleaning up
        except BaseException:
            with contextlib.suppress(Exception):
                end_owned(pgid, grace=min(grace, 2))   # V7-LD-001: the group AND the session, as the guardian does
            with contextlib.suppress(Exception):
                proc.wait(timeout=grace + 5)
            raise
        with _LIVE_GROUPS_LOCK:
            _LIVE_GROUPS.add(pgid)
        try:
            t0 = last_change = time.monotonic()
            last_sig, next_probe = None, t0
            while True:
                try:
                    return proc.wait(timeout=poll)
                except subprocess.TimeoutExpired:
                    pass
                if guardian.poll() is not None:   # V8-LD-001: the guardian died while the stage is live: nothing supervises it. End it and fail.
                    end_owned(pgid, grace=min(grace, 2))
                    proc.wait()
                    raise GuardianLost(f"stage {name}: its guardian ended (exit {guardian.returncode}) before the stage; the stage and its descendants were ended")
                now_ = time.monotonic()
                if now_ >= next_probe:
                    next_probe = now_ + max(min(stall_s / 4, 5.0), poll)
                    sig = (os.path.getsize(log_path), _tree_bytes(out))
                    if sig != last_sig:
                        last_sig, last_change = sig, now_
                why = (f"ran past its deadline of {deadline_s:g} s" if now_ - t0 > deadline_s else
                       f"made no progress for {stall_s:g} s (log and output folder did not grow)" if now_ - last_change > stall_s else None)
                if why:
                    kill_group(pgid, grace)
                    proc.wait()
                    raise StageTimeout(f"stage {name} {why}; its process group was ended (log {Path(log_path).name})")
        finally:
            try:  # a stage that exited but left descendants: end them too
                os.killpg(pgid, 0)
                kill_group(pgid, grace=2)
            except (ProcessLookupError, PermissionError):
                pass
            acknowledged = _release_guardian(guardian)
            # V9-LD-001: the group is unregistered only after the release is acknowledged AND no process of the stage's group or session is left. If the
            # guardian failed, timed out or could not be told, the same session-wide rule it applies (end_owned) runs here and the result is verified.
            left = _owned_pids(pgid)
            lost = None
            if not acknowledged or left:
                with contextlib.suppress(Exception):
                    end_owned(pgid, grace=min(grace, 2))
                left = _owned_pids(pgid)
                lost = GuardianLost(f"stage {name}: its guardian did not acknowledge the release (acknowledged={acknowledged}, exit {guardian.returncode}); "
                                    "the stage's group and session were ended by the worker" +
                                    (f", but {len(left)} process(es) are still alive: {sorted(left)}" if left else ""))
            if not left:
                with _LIVE_GROUPS_LOCK:
                    _LIVE_GROUPS.discard(pgid)   # a group that could not be ended stays registered, so the worker's SIGTERM handler still tries
            if lost is not None:
                active = sys.exc_info()[1]
                if active is None:
                    raise lost   # a stage that returned its exit code is not a success when its cleanup was not acknowledged
                active.add_note(str(lost))   # the triggering exception (timeout, guardian loss, ...) is kept and reported as is


def run_stages(part, raw, work, stages, python=sys.executable, limits=None):
    """Run the stages in order; returns the last stage's output folder. Each stage runs in its own process group with a
    deadline (size-aware) and a no-progress watchdog (V2-LD-009): a blocked stage is ended with all its descendants and
    StageTimeout (a RuntimeError) is raised, so the part fails and its claim is released by the caller."""
    src = raw
    nbytes = _input_bytes(raw)
    claim = str(make_claim(part, raw, work)) if any("{claim}" in a for st in stages for a in st["cmd"]) else ""
    for i, st in enumerate(stages):
        out = work / f"{i:02d}-{st['name']}"
        out.mkdir(parents=True, exist_ok=True)
        if "first_shard" not in part and any("{first_shard}" in x for x in st["cmd"]):
            raise QueueRefused(f"{part['part']} has no first_shard: this queue was made before shard-number blocks. Make the queue again.")
        cmd = [fill(a, {"{in}": str(src), "{out}": str(out), "{part}": part["part"], "{python}": python,
                        "{claim}": claim, "{first_shard}": str(part["first_shard"]) if "first_shard" in part else "0", "{max_shards}": str(part.get("max_shards", SHARD_BLOCK)), "{here}": str(HERE)}) for a in st["cmd"]]
        deadline, stall = stage_limits(st, nbytes, limits)
        lp = work / f"{i:02d}-{st['name']}.log"
        rc = run_stage_process(cmd, lp, out, stage_env(part), deadline, stall, name=f"{part['part']}:{st['name']}",
                               **({"poll": limits["poll"]} if limits and "poll" in limits else {}),
                               **({"grace": limits["grace"]} if limits and "grace" in limits else {}))
        if rc != 0:
            raise RuntimeError(f"{part['part']}: stage {st['name']} exited {rc} (log {lp.name})")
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


def _reuse_published(store, state, fingerprint, components, out, allow, skip):
    """V7-PK-002: (outputs, left_out, attempt) of an earlier attempt of THIS computation whose objects are already uploaded and verified, or None. The state
    record must be a publish-pending one (status "uploaded" or the "processed" record that kept its outputs), carry the same fingerprint and components, and
    every listed object must exist in the store with the listed size and sha256 AND equal the local output file of the same name (the charged output that is
    bound to this fingerprint). Any difference means a new upload under a new attempt prefix; an attempt of another identity is never taken over."""
    try:
        listed, attempt = state.get("outputs"), state.get("attempt_prefix")
        if not listed or not attempt or state.get("fingerprint") != fingerprint or state.get("identity") != components:
            return None
        local = {}
        for p in Path(out).rglob("*"):
            if p.is_file():
                local[p.relative_to(out).as_posix()] = p
        chosen = {r for r, p in local.items() if any(fnmatch.fnmatchcase(p.name, pat) for pat in allow)}
        seen = set()
        prefix = f"out/"
        for o in listed:
            key = o["key"]
            rel = key.split("/", 3)[3] if key.count("/") >= 3 else None
            if rel is None or rel not in local or not key.startswith(f"out/") or f"/{attempt}/" not in key:
                return None
            if store.stat(key) != (int(o["bytes"]), o["sha256"]):
                return None
            if local[rel].stat().st_size != int(o["bytes"]) or sha256_file(local[rel]) != o["sha256"]:
                return None
            seen.add(rel)
        if seen != chosen:
            return None
        left = sorted(r for r in local if r not in chosen)
        return listed, left, attempt
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def upload_verified(part, out, store, keep_going=None, *, allow, inputs, skip=(), prefix=None):
    """Upload the files of out whose names match `allow`, then read each back from the store; returns (outputs, left
    out). A file that matches `skip` and not `allow` is left out (listed); a file that matches neither, a symlink or
    anything that is not a regular file, no file to upload, or a file to upload with a sha256 in `inputs` (the
    downloaded files': raw bytes) fails the part before anything is uploaded (ValueError; RawBytesRefused for the
    last). `keep_going()` is asked before each upload: when it says False (the part's claim is lost), ClaimLost stops
    the upload. Objects go to <prefix>/<relative path>; the run passes a prefix that is unique to this attempt
    (out/<part>/<attempt>), so no attempt writes a key that another attempt's completion refers to (LD-001); the
    default is out/<part>."""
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
        key = f"{prefix or 'out/' + part['part']}/{rel}"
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
PINS_FILE = HERE / "pins_v1.json"  # Lab 6: the value every part must record for these pins (cleaner 1.3, the final dictionary and the encoder v2 binary)
REQUIRED_PINS = ("cleaner_sha256", "tokenizer_sha256", "dictionary_sha256", "encoder_sha256")  # a pins file without one of them would switch its check off


def expected_pins(path):
    """{pin: sha256} from the "pins" of pins_v1.json. PinsMissing if a value is not a full sha256 (64 lowercase hex), or
    if one of REQUIRED_PINS is not there: an empty or partial pins file must not turn the check off."""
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
      tokenizer_sha256          the dictionary the shards were made with (header slots 3-10; in dictionary mode the dictionary_sha256)
      dictionary_sha256         the same dictionary, named (shard and part manifests)
      encoder_sha256            the supertok_enc binary that made the ids (part manifest)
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
        seen["dictionary_sha256"].add(d.get("dictionary_sha256"))
        seen["cleaning_pipeline_sha256"].add(d.get("cleaning_pipeline_sha256"))
        seen["f2_set_sha256"].add(d.get("decontam_set_sha256"))
    for d in parts:
        clean, f2 = d.get("clean") or {}, d.get("f2") or {}
        seen["tokenizer_sha256"].add(d.get("tokenizer_sha256"))
        seen["dictionary_sha256"].add(d.get("dictionary_sha256"))
        seen["encoder_sha256"].add(d.get("encoder_sha256"))
        seen["cleaning_pipeline_sha256"].add(d.get("cleaning_pipeline_sha256"))
        seen["f2_set_sha256"].add(f2.get("set_sha256"))
        seen["f2"].add(F2_NOT_RUN if f2.get("status") == F2_NOT_RUN else "run")
        seen["cleaner_sha256"].add(clean.get("clean_py_sha256"))
        seen["cleaner_config_sha256"].add(clean.get("config_sha256"))
    for pin in ("dictionary_sha256", "encoder_sha256"):  # dictionary mode only: a tokenizer.json run (tests, the p1536 path) records neither, and no pin asks for them
        if seen[pin] in (set(), {None}) and pin not in (expected or {}):
            del seen[pin]
        elif not seen[pin]:  # asked for by the pins, and no manifest of the kind that records it (the encoder is in the part manifest)
            seen[pin].add(None)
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


# ---- completion identity (LD-002) ---------------------------------------------------------------------------------
IDENTITY_SCHEMA = "part-identity-v2"  # v2 (V2-LD-001): the code that ran is a component
PERF_FLAGS = ("--threads", "--workers", "--jobs", "--num-workers", "--processes")  # change the speed, not the output
IDENTITY_FILE_LIMIT = 64 << 20  # a script or config is hashed; a bigger file (the encoder binary) is named by its size, and its pin is in `pins`


class StoreIdentityRefused(ValueError):
    """A done marker in the store was made from another source, stages, stage code or pins than this run's, or its output
    objects are missing or changed. Its output cannot be reused: give this run a new store (or the same inputs back)."""


class StageFileMissing(StoreIdentityRefused):
    """A stage argument ends in .py, .json or .sh and names no file: its content cannot go into the identity. A relative
    path is read from the folder the run started in (the repository root); from another folder a script change would go
    unseen, so the run stops."""


FILE_SUFFIXES = (".py", ".json", ".sh")


# An output is told apart from an input by position: the value of a flag whose name says it is written (--out, --output,
# --report, --log, --summary, --results, --save*, --write*, --dest*, anything --*-out or --*-output), whether given as
# `--flag value` or `--flag=value`, is an output. It is neither hashed nor checked, so a path the stage will create cannot
# stop the run. Everything else that ends in .py, .json or .sh is an input. Paths under {out} hold a placeholder and are
# never checked either way.
OUTPUT_FLAG = re.compile(r"^--(out|output|report|log|summary|results?|(save|write|dest)[\w-]*|output-[\w-]+|[\w-]+-(out|output))$")


def is_output_arg(cmd, i):
    """True when cmd[i] is (or is the value of) an output flag."""
    a = cmd[i]
    if a.startswith("--"):
        return "=" in a and bool(OUTPUT_FLAG.match(a.split("=", 1)[0]))
    return i > 0 and bool(OUTPUT_FLAG.match(cmd[i - 1])) and "=" not in cmd[i - 1]


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha_obj(obj):
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


def _token_identity(token, cache):
    """What a stage argument stands for when it names a file: "file:<sha256>" of a script or config (up to
    IDENTITY_FILE_LIMIT), "dir:<sha256 of its MANIFEST.json>" for a dictionary folder, "big:<name>:<bytes>" for a larger
    file; None when it names none. {here} is this folder; any other {placeholder} is a work path, not a file. An argument that
    ends in .py, .json or .sh and names no existing file raises StageFileMissing. Only files NAMED on the command line are
    hashed, not what they import or read at run time."""
    t = token.split("=", 1)[1] if token.startswith("--") and "=" in token else token
    t = t.replace("{here}", str(HERE))
    if not t or "{" in t or t.startswith("-") or "\n" in t or len(t) > 1024:
        return None
    try:
        p = Path(t)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p in cache:
            return cache[p]
        r = None
        if not p.exists() and t.endswith(FILE_SUFFIXES):
            raise StageFileMissing(f"stage argument {token!r} names a file ({p}) that does not exist; a relative path is read from the "
                                   f"folder the run started in ({Path.cwd()}): start the run from the repository root, or name the file by an absolute path")
        if p.is_file():
            n = p.stat().st_size
            r = f"file:{sha256_file(p)}" if n <= IDENTITY_FILE_LIMIT else f"big:{p.name}:{n}"
        elif p.is_dir() and (p / "MANIFEST.json").is_file():
            r = f"dir:{sha256_file(p / 'MANIFEST.json')}"
        cache[p] = r
        return r
    except StageFileMissing:
        raise
    except (OSError, ValueError):
        return None


def _stage_identity(st, cache):
    """A stage as it counts for identity: its name and command, with the value of a speed-only flag blanked and every
    argument that names a file replaced by that file's content hash (so the same dictionary or script on another path is
    the same identity)."""
    out, blank = [], False
    for i, a in enumerate(st["cmd"]):
        if blank:
            out.append("<speed>")
            blank = False
            continue
        if is_output_arg(st["cmd"], i):
            out.append(a)
            continue
        flag = a.split("=", 1)[0]
        if flag in PERF_FLAGS:
            out.append(flag + "=<speed>" if "=" in a else a)
            blank = "=" not in a
            continue
        h = _token_identity(a, cache)
        out.append(a if h is None else (f"{a.split('=', 1)[0]}={h}" if a.startswith("--") and "=" in a else h))
    return {"name": st["name"], "cmd": out}


BUNDLE_SUFFIXES = (".py", ".sh", ".json")


def code_bundle_digest(root=HERE):
    """sha256 over the relative path and content hash of every .py, .sh and .json file under `root`, except tests (test_*.py,
    tests/), stage lists (stages_*.json, named on the command line and hashed there) and caches. The same code at another path
    gives the same digest. A worker computes it ONCE at start, not per part (V2-LD-001)."""
    root = Path(root).resolve()
    rows = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if (not p.is_file() or p.suffix not in BUNDLE_SUFFIXES or "__pycache__" in rel.parts or "tests" in rel.parts
                or p.name.startswith(("test_", "stages_"))):
            continue
        rows.append([rel.as_posix(), sha256_file(p)])
    return _sha_obj(rows)


def part_identity(part, stages, upload, skip=(), pins=None, cache=None, code=None):
    """(fingerprint, components) of the work a done marker stands for (LD-002). components: the queue entry (source URL with
    its revision, file bytes and sha256, row groups or byte piece, pack, split, claim file, shard block), the stages (names
    and commands, with the content hash of every script, config and dictionary they name), the upload and skip lists, and
    the run's pins, and `code` (V2-LD-001): what names the code that ran beyond the files on the command line, i.e. the
    verified script commit and the digest of this folder's code bundle (code_bundle_digest), so a change in a module a stage
    imports changes the identity. The fingerprint is the sha256 of the canonical JSON of the components, each component
    also kept as its own digest so a refusal can name what changed."""
    cache = {} if cache is None else cache
    comp = {"schema": IDENTITY_SCHEMA, "part": _sha_obj(part),
            "stages": _sha_obj([_stage_identity(st, cache) for st in stages]),
            "upload": _sha_obj(sorted(upload)), "skip": _sha_obj(sorted(skip or ())),
            "pins": _sha_obj(dict(sorted((pins or {}).items()))), "code": _sha_obj(code)}
    return _sha_obj(comp), comp


DEFAULT_VERIFY_TTL = 3600  # s a node-local verification receipt is trusted (V2-LD-010)


class VerifiedReceipts:
    """Node-local receipts of verified completions (V2-LD-010). Every worker used to read back every completed object at
    restart: W workers and N objects cost W*N stat() calls and, for a local store, W full hashes of every byte. A receipt
    <dir>/<store hash>/<part>.json is written by the first worker that verifies a part and holds {fingerprint, the marker's
    outputs, the store's identity of each object, the time}. Workers on a node share the folder (default: next to the work
    folders); one process verifies a part at a time (an flock), the others wait and then read the receipt. A receipt is used only
    when the part's fingerprint and listed outputs are the same, it is younger than `ttl`, and the store's identity of every
    object is unchanged (a local file: size, mtime, ctime, inode; S3 gives none, so only the ttl bounds the trust there).
    A changed or missing object, an expired receipt or ttl 0 (--reverify) means the full read-back, as before. Integrity checks
    are not removed: they run once per node and ttl, and again on every change the store can show."""

    def __init__(self, folder, store, ttl=DEFAULT_VERIFY_TTL, clock=time.time):
        self.store, self.ttl, self.clock = store, float(ttl), clock
        self.dir = Path(folder) / hashlib.sha256(str(getattr(store, "spec", "")).encode()).hexdigest()[:16]

    @contextlib.contextmanager
    def guard(self, part):
        """One verifier per part on this node. Without flock (not POSIX) there is no coordination, only the receipts."""
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError:
            yield
            return
        with open(self.dir / f"{part}.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    @staticmethod
    def _outs(marker):
        return [[o.get("key"), o.get("bytes"), o.get("sha256")] for o in (marker.get("outputs") or [])]

    def valid(self, part, marker, fingerprint):
        if self.ttl <= 0:
            return False
        try:
            r = json.loads((self.dir / f"{part}.json").read_text(encoding="utf-8"))
            if r.get("fingerprint") != fingerprint or r.get("outputs") != self._outs(marker) or self.clock() - r["at"] >= self.ttl:
                return False
            ident = getattr(self.store, "identity", None)
            for (key, _, _), have in zip(r["outputs"], r["identity"]):
                if ident is not None and ident(key) != have:
                    return False
            return len(r["identity"]) == len(r["outputs"])
        except Exception:  # no receipt, a damaged one, or an object that is gone: verify in full
            return False

    def write(self, part, marker, fingerprint):
        ident = getattr(self.store, "identity", None)
        try:
            r = {"part": part, "fingerprint": fingerprint, "outputs": self._outs(marker), "at": self.clock(),
                 "identity": [ident(o[0]) if ident is not None else None for o in self._outs(marker)]}
            tmp = self.dir / f"{part}.json.tmp{os.getpid()}"
            tmp.write_text(json.dumps(r, sort_keys=True), encoding="utf-8")
            tmp.replace(self.dir / f"{part}.json")  # a reader sees the old or the new receipt, never half of one
        except OSError:
            pass  # no receipt: the next worker verifies again; nothing else depends on it


def done_problems(store, marker, fingerprint, components, accept_unfingerprinted=False, receipts=None):
    """Why a done marker cannot be reused by this run, as a list of texts (empty: reuse it). A marker needs the same
    fingerprint, and every object it lists must be in the store with the listed size and sha256 (the store's own
    checksum when it keeps one). With `receipts` (VerifiedReceipts), the read-back of the outputs is done once per node and
    ttl: the first caller verifies under the part's lock and writes the receipt, the others reuse it (V2-LD-010)."""
    bad = []
    if not isinstance(marker, dict) or "fingerprint" not in marker:
        if not accept_unfingerprinted:
            bad.append("no fingerprint (written before completion identity was recorded; --accept-unfingerprinted-done reuses it unverified)")
    elif marker["fingerprint"] != fingerprint:
        old = marker.get("identity") or {}
        names = sorted(k for k in components if old.get(k) != components[k]) or ["identity"]
        bad.append("fingerprint differs: " + ", ".join(names) + " changed")
    if bad or receipts is None or not isinstance(marker, dict):
        return bad + _output_problems(store, marker)
    part = marker.get("part")
    if not isinstance(part, str):
        return _output_problems(store, marker)
    with receipts.guard(part):
        if receipts.valid(part, marker, fingerprint):
            return []
        bad = _output_problems(store, marker)
        if not bad:
            receipts.write(part, marker, fingerprint)
    return bad


def _output_problems(store, marker):
    """Why an output of a done marker cannot be read back as listed: the full per-object check (store.stat)."""
    bad = []
    for o in (marker.get("outputs") or []) if isinstance(marker, dict) else []:
        try:
            size, sha = store.stat(o["key"])
        except Exception as e:  # missing object (S3 404 or a missing local file) or a store error: not reusable
            bad.append(f"output {o.get('key')} cannot be read back ({type(e).__name__})")
            continue
        if size != o.get("bytes") or (sha and sha != o.get("sha256")):
            bad.append(f"output {o.get('key')} is {size} bytes, sha256 {sha[:12]}; the marker lists {o.get('bytes')}, {str(o.get('sha256'))[:12]}")
    return bad


@contextlib.contextmanager
def work_lock(work, run_id):
    """One live process per work folder (LD-001): <work>/.worker.lock holds {pid, host, run}. A lock whose writer is gone
    (a dead pid on this host, or a lock from another host, which cannot be checked) is replaced."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / ".worker.lock"
    mine = json.dumps({"pid": os.getpid(), "host": HOST, "run": run_id})
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                cur = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cur = None
            if isinstance(cur, dict) and _alive(cur.get("pid"), cur.get("run"), cur.get("host")):
                raise WorkerBusy(f"{work} is in use by a live process (pid {cur.get('pid')}); one --work folder per worker, "
                                 "and never two live workers on one folder") from None
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(mine)
        break
    else:
        raise WorkerBusy(f"could not take the work lock {path}")
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            if path.read_text(encoding="utf-8") == mine:
                path.unlink()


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


class PartCommitted(ClaimLost):
    """Another attempt committed this part's completion first: this attempt's objects stay unreferenced."""


class Counts(dict):
    """The run's counts (done, failed, skipped, claimed_elsewhere), plus `.held`: {part: (worker, expires)} for the parts
    left held by other workers when the run stopped."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.held = {}


HOST = socket.gethostname()
_LIVE_RUNS = set()  # run ids of the Claims objects whose run() is still going in this process (tests and threads)


def _alive(pid, run, host):
    """Is the process that wrote a claim or a lock still running? Only known for this host: another host's is unknown
    (False), so the ttl alone decides there."""
    if host != HOST:
        return False
    if pid == os.getpid():
        return run in _LIVE_RUNS
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError, OverflowError):
        return True  # exists, or cannot tell: do not take it over
    return True


class WorkerBusy(RuntimeError):
    """Another live process is using this work folder (or this worker id on this host)."""


class Claims:
    """Claims by conditional put: claims/<part>.json = {"part", "worker", "run", "at", "expires" (epoch seconds),
    "status": "claimed" | "released"}. `run` is a random id of this process, so a claim can be told to be ours even if
    the worker id is shared. A part is taken with put-if-absent. An existing claim is taken over, with a put that
    carries its etag (so one contender wins), when it is released, expired, or this worker's own id (a restarted
    worker, unless its writer is a live process on this host: a second process with the same worker id must not shorten
    the ttl of a live worker's claims, LD-001). The claim is renewed between the phases of a part, and by a Heartbeat every ttl/4 seconds, so it stays live
    while this process runs. One lock per part keeps the Heartbeat's and the loop's renewals, and forget(), from
    racing; the lock order is always the part's lock, then self.lock.

    The store's put_json_if_absent and replace_json_if return the new etag (a string), or True when the store cannot
    say it (then the claim is read back), or False when the condition failed."""

    def __init__(self, store, worker, ttl, wall=time.time, log=None, run=None):
        self.store, self.worker, self.ttl, self.wall, self.log = store, worker, float(ttl), wall, log or (lambda m: None)
        self.run = run or uuid.uuid4().hex
        self.fingerprints = {}  # part -> the identity fingerprint of the work (LD-002), written into the claim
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
        obj = {"part": pid, "worker": self.worker, "run": self.run, "at": now(), "status": status, "host": HOST,
               "pid": os.getpid(), "expires": self.wall() + self.ttl if status == "claimed" else 0}
        if pid in self.fingerprints:
            obj["fingerprint"] = self.fingerprints[pid]
        return obj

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
                if live and pid not in self.held and cur.get("run") != self.run \
                        and _alive(cur.get("pid"), cur.get("run"), cur.get("host")):
                    self.log(f"the claim on {pid} has this worker's id ({self.worker[:8]}...) and its writer is a live process "
                             f"(pid {cur.get('pid')}): not taken over; two live workers must not share an id")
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


def run(queue_path, store, stages, work, **kw):
    """_run_locked under the work folder's lock (LD-001): a second live process on one --work folder is refused
    (WorkerBusy). See _run_locked for the arguments."""
    run_id = uuid.uuid4().hex
    _LIVE_RUNS.add(run_id)
    try:
        with contextlib.ExitStack() as locks:  # the lock is taken after the queue and class checks (_run_locked), so a refused run leaves no work folder
            return _run_locked(queue_path, store, stages, work, _run_id=run_id, _locks=locks, **kw)
    finally:
        _LIVE_RUNS.discard(run_id)


def _run_locked(queue_path, store, stages, work, *, worker_class, upload, record, skip=None, fetcher=fetch,
                idle_shutdown=DEFAULT_IDLE_SHUTDOWN, poll=30, on_idle=None, clock=time.monotonic, sleep=time.sleep, log=print,
                worker_id=None, claim_ttl=DEFAULT_CLAIM_TTL, part_retries=2, download_attempts=8, download_opts=None,
                expected=None, accept_unfingerprinted_done=False, adopt_allocation=False, admission=None, pilot_ledger=None, code=None, verify_dir=None,
                verify_ttl=DEFAULT_VERIFY_TTL, stage_limits_cfg=None, _run_id=None, _locks=None):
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
    the parts of one pinned configuration, so a new cleaner or tokenizer needs a new store.

    LD-001/LD-002: a part's objects go to out/<part>/<attempt>/..., where the attempt is this process's run id plus the
    part's attempt number, so no attempt writes a key another attempt's completion refers to; the done marker is created
    with put-if-absent (one winner; a stale worker's attempt stays unreferenced, PartCommitted) and carries the part's
    fingerprint (part_identity: source, stages and the code and configs they name, upload lists, pins, and `code`: the script
    commit and the code bundle digest main() passes, V2-LD-001), its identity
    components and the attempt. A done marker is reused only with the same fingerprint and every listed object present
    with its bytes and sha256, checked once per part and run (StoreIdentityRefused otherwise); a marker with no
    fingerprint (written before this) is refused unless `accept_unfingerprinted_done`, which reuses it unverified."""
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
    if _locks is not None:
        _locks.enter_context(work_lock(work, _run_id))  # LD-001: one live process per work folder (WorkerBusy)
    if admission is not None:   # without an admission manifest (tests, samples, --allow-unadmitted) a run is NOT fenced
        bind_allocation_namespace(store, admission, adopt_allocation)   # V4-PK-009: before any claim, download or stage
    claims = Claims(store, worker_id or _work_worker_id(work), claim_ttl, log=log, run=_run_id)
    fp_cache = {}
    dl = dict(download_opts or {}, attempts=download_attempts)
    dl.setdefault("log", log)
    counts = Counts(done=0, failed=0, claimed_elsewhere=0,
                    skipped=sum(1 for p in read_queue(queue_path) if store.exists(f"done/{p['part']}.json")))
    failed, tries, claim_errors = set(), {}, {}
    receipts = VerifiedReceipts(verify_dir if verify_dir is not None else work.parent / ".verified", store, verify_ttl)
    reusable = set()  # parts whose done marker has the expected pins and this run's fingerprint, objects checked (once)
    idle_since = None
    with Heartbeat(claims, claims.ttl / 4, log), ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            queue = read_queue(queue_path)
            try:
                check_worker_class(queue, worker_class, spec, known)  # a line added while the run goes on, too
                if admission is not None:
                    check_admission(queue, admission)  # V2-PK-005: so is the admission digest
            except QueueRefused:
                for held in list(claims.held):  # parts waiting for a download retry: free them for other workers
                    _release(claims, held, log)
                raise
            todo, stale, unusable = [], [], []
            ident = {}  # part -> (fingerprint, components), this pass
            for p in queue:
                ident[p["part"]] = part_identity(p, stages, upload, skip, expected, fp_cache, code)
                claims.fingerprints[p["part"]] = ident[p["part"]][0]
            for p in queue:
                if p["part"] in failed:
                    continue
                if store.exists(f"done/{p['part']}.json"):
                    if p["part"] not in reusable:
                        marker = store.get_json(f"done/{p['part']}.json")
                        bad = done_pins_differ(marker, expected) if expected else ""  # #1502 follow-up: done with this run's pins?
                        if bad:
                            stale.append(f"{p['part']} ({bad})")
                        else:
                            why = done_problems(store, marker, *ident[p["part"]], accept_unfingerprinted_done, receipts)  # LD-002, V2-LD-010
                            if why:
                                unusable.append(f"{p['part']} ({'; '.join(why)})")
                            else:
                                reusable.add(p["part"])
                    shutil.rmtree(work / p["part"], ignore_errors=True)  # done by any worker: a leftover raw goes
                    continue
                if _pilot_exhausted(admission, pilot_ledger, p["part"]):
                    log(f"pilot token ceiling reached: {p['part']} is not downloaded")   # V3-PK-004: no paid work for a part whose publication would be refused
                    continue
                todo.append(p)
            if unusable and not stale:
                for held in list(claims.held):
                    _release(claims, held, log)
                raise StoreIdentityRefused(
                    f"{len(unusable)} done marker(s) this run cannot reuse: {'; '.join(unusable[:3])}"
                    + (f"; and {len(unusable) - 3} more" if len(unusable) > 3 else "")
                    + ". Give this run a new store, or restore the inputs the marker was made with")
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
                    if _pilot_exhausted(admission, pilot_ledger, todo[i + 1]["part"]):
                        nxt = pool.submit(lambda: ClaimedElsewhere("pilot token ceiling reached"))   # not downloaded; the loop skips it
                    else:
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
                if not isinstance(raw, Exception) and _pilot_exhausted(admission, pilot_ledger, pid):
                    shutil.rmtree(pwork, ignore_errors=True)   # V3-PK-004: the prefetched part is dropped before any encoding. The charge is not atomic with this check, so with W workers the overshoot is bounded by about W parts in flight
                    _release(claims, pid, log)
                    log(f"pilot token ceiling reached: {pid} is dropped before processing")
                    continue
                worked = True
                state = _state(store, pid)
                try:
                    if isinstance(raw, Exception):
                        raise raw
                    _renew(claims, pid, "start")  # the part may have waited in the prefetch slot behind another
                    _pilot_attempt(admission, pilot_ledger, part)  # V2-PK-006: a retry is cost, never new supply
                    inputs = input_sha256s(part, raw)  # before the stages, which could change their {in}
                    out, pins = _reuse_charged_output(pwork, record, inputs, *ident[pid])   # V5-PK-001, V6-PK-001: a charged part's verified output survives a publication failure
                    if out is None:
                        out = run_stages(part, raw, pwork, stages, limits=stage_limits_cfg)
                        counts["stage_executions"] = counts.get("stage_executions", 0) + 1   # V8-PK-005: how many times the expensive stages ran
                        pins = record(out)  # condition 2: a part whose outputs lack a pin fails here, before any upload
                    else:
                        counts["completed_outputs_reused"] = counts.get("completed_outputs_reused", 0) + 1
                    _charge_pilot(admission, pilot_ledger, part, pins)  # V2-PK-006: kept native tokens against the pilot's token ceiling (idempotent for the same identity)
                    _mark_charged(pwork, out, inputs, pins, *ident[pid])   # V8-PK-005: the completed-output record does not depend on a pilot ceiling: CORE and PILOT alike
                    _renew(claims, pid, "processed, before upload")
                    store.put_json(f"state/{pid}.json", dict(state, status="processed", updated=now()))
                    attempt = f"{claims.run[:12]}-{int(state.get('attempt', 0)):03d}"
                    fp, comp = ident[pid]
                    pending = _reuse_published(store, state, fp, comp, out, upload, skip)   # V7-PK-002: verified objects of this very computation are referenced, not sent again
                    if pending is not None:
                        outputs, left, attempt = pending
                        log(f"{pid}: the verified objects of an earlier attempt ({attempt}) are reused; nothing is uploaded again")
                    else:
                        outputs, left = upload_verified(part, out, store, lambda: pid in claims.held, allow=upload,
                                                        inputs=inputs, skip=skip, prefix=f"out/{pid}/{attempt}")
                    if left:
                        log(f"{pid}: not uploaded (on the skip list): {', '.join(left[:10])}"
                            + (f" and {len(left) - 10} more" if len(left) > 10 else ""))
                    store.put_json(f"state/{pid}.json", dict(state, status="uploaded", outputs=outputs, left_out=left, attempt_prefix=attempt,
                                                             fingerprint=fp, identity=comp, updated=now()))   # V7-PK-002: the publish-pending record
                    _renew(claims, pid, "uploaded")   # V6-PK-002: raw data and local outputs go only after the completion is PUBLISHED (below), not before
                    won = store.put_json_if_absent(f"done/{pid}.json", {"part": pid, "outputs": outputs, "at": now(), "attempt": attempt,
                                                                       "worker": claims.worker, "fingerprint": fp, "identity": comp, **pins})
                    shutil.rmtree(pwork, ignore_errors=True)   # published (or lost the race): the local copy is no longer needed
                    if not won:  # the one conditional publication: another attempt's completion is committed, ours stays unreferenced
                        raise PartCommitted(f"{pid}: another attempt committed its completion first; this attempt's objects "
                                            f"(out/{pid}/{attempt}/) stay unreferenced")
                    reusable.add(pid)
                    claims.forget(pid)
                    counts["done"] += 1
                    log(f"done {pid}: {len(outputs)} files uploaded and verified")
                except ClaimLost as e:  # no done marker of ours: the part is the other worker's now (this attempt's objects, if any
                    # were uploaded, sit under their own attempt prefix and nothing refers to them)
                    shutil.rmtree(pwork, ignore_errors=True)
                    log(f"stopped {pid}: {e}")
                except Exception as e:
                    if isinstance(e, StageTimeout):  # recorded before the lease is released: the cost ledger is the work folder's stage_timeouts.jsonl
                        counts["timed_out"] = counts.get("timed_out", 0) + 1
                        with open(work / "stage_timeouts.jsonl", "a", encoding="utf-8") as led:
                            led.write(json.dumps({"part": pid, "at": now(), "worker": claims.worker, "try": tries.get(pid, 0) + 1, "error": str(e)[:300]}, sort_keys=True) + "\n")
                    try:   # V7-PK-002: a failure after the upload keeps the publish-pending record (verified outputs, attempt, identity) for the retry
                        latest = _state(store, pid)
                    except Exception:  # noqa: BLE001
                        latest = {}
                    keep_pending = {k: latest[k] for k in ("outputs", "left_out", "attempt_prefix", "fingerprint", "identity") if k in latest}
                    store.put_json(f"state/{pid}.json", dict(state, status="failed", error=str(e)[:500], updated=now(), **keep_pending))
                    tries[pid] = tries.get(pid, 0) + 1
                    if not isinstance(raw, Exception) or tries[pid] > part_retries:
                        # a failing stage or upload is not tried again in this run; a failing download is, part_retries times
                        failed.add(pid)
                        counts["failed"] += 1
                        keep = (pwork / CHARGED_MARK).is_file() and _retain_ok(pwork)   # V5-PK-001, V8-PK-005: completed, not yet published: keep the verified output for the restart, within the disk bound
                        if not keep:
                            _give_up(pwork)  # given up: its raw files and outputs go (kept only while the part may
                            # be retried: a download retry resumes from them); the stage logs stay
                        _release(claims, pid, log)
                        log(f"FAILED {pid}: {e} (" + ("its charged output is kept for the restart)" if keep else "its raw files and outputs are deleted)"))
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
            if child.name != "raw" and not (pwork / CHARGED_MARK).is_file():   # V5-PK-001: a charged, unpublished output survives the restart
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


def dry_run(queue_path, stages, store_spec, log=print, work=None, show_commands=False, *, worker_class, upload, skip=None):
    """The plan, without reading or writing the store; refused (QueueRefused, UploadListError) as run() would be. show_commands (with a work folder): also print every stage's
    command as run_stages would run it for each part ({in}, {out}, {part}, {python}, {claim}, {first_shard}, {max_shards}, {here} filled), so a stages file can be read before anything runs."""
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
        if show_commands:
            src = Path(work or "<work>") / p["part"] / "raw"
            for i, st in enumerate(stages):
                out = Path(work or "<work>") / p["part"] / f"{i:02d}-{st['name']}"
                cmd = [fill(a, {"{in}": str(src), "{out}": str(out), "{part}": p["part"], "{python}": sys.executable, "{claim}": str(Path(work or "<work>") / p["part"] / "claim.json"),
                                "{first_shard}": str(p["first_shard"]) if "first_shard" in p else "0", "{max_shards}": str(p.get("max_shards", SHARD_BLOCK)), "{here}": str(HERE)}) for a in st["cmd"]]
                log(f"  stage {st['name']}: {shlex.join(cmd)}")
                src = out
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
    q.add_argument("--split-bytes", type=int, default=0, help="with --source-list: cut a parquet file above this many bytes into sub-parts of consecutive row groups "
                                                              "(default 0: never; it READS each such file's footer over the network). Production: 134217728 (128 MB)")
    q.add_argument("--piece-bytes", type=int, default=0, help="with --source-list: cut a .txt or .jsonl file above this many bytes into byte pieces at line ends (default 0: never; no network). Production: 134217728 (128 MB)")
    q.add_argument("--report-only", action="store_true", help="with --source-list: print what the list holds that cannot be split (no network) and stop")
    q.add_argument("--lanes", help="a source list with `lane` and `lane_cap_b` columns (#1406's first-1T caps file): "
                   "every part gets its pack's lane and cap, and a pack with no lane there is refused. Without it the "
                   "entries have no lane (the sharded global dedup refuses such a queue)")
    q.add_argument("--registry", help="with --source-list: source_registry_v1.csv. A PILOT dataset's files are taken in list order until its "
                   "pilot_ceiling_bytes, a CORE pack is not cut, a pack whose status is not READY is refused (PK-009)")
    q.add_argument("--pilot-ledger", help="the durable pilot ledger (JSON, shared by every queue build): a PILOT dataset's files are reserved in it once, "
                   "so a second queue build cannot take the same ceiling again (V2-PK-006)")
    q.add_argument("--allow-unadmitted", action="store_true", help="TEST AND SAMPLE ONLY: build a queue with no registry and no caps file, so with no admission "
                   "digest. A worker refuses such a queue unless it is also given --allow-unadmitted")
    q.add_argument("--allocation-catalog", help="the canonical catalog the shard ranges are numbered from (a folder of source_list_v1_files*.csv, or one file; default "
                   "teams/02-data-b/supply): a part keeps its range whatever the queue's folder, name or selection (V3-PK-003)")
    q.add_argument("--release-profile", action="store_true", help="the production profile: --allow-unadmitted is refused")
    q.add_argument("--out", required=True)
    sq = sub.add_parser("select-queue", help="the bounded queue of a made queue, with its own sealed admission manifest (V3-PK-001)")
    sq.add_argument("--queue", required=True, help="a queue made with make-queue (its <queue>.admission.json is read)")
    sq.add_argument("--out", required=True)
    sq.add_argument("--free-kb", type=int, help="free disk in KB: parts are kept while 9 x their bytes fit free space minus --headroom-gb")
    sq.add_argument("--headroom-gb", type=float, default=10.0)
    sq.add_argument("--max-parts", type=int, default=0)
    sq.add_argument("--min-bytes", type=int, default=0)
    sq.add_argument("--pick-smallest", action="store_true", help="a proof run: the smallest parts first")
    cq = sub.add_parser("check-queue", help="the worker's admission check alone (the queue against <queue>.admission.json), no store, no download")
    cq.add_argument("--queue", required=True)
    cq.add_argument("--admission")
    r = sub.add_parser("run")
    r.add_argument("--queue", required=True)
    r.add_argument("--stages", required=True)
    r.add_argument("--store", required=True, help="a local folder or s3://bucket/prefix, with /corpus/shared/ (for "
                   "--worker-class shared) or /corpus/private/ (tsai-only) in it")
    r.add_argument("--worker-class", required=True, choices=sorted(WORKER_CLASSES), help="the class of this worker "
                   "and store: every queue part must have it, or the run is refused")
    r.add_argument("--work", required=True, help="local scratch folder for downloads and stage outputs")
    r.add_argument("--admission", help="the admission manifest made with the queue (default: <queue>.admission.json): every queue entry must carry its digest (V2-PK-005)")
    r.add_argument("--pilot-ledger", help="the durable pilot ledger; kept native tokens of a PILOT part are charged in it against the dataset's token ceiling (V2-PK-006)")
    r.add_argument("--allow-unadmitted", action="store_true", help="TEST AND SAMPLE ONLY: run a queue with no admission digest")
    r.add_argument("--release-profile", action="store_true", help="the production profile: --allow-unadmitted is refused")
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
    r.add_argument("--adopt-allocation", action="store_true", help="V4-PK-009: write this queue's allocation record into a store that already holds finished "
                   "parts of the pack but no record (made before the fence). Only after checking they were numbered with this splitter policy and catalog")
    r.add_argument("--accept-unfingerprinted-done", action="store_true", help="reuse done markers that carry no fingerprint (written "
                   "before completion identity was recorded) without checking their source and stages; their output objects are still read back and checked")
    r.add_argument("--verify-ttl", type=float, default=DEFAULT_VERIFY_TTL, help="seconds a node-local verification receipt of a completed part is "
                   "trusted at restart (default 3600): workers on a node check each completed part's objects once, not once per worker")
    r.add_argument("--reverify", action="store_true", help="ignore the verification receipts: read every completed object back at start")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--stage-min-seconds", type=float, default=DEFAULT_STAGE_MIN_S, help="every stage may run at least this long (default 7200); the deadline is max(this, input bytes / --stage-min-bytes-per-s)")
    r.add_argument("--stage-min-bytes-per-s", type=float, default=DEFAULT_STAGE_MIN_BYTES_PER_S, help="the slowest input rate a healthy stage keeps (default 20000): sets the size-aware deadline")
    r.add_argument("--stage-stall-seconds", type=float, default=DEFAULT_STAGE_STALL_S, help="a stage whose log and output folder do not grow for this long is ended with its process group (default 1800)")
    r.add_argument("--show-commands", action="store_true", help="with --dry-run: also print every stage command for every part, with the folders filled in")
    a = ap.parse_args(argv)
    if a.cmd in ("make-queue", "run") and a.allow_unadmitted and a.release_profile:
        print("refused: --allow-unadmitted is refused under --release-profile (tests and samples only)", file=sys.stderr)
        return 2
    if a.cmd == "check-queue":
        try:
            manifest = load_admission(a.admission or str(a.queue) + ".admission.json")
            check_admission(read_queue(a.queue), manifest)
        except QueueRefused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        print(f"{a.queue}: {len(read_queue(a.queue))} parts match admission {manifest['digest'][:12]}")
        return 0
    if a.cmd == "select-queue":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
        import admission
        try:
            manifest = load_admission(str(a.queue) + ".admission.json")
            parts = read_queue(a.queue)
            check_admission(parts, manifest)
            keep, msg = select_parts(parts, a.free_kb, a.headroom_gb, a.max_parts, a.min_bytes, a.pick_smallest)
            print(msg)
            if not keep:
                raise QueueRefused("not enough free disk (or no part) for one part: numbers above")
            sub_m = admission.select_subset(manifest, keep)
            for p in keep:
                p["admission"] = sub_m["digest"]
            check_admission(keep, sub_m)
        except (QueueRefused, admission.AdmissionRefused) as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        write_queue_with_manifest(a.out, keep, sub_m)
        print(f"wrote {a.out}: {len(keep)} of {len(parts)} parts, admission {sub_m['digest'][:12]} (parent {manifest['digest'][:12]})")
        return 0
    if a.cmd == "make-queue":
        if a.sha256sums and not a.worker_class:
            ap.error("--sha256sums needs --worker-class")
        if a.source_list and a.worker_class:
            ap.error("--worker-class is for --sha256sums; with --source-list each pack's class comes from the source list")
        if a.source_list:
            for e in queue_report(a.source_list, a.pack, a.split_bytes):
                if e["kind"] != "parquet" or e["above_max"]:
                    print(f"queue report: pack {e['pack']} {e['kind']}: {e['files']} file(s), largest {e['max_bytes']:,} bytes ({e['max_path']})"
                          + (f", {e['above_max']} above --split-bytes" if e["kind"] == "parquet" else ": stays whole parts, never split"))
            if a.report_only:
                return 0
        try:
            other = []
            src_list, src_sources, manifest = a.source_list, a.sources, None
            if a.registry and not a.source_list:
                ap.error("--registry needs --source-list")
            if a.source_list and not a.allow_unadmitted:
                if not a.registry or not a.lanes:
                    raise QueueRefused("make-queue --source-list needs --registry and --lanes (the caps file): no admission, no queue "
                                       "(V2-PK-005; --allow-unadmitted is for tests and samples only)")
            if a.registry:
                src_list, src_sources, manifest = apply_registry(a.source_list, a.registry, a.pack, a.sources, a.out, a.lanes, a.pilot_ledger)
            elif a.sha256sums and not a.allow_unadmitted:
                raise QueueRefused("make-queue --sha256sums has no registry to admit its shards: it needs --allow-unadmitted (samples only)")
            places = None
            if manifest:
                places = canonical_places(a.allocation_catalog or DEFAULT_ALLOCATION_CATALOG, set(manifest["packs"]), a.split_bytes, a.piece_bytes)
            parts = (queue_from_sha256sums(a.sha256sums, a.worker_class, other) if a.sha256sums else
                     queue_from_source_list(src_list, a.pack, src_sources, a.split_bytes, None, a.piece_bytes, places=places))
            if a.lanes:
                add_lanes(parts, source_lanes(a.lanes))
            if manifest:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "registry"))
                import admission
                manifest = admission.seal(manifest, parts, allocation_identity(places, manifest["packs"], a.split_bytes, a.piece_bytes),
                                          {"registry_sha256": admission.file_sha256(a.registry), "caps_sha256": admission.file_sha256(a.lanes),
                                           "source_list_sha256": admission.file_sha256(a.source_list)})
                for p in parts:
                    p["admission"] = manifest["digest"]
                check_admission(parts, manifest)
            else:
                print("warning: --allow-unadmitted: this queue has no admission digest; a worker needs --allow-unadmitted too", file=sys.stderr)
        except QueueRefused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        write_queue_with_manifest(a.out, parts, manifest)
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
    if min(a.stage_min_seconds, a.stage_min_bytes_per_s, a.stage_stall_seconds) <= 0:
        ap.error("--stage-min-seconds, --stage-min-bytes-per-s and --stage-stall-seconds must be more than 0")
    spec_file = json.loads(Path(a.stages).read_text(encoding="utf-8"))
    stages = spec_file["stages"]
    try:
        upload = check_upload_allow(spec_file.get("upload"))
        skip = check_upload_allow(spec_file.get("skip"), "skip", required=False)
        check_worker_class(read_queue(a.queue), a.worker_class, a.store, known_workers())  # before the store is opened
        manifest = None
        if not a.allow_unadmitted:
            manifest = load_admission(a.admission or str(a.queue) + ".admission.json")
            check_admission(read_queue(a.queue), manifest)  # V2-PK-005: the worker's own check, before anything is claimed
            bind_pilot_ledger(manifest, a.pilot_ledger)  # V3-PK-004: the ledger is the one the queue was made with
        commit = a.script_commit or script_commit_of()  # the done markers pin it (T02 R1 condition 2)
        if not HEX40.fullmatch(commit):
            raise ScriptCommitError(f"--script-commit {commit!r} is not a 40-character lowercase hex commit")
        expected = expected_pins(PINS_FILE)  # Lab 6: a part that records another cleaner or tokenizer gets no done marker
    except (QueueRefused, UploadListError, ScriptCommitError, PinsMissing) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        dry_run(a.queue, stages, a.store, work=a.work, show_commands=a.show_commands, worker_class=a.worker_class, upload=upload, skip=skip)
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
    import signal

    def _on_term(signum, _frame):  # `stop`: end every stage's process group first, then leave (the claims expire, or the next worker takes them)
        kill_live_groups()
        raise SystemExit(128 + signum)
    for sg in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sg, _on_term)
    t0 = time.time()
    try:
        code = {"commit": commit, "bundle": code_bundle_digest()}  # once per worker (V2-LD-001)
        c = run(a.queue, open_store(a.store), stages, a.work, worker_class=a.worker_class, upload=upload, skip=skip, code=code,
                verify_ttl=0 if a.reverify else a.verify_ttl,
                record=lambda out: done_record(out, commit, expected), idle_shutdown=a.idle_shutdown, poll=a.poll, on_idle=a.on_idle, worker_id=a.worker_id,
                claim_ttl=a.claim_ttl, part_retries=a.part_retries, download_attempts=a.download_attempts,
                expected=expected, accept_unfingerprinted_done=a.accept_unfingerprinted_done, adopt_allocation=a.adopt_allocation, admission=manifest, pilot_ledger=a.pilot_ledger,
                stage_limits_cfg={"min_s": a.stage_min_seconds, "min_bytes_per_s": a.stage_min_bytes_per_s, "stall_s": a.stage_stall_seconds})
    except (QueueRefused, StorePinsRefused, StoreIdentityRefused, WorkerBusy) as e:  # a queue line of another class, a done marker of other pins or identity, or a busy work folder
        print(f"refused: {e}", file=sys.stderr)
        return 2
    held = ""
    if c.held:
        first = min(exp for _, exp in c.held.values())
        held = f" (the first claim expires {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(first))})"
    print(f"done {c['done']}, failed {c['failed']}, skipped (already done) {c['skipped']}, claimed by another worker "
          f"{c['claimed_elsewhere']}{held}; stage timeouts {c.get('timed_out', 0)}; {time.time() - t0:.1f} s")
    return 1 if c["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
