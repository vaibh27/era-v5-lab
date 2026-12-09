#!/usr/bin/env python3
"""test_stream_v1.py - CPU tests of stream_v1.py and check_shard_v1.py on tiny shards in a temporary folder (no network,
no AWS). Run from this folder:
    python3 test_stream_v1.py
"""
import ast
import base64
import contextlib
import csv
import errno
import fnmatch
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import unittest.mock
import urllib.error
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_shard_v1 as cs  # noqa: E402
import stream_v1 as sv  # noqa: E402

def _main(args):
    """sv.main with --allow-unadmitted on make-queue and run: these tests are about queue and run mechanics, with no registry
    (admission is tested in test_admission.py)."""
    args = list(args)
    if args and args[0] in ("make-queue", "run") and "--allow-unadmitted" not in args:
        args.append("--allow-unadmitted")
    return sv.main(args)


EOS = 130822
CHECK = [{"name": "check", "cmd": ["{python}", "-I", "{here}/check_shard_v1.py", "--in", "{in}", "--out", "{out}"]}]
# T02 R9: what the test stages may upload. check_shard_v1 copies its input shard to its output (those copies are refused,
# they are downloaded bytes), so only its report goes; REV writes each input file reversed, as <name>.rev.
UP = ["*.check.json", "*.rev"]
SKIP = ["*.bin", "*.idx.npy", "*.json"]  # the check stage's copies of the shard
REV = ("[pathlib.Path(sys.argv[2], f.name + '.rev').write_bytes(f.read_bytes()[::-1]) "
       "for f in pathlib.Path(sys.argv[1]).iterdir()]")
KNOWN = {"ind-xx-fw2": "shared", "pk": "shared"}  # the packs of the tests' own shards: not in the repository's source list
# run refuses a part whose pack is not in the source list, so the tests run with a copy of it plus KNOWN (setUpModule)
_run, _sources = sv.run, sv.DEFAULT_SOURCES
# T02 R1 condition 2: the done marker's pins come from the manifests that the last stage writes. The test stages above
# (check, rev, copy) write none, so their runs record no pins (NO_PINS), and main() gets the same stub and a fixed commit
# (setUpModule): the test checkout may have changes. DoneRecord tests the real done_record and script_commit_of.
# The stub records the pins main() expects, as a real part's manifests give them, so that the run's own done markers
# pass the done-marker pin check (#1502 follow-up) on its next pass.
_done_record, _script_commit_of = sv.done_record, sv.script_commit_of
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def NO_PINS(out):
    return {}


def setUpModule():
    sv.done_record = lambda out, script_commit, expected=None: {"pins": dict(expected or {})}
    sv.script_commit_of = lambda folder=sv.HERE: COMMIT
    sv.DEFAULT_SOURCES = write_sources(tempfile.mkdtemp(), {**sv.source_workers(_sources), **KNOWN})


def tearDownModule():
    shutil.rmtree(sv.DEFAULT_SOURCES.parent)
    sv.done_record, sv.script_commit_of, sv.DEFAULT_SOURCES = _done_record, _script_commit_of, _sources


def RUN(*a, **kw):
    """sv.run for a shared store (the tests' stores are under corpus/shared) with the test stages' upload list."""
    kw.setdefault("worker_class", "shared")
    kw.setdefault("upload", UP)
    kw.setdefault("skip", SKIP)
    kw.setdefault("record", NO_PINS)
    kw.setdefault("accept_unfingerprinted_done", True)  # a few tests write a done marker by hand; test_stream_publication.py tests the refusal
    return _run(*a, **kw)


ATTEMPT = re.compile(r"^(out/[^/]+)/[0-9a-f]{12}-\d{3}/")


def plain(key):
    """out/<part>/<attempt>/<rel> as out/<part>/<rel>: the attempt is unique to a process and a try (LD-001)."""
    return ATTEMPT.sub(r"\1/", key)


def write_shard(folder, sid, docs):
    """A shard-v1 shard of documents (lists of ids; EOS added): <sid>.json, .bin, .idx.npy."""
    toks = [t for d in docs for t in d + [EOS]]
    hdr = np.zeros(256, dtype="<i4")
    hdr[:3] = (cs.MAGIC, cs.VERSION, len(toks))
    (folder / f"{sid}.bin").write_bytes(hdr.tobytes() + np.array(toks, dtype="<u4").tobytes())
    np.save(folder / f"{sid}.idx.npy", np.cumsum([0] + [len(d) + 1 for d in docs]).astype(np.int64))
    m = {"shard_id": sid, "pack_id": sid.rsplit("-", 2)[0], "split": "train", "token_count": len(toks),
         "doc_count": len(docs), "eos_token_id": EOS, "payload_uri": f"{sid}.bin", "index_uri": f"{sid}.idx.npy",
         "payload_sha256": sv.sha256_file(folder / f"{sid}.bin"),
         "index_sha256": sv.sha256_file(folder / f"{sid}.idx.npy")}
    (folder / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")


def write_sources(folder, workers, name="source_list_v1.csv"):
    """A source list with only the columns make-queue reads: pack_id and worker."""
    p = Path(folder) / name
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "worker"])
        w.writeheader()
        for pack, worker in workers.items():
            w.writerow(dict(lane="x", pack_id=pack, worker=worker))
    return p


def write_files(folder, packs):
    """A file list (source_list_v1_files.csv shape) with one local file per pack; returns its path."""
    p = Path(folder) / "files.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
        w.writeheader()
        for pack in packs:
            d = f"text of {pack}\n".encode()
            src = Path(folder) / f"{pack}.txt"
            src.write_bytes(d)
            w.writerow(dict(lane="x", pack_id=pack, hub_id="h/x", revision="r", path=f"{pack}/rawfile.txt",
                            bytes=len(d), sha256=hashlib.sha256(d).hexdigest(), url=str(src)))
    return p


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = self.tmp / "src"
        (src / "shards").mkdir(parents=True)
        for i in range(3):
            write_shard(src / "shards", f"ind-xx-fw2-train-{i:06d}", [[5, 6, 7], [8] * (i + 1)])
        lines = [f"{sv.sha256_file(p)}  shards/{p.name}" for p in sorted((src / "shards").iterdir())]
        (src / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.parts = sv.queue_from_sha256sums(src, "shared", known=KNOWN)
        self.queue = self.tmp / "queue.jsonl"
        self.write_queue(self.parts)
        self.store = sv.LocalStore(self.tmp / "corpus" / "shared")
        self.work = self.tmp / "work"
        self.events = []

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_queue(self, parts):
        self.queue.write_text("".join(json.dumps(p) + "\n" for p in parts), encoding="utf-8")

    def run_once(self, **kw):
        kw.setdefault("idle_shutdown", 0)
        return RUN(self.queue, self.store, kw.pop("stages", CHECK), self.work, poll=0, log=self.log, **kw)

    def log(self, msg):
        self.events.append((time.monotonic(), msg))

    def done(self):
        return sorted(p.name for p in (self.tmp / "corpus" / "shared" / "done").glob("*.json"))


class Loop(Base):
    def test_every_part_done_verified_and_raw_deleted(self):
        self.assertEqual(len(self.parts), 3)
        self.assertEqual([len(p["files"]) for p in self.parts], [3, 3, 3])
        c = self.run_once()
        self.assertEqual(c, {"done": 3, "failed": 0, "skipped": 0, "claimed_elsewhere": 0})
        self.assertEqual(len(self.done()), 3)
        for p in self.parts:
            d = self.store.get_json(f"done/{p['part']}.json")
            self.assertEqual([o["key"].rsplit("/", 1)[1] for o in d["outputs"]], [f"{p['part']}.check.json"])
            # only the check report: the shard files in the stage's output are copies of the downloaded ones (T02 R9)
            for o in d["outputs"]:
                self.assertEqual(self.store.stat(o["key"]), (o["bytes"], o["sha256"]))
        self.assertEqual([p.name for p in self.work.iterdir() if p.name != ".worker-id"], [])  # raw and outputs deleted

    def test_restart_redoes_nothing(self):
        self.run_once()
        stamps = {p: p.stat().st_mtime_ns for p in (self.tmp / "corpus" / "shared").rglob("*") if p.is_file()}
        c = self.run_once()
        self.assertEqual(c, {"done": 0, "failed": 0, "skipped": 3, "claimed_elsewhere": 0})
        self.assertEqual(stamps, {p: p.stat().st_mtime_ns for p in (self.tmp / "corpus" / "shared").rglob("*") if p.is_file()})

    def test_killed_run_resumes(self):
        third = self.parts[2]["part"]

        def killer(url, dest):  # the process dies while it downloads the third part
            if third in url:
                raise KeyboardInterrupt
            sv.fetch(url, dest)
        with self.assertRaises(KeyboardInterrupt):
            self.run_once(fetcher=killer)
        self.assertEqual(len(self.done()), 2)
        c = self.run_once()  # no worker id given: the id kept in the work folder takes back its own claim at once
        self.assertEqual(c, {"done": 1, "failed": 0, "skipped": 2, "claimed_elsewhere": 0})
        self.assertEqual(self.store.get_json(f"state/{third}.json")["attempt"], 2)

    KILL_POINTS = ("after the claim", "during the download", "during stage 00-copy", "during stage 01-rev",
                   "during the upload", "after the upload is verified, before the done marker")

    def test_a_worker_killed_at_any_point_gives_the_same_output_when_run_again(self):
        """Lab 6, step 2: "Killing the worker in any stage and starting it again gives the same output." The worker stops
        (KeyboardInterrupt, as in the test above) at each KILL_POINT of the second of three parts, on a local store and
        on the S3 stub; the same command is run again on the same work folder. The stored outputs are byte-identical to
        a run that was never stopped, and so are the done markers, except "at" (the time the marker was written)."""
        m = write_manifests(self.tmp / "m")  # the last stage adds a part's manifests, so the done marker has its pins
        stages = [{"name": "copy", "cmd": ["{python}", "-I", "-c", "import shutil, sys; shutil.copytree(sys.argv[1], "
                                           "sys.argv[2], dirs_exist_ok=True)", "{in}", "{out}"]},
                  {"name": "rev", "cmd": ["{python}", "-I", "-c", "import pathlib, shutil, sys; " + REV + "; shutil."
                                          "copytree(sys.argv[3], sys.argv[2], dirs_exist_ok=True)", "{in}", "{out}", str(m)]}]
        pid = self.parts[1]["part"]
        real_acquire, real_run = sv.Claims.acquire, sv.run_stage_process

        def run(store, work, fetcher=sv.fetch):
            return RUN(self.queue, store, stages, work, upload=["*.rev", "*.json"], skip=[], fetcher=fetcher,
                       record=lambda out: _done_record(out, COMMIT, PINS), idle_shutdown=0, poll=0, log=lambda msg: None)

        def stored(store, fake):  # {key without the attempt: bytes} of the objects the done markers list, and {key: done marker without "at", attempt, worker}
            objs = ({k[len(store.prefix) + 1:]: v[0] for k, v in fake.objects.items()} if fake else
                    {p.relative_to(store.root).as_posix(): p.read_bytes() for p in store.root.rglob("*") if p.is_file()})
            marks = {k: json.loads(v) for k, v in objs.items() if k.startswith("done/")}
            listed = {o["key"] for m in marks.values() for o in m["outputs"]}  # objects of a killed attempt that no marker lists are orphans, not output
            return ({plain(k): v for k, v in objs.items() if k in listed},
                    {k: dict(m, at=None, attempt=None, worker=None, outputs=[dict(o, key=plain(o["key"])) for o in m["outputs"]])
                     for k, m in marks.items()})

        def stop_at(point, store, work):  # (patch, fetcher) that stop the worker at `point` of part pid
            def acquire(claims, p):
                got = real_acquire(claims, p)
                if p == pid:
                    raise KeyboardInterrupt
                return got

            def fetcher(url, dest):
                if pid in url:
                    Path(dest).write_bytes(Path(url).read_bytes()[:100])  # half a file on disk
                    raise KeyboardInterrupt
                sv.fetch(url, dest)

            def stage(cmd, log_path, stage_out, *a, **kw):
                out = work / pid / point.rsplit(" ", 1)[1]
                if str(out) == str(stage_out):  # {out} of this part's stage: it dies with half its output written
                    (out / "half.rev").write_bytes(b"half")
                    raise KeyboardInterrupt
                return real_run(cmd, log_path, stage_out, *a, **kw)
            uploads, real_put_file, real_put_json = [], store.put_file, store.put_json

            def put_file(key, path, sha):
                if key.startswith(f"out/{pid}/"):
                    uploads.append(key)
                    if len(uploads) == 2:  # the part's second file is stored half-written, then the worker stops
                        half = self.tmp / "half"
                        half.write_bytes(Path(path).read_bytes()[:10])
                        real_put_file(key, half, sv.sha256_file(half))
                        raise KeyboardInterrupt
                real_put_file(key, path, sha)

            real_put_if_absent = store.put_json_if_absent

            def put_json_if_absent(key, obj):  # the done marker is created with put-if-absent
                if key == f"done/{pid}.json":
                    self.assertTrue((work / pid).exists())  # V6-PK-002: the local copy is kept until the completion is published; the done marker is not yet written
                    raise KeyboardInterrupt
                return real_put_if_absent(key, obj)
            if point == "after the claim":
                return unittest.mock.patch.object(sv.Claims, "acquire", acquire), sv.fetch
            if point == "during the download":
                return contextlib.nullcontext(), fetcher
            if point.startswith("during stage"):
                return unittest.mock.patch.object(sv, "run_stage_process", stage), sv.fetch
            if point == "during the upload":
                return unittest.mock.patch.object(store, "put_file", put_file), sv.fetch
            return unittest.mock.patch.object(store, "put_json_if_absent", put_json_if_absent), sv.fetch
        for kind in ("local", "s3"):
            def new_store(name):
                fake = FakeS3() if kind == "s3" else None
                return (sv.S3Store(f"s3://b/corpus/shared/{name}", client=fake) if fake else
                        sv.LocalStore(self.tmp / kind / name / "corpus" / "shared"), fake)
            ref, ref_fake = new_store("ref")
            self.assertEqual(run(ref, self.tmp / kind / "ref-work")["done"], 3)
            want = stored(ref, ref_fake)
            self.assertEqual((len(want[0]), len(want[1])), (18, 3))  # 3 .rev files and 3 manifests a part
            for n, point in enumerate(self.KILL_POINTS):
                with self.subTest(store=kind, point=point):
                    store, fake = new_store(f"s{n}")
                    work = self.tmp / kind / f"work{n}"
                    patch, fetcher = stop_at(point, store, work)
                    with self.assertRaises(KeyboardInterrupt), patch:
                        run(store, work, fetcher)
                    self.assertFalse(store.exists(f"done/{pid}.json"))
                    c = run(store, work)
                    self.assertEqual((c["done"] + c["skipped"], c["failed"]), (3, 0))
                    self.assertEqual(stored(store, fake), want)

    def test_bad_sha256_fails_only_that_part(self):
        parts = json.loads(json.dumps(self.parts))
        parts[1]["files"][0]["sha256"] = "0" * 64
        self.write_queue(parts)
        c = self.run_once()
        self.assertEqual((c["done"], c["failed"]), (2, 1))
        st = self.store.get_json(f"state/{parts[1]['part']}.json")
        self.assertEqual(st["status"], "failed")
        self.assertIn("sha256", st["error"])
        self.assertFalse(self.store.exists(f"done/{parts[1]['part']}.json"))

    def test_failed_stage_deletes_raw_and_writes_no_done_marker(self):
        stages = [{"name": "boom", "cmd": ["{python}", "-c", "import sys; sys.exit(3)"]}]
        c = self.run_once(stages=stages)
        self.assertEqual((c["done"], c["failed"]), (0, 3))  # a failing stage is not tried again in this run
        self.assertEqual([self.store.get_json(f"state/{p['part']}.json")["attempt"] for p in self.parts], [1, 1, 1])
        left = sorted(p.name for p in (self.work / self.parts[0]["part"]).iterdir())
        self.assertEqual(left, ["00-boom.log"])  # given up: raw files and outputs deleted, the log named in the error kept
        self.assertIn("exited 3", self.store.get_json(f"state/{self.parts[0]['part']}.json")["error"])

    def test_next_download_overlaps_processing(self):
        starts = {}

        def timed(url, dest):
            starts.setdefault(Path(dest).parent.parent.name, time.monotonic())
            sv.fetch(url, dest)
        slow = [{"name": "slow", "cmd": ["{python}", "-c", "import shutil, sys, time; time.sleep(0.4); "
                                         "shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                                         "{in}", "{out}"]}] + CHECK
        self.run_once(fetcher=timed, stages=slow)
        done1 = next(t for t, m in self.events if m.startswith(f"done {self.parts[0]['part']}"))
        self.assertLess(starts[self.parts[1]["part"]], done1)  # part 2 started downloading before part 1 finished

    def test_stage_command_may_hold_braces(self):
        braces = [{"name": "json", "cmd": ["{python}", "-c", "import json, pathlib, sys; pathlib.Path(sys.argv[1], "
                                           "'n.json').write_text(json.dumps({'part': sys.argv[2]}))",
                                           "{out}", "{part}"]}]
        self.assertEqual(self.run_once(stages=braces, upload=["n.json"])["done"], 3)
        (found,) = (self.tmp / "corpus" / "shared" / "out" / self.parts[0]["part"]).glob("*/n.json")  # out/<part>/<attempt>/n.json
        self.assertEqual(json.loads(found.read_text()), {"part": self.parts[0]["part"]})

    def test_idle_shutdown_runs_on_idle(self):
        self.write_queue([])
        flag = self.tmp / "idle.flag"
        clock = iter(range(0, 1000, 10))
        c = RUN(self.queue, self.store, CHECK, self.work, idle_shutdown=30, poll=0, log=self.log,
                   clock=lambda: next(clock), sleep=lambda s: None,
                   on_idle=f"{sys.executable} -c \"open(r'{flag}', 'w').close()\"")
        self.assertEqual(c["done"], 0)
        self.assertTrue(flag.exists())

    def test_new_parts_are_picked_up(self):
        self.write_queue(self.parts[:1])
        calls = {"n": 0}

        def sleep(s):  # while idle, a second part is added to the queue
            calls["n"] += 1
            if calls["n"] == 1:
                self.write_queue(self.parts[:2])
        clock = iter(range(0, 1000, 1))
        c = RUN(self.queue, self.store, CHECK, self.work, idle_shutdown=5, poll=0, log=self.log,
                   clock=lambda: next(clock), sleep=sleep)
        self.assertEqual(c["done"], 2)


class Plan(Base):
    def test_dry_run_reads_and_writes_nothing(self):
        lines = []
        n = sv.dry_run(self.queue, CHECK, "s3://bucket/corpus/shared/x", log=lines.append, worker_class="shared",
                       upload=UP)
        self.assertEqual(n, 3)
        self.assertIn("3 parts", lines[0])
        self.assertIn(f"claim claims/{self.parts[0]['part']}.json first (conditional put, If-None-Match", lines[1])
        self.assertFalse((self.tmp / "corpus" / "shared").exists())

    def test_main_dry_run_and_make_queue(self):
        q = self.tmp / "q.jsonl"
        sources = write_sources(self.tmp, KNOWN)  # the tests' own pack is not in the repository's source list
        with unittest.mock.patch.object(sv, "DEFAULT_SOURCES", sources):
            self.assertEqual(_main(["make-queue", "--sha256sums", str(self.tmp / "src"), "--worker-class", "shared",
                                      "--out", str(q)]), 0)
        self.assertEqual(len(sv.read_queue(q)), 3)
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": CHECK, "upload": UP, "skip": SKIP}), encoding="utf-8")
        self.assertEqual(_main(["run", "--queue", str(q), "--stages", str(st), "--store", "s3://b/corpus/shared/p", "--worker-class", "shared",
                                  "--work", str(self.work), "--dry-run"]), 0)
        self.assertFalse(self.work.exists())

    def test_queue_from_source_list(self):
        p = self.tmp / "files.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256"])
            w.writeheader()
            w.writerow(dict(lane="indic", pack_id="ind-pa-fw2", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
                            path="data/pan_Guru/train/000_00000.parquet", bytes=10, sha256="ff"))
            w.writerow(dict(lane="indic", pack_id="ind-as-fw2", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
                            path="data/asm_Beng/train/000_00000.parquet", bytes=5, sha256="ee"))
        write_sources(self.tmp, {"ind-pa-fw2": "shared", "ind-as-fw2": "shared"})
        q = sv.queue_from_source_list(p, ["ind-pa-fw2"])
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["worker"], "shared")
        self.assertEqual(q[0]["files"][0]["url"], "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/abc/"
                                                  "data/pan_Guru/train/000_00000.parquet")

    def test_queue_from_source_list_takes_the_url_column(self):
        """T02 R2's file lists carry `url`; a source that is not on the Hub (HPLT) is fetched from it."""
        p = self.tmp / "files.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
            w.writeheader()
            w.writerow(dict(lane="indic", pack_id="ind-hi-hplt", hub_id="data.hplt-project.org/three/sorted",
                            revision="0c9f", path="hin_Deva/5_1.jsonl.zst", bytes=10, sha256="",
                            url="https://data.hplt-project.org/three/sorted/hin_Deva/5_1.jsonl.zst"))
        write_sources(self.tmp, {"ind-hi-hplt": "shared"})
        q = sv.queue_from_source_list(p, ["ind-hi-hplt"])
        self.assertEqual(q[0]["files"][0]["url"], "https://data.hplt-project.org/three/sorted/hin_Deva/5_1.jsonl.zst")
        self.assertEqual(q[0]["files"][0]["sha256"], "")

    def test_download_without_a_published_sha256_checks_bytes_only(self):
        src = self.tmp / "nosha.bin"
        src.write_bytes(b"0123456789")
        part = {"part": "p", "files": [{"name": "nosha.bin", "url": str(src), "bytes": 10, "sha256": ""}]}
        out = sv.download(part, self.tmp / "dl-nosha")
        self.assertEqual((out / "nosha.bin").read_bytes(), b"0123456789")
        self.assertEqual(sv.download(part, self.tmp / "dl-nosha"), out)  # complete already: kept
        bad = {"part": "p", "files": [{"name": "nosha.bin", "url": str(src), "bytes": 11, "sha256": ""}]}
        with self.assertRaises(ValueError):
            sv.download(bad, self.tmp / "dl-nosha-bad")


class Claim(Base):
    """{claim}: the part-claim-v1 file of the one source file of a part (clean_job.py --claim, #1385)."""

    def make_queue(self, rows):
        p = self.tmp / "claimfiles.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256"])
            w.writeheader()
            for pack, path, n in rows:
                w.writerow(dict(lane="x", pack_id=pack, hub_id="h/i", revision="r", path=path, bytes=n, sha256="ab" * 32))
        write_sources(self.tmp, {r[0]: "shared" for r in rows})
        return sv.queue_from_source_list(p)

    def raw_part(self, name, n_rows):
        import pyarrow as pa
        import pyarrow.parquet as pq
        raw = self.tmp / f"raw-{name}"
        raw.mkdir(exist_ok=True)
        pq.write_table(pa.table({"text": [f"doc {i}" for i in range(n_rows)]}), raw / name)
        return raw

    def test_the_queue_entry_has_pack_split_and_a_unique_claim_file(self):
        q = self.make_queue([("pk", "data/aaa_Latn/train/000_00000.parquet", 10), ("pk", "data/bbb_Latn/train/000_00000.parquet", 10), ("pk", "data/aaa_Latn/test/0000.parquet", 5), ("pk", "data/aaa_Latn/other/0000.parquet", 5)])
        self.assertEqual([(x["pack"], x.get("split"), x["claim_file"]) for x in q],
                         [("pk", "train", "data__aaa_Latn__train__000_00000.parquet"), ("pk", "train", "data__bbb_Latn__train__000_00000.parquet"),
                          ("pk", "heldout", "data__aaa_Latn__test__0000.parquet"), ("pk", None, "data__aaa_Latn__other__0000.parquet")])
        self.assertEqual(len({x["claim_file"] for x in q[:2]}), 2)   # the same file name in two folders of one pack stays apart
        self.assertEqual([x["part"] for x in sv.queue_from_source_list(self.tmp / "claimfiles.csv", None, 0)], [x["part"] for x in q])   # ids unchanged

    def test_claim_json_from_the_queue_entry_and_the_parquet_footer(self):
        q = self.make_queue([("pk", "data/aaa_Latn/train/000_00000.parquet", 10)])[0]
        raw = self.raw_part("000_00000.parquet", 7)
        q["files"][0]["bytes"] = (raw / "000_00000.parquet").stat().st_size
        path = sv.make_claim(q, raw, self.tmp / "w")
        claim = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(claim, {"schema": "part-claim-v1", "part": "train/pk/data__aaa_Latn__train__000_00000.parquet", "sha256": "ab" * 32,
                                 "bytes": q["files"][0]["bytes"], "rows": 7})

    def test_run_stages_fills_claim_only_when_a_stage_uses_it(self):
        q = self.make_queue([("pk", "data/aaa_Latn/train/000_00000.parquet", 10)])[0]
        raw = self.raw_part("000_00000.parquet", 3)
        q["files"][0]["bytes"] = (raw / "000_00000.parquet").stat().st_size
        copy = [{"name": "c", "cmd": ["{python}", "-c", "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2] + '/seen.json')", "{claim}", "{out}"]}]
        out = sv.run_stages(q, raw, self.tmp / "w1", copy)
        self.assertEqual(json.loads((out / "seen.json").read_text())["rows"], 3)
        plain = [{"name": "p", "cmd": ["{python}", "-c", "pass"]}]
        sv.run_stages(q, raw, self.tmp / "w2", plain)
        self.assertFalse((self.tmp / "w2" / "claim.json").exists())     # no {claim} in the stages: nothing written, nothing needed (pyarrow, split)

    def test_an_entry_without_a_split_is_refused_with_claim(self):
        q = self.make_queue([("pk", "data/aaa_Latn/other/0000.parquet", 10)])[0]
        raw = self.raw_part("0000.parquet", 2)
        with self.assertRaisesRegex(RuntimeError, "no pack, split and claim_file"):
            sv.make_claim(q, raw, self.tmp / "w4")

    def test_show_commands_gives_the_claim_path(self):
        q = self.make_queue([("pk", "data/aaa_Latn/train/000_00000.parquet", 10)])
        qp = self.tmp / "q.jsonl"
        qp.write_text("".join(json.dumps(x) + "\n" for x in q), encoding="utf-8")
        lines = []
        sv.dry_run(qp, [{"name": "c", "cmd": ["x", "--claim", "{claim}"]}], str(self.tmp / "corpus" / "shared" / "store"), log=lines.append, work=str(self.tmp / "w"), show_commands=True, worker_class="shared", upload=UP)
        self.assertTrue(any(l.strip().endswith("claim.json") for l in lines), lines)


class SubParts(Base):
    """Sub-parts: a big parquet file cut into runs of whole row groups (the bound on work lost when a worker is stopped), each its own part with its own claim."""

    def big_file(self, groups=6, rows_per=40, name="big.parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = self.tmp / "srcfiles" / name
        path.parent.mkdir(exist_ok=True)
        writer = None
        for g in range(groups):
            t = pa.table({"doc_id": [f"d{g}-{i}" for i in range(rows_per)], "text": [("x" * 200) + f" {g}-{i}" for i in range(rows_per)]})
            writer = writer or pq.ParquetWriter(path, t.schema)
            writer.write_table(t)
        writer.close()
        return path

    def csv(self, rows):
        p = self.tmp / "sub.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
            w.writeheader()
            for pack, path, n, url in rows:
                w.writerow(dict(lane="x", pack_id=pack, hub_id="h/i", revision="r", path=path, bytes=n, sha256=sv.sha256_file(Path(url)) if Path(url).is_file() else "", url=url))
        write_sources(self.tmp, {r[0]: "shared" for r in rows})
        return p

    def test_sub_parts_are_counted_after_the_split_over_all_sibling_lists(self):
        big = self.big_file(groups=6, rows_per=40, name="big.parquet"); small = self.big_file(groups=2, rows_per=10, name="small.parquet")
        sizes = [b for b, _ in sv.parquet_row_groups(str(big), big.stat().st_size)]
        limit = sum(sizes[:3]) + 1                                               # big -> 2 sub-parts of 3 row groups
        first = self.csv([("pk", "data/l/train/big.parquet", big.stat().st_size, str(big))])
        first.rename(self.tmp / "source_list_v1_files_a.csv")
        c = self.csv([("pk", "data/l/train/small.parquet", small.stat().st_size, str(small))])
        c.rename(self.tmp / "source_list_v1_files_b.csv")
        q = sv.queue_from_source_list(self.tmp / "source_list_v1_files_b.csv", None, None, limit)      # only list b is queued, but a comes first in the pack
        self.assertEqual([x["part"] for x in q], ["pk--data__l__train__small.parquet"])
        self.assertEqual((q[0]["first_shard"], q[0]["max_shards"]), (2 * 64, 64))                     # after the two sub-parts of list a's big file
        qa = sv.queue_from_source_list(self.tmp / "source_list_v1_files_a.csv", None, None, limit)
        self.assertEqual([(x["part"][-13:], x["first_shard"]) for x in qa], [("--rg0000-0002", 0), ("--rg0003-0005", 64)])
        self.assertEqual(len({x["first_shard"] for x in qa + q}), 3)

    def test_split_row_groups_is_greedy_and_never_empty(self):
        self.assertEqual(sv.split_row_groups([(10, 1)] * 5, 25), [(0, 1, 20, 2), (2, 3, 20, 2), (4, 4, 10, 1)])
        self.assertEqual(sv.split_row_groups([(50, 3), (10, 1)], 25), [(0, 0, 50, 3), (1, 1, 10, 1)])   # one row group above the maximum: a sub-part of its own
        self.assertEqual(sv.split_row_groups([], 25), [])

    def test_a_big_file_becomes_sub_parts_and_a_small_one_keeps_its_id(self):
        big = self.big_file()
        small = self.big_file(groups=1, name="small.parquet")
        sizes = sv.parquet_row_groups(str(big), big.stat().st_size)
        self.assertEqual([r for _, r in sizes], [40] * 6)
        limit = sum(b for b, _ in sizes[:2]) + 1     # two row groups per sub-part
        c = self.csv([("pk", "data/l/train/big.parquet", big.stat().st_size, str(big)), ("pk", "data/l/train/small.parquet", small.stat().st_size, str(small))])
        q = sv.queue_from_source_list(c, None, None, limit)
        ids = [x["part"] for x in q]
        self.assertEqual(ids, ["pk--data__l__train__big.parquet--rg0000-0001", "pk--data__l__train__big.parquet--rg0002-0003", "pk--data__l__train__big.parquet--rg0004-0005", "pk--data__l__train__small.parquet"])
        self.assertEqual([x["files"][0].get("row_groups") for x in q], [[0, 1], [2, 3], [4, 5], None])
        self.assertEqual(sum(x["files"][0]["rows"] for x in q[:3]), 240)
        self.assertEqual(q[0]["claim_file"], "data__l__train__big__rg0000-0001.parquet")
        self.assertEqual(q[0]["split_rule"]["max_bytes"], limit)
        self.assertNotIn("row_groups", q[3]["files"][0])
        self.assertEqual(len(set(x["claim_file"] for x in q)), 4)                       # one part name per upload
        self.assertEqual(sv.queue_from_source_list(c, None, None, limit), q)               # same list, same maximum: same ids
        self.assertEqual([x["part"] for x in sv.queue_from_source_list(c)], ["pk--data__l__train__big.parquet", "pk--data__l__train__small.parquet"])  # default: unchanged

    def test_download_extracts_only_the_row_groups_and_keeps_a_finished_file(self):
        import pyarrow.parquet as pq
        big = self.big_file()
        limit = sum(b for b, _ in sv.parquet_row_groups(str(big), big.stat().st_size)[:2]) + 1
        q = sv.queue_from_source_list(self.csv([("pk", "data/l/train/big.parquet", big.stat().st_size, str(big))]), None, None, limit)
        raw = sv.download(q[1], self.tmp / "dl")
        got = pq.read_table(raw / q[1]["files"][0]["name"])
        self.assertEqual(got.num_rows, 80)
        self.assertEqual(got.column("doc_id").to_pylist()[0], "d2-0")
        self.assertEqual(got.column("doc_id").to_pylist()[-1], "d3-39")
        before = (raw / q[1]["files"][0]["name"]).stat().st_mtime_ns
        sv.download(q[1], self.tmp / "dl")                                              # complete already: kept, not written again
        self.assertEqual((raw / q[1]["files"][0]["name"]).stat().st_mtime_ns, before)
        self.assertEqual(sorted(x.name for x in raw.iterdir()), [q[1]["files"][0]["name"]])   # no temp file left

    def test_the_claim_of_a_sub_part_is_of_the_extracted_file(self):
        big = self.big_file()
        limit = sum(b for b, _ in sv.parquet_row_groups(str(big), big.stat().st_size)[:2]) + 1
        q = sv.queue_from_source_list(self.csv([("pk", "data/l/train/big.parquet", big.stat().st_size, str(big))]), None, None, limit)[2]
        raw = sv.download(q, self.tmp / "dl2")
        claim = json.loads(sv.make_claim(q, raw, self.tmp / "w").read_text(encoding="utf-8"))
        local = raw / q["files"][0]["name"]
        self.assertEqual(claim, {"schema": "part-claim-v1", "part": "train/pk/data__l__train__big__rg0004-0005.parquet", "sha256": sv.sha256_file(local), "bytes": local.stat().st_size, "rows": 80})

    def test_the_report_lists_what_cannot_be_split(self):
        c = self.tmp / "rep.csv"
        with open(c, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256"])
            w.writeheader()
            for pack, path, n in [("a", "x/1.jsonl.zst", 50), ("a", "x/2.jsonl.zst", 900), ("b", "y/1.tar", 700), ("c", "z/1.parquet", 500), ("c", "z/2.parquet", 20)]:
                w.writerow(dict(lane="x", pack_id=pack, hub_id="h/i", revision="r", path=path, bytes=n, sha256=""))
        rep = sv.queue_report(c, None, 100)
        self.assertEqual([(e["pack"], e["kind"], e["files"], e["max_bytes"]) for e in rep if e["kind"] != "parquet"], [("a", ".jsonl.zst", 2, 900), ("b", ".tar", 1, 700)])
        par = next(e for e in rep if e["kind"] == "parquet")
        self.assertEqual((par["files"], par["above_max"]), (2, 1))

    def test_a_sub_part_killed_in_the_middle_restarts_cleanly_without_a_second_upload(self):
        big = self.big_file()
        limit = sum(b for b, _ in sv.parquet_row_groups(str(big), big.stat().st_size)[:3]) + 1   # two sub-parts of three row groups
        q = sv.queue_from_source_list(self.csv([("pk", "data/l/train/big.parquet", big.stat().st_size, str(big))]), None, None, limit)
        self.assertEqual(len(q), 2)
        self.write_queue(q)
        flag = self.tmp / "died-once"
        stage = [{"name": "c", "cmd": ["{python}", "-c",
                                       "import os, pathlib, sys\n"
                                       "if '--rg0003-0005' in sys.argv[1] and not os.path.exists(sys.argv[4][1:]):\n"
                                       "    open(sys.argv[4][1:], 'w').close(); sys.exit(9)\n"
                                       + REV,
                                       "{in}", "{out}", "die", "@" + str(flag)]}]  # "@": a path that does not exist yet must not change the stages' identity once it does
        first = self.run_once(stages=stage)                # the second sub-part's stage dies (killed in the middle): the first is done and uploaded
        self.assertEqual(first["done"], 1)
        self.assertEqual(self.done(), [f"{q[0]['part']}.json"])
        uploaded = sorted(str(p.relative_to(self.tmp / "corpus" / "shared")) for p in (self.tmp / "corpus" / "shared" / "out").rglob("*") if p.is_file())
        self.assertEqual([plain(u) for u in uploaded], [f"out/{q[0]['part']}/{q[0]['files'][0]['name']}.rev"])
        flag.write_text("")                                 # the next try is not killed
        second = self.run_once(stages=stage)
        self.assertEqual(second["done"], 1)                 # only the interrupted sub-part is done now; the finished one was not touched again
        self.assertEqual(second["skipped"] if "skipped" in second else 1, 1)
        self.assertEqual(self.done(), sorted(f"{x['part']}.json" for x in q))
        uploaded = sorted(str(p.relative_to(self.tmp / "corpus" / "shared")) for p in (self.tmp / "corpus" / "shared" / "out").rglob("*") if p.is_file())
        self.assertEqual(sorted(plain(u) for u in uploaded), sorted(f"out/{x['part']}/{x['files'][0]['name']}.rev" for x in q))   # one object per sub-part: no duplicate, no temp file


class Pieces(SubParts):
    """Byte pieces of a .txt or .jsonl file: cut at line ends, every line in exactly one piece, each piece its own part with its own block of shard numbers."""

    def text_file(self, name="t.txt", lines=None, newline_end=True):
        p = self.tmp / "srcfiles" / name
        p.parent.mkdir(exist_ok=True)
        lines = lines if lines is not None else [("line %d " % i) + "x" * (i * 7 % 41) for i in range(300)] + ["", "", "tail line"]
        p.write_bytes(("\n".join(lines) + ("\n" if newline_end else "")).encode("utf-8"))
        return p

    def test_the_pieces_tile_the_file_and_never_cut_a_line(self):
        for newline_end in (True, False):
            p = self.text_file(newline_end=newline_end, lines=["a" * n for n in (0, 1, 5, 200, 3, 0, 0, 77, 40, 9, 1000, 2)] + ["z"] * 40)
            data, size = p.read_bytes(), p.stat().st_size
            for mx in (1, 7, 64, 100, 513, 5000, size, size + 5):
                n = sv.piece_count(size, mx)
                got = []
                with open(p, "rb") as f:
                    for i in range(n):
                        a, b = sv.piece_bounds(f, size, i, mx)
                        self.assertTrue(a == 0 or data[a - 1:a] == b"\n", (mx, i, a))      # a piece starts at a line start
                        got.append((a, b))
                self.assertEqual(got[0][0], 0)
                self.assertEqual(got[-1][1], size)
                for (a1, b1), (a2, b2) in zip(got, got[1:]):
                    self.assertEqual(b1, a2)                                                  # tile: no gap, no overlap
                self.assertEqual(b"".join(data[a:b] for a, b in got), data)

    def test_the_lines_of_a_piece_are_the_lines_whose_first_byte_lies_in_its_range(self):
        p = self.text_file(lines=["w%d" % i * (i % 13 + 1) for i in range(400)])
        data, size, mx = p.read_bytes(), p.stat().st_size, 300
        starts, pos = [], 0
        for ln in data.split(b"\n")[:-1]:
            starts.append(pos); pos += len(ln) + 1
        with open(p, "rb") as f:
            for i in range(sv.piece_count(size, mx)):
                a, b = sv.piece_bounds(f, size, i, mx)
                owned = [x for x in starts if i * mx <= x < (i + 1) * mx]
                self.assertEqual([x for x in starts if a <= x < b], owned)

    def test_queue_has_one_part_per_piece_with_blocks_after_the_split_and_small_files_stay_whole(self):
        big, small = self.text_file("big.txt"), self.text_file("small.txt", lines=["a", "b"])
        pq_ = self.big_file(groups=2, rows_per=5, name="p.parquet")
        first = self.csv([("pk", "data/big.txt", big.stat().st_size, str(big)), ("pk", "data/p.parquet", pq_.stat().st_size, str(pq_))])
        first.rename(self.tmp / "source_list_v1_files_a.csv")
        c = self.csv([("pk", "data/small.txt", small.stat().st_size, str(small))])
        c.rename(self.tmp / "source_list_v1_files_b.csv")
        mx = big.stat().st_size // 3 + 1
        qa = sv.queue_from_source_list(self.tmp / "source_list_v1_files_a.csv", None, None, 0, None, mx)
        self.assertEqual([x["part"] for x in qa], [f"pk--data__big.txt--pc{k:06d}" for k in range(3)] + ["pk--data__p.parquet"])
        self.assertEqual([x["files"][0]["name"] for x in qa[:3]], [f"big__pc{k:06d}.txt" for k in range(3)])
        self.assertEqual([x["claim_file"] for x in qa[:3]], [f"data__big__pc{k:06d}.txt" for k in range(3)])
        self.assertEqual([x["piece"]["index"] for x in qa[:3]], [0, 1, 2]); self.assertEqual(qa[0]["piece"]["of"], 3)
        qb = sv.queue_from_source_list(self.tmp / "source_list_v1_files_b.csv", None, None, 0, None, mx)
        self.assertEqual([x["part"] for x in qb], ["pk--data__small.txt"])                    # below the piece size: one part, the old id
        self.assertEqual([x["first_shard"] for x in qa + qb], [0, 64, 128, 192, 256])        # the pieces come before list b's file in the pack
        self.assertEqual(sv.queue_from_source_list(self.tmp / "source_list_v1_files_a.csv", None, None, 0, None, 0)[0]["part"], "pk--data__big.txt")    # default: no pieces

    def test_download_extracts_only_the_piece_and_writes_piece_json_and_keeps_a_finished_file(self):
        big = self.text_file("big.txt"); mx = big.stat().st_size // 3 + 1
        q = sv.queue_from_source_list(self.csv([("pk", "data/big.txt", big.stat().st_size, str(big))]), None, None, 0, None, mx)
        raw = sv.download(q[1], self.tmp / "dl")
        info = json.loads((raw / "piece.json").read_text())
        data = big.read_bytes()
        self.assertEqual((raw / "big__pc000001.txt").read_bytes(), data[info["start"]:info["end"]])
        self.assertEqual((info["piece_index"], info["source_bytes"], info["source_path"]), (1, len(data), "data/big.txt"))
        before = (raw / "big__pc000001.txt").stat().st_mtime_ns
        sv.download(q[1], self.tmp / "dl")
        self.assertEqual((raw / "big__pc000001.txt").stat().st_mtime_ns, before)


class ClientErr(Exception):
    """What botocore's ClientError carries: response["Error"]["Code"]."""

    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    """The boto3 calls S3Store uses, in memory, with S3's ETags and conditional writes (IfNoneMatch, IfMatch)."""

    class Missing(Exception):
        response = {"Error": {"Code": "404"}}

    def __init__(self):
        self.objects = {}
        self.lock = threading.Lock()

    @staticmethod
    def etag(data):
        return '"' + hashlib.md5(data).hexdigest() + '"'

    def put_object(self, Bucket, Key, Body, ChecksumSHA256=None, IfNoneMatch=None, IfMatch=None):
        data = Body.read() if hasattr(Body, "read") else Body
        if ChecksumSHA256 and base64.b64encode(hashlib.sha256(data).digest()).decode() != ChecksumSHA256:
            raise ValueError("BadDigest")  # S3 refuses a body that does not match the checksum sent with it
        with self.lock:
            if IfNoneMatch == "*" and Key in self.objects:
                raise ClientErr("PreconditionFailed")
            if IfMatch is not None and Key not in self.objects:
                raise ClientErr("NoSuchKey")  # S3 answers 404 for a conditional overwrite of a key that is gone
            if IfMatch is not None and self.etag(self.objects[Key][0]) != IfMatch:
                raise ClientErr("PreconditionFailed")
            self.objects[Key] = (data, ChecksumSHA256)
        return {"ETag": self.etag(data)}

    def head_object(self, Bucket, Key, ChecksumMode=None):
        if Key not in self.objects:
            raise self.Missing()
        data, ck = self.objects[Key]
        return {"ContentLength": len(data), **({"ChecksumSHA256": ck} if ck and ChecksumMode else {})}

    def get_object(self, Bucket, Key):
        with self.lock:
            if Key not in self.objects:
                raise ClientErr("NoSuchKey")
            data = self.objects[Key][0]
        return {"Body": io.BytesIO(data), "ETag": self.etag(data)}


class S3(Base):
    def test_s3_store_end_to_end_with_a_stub_client(self):
        fake = FakeS3()
        self.store = sv.S3Store("s3://bucket/corpus/shared/run1", client=fake)
        c = self.run_once()
        self.assertEqual(c["done"], 3)
        self.assertTrue(all(k.startswith("corpus/shared/run1/") for k in fake.objects))
        key = next(k for k in fake.objects if k.endswith(".check.json"))
        self.assertEqual(self.store.stat(key[len("corpus/shared/run1/"):])[1], hashlib.sha256(fake.objects[key][0]).hexdigest())
        self.assertFalse(self.store.exists("done/nothing.json"))


# ---- download: a local http server with Range support and injected faults ---------------------------------------------
class Resource:
    """One path on the test server. `script` holds one fault per request, in order, then requests are served normally:
    {"drop": k} sends k body bytes and closes; {"status": n} answers n; {"range416": True}; {"cr_start": n} (a 206
    whose Content-Range starts at n); {"swap": data} serves this request, then changes the file to `data`."""

    def __init__(self, data):
        self.data, self.script, self.ignore_range = data, [], False
        self.requests, self.sent = [], 0


class Hub:
    def __init__(self):
        self.res, self.lock = {}, threading.Lock()
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                r = hub.res.get(self.path)
                if r is None:
                    return self.send_error(404)
                rng = self.headers.get("Range")
                with hub.lock:
                    r.requests.append(rng)
                    beh = r.script.pop(0) if r.script else {}
                if "status" in beh:
                    return self.send_error(beh["status"])
                data, start, code = r.data, 0, 200
                if rng and not r.ignore_range:
                    start, code = int(re.match(r"bytes=(\d+)-", rng).group(1)), 206
                    if start >= len(data) or beh.get("range416"):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        return self.end_headers()
                body = data[start:]
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                if code == 206:
                    self.send_header("Content-Range", f"bytes {beh.get('cr_start', start)}-{len(data) - 1}/{len(data)}")
                self.end_headers()
                n = beh.get("drop", len(body))
                self.wfile.write(body[:n])
                self.wfile.flush()
                with hub.lock:
                    r.sent += n
                    if "swap" in beh:
                        r.data = beh["swap"]
                # a short body: the handler returns and the connection closes

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.05), daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def add(self, path, data):
        self.res[path] = Resource(data)
        return self.base + path

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def blob(n, seed=1):
    return bytes((i * 31 + seed * 7) % 251 for i in range(n))


class Resume(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.hub = Hub()
        self.sleeps = []
        self.data = blob(300_000)
        self.url = self.hub.add("/f.bin", self.data)
        self.res = self.hub.res["/f.bin"]
        self.dest = self.tmp / "raw" / "f.bin"

    def tearDown(self):
        self.hub.close()
        shutil.rmtree(self.tmp)

    def get(self, expected=None, **kw):
        kw.setdefault("sleep", self.sleeps.append)
        kw.setdefault("backoff", 0.5)
        return sv.fetch_resumable(self.url, self.dest, len(self.data) if expected is None else expected, **kw)

    def test_resume_gives_the_same_bytes_with_range_from_the_right_offsets(self):
        self.res.script = [{"drop": 100_000}, {"drop": 50_000}]
        self.assertTrue(self.get())
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, [None, "bytes=100000-", "bytes=150000-"])
        self.assertEqual(self.res.sent, len(self.data))  # no byte was sent twice
        self.assertEqual(self.sleeps, [0.5, 0.5])  # each retry wrote bytes, so the wait starts again from the first

    def test_a_server_that_ignores_range_is_written_from_zero(self):
        self.res.ignore_range = True
        self.res.script = [{"drop": 1000}]
        self.get()
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, [None, "bytes=1000-"])

    def test_a_503_is_retried_with_a_growing_wait_capped(self):
        self.res.script = [{"status": 503}, {"status": 503}, {"status": 429}, {"status": 503}]
        self.get(max_backoff=1.5)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.sleeps, [0.5, 1.0, 1.5, 1.5])

    def test_a_404_fails_at_once_without_a_retry(self):
        self.res.script = [{"status": 404}]
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get()
        self.assertEqual(cm.exception.code, 404)
        self.assertEqual((len(self.res.requests), self.sleeps), (1, []))

    def test_tries_without_progress_run_out(self):
        self.res.script = [{"drop": 0}] * 10
        with self.assertRaisesRegex(RuntimeError, "no progress in 3 tries"):
            self.get(attempts=3)
        self.assertEqual(len(self.res.requests), 3)
        self.assertEqual(len(self.sleeps), 2)  # no wait after the last try

    def test_tries_that_make_progress_do_not_count(self):
        self.res.script = [{"drop": 70_000}] * 4  # 4 failures, but each wrote bytes; only 2 no-progress tries allowed
        self.get(attempts=2)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(len(self.res.requests), 5)

    def test_416_for_a_partial_file_restarts_it(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(b"x" * 1000)  # not a prefix of the server's file
        self.res.script = [{"range416": True}]
        self.get()
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, ["bytes=1000-", None])

    def test_416_that_says_the_file_is_whole_is_complete(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data)
        self.get(expected=len(self.data) + 7)  # a listed size that is wrong: the server's 416 says what is on disk is all
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual((len(self.res.requests), self.sleeps), (1, []))

    def test_a_206_that_starts_in_the_wrong_place_restarts_the_file(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data[:1000])
        self.res.script = [{"cr_start": 0}]
        self.get()
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, ["bytes=1000-", None])

    def test_a_longer_file_on_disk_than_listed_is_started_again(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data + b"junk")
        self.get()
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, [None])

    def part(self, data):
        return {"part": "p", "worker": "shared", "files": [{"name": "f.bin", "url": self.url, "bytes": len(data),
                                        "sha256": hashlib.sha256(data).hexdigest()}]}

    def test_sha_mismatch_after_a_resume_fetches_once_more_from_zero(self):
        other = blob(len(self.data), seed=2)  # the server's file changes between the two requests
        self.res.script = [{"drop": 100_000, "swap": other}]
        sv.download(self.part(other), self.tmp / "raw", sleep=self.sleeps.append, backoff=0.5)
        self.assertEqual(self.dest.read_bytes(), other)
        self.assertEqual(self.res.requests, [None, "bytes=100000-", None])

    def test_sha_mismatch_without_a_resume_is_an_error_at_once(self):
        part = self.part(self.data)
        part["files"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sha256"):
            sv.download(part, self.tmp / "raw", sleep=self.sleeps.append)
        self.assertEqual(len(self.res.requests), 1)

    def test_a_restart_continues_the_partial_raw_file(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data[:120_000])  # what a killed process left
        sv.download(self.part(self.data), self.tmp / "raw")
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, ["bytes=120000-"])
        self.assertEqual(self.res.sent, len(self.data) - 120_000)

    def test_a_complete_raw_file_is_not_fetched_again(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(self.data)
        sv.download(self.part(self.data), self.tmp / "raw")
        self.assertEqual(self.res.requests, [])

    def test_a_complete_raw_file_with_the_wrong_content_is_fetched_from_zero(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.write_bytes(b"z" * len(self.data))
        sv.download(self.part(self.data), self.tmp / "raw")
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.res.requests, [None])

    def test_a_restart_keeps_raw_and_drops_stage_output(self):
        store = sv.LocalStore(self.tmp / "corpus" / "shared")
        work = self.tmp / "work"
        (work / "p" / "raw").mkdir(parents=True)
        (work / "p" / "raw" / "f.bin").write_bytes(self.data[:5000])
        (work / "p" / "00-check").mkdir()
        (work / "p" / "00-check.log").write_text("old")
        raw = sv._download_state(self.part(self.data), work, store, sv.fetch)
        self.assertEqual((raw / "f.bin").read_bytes(), self.data)
        self.assertEqual(sorted(x.name for x in (work / "p").iterdir()), ["raw"])
        self.assertEqual(self.res.requests, ["bytes=5000-"])

    def test_network_read_errors_of_any_kind_are_retried_with_the_right_range(self):
        data, calls = self.data, []
        faults = [(len(data) // 2, ssl.SSLEOFError(8, "EOF occurred in violation of protocol")),
                  (3 * len(data) // 4, OSError(errno.ENETRESET, "Network dropped connection on reset")),
                  (None, None)]

        class Resp:
            def __init__(self, start, cut, err):
                self.pos, self.cut, self.err = start, cut, err
                self.status = 206 if start else 200
                self.headers = {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"} if start else {}

            def read(self, n):
                if self.cut is not None and self.pos >= self.cut:
                    raise self.err
                end = min(self.pos + n, len(data) if self.cut is None else self.cut)
                b, self.pos = data[self.pos:end], end
                return b

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        def opener(req, timeout):
            rng = req.get_header("Range")
            calls.append(rng)
            cut, err = faults[len(calls) - 1]
            return Resp(int(rng.split("=")[1].rstrip("-")) if rng else 0, cut, err)
        self.get(opener=opener)
        self.assertEqual(self.dest.read_bytes(), data)
        self.assertEqual(calls, [None, f"bytes={len(data) // 2}-", f"bytes={3 * len(data) // 4}-"])
        self.assertEqual(len(self.sleeps), 2)

    def test_a_disk_error_is_not_retried(self):
        self.dest.parent.mkdir(parents=True)
        self.dest.mkdir()  # opening the destination for writing fails: not a network error
        with self.assertRaises(OSError):
            self.get()
        self.assertEqual(self.sleeps, [])


class RunWithDownloads(unittest.TestCase):
    """run() over http parts: one failing download does not fail the run."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.hub = Hub()
        self.store = sv.LocalStore(self.tmp / "corpus" / "shared")
        self.work = self.tmp / "work"
        self.queue = self.tmp / "q.jsonl"
        self.parts = []
        for i in range(3):
            d = blob(5000, seed=i + 3)
            url = self.hub.add(f"/p{i}.bin", d)
            self.parts.append({"part": f"ind-xx-fw2--p{i}", "worker": "shared", "files": [{"name": "d.bin", "url": url, "bytes": len(d),
                                                           "sha256": hashlib.sha256(d).hexdigest()}]})
        self.queue.write_text("".join(json.dumps(p) + "\n" for p in self.parts), encoding="utf-8")
        self.events = []
        self.copy = [{"name": "copy", "cmd": ["{python}", "-c", "import pathlib, sys; " + REV,
                                              "{in}", "{out}"]}]

    def tearDown(self):
        self.hub.close()
        shutil.rmtree(self.tmp)

    def run_(self, **kw):
        kw.setdefault("download_opts", {"sleep": lambda s: None, "backoff": 0})
        return RUN(self.queue, self.store, self.copy, self.work, idle_shutdown=0, poll=0, log=self.events.append, **kw)

    def test_a_download_that_keeps_failing_fails_only_its_part_after_the_retries(self):
        self.hub.res["/p1.bin"].script = [{"status": 404}] * 10
        c = self.run_(part_retries=2)
        self.assertEqual(c, {"done": 2, "failed": 1, "skipped": 0, "claimed_elsewhere": 0})
        self.assertEqual(len(self.hub.res["/p1.bin"].requests), 3)  # 1 try and 2 retries
        st = self.store.get_json("state/ind-xx-fw2--p1.json")
        self.assertEqual((st["status"], st["attempt"]), ("failed", 3))
        self.assertFalse(self.store.exists("done/ind-xx-fw2--p1.json"))
        self.assertEqual(self.store.get_json("claims/ind-xx-fw2--p1.json")["status"], "released")  # given up: another worker may try

    def test_a_part_that_fails_once_and_then_works_ends_done(self):
        self.hub.res["/p0.bin"].script = [{"status": 404}]
        c = self.run_(part_retries=2)
        self.assertEqual(c, {"done": 3, "failed": 0, "skipped": 0, "claimed_elsewhere": 0})
        self.assertEqual(self.store.get_json("state/ind-xx-fw2--p0.json")["attempt"], 2)
        # the retry came after the other parts
        order = [m.split()[1].rstrip(":") for m in self.events if m.startswith("done ")]
        self.assertEqual(order, ["ind-xx-fw2--p1", "ind-xx-fw2--p2", "ind-xx-fw2--p0"])

    def test_part_retries_zero_drops_the_part_at_once(self):
        self.hub.res["/p2.bin"].script = [{"status": 404}]
        c = self.run_(part_retries=0)
        self.assertEqual((c["done"], c["failed"]), (2, 1))
        self.assertEqual(len(self.hub.res["/p2.bin"].requests), 1)

    def test_flaky_connections_still_finish_every_part(self):
        for r in self.hub.res.values():
            r.script = [{"drop": 1200}, {"status": 503}, {"drop": 800}]
        self.assertEqual(self.run_()["done"], 3)

    def test_download_attempts_reaches_the_download(self):
        self.hub.res["/p0.bin"].script = [{"drop": 0}] * 20
        c = self.run_(download_attempts=2, part_retries=0)
        self.assertEqual((c["done"], c["failed"]), (2, 1))
        self.assertEqual(len(self.hub.res["/p0.bin"].requests), 2)


# ---- claims ---------------------------------------------------------------------------------------------------------
class ClaimsTests:
    """Run on a LocalStore and on an S3Store over the stub client (below)."""

    def make_store(self):
        raise NotImplementedError

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = self.make_store()
        self.t = [1000.0]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def claims(self, worker, ttl=100):
        return sv.Claims(self.store, worker, ttl, wall=lambda: self.t[0])

    def test_put_if_absent_twice_the_second_is_false(self):
        self.assertTrue(self.store.put_json_if_absent("claims/a.json", {"n": 1}))
        self.assertFalse(self.store.put_json_if_absent("claims/a.json", {"n": 2}))
        self.assertEqual(self.store.get_json_etag("claims/a.json")[0], {"n": 1})

    def test_missing_key_has_no_etag(self):
        self.assertEqual(self.store.get_json_etag("claims/none.json"), (None, None))

    def test_replace_with_a_stale_etag_is_false(self):
        self.store.put_json_if_absent("k.json", {"n": 1})
        _, e1 = self.store.get_json_etag("k.json")
        self.assertTrue(self.store.replace_json_if("k.json", {"n": 2}, e1))
        self.assertFalse(self.store.replace_json_if("k.json", {"n": 3}, e1))  # e1 is stale now
        self.assertEqual(self.store.get_json_etag("k.json")[0], {"n": 2})
        self.assertFalse(self.store.replace_json_if("gone.json", {"n": 1}, e1))

    def test_one_of_many_racing_replacements_wins(self):
        self.store.put_json_if_absent("k.json", {"n": 0})
        _, etag = self.store.get_json_etag("k.json")
        wins, barrier = [], threading.Barrier(8)

        def go(i):
            barrier.wait()
            wins.append(self.store.replace_json_if("k.json", {"n": i + 1}, etag))
        ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sum(bool(w) for w in wins), 1)

    def test_one_of_many_racing_creations_wins(self):
        wins, barrier = [], threading.Barrier(8)

        def go(i):
            barrier.wait()
            wins.append(self.store.put_json_if_absent("k.json", {"n": i}))
        ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sum(bool(w) for w in wins), 1)

    def test_a_live_claim_of_another_worker_is_not_taken(self):
        self.assertTrue(self.claims("a").acquire("p"))
        self.assertFalse(self.claims("b").acquire("p"))
        obj = self.store.get_json("claims/p.json")
        self.assertEqual((obj["worker"], obj["status"], obj["expires"], obj["part"]), ("a", "claimed", 1100, "p"))
        self.assertRegex(obj["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_an_expired_claim_is_taken_over(self):
        self.assertTrue(self.claims("a").acquire("p"))
        self.t[0] = 1100.5
        self.assertTrue(self.claims("b").acquire("p"))
        self.assertEqual(self.store.get_json("claims/p.json")["worker"], "b")

    def test_a_released_claim_is_taken_over(self):
        a = self.claims("a")
        a.acquire("p")
        a.release("p")
        self.assertEqual(self.store.get_json("claims/p.json")["status"], "released")
        self.assertTrue(self.claims("b").acquire("p"))

    def test_the_same_worker_id_takes_back_its_own_claim(self):
        self.assertTrue(self.claims("a").acquire("p"))
        self.assertTrue(self.claims("a").acquire("p"))  # a new process with the same id
        self.assertFalse(self.claims("b").acquire("p"))

    def test_renew_pushes_the_expiry_and_fails_after_a_takeover(self):
        a = self.claims("a")
        a.acquire("p")
        self.t[0] = 1050
        self.assertTrue(a.renew("p"))
        self.assertEqual(self.store.get_json("claims/p.json")["expires"], 1150)
        self.t[0] = 1200  # a's claim ran out and b takes it
        self.assertTrue(self.claims("b").acquire("p"))
        self.assertFalse(a.renew("p"))
        a.release("p")  # not ours: does nothing
        self.assertEqual(self.store.get_json("claims/p.json")["worker"], "b")
        self.assertEqual(self.store.get_json("claims/p.json")["status"], "claimed")

    def test_two_claimants_race_for_an_expired_claim_one_wins(self):
        self.claims("a").acquire("p")
        self.t[0] = 5000
        res, barrier = [], threading.Barrier(2)

        def go(w):
            c = self.claims(w)
            barrier.wait()
            res.append(c.acquire("p"))
        ts = [threading.Thread(target=go, args=(w,)) for w in "bc"]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(res), [False, True])

    # -- inside run() --
    def shard_parts(self, n=3):
        src = self.tmp / "src"
        (src / "shards").mkdir(parents=True)
        for i in range(n):
            write_shard(src / "shards", f"ind-xx-fw2-train-{i:06d}", [[5, 6, 7], [8] * (i + 1)])
        lines = [f"{sv.sha256_file(p)}  shards/{p.name}" for p in sorted((src / "shards").iterdir())]
        (src / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        parts = sv.queue_from_sha256sums(src, "shared", known=KNOWN)
        q = self.tmp / "queue.jsonl"
        q.write_text("".join(json.dumps(p) + "\n" for p in parts), encoding="utf-8")
        return parts, q

    def test_a_part_with_a_done_marker_is_skipped_before_any_claim(self):
        parts, q = self.shard_parts()
        self.store.put_json(f"done/{parts[0]['part']}.json", {"part": parts[0]["part"]})
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None)
        self.assertEqual((c["done"], c["skipped"]), (2, 1))
        self.assertEqual(self.store.get_json_etag(f"claims/{parts[0]['part']}.json"), (None, None))

    def test_a_part_claimed_by_a_live_worker_is_left_alone(self):
        parts, q = self.shard_parts()
        self.assertTrue(sv.Claims(self.store, "other", 3600).acquire(parts[1]["part"]))
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        self.assertEqual(c, {"done": 2, "failed": 0, "skipped": 0, "claimed_elsewhere": 1})
        self.assertFalse(self.store.exists(f"done/{parts[1]['part']}.json"))
        self.assertEqual(self.store.get_json_etag(f"state/{parts[1]['part']}.json"), (None, None))  # no state written
        self.assertEqual(self.store.get_json(f"claims/{parts[1]['part']}.json")["worker"], "other")

    def test_a_claim_that_expired_is_taken_by_run(self):
        parts, q = self.shard_parts()
        sv.Claims(self.store, "other", -5).acquire(parts[1]["part"])  # already expired
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        self.assertEqual((c["done"], c["claimed_elsewhere"]), (3, 0))

    def test_when_the_claim_is_lost_the_part_is_dropped_without_upload_or_done_marker(self):
        parts, q = self.shard_parts()
        target = parts[0]["part"]
        store, events = self.store, []

        def fetcher(url, dest):  # another worker takes the claim while this one downloads the first part
            sv.fetch(url, dest)
            if Path(dest).parent.parent.name == target:
                obj, etag = store.get_json_etag(f"claims/{target}.json")
                self.assertTrue(store.replace_json_if(f"claims/{target}.json", dict(obj, worker="thief", expires=2 ** 40),
                                                      etag))
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=events.append, worker_id="me",
                   fetcher=fetcher)
        self.assertEqual(c, {"done": 2, "failed": 0, "skipped": 0, "claimed_elsewhere": 1})
        self.assertFalse(self.store.exists(f"done/{target}.json"))
        self.assertEqual(self.store.get_json(f"state/{target}.json")["status"], "downloading")  # nothing after the loss
        self.assertFalse((self.tmp / "work" / target).exists())  # the raw files are removed
        self.assertEqual(self.store.get_json(f"claims/{target}.json")["worker"], "thief")
        self.assertTrue(any("another worker" in m and target in m for m in events))

    def test_when_the_claim_is_lost_during_the_stages_nothing_is_uploaded(self):
        parts, q = self.shard_parts(1)
        target, store = parts[0]["part"], self.store
        stolen = []

        def steal(*args):  # the stage runs; the claim is taken during it (a stage command cannot reach the store)
            obj, etag = store.get_json_etag(f"claims/{target}.json")
            store.replace_json_if(f"claims/{target}.json", dict(obj, worker="thief", expires=2 ** 40), etag)
            stolen.append(1)
        orig = sv.run_stages

        def stages(*a, **k):
            r = orig(*a, **k)
            steal()
            return r
        sv.run_stages = stages
        try:
            c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None,
                       worker_id="me")
        finally:
            sv.run_stages = orig
        self.assertEqual(stolen, [1])
        self.assertEqual((c["done"], c["failed"], c["claimed_elsewhere"]), (0, 0, 1))
        self.assertFalse(self.store.exists(f"done/{target}.json"))
        self.assertFalse(self.store.exists(f"out/{target}/{target}.json"))
        self.assertEqual(self.store.get_json(f"state/{target}.json")["status"], "downloaded")
        self.assertFalse((self.tmp / "work" / target).exists())  # raw files and stage outputs are removed

    def test_a_failed_download_keeps_its_claim_until_the_last_try_then_releases_it(self):
        parts, q = self.shard_parts(1)
        seen = []
        store, pid = self.store, parts[0]["part"]

        def fetcher(url, dest):
            seen.append(store.get_json(f"claims/{pid}.json")["status"])  # at each try the part is claimed by us
            raise OSError("link down")
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me",
                   part_retries=1, fetcher=fetcher)
        self.assertEqual((c["done"], c["failed"]), (0, 1))
        self.assertEqual(seen, ["claimed", "claimed"])
        self.assertEqual(self.store.get_json(f"claims/{pid}.json")["status"], "released")
        self.assertEqual(self.store.get_json(f"state/{pid}.json")["attempt"], 2)

    def test_a_failing_stage_is_failed_at_once_and_its_claim_released(self):
        parts, q = self.shard_parts(1)
        bad = [{"name": "boom", "cmd": ["{python}", "-c", "import sys; sys.exit(3)"]}]
        c = RUN(q, self.store, bad, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        self.assertEqual((c["done"], c["failed"]), (0, 1))
        self.assertEqual(self.store.get_json(f"state/{parts[0]['part']}.json")["attempt"], 1)
        self.assertEqual(self.store.get_json(f"claims/{parts[0]['part']}.json")["status"], "released")

    def test_renewals_before_the_stages_and_one_right_before_the_done_marker(self):
        parts, q = self.shard_parts(2)
        ops = []
        real_replace, real_put, real_pia = self.store.replace_json_if, self.store.put_json, self.store.put_json_if_absent
        self.store.replace_json_if = lambda key, obj, etag: ops.append(("claim", key)) or real_replace(key, obj, etag)
        self.store.put_json = lambda key, obj: ops.append(("put", key)) or real_put(key, obj)
        # the done marker is created with put-if-absent (LD-001): one winner
        self.store.put_json_if_absent = lambda key, obj: (ops.append(("put", key)) if key.startswith("done/") else None) or real_pia(key, obj)
        RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        for p in parts:
            mine = [o for o in ops if p["part"] in o[1]]
            i = mine.index(("put", f"done/{p['part']}.json"))
            self.assertEqual(mine[i - 1], ("claim", f"claims/{p['part']}.json"))  # exactly one, right before
            self.assertEqual(mine[i - 2], ("put", f"state/{p['part']}.json"))  # not a second one next to it
            # downloaded, start (picked up after the prefetch), processed/before upload, before the done marker
            self.assertEqual(sum(1 for o in mine if o[0] == "claim"), 4)

    def test_a_claim_lost_after_the_upload_removes_the_local_files_and_writes_no_done_marker(self):
        parts, q = self.shard_parts(1)
        target, store, orig = parts[0]["part"], self.store, sv.upload_verified

        def upload(part, out, st, keep_going=None, **kw):
            r = orig(part, out, st, keep_going, **kw)
            obj, etag = st.get_json_etag(f"claims/{target}.json")
            st.replace_json_if(f"claims/{target}.json", dict(obj, worker="thief", expires=2 ** 40), etag)
            return r
        sv.upload_verified = upload
        try:
            c = RUN(q, store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        finally:
            sv.upload_verified = orig
        self.assertEqual((c["done"], c["failed"], c["claimed_elsewhere"]), (0, 0, 1))
        self.assertFalse(store.exists(f"done/{target}.json"))
        self.assertEqual(store.get_json(f"state/{target}.json")["status"], "uploaded")  # the outputs are in the store
        self.assertFalse((self.tmp / "work" / target).exists())

    def test_a_stale_file_in_raw_is_not_fed_to_the_stages(self):
        parts, q = self.shard_parts(1)
        pid = parts[0]["part"]
        raw = self.tmp / "work" / pid / "raw"
        raw.mkdir(parents=True)
        (raw / "old-name.bin").write_bytes(b"left by an earlier queue entry")
        (raw / "stray-dir").mkdir()
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me")
        self.assertEqual(c["done"], 1)
        keys = [o["key"] for o in self.store.get_json(f"done/{pid}.json")["outputs"]]
        self.assertEqual(len(keys), 1)  # the check report
        left = self.store.get_json(f"state/{pid}.json")["left_out"]
        self.assertEqual(len(left), 3)  # the shard's three files, copied by the check stage
        self.assertFalse(any("old-name" in k or "stray" in k for k in keys + left))

    def flaky_claims(self, bad, fails):
        real, calls = self.store.put_json_if_absent, []

        def flaky(key, obj):
            if key == f"claims/{bad}.json":
                calls.append(key)
                if len(calls) <= fails:
                    raise RuntimeError("SlowDown (simulated 503 on the claim PUT)")
            return real(key, obj)
        self.store.put_json_if_absent = flaky
        return calls

    def test_an_error_in_the_claim_step_writes_no_state_and_is_not_a_failure(self):
        parts, q = self.shard_parts(2)
        bad = parts[1]["part"]
        calls = self.flaky_claims(bad, 99)
        logs = []
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=logs.append, worker_id="me",
                   part_retries=0)
        self.assertEqual((c["done"], c["failed"]), (1, 0))
        self.assertEqual(self.store.get_json_etag(f"state/{bad}.json"), (None, None))
        self.assertTrue(any(f"could not claim {bad}" in m for m in logs))

    def test_the_claim_step_is_asked_again_but_only_so_often(self):
        parts, q = self.shard_parts(2)
        calls = self.flaky_claims(parts[1]["part"], 99)
        ticks = iter(range(0, 10 ** 6, 1))
        logs = []
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=1000, poll=0, log=logs.append,
                   worker_id="me", clock=lambda: next(ticks), sleep=lambda s: None)
        self.assertEqual(len(calls), sv.CLAIM_ERROR_LIMIT)  # then the run stops asking, and the idle stop comes
        self.assertEqual((c["done"], c["failed"]), (1, 1))  # a part that cannot be claimed counts as failed
        self.assertEqual(self.store.get_json_etag(f"state/{parts[1]['part']}.json"), (None, None))  # and has no state
        self.assertTrue(any(m.startswith(f"FAILED to claim {parts[1]['part']}") for m in logs))

    def test_a_claim_step_that_recovers_is_done_on_the_next_pass(self):
        parts, q = self.shard_parts(2)
        self.flaky_claims(parts[1]["part"], 1)
        ticks = iter(range(0, 10 ** 6, 1))
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=5, poll=0, log=lambda m: None,
                   worker_id="me", clock=lambda: next(ticks), sleep=lambda s: None)
        self.assertEqual((c["done"], c["failed"]), (2, 0))

    def test_claimed_elsewhere_is_what_is_held_by_others_at_exit(self):
        parts, q = self.shard_parts(5)
        names = [p["part"] for p in parts]
        self.store.put_json(f"done/{names[0]}.json", {"part": names[0]})  # done before: skipped
        sv.Claims(self.store, "other", 3600).acquire(names[1])  # held by another worker
        bad = json.loads(json.dumps(parts))
        bad[2]["files"][0]["sha256"] = "0" * 64  # fails
        q.write_text("".join(json.dumps(p) + "\n" for p in bad), encoding="utf-8")
        logs = []
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, log=logs.append, worker_id="me",
                   part_retries=0)
        self.assertEqual(c, {"done": 2, "failed": 1, "skipped": 1, "claimed_elsewhere": 1})
        self.assertLessEqual(sum(c.values()), 5)
        self.assertEqual(list(c.held), [names[1]])
        line = next(m for m in logs if m.startswith("not done, held by another worker"))
        self.assertIn(names[1], line)
        self.assertRegex(line, r"claim expires \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ, in \d+ s")

    def test_a_claim_that_runs_out_while_the_run_waits_is_taken_over(self):
        parts, q = self.shard_parts(1)
        # a claim of another worker that runs out while this run is idle: the next pass takes the part over
        sv.Claims(self.store, "other", 0.2).acquire(parts[0]["part"])
        logs = []
        ticks = iter(range(0, 10 ** 6, 1))
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=3, poll=0, log=logs.append, worker_id="me",
                   clock=lambda: next(ticks), sleep=lambda s: time.sleep(0.3))
        self.assertEqual(c["done"], 1)  # the claim ran out while the run waited: it took the part over

    # -- the heartbeat --
    def test_the_heartbeat_keeps_a_claim_live(self):
        a = sv.Claims(self.store, "a", 0.6)
        a.acquire("p")
        first = self.store.get_json("claims/p.json")["expires"]
        with sv.Heartbeat(a, 0.1) as hb:
            time.sleep(1.2)  # twice the ttl
            self.assertFalse(sv.Claims(self.store, "b", 60).acquire("p"))
        self.assertGreater(self.store.get_json("claims/p.json")["expires"], first + 0.6)
        self.assertFalse(hb.thread.is_alive())  # stopped cleanly

    def test_heartbeat_and_loop_renewals_do_not_race(self):
        a = sv.Claims(self.store, "a", 30)
        a.acquire("p")
        with sv.Heartbeat(a, 0.001):
            for _ in range(120):
                self.assertTrue(a.renew("p"))
        self.assertEqual(self.store.get_json("claims/p.json")["worker"], "a")
        self.assertTrue(a.renew("p"))

    def test_the_heartbeat_leaves_a_done_part_alone(self):
        a = sv.Claims(self.store, "a", 30)
        a.acquire("p")
        a.forget("p")
        before = self.store.get_json("claims/p.json")
        with sv.Heartbeat(a, 0.01):
            time.sleep(0.2)
        self.assertEqual(self.store.get_json("claims/p.json"), before)

    def test_the_heartbeat_reports_a_claim_it_lost_and_carries_on(self):
        logs = []
        a = sv.Claims(self.store, "a", 0.2)
        a.acquire("p")
        a.acquire("q")
        time.sleep(0.3)
        self.assertTrue(sv.Claims(self.store, "b", 60).acquire("p"))  # b takes p after it ran out
        with sv.Heartbeat(a, 0.05, log=logs.append):
            time.sleep(0.3)
        self.assertTrue(any("p is no longer ours" in m or "claim on p" in m for m in logs))
        self.assertEqual(self.store.get_json("claims/p.json")["worker"], "b")

    def test_a_stage_longer_than_the_ttl_keeps_its_claim_through_the_heartbeat(self):
        parts, q = self.shard_parts(2)
        slow = [{"name": "slow", "cmd": ["{python}", "-c", "import shutil, sys, time; time.sleep(1.8); "
                                         "shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                                         "{in}", "{out}"]}] + CHECK
        took, stop = [], threading.Event()

        def thief():  # tries to take the second part while the first is in its slow stage (ttl 1.2 s)
            c = sv.Claims(self.store, "thief", 3600)
            while not stop.is_set():
                if self.store.exists(f"claims/{parts[1]['part']}.json") and not self.store.exists(
                        f"done/{parts[1]['part']}.json") and c.acquire(parts[1]["part"]):
                    took.append(1)
                    return
                time.sleep(0.05)
        th = threading.Thread(target=thief)
        th.start()
        c = RUN(q, self.store, slow, self.tmp / "work", idle_shutdown=0, poll=0, log=lambda m: None, worker_id="me",
                   claim_ttl=1.2)
        stop.set()
        th.join()
        self.assertEqual((took, c["done"]), ([], 2))

    def test_the_default_ttl_is_240_s_and_below_the_default_idle_shutdown(self):
        import inspect
        params = inspect.signature(sv._run_locked).parameters
        self.assertEqual(params["claim_ttl"].default, 240)  # the heartbeat then beats every 60 s
        self.assertEqual(params["idle_shutdown"].default, 300)  # an existing interface: unchanged
        self.assertLess(params["claim_ttl"].default, params["idle_shutdown"].default)  # the defaults do not warn

    def test_a_live_claim_with_our_own_id_is_taken_over_with_a_warning(self):
        logs = []
        sv.Claims(self.store, "a", 100).acquire("p")
        self.assertTrue(sv.Claims(self.store, "a", 100, log=logs.append).acquire("p"))
        self.assertTrue(any("warning" in m and "live claim" in m for m in logs))
        logs.clear()
        sv.Claims(self.store, "c", -5).acquire("q")  # an expired claim of our own id: no warning
        self.assertTrue(sv.Claims(self.store, "c", 100, log=logs.append).acquire("q"))
        self.assertEqual(logs, [])

    def test_every_claim_denied_fails_every_part_and_the_exit_code_is_1(self):
        parts, q = self.shard_parts(3)

        def denied(key, obj):
            raise PermissionError("AccessDenied (simulated 403 on the claim PUT)")
        self.store.put_json_if_absent = denied
        ticks = iter(range(0, 10 ** 6, 1))
        logs = []
        c = RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=5, poll=0, log=logs.append, worker_id="me",
                   clock=lambda: next(ticks), sleep=lambda s: None)
        self.assertEqual((c["done"], c["failed"]), (0, 3))
        self.assertEqual(sum(1 for m in logs if m.startswith("FAILED to claim")), 3)
        for p in parts:
            self.assertEqual(self.store.get_json_etag(f"state/{p['part']}.json"), (None, None))  # no state
        if isinstance(self.store, sv.LocalStore):
            st = self.tmp / "stages.json"
            st.write_text(json.dumps({"stages": CHECK, "upload": UP, "skip": SKIP}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                orig = sv.open_store
                sv.open_store = lambda spec: self.store
                try:
                    rc = _main(["run", "--queue", str(q), "--stages", str(st), "--store", str(self.tmp / "corpus" / "shared"),
                                  "--worker-class", "shared", "--work", str(self.tmp / "w2"), "--idle-shutdown", "1", "--poll", "0", "--part-retries", "0"])
                finally:
                    sv.open_store = orig
            self.assertEqual(rc, 1)

    def test_a_store_without_the_claim_methods_is_refused_with_a_clear_error(self):
        parts, q = self.shard_parts(1)

        class OldStore:  # the methods run() used before the claims
            exists = get_json = put_json = put_file = stat = lambda *a: None
        with self.assertRaisesRegex(TypeError, "claim methods get_json_etag, put_json_if_absent, replace_json_if"):
            RUN(q, OldStore(), CHECK, self.tmp / "work", idle_shutdown=0, poll=0)

    def test_forget_waits_for_a_renewal_in_progress(self):
        a = sv.Claims(self.store, "a", 30)
        a.acquire("p")
        inside, gate = threading.Event(), threading.Event()
        real = self.store.replace_json_if

        def slow(key, obj, etag):  # only the heartbeat thread is held up, inside its renewal
            if threading.current_thread().name == "claim-heartbeat":
                inside.set()
                gate.wait(5)
            return real(key, obj, etag)
        self.store.replace_json_if = slow
        with sv.Heartbeat(a, 0.01):
            self.assertTrue(inside.wait(5))
            forgotten = threading.Thread(target=lambda: a.forget("p"))  # the loop: the done marker is written
            forgotten.start()
            time.sleep(0.1)
            self.assertTrue(forgotten.is_alive())  # waits for the renewal
            gate.set()
            forgotten.join(5)
            time.sleep(0.1)  # let the heartbeat run again
            self.assertNotIn("p", a.held)  # the renewal did not put the part back

    # -- a renewal that applied must not be reported as lost --
    def test_a_renewal_whose_answer_was_lost_is_not_reported_as_lost(self):
        a = sv.Claims(self.store, "a", 30)
        a.acquire("p")
        real_put, real_get = self.store.replace_json_if, self.store.get_json_etag
        state = {"armed": True, "get_fails": True}

        def lossy_put(key, obj, etag):
            r = real_put(key, obj, etag)  # applied...
            if state["armed"]:
                state["armed"] = False
                raise ConnectionResetError("the answer was lost")  # ...but the caller never hears of it
            return r

        def get(key):
            if state["get_fails"] and not state["armed"]:
                state["get_fails"] = False
                raise ConnectionResetError("the read-back failed too")
            return real_get(key)
        self.store.replace_json_if, self.store.get_json_etag = lossy_put, get
        with self.assertRaises(ConnectionResetError):  # the put applied, its answer and the read-back were lost
            a.renew("p")
        self.assertIn("p", a.held)  # still ours as far as we know: not dropped
        # the next renewal's put has a stale etag and is refused (412 on a retry of our own write): the claim is read,
        # it is ours (worker and run), so the put is tried again with its etag
        self.assertTrue(a.renew("p"))
        self.assertTrue(a.renew("p"))
        cur = self.store.get_json("claims/p.json")
        self.assertEqual((cur["worker"], cur["run"], cur["status"]), ("a", a.run, "claimed"))

    def test_a_refused_put_is_lost_only_if_the_claim_is_not_ours(self):
        a = sv.Claims(self.store, "a", 100, wall=lambda: self.t[0])
        a.acquire("p")
        self.t[0] = 5000  # a's claim ran out and a process with the same worker id took the part: another run
        b = sv.Claims(self.store, "a", 100, wall=lambda: self.t[0])
        self.assertTrue(b.acquire("p"))
        self.assertFalse(a.renew("p"))  # same worker id, different run: not ours
        self.assertEqual(self.store.get_json("claims/p.json")["run"], b.run)
        self.assertTrue(b.renew("p"))

    def test_the_etag_of_our_own_write_is_kept_without_a_read_back(self):
        reads = []
        real = self.store.get_json_etag
        self.store.get_json_etag = lambda key: reads.append(key) or real(key)
        a = sv.Claims(self.store, "a", 100)
        self.assertTrue(a.acquire("p"))
        self.assertTrue(a.renew("p"))
        self.assertEqual(reads, [])  # the store returns the etag of its write (a stub that does not: see the S3 tests)

    def test_a_forgotten_own_claim_is_taken_over_without_a_warning_when_held(self):
        logs = []
        a = sv.Claims(self.store, "a", 100, log=logs.append)
        a.acquire("p")
        a.acquire("p")  # this process holds it already
        self.assertEqual(logs, [])

    def test_the_heartbeat_survives_a_log_function_that_raises(self):
        a = sv.Claims(self.store, "a", 0.2)
        a.acquire("p")
        a.acquire("q")
        time.sleep(0.3)
        sv.Claims(self.store, "b", 60).acquire("p")  # p is lost: every beat logs

        def bad_log(msg):
            raise RuntimeError("the log is broken")
        with sv.Heartbeat(a, 0.02, log=bad_log) as hb:
            time.sleep(0.2)
            self.assertTrue(hb.thread.is_alive())

    def test_an_upload_stops_when_the_claim_is_lost(self):
        parts, q = self.shard_parts(1)
        out = self.tmp / "out"
        out.mkdir()
        for n in "abc":
            (out / f"{n}.bin").write_bytes(n.encode() * 10)
        asked = []

        def keep_going():
            asked.append(1)
            return len(asked) < 2  # the claim is lost before the second file
        with self.assertRaises(sv.ClaimLost):
            sv.upload_verified(parts[0], out, self.store, keep_going, allow=["*.bin"], inputs=set())
        self.assertTrue(self.store.exists(f"out/{parts[0]['part']}/a.bin"))
        self.assertFalse(self.store.exists(f"out/{parts[0]['part']}/b.bin"))

    def test_run_refuses_a_ttl_of_zero_or_less(self):
        parts, q = self.shard_parts(1)
        with self.assertRaises(ValueError):
            RUN(q, self.store, CHECK, self.tmp / "work", idle_shutdown=0, poll=0, claim_ttl=0)

    # -- two workers on one queue and one store --
    def test_two_workers_process_every_part_exactly_once(self):
        parts, q = self.shard_parts(16)
        counter = self.tmp / "counter"
        counter.mkdir()
        stages = [{"name": "count", "cmd": ["{python}", "-c", "import pathlib, sys, time, uuid; time.sleep(0.03); "
                                            "pathlib.Path(sys.argv[3], sys.argv[4] + '.' + uuid.uuid4().hex).write_text(''); " + REV,
                                            "{in}", "{out}", str(counter), "{part}"]}]
        results = {}

        def worker(name):
            results[name] = RUN(q, self.store, stages, self.tmp / f"work-{name}", idle_shutdown=0, poll=0,
                                   log=lambda m: None, worker_id=name)
        ts = [threading.Thread(target=worker, args=(n,)) for n in ("w1", "w2")]
        [t.start() for t in ts]
        [t.join() for t in ts]
        runs = sorted(x.name.split(".")[0] for x in counter.iterdir())
        self.assertEqual(runs, sorted(p["part"] for p in parts))  # one stage run per part, none twice
        for p in parts:
            self.assertTrue(self.store.exists(f"done/{p['part']}.json"))
        self.assertEqual(results["w1"]["done"] + results["w2"]["done"], 16)
        for r in results.values():  # a part is counted once: done, failed, skipped or still held at exit
            self.assertLessEqual(sum(r.values()), 16)
        self.assertEqual(results["w1"]["failed"] + results["w2"]["failed"], 0)
        self.assertGreater(min(r["done"] for r in results.values()), 0)  # the work was shared


class ClaimsLocal(ClaimsTests, unittest.TestCase):
    def make_store(self):
        return sv.LocalStore(self.tmp / "corpus" / "shared")

    def test_the_cli_flags(self):
        parts, q = self.shard_parts()
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": CHECK, "upload": UP, "skip": SKIP}), encoding="utf-8")
        spec = str(self.store.root)
        with contextlib.redirect_stderr(io.StringIO()):  # the idle-shutdown warning
            rc = _main(["run", "--queue", str(q), "--stages", str(st), "--store", spec, "--work", str(self.tmp / "w"),
                          "--worker-class", "shared", "--idle-shutdown", "0", "--poll", "0", "--worker-id", "w-cli", "--claim-ttl", "60",
                          "--download-attempts", "3", "--part-retries", "0"])
        self.assertEqual(rc, 0)
        obj = self.store.get_json(f"claims/{parts[0]['part']}.json")
        self.assertEqual(obj["worker"], "w-cli")
        self.assertLess(obj["expires"] - time.time(), 61)


    def cli(self, *extra):
        q = self.tmp / "queue.jsonl"
        parts = sv.read_queue(q) if q.exists() else self.shard_parts(2)[0]
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": CHECK, "upload": UP, "skip": SKIP}), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = _main(["run", "--queue", str(q), "--stages", str(st), "--store", str(self.store.root), "--work",
                          str(self.tmp / "w"), "--worker-class", "shared", "--poll", "0", *extra])
        return rc, out.getvalue(), err.getvalue(), parts

    def test_cli_rejects_a_ttl_of_zero_or_less(self):
        for bad in ("0", "-5"):
            with self.assertRaises(SystemExit):
                self.cli("--idle-shutdown", "0", "--claim-ttl", bad)

    def test_cli_warns_when_idle_shutdown_is_shorter_than_the_ttl(self):
        rc, out, err, _ = self.cli("--idle-shutdown", "0", "--claim-ttl", "60")
        self.assertIn("warning: --idle-shutdown 0 s is not longer than --claim-ttl 60 s", err)
        self.assertEqual(rc, 0)  # a warning, not an error
        rc, out, err, _ = self.cli("--idle-shutdown", "1", "--claim-ttl", "1")  # equal: still a warning
        self.assertIn("warning", err)
        rc, out, err, _ = self.cli("--idle-shutdown", "2", "--claim-ttl", "1")
        self.assertNotIn("warning", err)

    def test_cli_summary_line_shows_the_parts_held_by_others(self):
        parts, q = self.shard_parts(2)
        sv.Claims(self.store, "other", 3600).acquire(parts[1]["part"])
        rc, out, err, _ = self.cli("--idle-shutdown", "0")
        self.assertRegex(out, r"claimed by another worker 1 \(the first claim expires \d{4}-\d\d-\d\dT[\d:]+Z\)")


class WorkerId(Base):
    def test_the_default_worker_id_is_made_once_per_work_folder(self):
        self.run_once()
        f = self.work / ".worker-id"
        wid = f.read_text().strip()
        self.assertRegex(wid, r"^[0-9a-f]{32}$")
        self.assertEqual(self.store.get_json(f"claims/{self.parts[0]['part']}.json")["worker"], wid)
        self.run_once()
        self.assertEqual(f.read_text().strip(), wid)  # reused by the next run on this folder
        self.assertNotEqual(sv._work_worker_id(self.tmp / "other-work"), wid)  # another folder, another worker

    def test_worker_id_overrides_the_file(self):
        self.run_once(worker_id="slot-3")
        self.assertFalse((self.work / ".worker-id").exists())
        self.assertEqual(self.store.get_json(f"claims/{self.parts[0]['part']}.json")["worker"], "slot-3")

    def test_an_empty_worker_id_file_is_replaced(self):
        self.work.mkdir()
        (self.work / ".worker-id").write_text("")
        self.assertRegex(sv._work_worker_id(self.work), r"^[0-9a-f]{32}$")
        self.assertEqual(sv._work_worker_id(self.work), (self.work / ".worker-id").read_text())

    def test_a_killed_worker_restarted_with_the_same_command_finishes_every_part(self):
        # the same shape as TSAI's rehearsal: no --worker-id, same --work, SIGKILL in the middle of a part, run again
        calls = {"n": 0}

        def killer(url, dest):
            calls["n"] += 1
            if calls["n"] == 5:  # the second part, second file
                raise KeyboardInterrupt
            sv.fetch(url, dest)
        with self.assertRaises(KeyboardInterrupt):
            self.run_once(fetcher=killer)
        killed = [p["part"] for p in self.parts if not self.store.exists(f"done/{p['part']}.json")]
        self.assertTrue(killed)
        held = [pid for pid in killed if self.store.exists(f"claims/{pid}.json")]
        self.assertTrue(held)  # the part that was running still holds a live claim: only its own id can take it now
        c = self.run_once()
        self.assertEqual((c["done"] + c["skipped"], c["failed"], c["claimed_elsewhere"]), (3, 0, 0))


class ClaimsS3Stub(ClaimsTests, unittest.TestCase):
    def make_store(self):
        self.fake = FakeS3()
        return sv.S3Store("s3://bucket/corpus/shared/run1", client=self.fake)

    def test_conditional_put_error_codes(self):
        class Raises:
            def __init__(self, code):
                self.code = code

            def put_object(self, **kw):
                raise ClientErr(self.code)
        for code in ("PreconditionFailed", "ConditionalRequestConflict"):
            self.assertFalse(sv.S3Store("s3://b/p", client=Raises(code)).put_json_if_absent("k", {}))
            self.assertFalse(sv.S3Store("s3://b/p", client=Raises(code)).replace_json_if("k", {}, '"e"'))
        with self.assertRaises(ClientErr):
            sv.S3Store("s3://b/p", client=Raises("AccessDenied")).put_json_if_absent("k", {})

    def test_a_stub_that_returns_no_etag_makes_the_claims_read_back(self):
        class NoEtag(FakeS3):
            def put_object(self, **kw):
                super().put_object(**kw)  # the response carries no ETag

        store = sv.S3Store("s3://bucket/corpus/shared/run1", client=NoEtag())
        reads, real = [], store.get_json_etag
        store.get_json_etag = lambda key: reads.append(key) or real(key)
        a = sv.Claims(store, "a", 100)
        self.assertTrue(a.acquire("p"))
        self.assertTrue(a.renew("p"))
        self.assertEqual(len(reads), 2)  # one read-back per write
        # the read-back failing after an applied write, then the next renewal: refused as stale, ours, tried again
        fail = {"n": 0}

        def flaky(key):
            fail["n"] += 1
            if fail["n"] == 1:
                raise ConnectionResetError("read-back failed")
            return real(key)
        store.get_json_etag = flaky
        with self.assertRaises(ConnectionResetError):
            a.renew("p")
        self.assertTrue(a.renew("p"))
        self.assertEqual(store.get_json("claims/p.json")["worker"], "a")

    def test_the_claim_calls_use_their_own_client_when_the_store_builds_its_clients(self):
        made = []

        class Config:
            def __init__(self, **kw):
                self.kw = kw
        fake_boto3 = types.ModuleType("boto3")
        fake_boto3.client = lambda name, **kw: made.append((name, kw)) or FakeS3()
        fake_botocore = types.ModuleType("botocore")
        fake_config = types.ModuleType("botocore.config")
        fake_config.Config = Config
        fake_botocore.config = fake_config
        mods = {"boto3": fake_boto3, "botocore": fake_botocore, "botocore.config": fake_config}
        with unittest.mock.patch.dict(sys.modules, mods):
            store = sv.S3Store("s3://bucket/corpus/shared/run1")
        self.assertEqual(len(made), 2)
        cfg = made[1][1]["config"].kw
        self.assertEqual((cfg["connect_timeout"], cfg["read_timeout"], cfg["retries"]),
                         (5, 15, {"mode": "standard", "max_attempts": 2}))
        self.assertIsNot(store.s3, store.claims_s3)
        store.put_json_if_absent("claims/x.json", {})  # the claim calls go to the claims client
        self.assertIn("corpus/shared/run1/claims/x.json", store.claims_s3.objects)
        self.assertNotIn("corpus/shared/run1/claims/x.json", store.s3.objects)
        store.put_json("state/x.json", {})  # the others to the main client
        self.assertIn("corpus/shared/run1/state/x.json", store.s3.objects)
        injected = sv.S3Store("s3://bucket/corpus/shared/run1", client=FakeS3())
        self.assertIs(injected.s3, injected.claims_s3)  # an injected client is used for both

    def test_a_replace_of_a_key_that_is_gone_is_false(self):
        self.assertFalse(self.store.replace_json_if("claims/gone.json", {}, '"etag"'))

    def test_a_409_is_retried_once_for_a_replace_only(self):
        class Conflict:
            def __init__(self, times):
                self.times, self.calls = times, 0

            def put_object(self, **kw):
                self.calls += 1
                if self.calls <= self.times:
                    raise ClientErr("ConditionalRequestConflict")
        once, twice, create = Conflict(1), Conflict(2), Conflict(1)
        self.assertTrue(sv.S3Store("s3://b/p", client=once).replace_json_if("k", {}, '"e"'))
        self.assertEqual(once.calls, 2)
        self.assertFalse(sv.S3Store("s3://b/p", client=twice).replace_json_if("k", {}, '"e"'))
        self.assertEqual(twice.calls, 2)  # one retry, then "not ours"
        self.assertFalse(sv.S3Store("s3://b/p", client=create).put_json_if_absent("k", {}))
        self.assertEqual(create.calls, 1)

    def test_a_client_that_cannot_send_conditional_writes_is_refused_with_a_clear_error(self):
        def client(members):
            shape = types.SimpleNamespace(members=members)
            model = types.SimpleNamespace(operation_model=lambda name: types.SimpleNamespace(input_shape=shape))
            return types.SimpleNamespace(meta=types.SimpleNamespace(service_model=model))
        with self.assertRaisesRegex(RuntimeError, r"botocore >= 1\.35\.69"):
            sv.S3Store("s3://b/p", client=client({"Bucket": 1, "Key": 1}))
        sv.S3Store("s3://b/p", client=client({"Bucket": 1, "IfMatch": 1, "IfNoneMatch": 1}))  # a recent botocore
        sv.S3Store("s3://b/p", client=FakeS3())  # a stub has no .meta: not checked

    def test_the_conditional_headers_are_sent(self):
        calls = []

        class Spy(FakeS3):
            def put_object(self, **kw):
                calls.append({k: v for k, v in kw.items() if k in ("IfNoneMatch", "IfMatch")})
                return super().put_object(**kw)
        store = sv.S3Store("s3://bucket/p", client=Spy())
        store.put_json_if_absent("claims/a.json", {"n": 1})
        _, etag = store.get_json_etag("claims/a.json")
        store.replace_json_if("claims/a.json", {"n": 2}, etag)
        self.assertEqual(calls, [{"IfNoneMatch": "*"}, {"IfMatch": etag}])


class Check(unittest.TestCase):
    def test_check_shard_finds_a_missing_eos(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_shard(d, "ind-xx-fw2-train-000000", [[1, 2], [3]])
            self.assertEqual(cs.check(d)[1]["problems"], [])
            b = bytearray((d / "ind-xx-fw2-train-000000.bin").read_bytes())
            b[-4:] = np.array([9], dtype="<u4").tobytes()  # the last EOS becomes a normal id
            (d / "ind-xx-fw2-train-000000.bin").write_bytes(bytes(b))
            m = json.loads((d / "ind-xx-fw2-train-000000.json").read_text())
            m["payload_sha256"] = sv.sha256_file(d / "ind-xx-fw2-train-000000.bin")
            (d / "ind-xx-fw2-train-000000.json").write_text(json.dumps(m))
            self.assertIn("a document does not end with EOS", cs.check(d)[1]["problems"])



# ---- T02 R9: the store guard -------------------------------------------------------------------------------------
SUPPLY = HERE.parent / "supply"


class WorkerClass(unittest.TestCase):
    """A tsai-only source never reaches a shared store, and a shared source never a private one; refused before the
    store or the work folder is touched."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        write_sources(self.tmp, {"code-go": "tsai-only", "ind-pa-fw2": "shared"})
        self.files = write_files(self.tmp, ["code-go", "ind-pa-fw2"])
        self.stages = self.tmp / "stages.json"
        self.stages.write_text(json.dumps({"stages": [{"name": "rev", "cmd": ["{python}", "-c", "import pathlib, sys; "
                                                                               + REV, "{in}", "{out}"]}],
                                           "upload": ["*.rev"]}), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def queue(self, packs):
        q = self.tmp / f"q-{'-'.join(packs)}.jsonl"
        args = ["make-queue", "--source-list", str(self.files), "--out", str(q)]
        for p in packs:
            args += ["--pack", p]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_main(args), 0)
        return q

    def cli(self, q, store, worker_class, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = _main(["run", "--queue", str(q), "--stages", str(self.stages), "--store", str(store),
                          "--worker-class", worker_class, "--work", str(self.tmp / "work"), "--idle-shutdown", "0",
                          "--poll", "0", *extra])
        return rc, out.getvalue(), err.getvalue()

    def test_make_queue_tags_every_part_with_its_pack_worker_class(self):
        parts = sv.read_queue(self.queue(["code-go", "ind-pa-fw2"]))
        self.assertEqual({p["part"].split("--")[0]: p["worker"] for p in parts},
                         {"code-go": "tsai-only", "ind-pa-fw2": "shared"})

    def test_make_queue_refuses_a_pack_that_is_not_in_the_source_list(self):
        write_sources(self.tmp, {"ind-pa-fw2": "shared"})
        with self.assertRaisesRegex(sv.WorkerClassError, "code-go is not in the source list"):
            sv.queue_from_source_list(self.files)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = _main(["make-queue", "--source-list", str(self.files), "--out", str(self.tmp / "q.jsonl")])
        self.assertEqual(rc, 2)
        self.assertIn("refused", err.getvalue())
        self.assertFalse((self.tmp / "q.jsonl").exists())

    def test_make_queue_refuses_an_unknown_worker_value(self):
        write_sources(self.tmp, {"code-go": "anyone", "ind-pa-fw2": "shared"})
        with self.assertRaisesRegex(sv.WorkerClassError, "code-go has worker 'anyone'"):
            sv.queue_from_source_list(self.files)

    def test_make_queue_takes_another_source_list_with_sources(self):
        other = write_sources(self.tmp, {"code-go": "shared", "ind-pa-fw2": "shared"}, name="other.csv")
        self.assertEqual({p["worker"] for p in sv.queue_from_source_list(self.files, sources=other)}, {"shared"})

    def test_make_queue_sha256sums_needs_a_worker_class(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            _main(["make-queue", "--sha256sums", str(self.tmp), "--out", str(self.tmp / "q.jsonl")])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            _main(["make-queue", "--source-list", str(self.files), "--worker-class", "shared",
                     "--out", str(self.tmp / "q.jsonl")])
        with self.assertRaises(sv.WorkerClassError):
            sv.queue_from_sha256sums(self.tmp, "everyone")

    def test_a_tsai_only_queue_is_refused_on_a_shared_store(self):
        q = self.queue(["code-go"])
        store = self.tmp / "s3" / "corpus" / "shared"
        for dry in ([], ["--dry-run"]):
            rc, out, err = self.cli(q, store, "shared", *dry)
            self.assertEqual(rc, 2)
            self.assertIn("refused: 1 of 1 queue parts are not shared (tsai-only; first: code-go--code-go__rawfile.txt)",
                          err)
            self.assertEqual(out, "")  # no plan printed
        rc, out, err = self.cli(q, store, "tsai-only")  # the worker says tsai-only, the store is shared
        self.assertEqual(rc, 2)
        self.assertIn("--worker-class tsai-only needs a store under /corpus/private/", err)
        self.assertFalse((self.tmp / "s3").exists())  # the store was never written
        self.assertFalse((self.tmp / "work").exists())
        with self.assertRaises(sv.WorkerClassError):
            sv.run(q, sv.LocalStore(store), [], self.tmp / "work", worker_class="shared", record=NO_PINS, upload=["*.rev"])
        with self.assertRaises(sv.WorkerClassError):
            sv.dry_run(q, [], "s3://bucket/corpus/shared/x", worker_class="shared", upload=["*.rev"], log=print)
        self.assertFalse((self.tmp / "work").exists())

    def test_a_shared_queue_is_refused_on_a_private_store(self):
        q = self.queue(["ind-pa-fw2"])
        store = self.tmp / "s3" / "corpus" / "private"
        rc, out, err = self.cli(q, store, "tsai-only")
        self.assertEqual(rc, 2)
        self.assertIn("1 of 1 queue parts are not tsai-only (shared;", err)
        rc, out, err = self.cli(q, store, "shared")
        self.assertIn("--worker-class shared needs a store under /corpus/shared/", err)
        self.assertFalse((self.tmp / "s3").exists())

    def test_a_mixed_queue_is_refused_on_either_store(self):
        q = self.queue(["code-go", "ind-pa-fw2"])
        for cls, seg in (("shared", "shared"), ("tsai-only", "private")):
            rc, out, err = self.cli(q, self.tmp / "s3" / "corpus" / seg, cls)
            self.assertEqual(rc, 2)
            self.assertIn("1 of 2 queue parts are not", err)

    def test_each_class_runs_on_its_own_store(self):
        for pack, cls, seg in (("code-go", "tsai-only", "private"), ("ind-pa-fw2", "shared", "shared")):
            store = self.tmp / "s3" / "corpus" / seg
            rc, out, err = self.cli(self.queue([pack]), store, cls, "--worker-id", "w")
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(list((store / "done").glob("*.json"))), 1)

    def test_a_store_prefix_needs_exactly_one_class_folder(self):
        self.assertEqual(sv.store_class("s3://b/corpus/shared/run1"), "shared")
        self.assertEqual(sv.store_class("s3://b/x/corpus/private"), "tsai-only")
        self.assertEqual(sv.store_class(self.tmp / "corpus" / "shared"), "shared")
        for bad in ("s3://b/p", "s3://b/corpus/sharedx/", "s3://b/corpus/shared/corpus/private/", "s3://b/corpus",
                    str(self.tmp / "store")):
            with self.assertRaises(sv.WorkerClassError, msg=bad):
                sv.store_class(bad)
        rc, out, err = self.cli(self.queue(["ind-pa-fw2"]), self.tmp / "store", "shared")
        self.assertEqual(rc, 2)
        self.assertIn("must have exactly one of /corpus/shared/ or /corpus/private/", err)

    def test_a_queue_line_without_a_worker_class_is_refused(self):
        q = self.tmp / "old.jsonl"  # a queue made before T02 R9
        parts = sv.read_queue(self.queue(["ind-pa-fw2"]))
        q.write_text("".join(json.dumps({k: v for k, v in p.items() if k != "worker"}) + "\n" for p in parts))
        rc, out, err = self.cli(q, self.tmp / "s3" / "corpus" / "shared", "shared")
        self.assertEqual(rc, 2)
        self.assertIn("(no worker class;", err)

    def test_a_tsai_only_line_added_while_the_run_goes_on_stops_it_before_the_part_is_claimed(self):
        q = self.queue(["ind-pa-fw2"])
        tsai = sv.read_queue(self.queue(["code-go"]))[0]
        store = sv.LocalStore(self.tmp / "s3" / "corpus" / "shared")

        def fetcher(url, dest):
            sv.fetch(url, dest)
            with open(q, "a", encoding="utf-8") as f:  # appended while the shared part is in hand
                f.write(json.dumps(tsai) + "\n")
        with self.assertRaisesRegex(sv.WorkerClassError, "not shared"):
            sv.run(q, store, json.loads(self.stages.read_text())["stages"], self.tmp / "work", worker_class="shared", record=NO_PINS,
                   upload=["*.rev"], fetcher=fetcher, idle_shutdown=0, poll=0, log=lambda m: None, worker_id="w")
        self.assertEqual(len(list((store.root / "done").glob("*.json"))), 1)  # the shared part finished
        self.assertFalse(any("code-go" in str(p) for p in store.root.rglob("*")))  # nothing of the tsai-only part
        self.assertFalse((self.tmp / "work" / tsai["part"]).exists())
        self.queue(["ind-pa-fw2"])  # the same file again: rewritten with the shared part only
        err = io.StringIO()
        with open(q, "a", encoding="utf-8") as f:
            f.write(json.dumps(tsai) + "\n")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = _main(["run", "--queue", str(q), "--stages", str(self.stages), "--store", str(store.root),
                          "--worker-class", "shared", "--work", str(self.tmp / "work"), "--idle-shutdown", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("refused", err.getvalue())

    def test_a_refusal_during_the_run_releases_the_claims_it_holds(self):
        q = self.queue(["ind-pa-fw2"])
        tsai = sv.read_queue(self.queue(["code-go"]))[0]
        store = sv.LocalStore(self.tmp / "s3" / "corpus" / "shared")

        def fetcher(url, dest):  # the shared part's download fails once, so it waits for a retry with its claim held
            with open(q, "a", encoding="utf-8") as f:
                f.write(json.dumps(tsai) + "\n")
            raise OSError("connection reset")
        with self.assertRaises(sv.WorkerClassError):
            sv.run(q, store, [], self.tmp / "work", worker_class="shared", record=NO_PINS, upload=["*.rev"], fetcher=fetcher,
                   idle_shutdown=0, poll=0, log=lambda m: None, worker_id="w", part_retries=2)
        pid = sv.read_queue(q)[0]["part"]
        self.assertEqual(store.get_json(f"claims/{pid}.json")["status"], "released")

    def test_a_queue_tag_that_disagrees_with_the_repository_source_list_is_refused(self):
        """make-queue --sources with another list, or a hand-edited queue: code-go is tsai-only in source_list_v1.csv."""
        other = write_sources(self.tmp, {"code-go": "shared", "ind-pa-fw2": "shared"}, name="other.csv")
        q = self.tmp / "relabelled.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            _main(["make-queue", "--source-list", str(self.files), "--sources", str(other), "--pack", "code-go",
                     "--out", str(q)])
        self.assertEqual(sv.read_queue(q)[0]["worker"], "shared")
        rc, out, err = self.cli(q, self.tmp / "s3" / "corpus" / "shared", "shared")
        self.assertEqual(rc, 2)
        self.assertIn("says shared, but its pack code-go is tsai-only in source_list_v1.csv", err)
        self.assertFalse((self.tmp / "s3").exists())
        shard = [{"part": "code-go-train-000000", "worker": "shared", "files": []}]  # a --sha256sums shard id
        with self.assertRaisesRegex(sv.WorkerClassError, "its pack code-go is tsai-only"):
            sv.check_worker_class(shard, "shared", "s3://b/corpus/shared/", sv.known_workers())

    def test_a_pack_that_is_not_in_the_source_list_is_refused_by_run(self):
        """Lab 6 store guard: a pack the source list does not have has no known class, whatever its tag says. Refused
        (run, dry run, the command line) before the store or the work folder is touched; the packs in the list pass."""
        line = sv.read_queue(self.queue(["ind-pa-fw2"]))[0]
        q = self.tmp / "unknown.jsonl"
        for pid, cls, seg in (("nvidia-new--a.parquet", "shared", "shared"), ("nvidia-new--a.parquet", "tsai-only", "private"),
                              ("nvidia-new-train-000000", "shared", "shared"),  # a --sha256sums shard id
                              ("nvidia-new-a.parquet", "shared", "shared")):  # an id of neither form: no pack
            q.write_text(json.dumps(dict(line, part=pid, worker=cls)) + "\n", encoding="utf-8")
            for dry in ([], ["--dry-run"]):
                rc, out, err = self.cli(q, self.tmp / "s3" / "corpus" / seg, cls, *dry)
                self.assertEqual((rc, out), (2, ""), pid)
                self.assertIn(f"refused: part {pid}: its pack ", err)
                self.assertIn("is not in source_list_v1.csv, so its worker class is unknown", err)
            with self.assertRaisesRegex(sv.WorkerClassError, f"part {pid}: its pack .* is not in source_list_v1.csv"):
                sv.run(q, sv.LocalStore(self.tmp / "s3" / "corpus" / seg), [], self.tmp / "work", worker_class=cls,
                       record=NO_PINS, upload=["*.rev"])
        self.assertFalse((self.tmp / "s3").exists())
        self.assertFalse((self.tmp / "work").exists())
        for pid, cls, seg in (("ind-pa-fw2--x.parquet", "shared", "shared"), ("code-go--x.parquet", "tsai-only", "private")):
            sv.check_worker_class([dict(line, part=pid, worker=cls)], cls, f"s3://b/corpus/{seg}/", sv.known_workers())

    def test_without_the_source_list_run_checks_the_queue_tag_only(self):
        """No source_list_v1.csv next to the script (a worker with the script only): run warns and checks the tag only,
        so an unknown pack tagged shared runs on a shared store; a tsai-only tag there is still refused."""
        line = sv.read_queue(self.queue(["ind-pa-fw2"]))[0]
        q, store, logs = self.tmp / "unknown.jsonl", sv.LocalStore(self.tmp / "s3" / "corpus" / "shared"), []
        q.write_text(json.dumps(dict(line, part="nvidia-new--a.parquet")) + "\n", encoding="utf-8")
        stages = json.loads(self.stages.read_text())["stages"]
        with unittest.mock.patch.object(sv, "DEFAULT_SOURCES", self.tmp / "no" / "source_list_v1.csv"):
            c = sv.run(q, store, stages, self.tmp / "work", worker_class="shared", record=NO_PINS, upload=["*.rev"],
                       idle_shutdown=0, poll=0, log=logs.append, worker_id="w")
            self.assertEqual(c["done"], 1)
            self.assertIn("is not there: the parts' worker class is checked against the queue tag only", logs[0])
            q.write_text(json.dumps(dict(line, part="nvidia-new--b.parquet", worker="tsai-only")) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(sv.WorkerClassError, "1 of 1 queue parts are not shared"):
                sv.run(q, store, stages, self.tmp / "work", worker_class="shared", record=NO_PINS, upload=["*.rev"],
                       idle_shutdown=0, poll=0, log=logs.append, worker_id="w")

    def test_a_sha256sums_queue_holds_only_the_shards_of_its_class(self):
        """sample-1pct holds tsai-only packs (code-go) and shared ones (ind-pa-fw2): one queue per class, each runs."""
        src = self.tmp / "sample"
        (src / "shards").mkdir(parents=True)
        for sid in ("code-go-train-000000", "ind-pa-fw2-train-000000", "ind-pa-fw2-validation-000000"):
            write_shard(src / "shards", sid, [[5, 6, 7]])
        lines = [f"{sv.sha256_file(p)}  shards/{p.name}" for p in sorted((src / "shards").iterdir())]
        (src / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stages = self.tmp / "s1.json"
        stages.write_text((HERE / "stages_sample1pct.json").read_text(encoding="utf-8"), encoding="utf-8")
        for cls, seg, n in (("shared", "shared", 2), ("tsai-only", "private", 1)):
            q = self.tmp / f"sample-{cls}.jsonl"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(_main(["make-queue", "--sha256sums", str(src), "--worker-class", cls,
                                          "--out", str(q)]), 0)
            self.assertIn(f"worker class: {cls} {n}; left out {3 - n} shards of the other class", out.getvalue())
            self.stages = stages
            rc, o, err = self.cli(q, self.tmp / "s3" / "corpus" / seg, cls, "--worker-id", "w")
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(list((self.tmp / "s3" / "corpus" / seg / "done").glob("*.json"))), n)
        self.assertEqual(len(list((self.tmp / "s3/corpus/private/out/code-go-train-000000").glob("*/code-go-train-000000.check.json"))), 1)

    def sums_folder(self, ids):
        """A --sha256sums folder (the shape of sample-1pct) with one shard per id."""
        src = self.tmp / "sums"
        (src / "shards").mkdir(parents=True)
        for sid in ids:
            write_shard(src / "shards", sid, [[5, 6, 7]])
        lines = [f"{sv.sha256_file(p)}  shards/{p.name}" for p in sorted((src / "shards").iterdir())]
        (src / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return src

    def make_queue_sums(self, src, worker_class="shared"):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = _main(["make-queue", "--sha256sums", str(src), "--worker-class", worker_class,
                          "--out", str(self.tmp / "sums.jsonl")])
        return rc, out.getvalue(), err.getvalue()

    def test_make_queue_sha256sums_refuses_when_the_source_list_is_missing(self):
        """No source list next to the script: a tsai-only shard (code-go) must not be queued as the requested class."""
        src = self.sums_folder(["code-go-train-000000"])
        with unittest.mock.patch.object(sv, "DEFAULT_SOURCES", self.tmp / "no" / "source_list_v1.csv"):
            with self.assertRaisesRegex(sv.WorkerClassError, "source list .* is not there"):
                sv.queue_from_sha256sums(src, "shared")
            rc, out, err = self.make_queue_sums(src)
        self.assertEqual(rc, 2)
        self.assertIn("refused: the repository's source list", err)
        self.assertIn("is not there", err)
        self.assertFalse((self.tmp / "sums.jsonl").exists())

    def test_make_queue_sha256sums_refuses_a_shard_whose_pack_is_not_in_the_source_list(self):
        """A pack the source list does not have is refused (first such shard named), not queued as the requested class."""
        src = self.sums_folder(["ind-pa-fw2-train-000000", "nope-xx-train-000001", "zzz-yy-train-000000"])
        with self.assertRaisesRegex(sv.WorkerClassError, "shard nope-xx-train-000001: its pack nope-xx is not in the "
                                                         "source list"):
            sv.queue_from_sha256sums(src, "shared")
        for cls in ("shared", "tsai-only"):  # whatever class is asked for
            rc, out, err = self.make_queue_sums(src, cls)
            self.assertEqual(rc, 2)
            self.assertIn("refused: shard nope-xx-train-000001: its pack nope-xx is not in the source list", err)
            self.assertFalse((self.tmp / "sums.jsonl").exists())
        parts = sv.queue_from_sha256sums(src, "shared", known={"ind-pa-fw2": "shared", "nope-xx": "shared",
                                                               "zzz-yy": "shared"})  # known to the list: queued
        self.assertEqual(len(parts), 3)

    def test_a_source_list_with_a_pack_twice_and_two_workers_is_refused(self):
        def listing(*rows):
            p = self.tmp / "dup.csv"
            p.write_text("lane,pack_id,worker\n" + "".join(f"x,{k},{w}\n" for k, w in rows), encoding="utf-8")
            return p
        dup = listing(("code-go", "tsai-only"), ("ind-pa-fw2", "shared"), ("code-go", "shared"))
        with self.assertRaisesRegex(sv.WorkerClassError, "pack code-go is listed twice with different workers "
                                                         r"\(tsai-only and shared\)"):
            sv.source_workers(dup)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = _main(["make-queue", "--source-list", str(self.files), "--sources", str(dup),
                          "--out", str(self.tmp / "q.jsonl")])
        self.assertEqual(rc, 2)
        self.assertIn("refused: ", err.getvalue())
        self.assertIn("pack code-go is listed twice with different workers", err.getvalue())
        self.assertFalse((self.tmp / "q.jsonl").exists())
        same = listing(("code-go", "tsai-only"), ("ind-pa-fw2", "shared"), ("code-go", "tsai-only"))  # same twice: fine
        self.assertEqual(sv.source_workers(same), {"code-go": "tsai-only", "ind-pa-fw2": "shared"})

    def test_part_ids_must_be_file_names_and_unique(self):
        ok = {"worker": "shared", "files": []}
        for bad in ("", ".", "..", "a/b", "a\\b", 3):
            with self.assertRaises(sv.QueueRefused, msg=repr(bad)):
                sv.check_worker_class([dict(ok, part=bad)], "shared", "s3://b/corpus/shared/")
        with self.assertRaisesRegex(sv.QueueRefused, "twice"):
            sv.check_worker_class([dict(ok, part="a"), dict(ok, part="a")], "shared", "s3://b/corpus/shared/")

    def test_store_prefixes_are_read_after_the_bucket_and_resolved(self):
        for bad in ("s3://corpus/shared/x", "s3://b/corpus/shared/../private/x", "s3://b//corpus/shared/",
                    "s3://b/./corpus/shared"):
            with self.assertRaises(sv.WorkerClassError, msg=bad):
                sv.store_class(bad)
        self.assertEqual(sv.store_class(self.tmp / "corpus" / "shared" / ".." / "private" / "x"), "tsai-only")
        (self.tmp / "corpus" / "private").mkdir(parents=True)
        (self.tmp / "link").mkdir()
        (self.tmp / "link" / "shared").symlink_to(self.tmp / "corpus" / "private")
        self.assertEqual(sv.store_class(self.tmp / "link" / "shared"), "tsai-only")  # the real folder counts
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(sv.store_class("corpus/shared/run"), "shared")
        finally:
            os.chdir(cwd)

    def test_every_file_list_in_supply_has_a_worker_class_and_code_go_is_tsai_only(self):
        """The real lists (no network): every pack of every source_list_v1_files*.csv is in source_list_v1.csv with a
        known worker class; TSAI's case: make-queue --pack code-go gives 24 tsai-only parts, refused on a shared store."""
        lists = sorted(SUPPLY.glob("source_list_v1_files*.csv"))
        self.assertGreater(len(lists), 5)
        workers = sv.source_workers(SUPPLY / "source_list_v1.csv")
        for fl in lists:
            with open(fl, encoding="utf-8") as f:
                self.assertTrue(all(r["pack_id"] in workers for r in csv.DictReader(f)), fl.name)
        q = self.tmp / "code-go.jsonl"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(_main(["make-queue", "--source-list", str(SUPPLY / "source_list_v1_files_code.csv"),
                                      "--pack", "code-go", "--out", str(q)]), 0)
        self.assertIn("24 parts", out.getvalue())
        self.assertIn("worker class: tsai-only 24", out.getvalue())
        rc, out, err = self.cli(q, "s3://bucket/corpus/shared/", "shared", "--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("refused: 24 of 24 queue parts are not shared", err)


class UploadGuard(unittest.TestCase):
    """Only outputs on the stages file's upload list go to the store, and never one with a downloaded file's bytes;
    a part given up leaves no local files."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = sv.LocalStore(self.tmp / "corpus" / "shared")
        self.work = self.tmp / "work"
        self.src = self.tmp / "rawfile.txt"
        self.src.write_bytes(b"raw text, not for the store\n")
        self.part = {"part": "ind-xx-fw2--p1", "worker": "shared", "files": [
            {"name": "rawfile.txt", "url": str(self.src), "bytes": self.src.stat().st_size,
             "sha256": sv.sha256_file(self.src)}]}
        self.q = self.tmp / "q.jsonl"
        self.q.write_text(json.dumps(self.part) + "\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def stage(self, code):
        return [{"name": "s", "cmd": ["{python}", "-c", "import pathlib, shutil, sys; i, o = pathlib.Path(sys.argv[1]), "
                                      "pathlib.Path(sys.argv[2]); " + code, "{in}", "{out}"]}]

    def run_(self, stages, upload, skip=None):
        logs = []
        c = sv.run(self.q, self.store, stages, self.work, worker_class="shared", record=NO_PINS, upload=upload, skip=skip,
                   idle_shutdown=0, poll=0, log=logs.append, worker_id="w", accept_unfingerprinted_done=True)
        return c, logs

    def left_local(self):
        """What is left in the part's work folder: only the stage log, once the part is given up."""
        d = self.work / "ind-xx-fw2--p1"
        return sorted(x.relative_to(d).as_posix() for x in d.rglob("*")) if d.exists() else []

    def keys(self):
        return sorted(plain(p.relative_to(self.store.root).as_posix()) for p in (self.store.root / "out").rglob("*")
                      if p.is_file()) if (self.store.root / "out").exists() else []

    def test_tsai_case_a_stage_that_copies_its_input_uploads_nothing(self):
        copy = self.stage("shutil.copytree(i, o, dirs_exist_ok=True)")
        c, logs = self.run_(copy, ["*.bin", "*.json"])  # rawfile.txt is not on the list: nothing to upload
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])
        self.assertIn("output rawfile.txt matches neither the upload list", self.store.get_json("state/ind-xx-fw2--p1.json")["error"])
        self.assertEqual(self.left_local(), ["00-s.log"])  # given up: raw and outputs deleted, the stage log kept

    def test_a_copy_with_an_allowed_name_is_refused_by_its_sha256(self):
        copy = self.stage("shutil.copy(i / 'rawfile.txt', o / 'shard.bin'); (o / 'shard.json').write_text('{}')")
        c, logs = self.run_(copy, ["*.bin", "*.json"])
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])  # not even the harmless shard.json: nothing of the part is uploaded
        err = self.store.get_json("state/ind-xx-fw2--p1.json")["error"]
        self.assertIn("refused to upload shard.bin: the same bytes (sha256) as a downloaded file", err)
        self.assertFalse(self.store.exists("done/ind-xx-fw2--p1.json"))
        self.assertEqual(self.left_local(), ["00-s.log"])

    def test_an_output_on_neither_list_fails_the_part_and_nothing_is_uploaded(self):
        st = self.stage("(o / 'a.bin').write_bytes(b'transformed'); (o / 'notes.txt').write_text('x')")
        c, logs = self.run_(st, ["*.bin"], skip=["*.log"])
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])
        self.assertIn("output notes.txt matches neither", self.store.get_json("state/ind-xx-fw2--p1.json")["error"])
        c, logs = self.run_(st, ["*.bin"], skip=["*.txt"])  # once it is on the skip list, the part is done
        self.assertEqual(c["done"], 1)
        self.assertEqual(self.keys(), ["out/ind-xx-fw2--p1/a.bin"])

    def test_a_symlink_in_the_output_fails_the_part(self):
        other = self.tmp / "elsewhere.bin"  # say, the next part's raw file in the prefetch slot
        other.write_bytes(b"not this part's input")
        c, logs = self.run_(self.stage(f"(o / 'y.bin').symlink_to({str(other)!r})"), ["*.bin"])
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])
        self.assertIn("symlink", self.store.get_json("state/ind-xx-fw2--p1.json")["error"])

    def test_the_input_sha256_is_taken_before_the_stages_run(self):
        """A source with no published sha256: a stage that copies its input and then changes the input is refused."""
        self.part["files"][0]["sha256"] = ""
        self.q.write_text(json.dumps(self.part) + "\n", encoding="utf-8")
        st = self.stage("shutil.copy(i / 'rawfile.txt', o / 'x.bin'); (i / 'rawfile.txt').write_bytes(b'changed')")
        c, logs = self.run_(st, ["*.bin"])
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])

    def test_a_part_given_up_after_failed_claims_loses_its_raw_files(self):
        (self.work / "ind-xx-fw2--p1" / "raw").mkdir(parents=True)
        (self.work / "ind-xx-fw2--p1" / "raw" / "rawfile.txt").write_bytes(b"left by an earlier try")

        def denied(key, obj):
            raise RuntimeError("AccessDenied (simulated, on the claim put)")
        self.store.put_json_if_absent = denied
        c = sv.run(self.q, self.store, self.stage("pass"), self.work, worker_class="shared", record=NO_PINS, upload=["*.bin"],
                   idle_shutdown=1, poll=0, log=lambda m: None, worker_id="w")
        self.assertEqual(c["failed"], 1)
        self.assertFalse((self.work / "ind-xx-fw2--p1").exists())

    def test_a_part_done_elsewhere_loses_its_leftover_raw_files(self):
        (self.work / "ind-xx-fw2--p1" / "raw").mkdir(parents=True)
        (self.work / "ind-xx-fw2--p1" / "raw" / "rawfile.txt").write_bytes(b"half")
        self.store.put_json("done/ind-xx-fw2--p1.json", {"part": "ind-xx-fw2--p1"})  # another worker finished it
        c, logs = self.run_(self.stage("pass"), ["*.bin"])
        self.assertEqual(c["skipped"], 1)
        self.assertFalse((self.work / "ind-xx-fw2--p1").exists())

    def test_a_file_without_a_published_sha256_is_hashed_for_the_check(self):
        self.part["files"][0]["sha256"] = ""  # HPLT, Nemotron-CC: bytes only at download
        self.q.write_text(json.dumps(self.part) + "\n", encoding="utf-8")
        c, logs = self.run_(self.stage("shutil.copy(i / 'rawfile.txt', o / 'x.jsonl.zst')"), ["*.jsonl.zst"])
        self.assertEqual(c["failed"], 1)
        self.assertEqual(self.keys(), [])

    def test_only_listed_outputs_are_uploaded_and_the_others_are_recorded(self):
        st = self.stage("(o / 'a.bin').write_bytes((i / 'rawfile.txt').read_bytes()[::-1]); "
                        "(o / 'a.idx.npy').write_bytes(b'idx'); (o / 'debug.log').write_text('log'); "
                        "(o / 'sub').mkdir(); (o / 'sub' / 'b.bin').write_bytes(b'bb')")
        c, logs = self.run_(st, ["*.bin", "*.idx.npy"], skip=["*.log"])
        self.assertEqual(c["done"], 1)
        self.assertEqual(self.keys(), ["out/ind-xx-fw2--p1/a.bin", "out/ind-xx-fw2--p1/a.idx.npy", "out/ind-xx-fw2--p1/sub/b.bin"])
        self.assertEqual(self.store.get_json("state/ind-xx-fw2--p1.json")["left_out"], ["debug.log"])
        self.assertIn("ind-xx-fw2--p1: not uploaded (on the skip list): debug.log", logs)
        self.assertFalse((self.work / "ind-xx-fw2--p1").exists())  # done: everything local deleted
        self.assertEqual([plain(o["key"]) for o in self.store.get_json("done/ind-xx-fw2--p1.json")["outputs"]], self.keys())

    def test_the_upload_list_is_checked(self):
        for ok in (["*.bin"], ["*.idx.npy", "manifest.json"]):
            self.assertEqual(sv.check_upload_allow(ok), ok)
        for bad in (None, [], "*.bin", ["*"], ["*.*"], ["*."], ["a*.bin"], ["*.b?n"], [3], ["*.bin "], [" *.bin"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                sv.check_upload_allow(bad)
        with self.assertRaises(ValueError):
            sv.run(self.q, self.store, [], self.work, worker_class="shared", record=NO_PINS, upload=["*"])
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": []}), encoding="utf-8")  # a stages file of before T02 R9
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = _main(["run", "--queue", str(self.q), "--stages", str(st), "--store", str(self.store.root),
                          "--worker-class", "shared", "--work", str(self.work), "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn('the stages file needs "upload"', err.getvalue())
        self.assertEqual(sv.check_upload_allow(None, "skip", required=False), [])
        with self.assertRaises(sv.UploadListError):
            sv.check_upload_allow(["*"], "skip", required=False)

    def test_the_stages_files_in_this_folder_have_upload_lists(self):
        for name in ("stages_sample1pct.json", "stages_team1_template.json", "stages_fw2_part_nof2.json",
                     "stages_fw2_part_f2.json"):
            spec = json.loads((HERE / name).read_text(encoding="utf-8"))
            sv.check_upload_allow(spec["upload"])
            sv.check_upload_allow(spec["skip"], "skip", required=False)
        self.assertEqual(json.loads((HERE / "stages_sample1pct.json").read_text())["upload"], ["*.check.json"])

    def test_the_team1_template_uploads_every_file_of_a_streamed_part(self):
        """Team 1's streamed part of record (2026-12-04 stream v13, its 02-shards folder, without the binary files that
        are not in git) and the shard and MinHash files shard_writer.py and part_signature.py name: each is uploaded,
        <shard>.dump.md too (verify_shards.py requires it; #1546), and so is a sampled part's kept Parquet
        (final_sample/, verify_sample.py keep); none would fail its part."""
        spec = json.loads((HERE / "stages_team1_template.json").read_text(encoding="utf-8"))
        up = lambda n: any(fnmatch.fnmatchcase(n, x) for x in spec["upload"])  # noqa: E731
        skip = lambda n: any(fnmatch.fnmatchcase(n, x) for x in spec["skip"])  # noqa: E731
        repo = HERE.parents[2]
        rec = repo / "teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/streamed_part/02-shards"
        names = [x.name for x in rec.rglob("*") if x.is_file()]
        self.assertGreaterEqual(len(names), 5)
        src = (repo / "teams/01-data-a/dedup/part_signature.py").read_text(encoding="utf-8")
        suffixes = ast.literal_eval(re.search(r"^SUFFIXES = (\(.*\))$", src, re.M).group(1))
        sid = "code-go-train-000000"
        names += [f"{sid}{e}" for e in (".bin", ".idx.npy", ".docs.parquet", ".json", ".quality_report.json")]
        names += [f"part-00000{e}" for e in suffixes + (".json",)]
        self.assertEqual([n for n in names if not up(n)], [])
        self.assertTrue(up(f"{sid}.dump.md") and up("part-00000.parquet") and not skip(f"{sid}.dump.md"))

    def test_raw_files_are_kept_while_a_download_may_be_retried_and_deleted_when_given_up(self):
        seen = []

        def fetcher(url, dest):
            seen.append(sorted(p.name for p in Path(dest).parent.iterdir()))
            Path(dest).write_bytes(b"half")  # a partial file, then the error
            raise OSError("connection reset")
        c = sv.run(self.q, self.store, self.stage("pass"), self.work, worker_class="shared", record=NO_PINS, upload=["*.bin"],
                   fetcher=fetcher, idle_shutdown=0, poll=0, log=lambda m: None, worker_id="w", part_retries=2)
        self.assertEqual(c["failed"], 1)
        self.assertEqual(seen, [[], ["rawfile.txt"], ["rawfile.txt"]])  # kept for the two retries
        self.assertFalse((self.work / "ind-xx-fw2--p1").exists())  # given up: deleted


PINS = sv.expected_pins(sv.PINS_FILE)  # Lab 6: the run's cleaner and tokenizer (pins_v1.json); main() refuses any other value
DIC, ENC = PINS["dictionary_sha256"], PINS["encoder_sha256"]
TOK, CPL, CLEANER, CFG, SET = PINS["tokenizer_sha256"], ("b" * 64), PINS["cleaner_sha256"], ("d" * 64), ("e" * 64)


def write_manifests(folder, f2_set=None, drop=()):
    """What run_shards.py writes for one streamed part: two shard manifests (shard-v1) and one part manifest
    (part-provenance-v1). f2_set None: F2 not run by decision (TSAI, 4 Dec); `drop`: (manifest, key) pins to leave out."""
    shard = {"schema_version": "shard-v1", "tokenizer_sha256": TOK, "dictionary_sha256": DIC, "cleaning_pipeline_sha256": CPL,
             "decontam_set_sha256": f2_set or ""}
    part = {"schema": "part-provenance-v1", "tokenizer_sha256": TOK, "dictionary_sha256": DIC, "encoder_sha256": ENC, "cleaning_pipeline_sha256": CPL,
            "clean": {"clean_py_sha256": CLEANER, "config_sha256": CFG, "summary": {"input_rows": 7, "output_rows": 5}},
            "f2": {"set_sha256": f2_set} if f2_set else {"status": "not run by decision", "set_sha256": ""}}
    files = {"shards/s-000000.json": dict(shard, doc_count=3, token_count=40),
             "shards/s-000001.json": dict(shard, doc_count=2, token_count=25),
             "parts/train/ind-sa-fw2/part-00000.parquet.json": part}
    for name, key in drop:
        files[name] = {k: v for k, v in files[name].items() if k != key}
    for name, d in files.items():
        (Path(folder) / name).parent.mkdir(parents=True, exist_ok=True)
        (Path(folder) / name).write_text(json.dumps(d), encoding="utf-8")
    return Path(folder)


class DoneRecord(Base):
    """T02 R1, TSAI's condition 2 on #1297: the done marker carries the pins and the row and token counts."""
    PART = "parts/train/ind-sa-fw2/part-00000.parquet.json"

    def copy_stage(self, fixture):  # a last stage that writes the manifests of `fixture` to {out}
        return [{"name": "shards", "cmd": ["{python}", "-I", "-c", "import shutil, sys; shutil.copytree(sys.argv[1], "
                                           "sys.argv[2], dirs_exist_ok=True)", str(fixture), "{out}"]}]

    def test_the_done_marker_has_the_pins_and_counts(self):
        stages = self.copy_stage(write_manifests(self.tmp / "m"))
        c = self.run_once(stages=stages, upload=["*.json"], skip=[], record=lambda out: _done_record(out, COMMIT))
        self.assertEqual((c["done"], c["failed"]), (3, 0))
        d = self.store.get_json(f"done/{self.parts[0]['part']}.json")
        self.assertEqual(d["pins"], {"tokenizer_sha256": TOK, "dictionary_sha256": DIC, "encoder_sha256": ENC, "cleaning_pipeline_sha256": CPL, "cleaner_sha256": CLEANER,
                                     "cleaner_config_sha256": CFG, "f2": "not run by decision", "f2_set_sha256": "",
                                     "script_commit": COMMIT})
        self.assertEqual(d["counts"], {"shards": 2, "docs": 5, "tokens": 65, "rows_raw": 7, "rows_clean": 5})
        self.assertEqual(len(d["outputs"]), 3)  # and the manifests were uploaded and verified, as before

    def test_a_missing_pin_fails_the_part_with_nothing_uploaded_and_no_done_marker(self):
        stages = self.copy_stage(write_manifests(self.tmp / "m", drop=[(self.PART, "tokenizer_sha256")]))
        c = self.run_once(stages=stages, upload=["*.json"], skip=[], record=lambda out: _done_record(out, COMMIT))
        self.assertEqual((c["done"], c["failed"]), (0, 3))
        self.assertEqual(self.done(), [])
        self.assertFalse((self.tmp / "corpus" / "shared" / "out").exists())  # refused before the upload
        err = self.store.get_json(f"state/{self.parts[0]['part']}.json")["error"]
        self.assertIn("no done marker", err)
        self.assertIn("tokenizer_sha256 ['None', '" + TOK, err)  # the part manifest lacks it; the shards have it

    def test_each_pin_must_be_there_well_formed_and_the_same_everywhere(self):
        m = self.tmp / "m"
        self.assertEqual(_done_record(write_manifests(m, f2_set=SET), COMMIT)["pins"]["f2_set_sha256"], SET)
        bad = [(dict(f2_set=SET, drop=[("shards/s-000001.json", "decontam_set_sha256")]), "f2_set_sha256"),
               (dict(drop=[(self.PART, "f2")]), "f2_set_sha256"),  # an empty set needs "not run by decision"
               (dict(drop=[(self.PART, "clean")]), "cleaner_config_sha256"),
               (dict(drop=[("shards/s-000000.json", "token_count")]), "count tokens")]
        for kw, what in bad:
            shutil.rmtree(m, ignore_errors=True)
            with self.assertRaisesRegex(sv.PinsMissing, what, msg=kw):
                _done_record(write_manifests(m, **kw), COMMIT)
        shutil.rmtree(m)
        write_manifests(m)
        p = m / "shards" / "s-000001.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), tokenizer_sha256="f" * 64)))
        with self.assertRaisesRegex(sv.PinsMissing, "tokenizer_sha256"):  # two dictionaries in one part
            _done_record(m, COMMIT)
        with self.assertRaisesRegex(sv.PinsMissing, "script_commit 'HEAD'"):
            _done_record(write_manifests(m), "HEAD")
        (self.tmp / "empty").mkdir()
        with self.assertRaisesRegex(sv.PinsMissing, "no shard manifest"):
            _done_record(self.tmp / "empty", COMMIT)

    def test_a_txt_pieces_sha256_from_the_recorded_claim_goes_into_the_done_marker(self):
        """#1511 (TSAI): the sha256 of a .txt piece's own bytes, which the clean job keeps in the claim it records (the
        part manifest's clean.claim), is in the done marker; a malformed one fails the part; a parquet part has none."""
        m = write_manifests(self.tmp / "m")
        p = m / self.PART
        part = json.loads(p.read_text())
        part["clean"]["claim"] = {"schema": "part-claim-v1", "part": "train/ind-sa-fw2/part-00000.parquet",
                                  "sha256": "1" * 64, "bytes": 9, "rows": 7, "piece_sha256": "a" * 64}
        p.write_text(json.dumps(part))
        self.assertEqual(_done_record(m, COMMIT)["piece_sha256"], "a" * 64)
        c = self.run_once(stages=self.copy_stage(m), upload=["*.json"], skip=[],
                          record=lambda out: _done_record(out, COMMIT))
        self.assertEqual((c["done"], c["failed"]), (3, 0))
        self.assertEqual(self.store.get_json(f"done/{self.parts[0]['part']}.json")["piece_sha256"], "a" * 64)
        for value in ("A" * 64, None, ["a" * 64], {"sha256": "a" * 64}, 7):  # given means validated, never a TypeError
            part["clean"]["claim"]["piece_sha256"] = value
            p.write_text(json.dumps(part))
            with self.assertRaisesRegex(sv.PinsMissing, "piece_sha256", msg=repr(value)):
                _done_record(m, COMMIT)
        part["clean"]["claim"]["piece_sha256"] = "a" * 64  # in one part manifest and not in another
        p.write_text(json.dumps(part))
        claim = {k: v for k, v in part["clean"]["claim"].items() if k != "piece_sha256"}
        (m / "parts/train/ind-sa-fw2/part-00001.parquet.json").write_text(json.dumps(dict(part, clean=dict(part["clean"], claim=claim))))
        with self.assertRaisesRegex(sv.PinsMissing, "piece_sha256 .*missing"):
            _done_record(m, COMMIT)
        self.assertNotIn("piece_sha256", _done_record(write_manifests(self.tmp / "m2"), COMMIT))

    def test_main_pins_the_given_commit_and_refuses_one_that_is_not_40_hex(self):
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": self.copy_stage(write_manifests(self.tmp / "m")), "upload": ["*.json"]}))
        args = ["run", "--queue", str(self.queue), "--stages", str(st), "--store", str(self.tmp / "corpus" / "shared"),
                "--worker-class", "shared", "--work", str(self.work), "--idle-shutdown", "0", "--poll", "0"]
        err = io.StringIO()
        with unittest.mock.patch.object(sv, "done_record", _done_record), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(_main(args + ["--script-commit", "abc123"]), 2)
            self.assertFalse((self.tmp / "corpus").exists())  # refused before the store is opened
            self.assertEqual(_main(args + ["--script-commit", "f" * 40]), 0)
        self.assertIn("refused: --script-commit 'abc123' is not a 40-character", err.getvalue())
        self.assertEqual(self.store.get_json(f"done/{self.parts[0]['part']}.json")["pins"]["script_commit"], "f" * 40)

    def test_a_part_with_another_cleaner_or_tokenizer_than_pins_v1_is_refused(self):
        """Lab 6, section 4: "A part whose manifest names a different pin is refused." pins_v1.json holds the full values
        of cleaner 1.3 and the frozen p1536 tokenizer; main() gives done_record() them, so another value, or a cleaner
        that is not recorded, leaves the part without a done marker (exit 1), with nothing uploaded."""
        self.assertEqual({k: v[:8] for k, v in PINS.items()}, {"cleaner_sha256": "caabce25", "tokenizer_sha256": "e6b93a93", "dictionary_sha256": "12940dda", "encoder_sha256": "f88045b1"})
        m = self.tmp / "m"

        def manifests(cleaner=CLEANER, tokenizer=TOK):
            shutil.rmtree(m, ignore_errors=True)
            for p in write_manifests(m).rglob("*.json"):
                d = json.loads(p.read_text())
                d["tokenizer_sha256"] = tokenizer
                if "clean" in d:
                    d["clean"]["clean_py_sha256"] = cleaner
                p.write_text(json.dumps(d))
            return m
        self.assertEqual(_done_record(manifests(), COMMIT, PINS)["pins"]["cleaner_sha256"], CLEANER)
        with self.assertRaisesRegex(sv.PinsMissing, r"cleaner_sha256 cccccccccccc, but the run pins caabce257478 \(pins_v1"):
            _done_record(manifests(cleaner="c" * 64), COMMIT, PINS)
        with self.assertRaisesRegex(sv.PinsMissing, r"tokenizer_sha256 aaaaaaaaaaaa, but the run pins e6b93a93a605"):
            _done_record(manifests(tokenizer="a" * 64), COMMIT, PINS)
        (manifests() / self.PART).unlink()  # shard manifests only: no cleaner recorded
        with self.assertRaisesRegex(sv.PinsMissing, "cleaner_sha256: not recorded, the run pins caabce257478"):
            _done_record(m, COMMIT, PINS)
        self.assertEqual(_done_record(manifests(cleaner="c" * 64), COMMIT)["pins"]["cleaner_sha256"], "c" * 64)  # no `expected`
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": self.copy_stage(manifests(cleaner="c" * 64)), "upload": ["*.json"]}))
        args = ["run", "--queue", str(self.queue), "--stages", str(st), "--store", str(self.tmp / "corpus" / "shared"),
                "--worker-class", "shared", "--work", str(self.work), "--idle-shutdown", "0", "--poll", "0",
                "--script-commit", COMMIT]
        bad_file = self.tmp / "bad" / "pins_v1.json"
        bad_file.parent.mkdir()
        bad_file.write_text(json.dumps({"pins": dict(PINS, cleaner_sha256="caabce25")}))  # a prefix, not a full sha256
        err = io.StringIO()
        with unittest.mock.patch.object(sv, "done_record", _done_record), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            with unittest.mock.patch.object(sv, "PINS_FILE", bad_file):
                self.assertEqual(_main(args), 2)
            self.assertIn("refused: pins_v1.json: cleaner_sha256 must be a full sha256", err.getvalue())
            self.assertFalse((self.tmp / "corpus").exists())  # refused before the store is opened
            self.assertEqual(_main(args), 1)  # the run: every part fails
        self.assertEqual(self.done(), [])
        self.assertFalse((self.tmp / "corpus" / "shared" / "out").exists())
        self.assertIn("cleaner_sha256 cccccccccccc, but the run pins caabce257478",
                      self.store.get_json(f"state/{self.parts[0]['part']}.json")["error"])

    @unittest.skipUnless(subprocess.run(["git", "--version"], capture_output=True).returncode == 0
                         if shutil.which("git") else False, "git does not run here")
    def test_the_script_commit_is_the_head_of_a_clean_checkout(self):
        repo = self.tmp / "repo"
        repo.mkdir()
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="")
        (repo / "code.py").write_text("x = 1\n")
        for cmd in (["init", "-q"], ["add", "code.py"], ["-c", "commit.gpgsign=false", "commit", "-qm", "x"]):
            subprocess.run(["git", "-C", str(repo), *cmd], check=True, env=env, capture_output=True)
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (repo / "new.txt").write_text("not tracked")  # an untracked file does not change the code that runs
        self.assertEqual(_script_commit_of(repo), head)
        (repo / "code.py").write_text("x = 2\n")
        with self.assertRaisesRegex(sv.ScriptCommitError, "not committed"):
            _script_commit_of(repo)
        (self.tmp / "plain").mkdir()
        with self.assertRaisesRegex(sv.ScriptCommitError, "git rev-parse failed"):
            _script_commit_of(self.tmp / "plain")


class PinsFollowUp(Base):
    """#1502 follow-up (Team 1): pins_v1.json must hold both pins, and a store's done markers must have the run's
    pins, so that parts made with cleaner 1.3 are not skipped as done by a run pinned to another cleaner."""

    def args(self):
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": CHECK, "upload": UP, "skip": SKIP}))
        return ["run", "--queue", str(self.queue), "--stages", str(st), "--store", str(self.tmp / "corpus" / "shared"),
                "--worker-class", "shared", "--work", str(self.work), "--idle-shutdown", "0", "--poll", "0",
                "--script-commit", COMMIT]

    def mark_done(self, pins):  # a done marker for every part of the queue, as an earlier run wrote it
        for p in self.parts:
            self.store.put_json(f"done/{p['part']}.json", {"part": p["part"], "outputs": [], "pins": pins})

    def test_a_pins_file_without_both_pins_is_refused(self):
        bad_file = self.tmp / "bad" / "pins_v1.json"
        bad_file.parent.mkdir()
        cases = [({"pins": {}}, "cleaner_sha256, dictionary_sha256, encoder_sha256, tokenizer_sha256 must be"),
                 ({"pins": {"cleaner_sha256": CLEANER}}, "tokenizer_sha256 must be"),
                 ({"pins": dict(PINS, tokenizer_sha256="")}, "tokenizer_sha256 must be"),
                 ({"about": "no pins"}, 'no "pins" object')]
        for data, what in cases:
            bad_file.write_text(json.dumps(data))
            with self.assertRaisesRegex(sv.PinsMissing, what, msg=data):
                sv.expected_pins(bad_file)
            err = io.StringIO()
            with unittest.mock.patch.object(sv, "PINS_FILE", bad_file), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(_main(self.args()), 2, msg=data)
            self.assertIn("refused: pins_v1.json: ", err.getvalue())
            self.assertFalse((self.tmp / "corpus").exists())  # refused before the store is opened
        self.assertEqual(sv.expected_pins(sv.PINS_FILE), PINS)  # the repository's file has both

    def test_a_done_marker_with_other_pins_stops_the_run_before_any_claim(self):
        self.mark_done(dict(PINS, cleaner_sha256="c" * 64))  # done under another cleaner (say v1.3, the run pins v1.4)
        with self.assertRaisesRegex(sv.StorePinsRefused, r"3 done marker\(s\) made with other pins than pins_v1.json: "
                                    r"ind-xx-fw2.* \(cleaner_sha256 cccccccccccc, the run pins caabce257478\).*new store"):
            self.run_once(expected=PINS)
        self.mark_done({})  # a marker without pins (a rehearsal before Lab 6)
        with self.assertRaisesRegex(sv.StorePinsRefused, "cleaner_sha256 not recorded, the run pins caabce257478; "
                                    "dictionary_sha256 not recorded, the run pins 12940ddad79d; "
                                    "encoder_sha256 not recorded, the run pins f88045b11fb7; tokenizer_sha256 not recorded"):
            self.run_once(expected=PINS)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(_main(self.args()), 2)  # main() passes pins_v1.json's pins to run()
        self.assertIn("refused: 3 done marker(s) made with other pins", err.getvalue())
        store = self.tmp / "corpus" / "shared"
        self.assertEqual(sorted(p.name for p in store.iterdir()), ["done"])  # no claim, state or upload
        self.assertEqual(self.run_once()["skipped"], 3)  # without `expected` (Team 1's store checks): skipped as before

    def test_a_done_marker_with_the_run_pins_is_skipped_as_before(self):
        self.mark_done(dict(PINS, script_commit=COMMIT))
        c = self.run_once(expected=PINS)
        self.assertEqual(c, {"done": 0, "failed": 0, "skipped": 3, "claimed_elsewhere": 0})
        self.assertFalse((self.tmp / "corpus" / "shared" / "claims").exists())


class ShardBlocks(unittest.TestCase):
    """TSAI, 5 Dec: every queue part gets a block of shard numbers (64, or a power of two below it for a very big pack)."""

    def test_every_queue_part_gets_a_block_of_64_shard_numbers_in_its_pack(self):
        q = [{"part": "pk-a--x0.parquet"}, {"part": "pk-b--y0.parquet"}, {"part": "pk-a--x1.parquet"}, {"part": "pk-a--x2.parquet"}]
        out = sv.assign_first_shards(q)
        self.assertEqual([(p["part"], p["first_shard"], p["max_shards"]) for p in out],
                         [("pk-a--x0.parquet", 0, 64), ("pk-b--y0.parquet", 0, 64), ("pk-a--x1.parquet", 64, 64), ("pk-a--x2.parquet", 128, 64)])

    def test_a_big_pack_gets_a_smaller_block_and_a_too_big_pack_is_refused(self):
        self.assertEqual(sv.pack_block(15_625), 64)
        self.assertEqual(sv.pack_block(15_626), 32)
        self.assertEqual(sv.pack_block(27_938), 32)
        self.assertEqual(sv.pack_block(1_000_000), 1)
        with self.assertRaisesRegex(sv.QueueRefused, "six digits"):
            sv.pack_block(1_000_001)
        big = [{"part": f"pk-a--f{i}.parquet"} for i in range(20_000)]
        out = sv.assign_first_shards(big)
        self.assertEqual((out[-1]["first_shard"], out[-1]["max_shards"]), (19_999 * 32, 32))
        self.assertLess(out[-1]["first_shard"] + out[-1]["max_shards"], sv.SHARD_NUMBER_LIMIT + 1)

    def test_a_pack_over_several_file_lists_is_numbered_once(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            head = "pack_id,hub_id,revision,path,bytes,sha256\n"
            (d / "source_list_v1.csv").write_text("pack_id,worker\nen-dclm,shared\nin-hi,shared\n")
            (d / "source_list_v1_files_english_1.csv").write_text(head + "".join(f"en-dclm,h/d,r,a/{i}.parquet,10,{'0' * 64}\n" for i in range(3)))
            (d / "source_list_v1_files_english_2.csv").write_text(head + "".join(f"en-dclm,h/d,r,b/{i}.parquet,10,{'0' * 64}\n" for i in range(2)) + f"in-hi,h/i,r,c.parquet,10,{'0' * 64}\n")
            first = {r["part"]: r["first_shard"] for r in sv.queue_from_source_list(d / "source_list_v1_files_english_1.csv")}
            second = {r["part"]: r["first_shard"] for r in sv.queue_from_source_list(d / "source_list_v1_files_english_2.csv")}
            self.assertEqual(sorted(first.values()), [0, 64, 128])
            self.assertEqual(sorted(v for k, v in second.items() if k.startswith("en-dclm")), [192, 256])  # no number repeats
            self.assertEqual(second["in-hi--c.parquet"], 0)
            only = {r["part"]: r["first_shard"] for r in sv.queue_from_source_list(d / "source_list_v1_files_english_2.csv", packs={"en-dclm"})}
            self.assertEqual(sorted(only.values()), [192, 256])  # does not depend on --pack

    def test_the_stage_command_gets_first_shard_and_max_shards_filled_in(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            raw = d / "raw"
            raw.mkdir()
            stages = [{"name": "echo", "cmd": ["{python}", "-c", "import sys; open(sys.argv[1] + '/n.txt', 'w').write(sys.argv[2] + ' ' + sys.argv[3])",
                                                "{out}", "{first_shard}", "{max_shards}"]}]
            out = sv.run_stages({"part": "pk-a--x1.parquet", "first_shard": 64, "max_shards": 32}, raw, d / "work", stages)
            self.assertEqual((out / "n.txt").read_text(), "64 32")
            with self.assertRaises(sv.QueueRefused):  # a queue from before the blocks has no first_shard: refused, not numbered from 0
                sv.run_stages({"part": "pk-a--x9.parquet"}, raw, d / "work2", stages)

    def test_the_stage_files_pass_first_shard_and_max_shards_to_the_writer(self):
        import json
        for name in ("stages_team1_template.json", "stages_fw2_part_f2.json", "stages_fw2_part_nof2.json"):
            stages = json.loads((Path(sv.__file__).parent / name).read_text())["stages"]
            cmd = next(st["cmd"] for st in stages if st["name"] == "shards")
            self.assertEqual((cmd[cmd.index("--first-shard") + 1], cmd[cmd.index("--max-shards") + 1]), ("{first_shard}", "{max_shards}"), name)


def write_lanes(folder, rows, name="caps.csv"):
    """A caps file with the columns make-queue --lanes reads: pack_id, lane, lane_cap_b."""
    p = Path(folder) / name
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pack_id", "lane", "lane_cap_b"])
        w.writerows(rows)
    return p


class Lanes(unittest.TestCase):
    """TSAI's follow-up on #1456: make-queue copies each pack's lane and lane cap into its queue entries."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        write_sources(self.tmp, {"code-go": "shared", "ind-pa-fw2": "shared", "ind-hi-fw2": "shared"})
        self.files = write_files(self.tmp, ["code-go", "ind-pa-fw2", "ind-hi-fw2"])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def make_queue(self, lanes):
        q, err = self.tmp / "q.jsonl", io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = _main(["make-queue", "--source-list", str(self.files), "--lanes", str(lanes), "--out", str(q)])
        return rc, q, err.getvalue()

    def test_every_entry_gets_its_pack_lane_and_cap(self):
        rc, q, _ = self.make_queue(write_lanes(self.tmp, [("code-go", "code", "350"), ("ind-pa-fw2", "indic-pa", ""),
                                                          ("ind-hi-fw2", "indic-hi", "9.9")]))
        self.assertEqual(rc, 0)
        got = {p["part"].split("--")[0]: (p["lane"], p.get("lane_cap_b")) for p in sv.read_queue(q)}
        self.assertEqual(got, {"code-go": ("code", 350.0), "ind-pa-fw2": ("indic-pa", None),
                               "ind-hi-fw2": ("indic-hi", 9.9)})

    def test_without_lanes_the_entries_have_none(self):
        self.assertTrue(all("lane" not in p for p in sv.queue_from_source_list(self.files)))

    def test_a_pack_without_a_lane_is_refused_and_nothing_is_written(self):
        rc, q, err = self.make_queue(write_lanes(self.tmp, [("code-go", "code", "350"), ("ind-pa-fw2", "", ""),
                                                            ("ind-hi-fw2", "indic-hi", "9.9")]))
        self.assertEqual(rc, 2)
        self.assertIn("ind-pa-fw2--ind-pa-fw2__rawfile.txt", err)
        self.assertFalse(q.exists())

    def test_two_caps_for_one_lane_or_a_bad_cap_are_refused(self):
        for rows, msg in [([("code-go", "code", "350"), ("ind-pa-fw2", "code", "300")], "two caps"),
                          ([("code-go", "code", "350"), ("ind-pa-fw2", "code", "")], "two caps"),
                          ([("code-go", "code", "-1")], "not a number >= 0"),
                          ([("code-go", "code", "nan")], "not a number >= 0"),
                          ([("code-go", "co/de", "1")], "has a"),
                          ([("code-go", "code", "1"), ("code-go", "web", "1")], "two lanes")]:
            with self.assertRaisesRegex(sv.QueueRefused, msg):
                sv.source_lanes(write_lanes(self.tmp, rows))

    def test_the_queue_passes_the_sharded_global_dedup_lane_check(self):
        """read_lanes of teams/01-data-a/dedup/global_dedup_sharded.py (#1456) is the reader of these fields."""
        sys.path.insert(0, str(HERE.parent.parent / "01-data-a" / "dedup"))
        try:
            import global_dedup_sharded as gds
        except ImportError as e:
            self.skipTest(f"global_dedup_sharded is not importable here: {e}")
        finally:
            sys.path.pop(0)
        _, q, _ = self.make_queue(write_lanes(self.tmp, [("code-go", "code", "350"), ("ind-pa-fw2", "indic-pa", ""),
                                                         ("ind-hi-fw2", "indic-hi", "9.9")]))
        lanes, caps = gds.read_lanes(q)
        self.assertEqual(sorted(set(lanes.values())), ["code", "indic-hi", "indic-pa"])
        self.assertEqual(caps, {"code": 350.0, "indic-pa": None, "indic-hi": 9.9})
        with self.assertRaises(gds.Fatal):  # and the same check refuses a queue made without --lanes
            q2 = self.tmp / "q2.jsonl"
            q2.write_text("".join(json.dumps(p) + "\n" for p in sv.queue_from_source_list(self.files)), encoding="utf-8")
            gds.read_lanes(q2)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is gone for our purposes
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z" if Path(f"/proc/{pid}").exists() else subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")
    except OSError:
        return True


# a stage that starts a descendant, writes its pid, and blocks (V2-LD-009)
BLOCKED = [{"name": "blocked", "cmd": ["{python}", "-I", "-c",
            "import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); "
            "open(sys.argv[1] + '/child.pid', 'w').write(str(c.pid)); time.sleep(600)", "{out}"]}]


class StageLimits(Base):
    FAST = {"stall_s": 1, "min_s": 3600, "grace": 1, "poll": 0.05}

    def test_deadline_is_size_aware_and_a_stage_can_override_it(self):
        self.assertEqual(sv.stage_limits({}, 0)[0], sv.DEFAULT_STAGE_MIN_S)
        big = sv.DEFAULT_STAGE_MIN_BYTES_PER_S * 100_000
        self.assertEqual(sv.stage_limits({}, big)[0], 100_000)
        self.assertEqual(sv.stage_limits({"timeout_s": 5, "stall_s": 2}, big), (5.0, 2.0))

    def test_blocked_stage_is_ended_with_its_descendants(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        t0 = time.monotonic()
        with self.assertRaisesRegex(sv.StageTimeout, "no progress"):
            sv.run_stages(self.parts[0], raw, self.tmp / "w", BLOCKED, limits=self.FAST)
        self.assertLess(time.monotonic() - t0, 30)
        child = int((self.tmp / "w" / "00-blocked" / "child.pid").read_text())
        time.sleep(0.2)
        self.assertFalse(_alive(child), "the descendant of the blocked stage is still running")

    def test_deadline_ends_a_stage_that_keeps_writing(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        busy = [{"name": "busy", "timeout_s": 1, "cmd": ["{python}", "-I", "-c", "import sys, time\nwhile True:\n    open(sys.argv[1] + '/x', 'a').write('y'); time.sleep(0.05)", "{out}"]}]
        with self.assertRaisesRegex(sv.StageTimeout, "deadline"):
            sv.run_stages(self.parts[0], raw, self.tmp / "w", busy, limits=self.FAST)

    def test_a_stage_that_finishes_is_unaffected(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        ok = [{"name": "ok", "cmd": ["{python}", "-I", "-c", "print('hi')"]}]
        self.assertEqual(sv.run_stages(self.parts[0], raw, self.tmp / "w", ok, limits=self.FAST), self.tmp / "w" / "00-ok")

    def test_run_counts_the_timeout_records_it_releases_the_claim_and_other_parts_go_on(self):
        blocked_first = [{"name": "s", "timeout_s": 1, "stall_s": 1, "cmd": ["{python}", "-I", "-c",
                          "import sys, time\nif '000000' in sys.argv[3]:\n    time.sleep(600)\nimport pathlib; " + REV, "{in}", "{out}", "{part}"]}]
        c = self.run_once(stages=blocked_first, stage_limits_cfg={"grace": 1, "poll": 0.05})
        self.assertEqual((c["done"], c["failed"], c["timed_out"]), (2, 1, 1))
        first = self.parts[0]["part"]
        self.assertEqual(self.store.get_json(f"state/{first}.json")["status"], "failed")
        self.assertIn("process group was ended", self.store.get_json(f"state/{first}.json")["error"])
        rows = [json.loads(x) for x in (self.work / "stage_timeouts.jsonl").read_text().splitlines()]
        self.assertEqual([r["part"] for r in rows], [first])
        self.assertFalse(self.store.exists(f"done/{first}.json"))
        claim = self.store.get_json(f"claims/{first}.json")  # released: another worker can take it at once
        self.assertTrue(claim.get("released") or claim.get("expires", 1) <= time.time() or claim.get("worker") in (None, ""), claim)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("pgrep"), "needs bash and pgrep")
    def test_stop_leaves_no_descendant(self):
        """start_workers.sh stop, and a SIGTERM to the worker, end the stage's process group."""
        import signal
        raw = self.tmp / "raw"
        raw.mkdir()
        script = self.tmp / "w.py"
        script.write_text(f"import sys, signal\nsys.path.insert(0, {str(HERE)!r})\nimport stream_v1 as sv\n"
                          "signal.signal(signal.SIGTERM, lambda *a: (sv.kill_live_groups(), sys.exit(1)))\n"
                          f"sv.run_stages({self.parts[0]!r}, __import__('pathlib').Path({str(raw)!r}), __import__('pathlib').Path({str(self.tmp / 'w')!r}), {BLOCKED!r})\n")
        p = subprocess.Popen([sys.executable, str(script)])
        pidfile = self.tmp / "w" / "00-blocked" / "child.pid"
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.1)
        child = int(pidfile.read_text())
        self.assertTrue(_alive(child))
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
        time.sleep(0.5)
        self.assertFalse(_alive(child), "stop left the stage's descendant running")


# V3-LD-003: a stage and an encoder-like descendant that both keep writing into the work folder
WRITER = [{"name": "writer", "cmd": ["{python}", "-I", "-c",
           "import os, subprocess, sys, time\n"
           "d = sys.argv[1]\n"
           "loop = 'import sys, time\\nwhile True:\\n    open(sys.argv[1], \"a\").write(\"x\"); time.sleep(0.05)'\n"
           "c = subprocess.Popen([sys.executable, '-c', loop, d + '/child.log'])\n"
           "open(d + '/child.pid', 'w').write(str(c.pid)); open(d + '/stage.pid', 'w').write(str(os.getpid()))\n"
           "while True:\n    open(d + '/stage.log', 'a').write('y'); time.sleep(0.05)", "{out}"]}]


class WorkerLoss(Base):
    """V3-LD-003: SIGKILL of the worker (an OOM kill) must not leave the stage or its descendants running."""

    def _start_worker(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        script = self.tmp / "w.py"
        script.write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport stream_v1 as sv\n"
                          f"sv.run_stages({self.parts[0]!r}, __import__('pathlib').Path({str(raw)!r}), __import__('pathlib').Path({str(self.tmp / 'w')!r}), {WRITER!r})\n")
        p = subprocess.Popen([sys.executable, str(script)])
        out = self.tmp / "w" / "00-writer"
        for _ in range(100):
            if (out / "child.pid").exists() and (out / "child.pid").read_text() and (out / "stage.pid").exists() and (out / "stage.pid").read_text():
                break
            time.sleep(0.1)
        return p, out, int((out / "stage.pid").read_text()), int((out / "child.pid").read_text())

    def test_sigkill_of_the_worker_ends_the_stage_and_its_descendant_and_stops_all_writes(self):
        import signal
        p, out, stage, child = self._start_worker()
        try:
            self.assertTrue(_alive(stage) and _alive(child))
            p.send_signal(signal.SIGKILL)
            p.wait(timeout=30)
            end = time.monotonic() + 30
            while time.monotonic() < end and (_alive(stage) or _alive(child)):
                time.sleep(0.2)
            self.assertFalse(_alive(stage), "the stage survived the loss of its worker")
            self.assertFalse(_alive(child), "the stage's descendant survived the loss of its worker")
            sizes = [(out / n).stat().st_size for n in ("child.log", "stage.log")]
            time.sleep(0.5)
            self.assertEqual(sizes, [(out / n).stat().st_size for n in ("child.log", "stage.log")], "an old process still writes the work folder")
        finally:
            for pid in (stage, child):
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass

    def test_a_worker_that_ends_the_stage_normally_leaves_nothing_and_no_guardian(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        ok = [{"name": "ok", "cmd": ["{python}", "-I", "-c", "print('hi')"]}]
        started = []
        real = sv._start_guardian

        def spy(*a, **kw):
            g = real(*a, **kw)
            started.append(g)
            return g
        with unittest.mock.patch.object(sv, "_start_guardian", spy):
            sv.run_stages(self.parts[0], raw, self.tmp / "w", ok, limits={"stall_s": 1, "min_s": 3600, "grace": 1, "poll": 0.05})
        self.assertEqual(len(started), 1)
        self.assertIsNotNone(started[0].poll(), "the guardian of a finished stage is still running")
        self.assertEqual(started[0].returncode, 0)                    # it left because it was told "done", it did not end a group

    def test_a_timeout_still_ends_the_group_with_the_guardian_in_place(self):
        raw = self.tmp / "raw"
        raw.mkdir()
        with self.assertRaisesRegex(sv.StageTimeout, "no progress"):
            sv.run_stages(self.parts[0], raw, self.tmp / "w", BLOCKED, limits={"stall_s": 1, "min_s": 3600, "grace": 1, "poll": 0.05})
        time.sleep(0.3)
        self.assertFalse(_alive(int((self.tmp / "w" / "00-blocked" / "child.pid").read_text())))


if __name__ == "__main__":
    unittest.main()
