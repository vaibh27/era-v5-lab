"""test_queue_admission_v3.py - AUDIT-V3 PK-001, PK-002, PK-003 (and the PK-004 binding): one supported launch makes the queue, its admission
sidecar and its verify sample together; admission binds every queued part (files, split, shard range); shard ranges come from the canonical
catalog, not from the queue's folder. CPU only, no network; the real second-pack scripts run against tiny local inputs."""
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import admission  # noqa: E402
import pilot_ledger as pl  # noqa: E402
import stream_v1 as sv  # noqa: E402

REV = "a" * 40
REG_HEAD = ["dataset_id", "decision", "active", "recommended_stage", "packs", "adapter", "status", "blockers",
            "pilot_ceiling_bytes", "pilot_ceiling_tokens", "revision_pin", "licence_note"]
FILE_HEAD = ["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"]
FINAL_ENC_SHA = "f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44"
FINAL_DICT_SHA = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"


def cli(args):
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        rc = sv.main([str(x) for x in args])
    return rc, o.getvalue(), e.getvalue()


class Fixture(unittest.TestCase):
    """A registry, a caps file, a catalog of N files per pack (ind-hi-fw2 CORE, ind-gu-fw2 PILOT), all local."""
    N = 5

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.reg, self.caps, self.cat = self.tmp / "reg.csv", self.tmp / "caps.csv", self.tmp / "catalog"
        self.cat.mkdir()
        with open(self.reg, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=REG_HEAD)
            w.writeheader()
            for ds, dec, pack, ceil in (("a/core", "CORE", "ind-hi-fw2", ""), ("a/pilot", "PILOT", "ind-gu-fw2", "100000")):
                w.writerow({k: "" for k in REG_HEAD} | dict(dataset_id=ds, decision=dec, packs=pack, status="READY", active="yes", pilot_ceiling_bytes=ceil,
                                                            pilot_ceiling_tokens="1000" if ceil else "", recommended_stage="D1", licence_note="receipt",
                                                            revision_pin="REQUIRED_BEFORE_INGESTION"))
        with open(self.tmp / "source_list_v1.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "worker"])
            w.writeheader()
            for p in ("ind-hi-fw2", "ind-gu-fw2"):
                w.writerow(dict(lane="x", pack_id=p, worker="shared"))
        with open(self.caps, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "lane_cap_b", "pack_id", "queued", "cap_tokens_b"])
            w.writeheader()
            for p in ("ind-hi-fw2", "ind-gu-fw2"):
                w.writerow(dict(lane=f"l-{p}", lane_cap_b="", pack_id=p, queued="yes", cap_tokens_b="1"))
        self.rows = []
        for p in ("ind-hi-fw2", "ind-gu-fw2"):
            for i in range(self.N):
                d = bytes([65 + i]) * (40 + i)
                src = self.tmp / f"{p}-{i}.txt"
                src.write_bytes(d)
                self.rows.append(dict(lane="x", pack_id=p, hub_id="h/x", revision=REV, path=f"{p}/f{i}.txt", bytes=len(d), sha256=hashlib.sha256(d).hexdigest(), url=str(src)))
        self.catalog_csv = self.cat / "source_list_v1_files.csv"
        self.write_list(self.catalog_csv, self.rows)
        self.ledger = self.tmp / "ledger" / "pilot.json"

    def write_list(self, path, rows):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FILE_HEAD)
            w.writeheader()
            w.writerows(rows)
        return path

    def make(self, out, rows=None, packs=("ind-hi-fw2",), ledger=True, extra=()):
        src = self.write_list(Path(out).parent / (Path(out).name + ".src.csv"), rows if rows is not None else self.rows)
        shutil.copy(self.tmp / "source_list_v1.csv", Path(src).parent / "source_list_v1.csv")
        args = ["make-queue", "--source-list", src, "--registry", self.reg, "--lanes", self.caps, "--allocation-catalog", self.cat, "--out", out]
        for p in packs:
            args += ["--pack", p]
        if ledger:
            args += ["--pilot-ledger", self.ledger]
        return cli(args + list(extra))


class PK003Allocation(Fixture):
    def shard_ranges(self, q):
        return {p["part"]: (p["first_shard"], p["max_shards"]) for p in sv.read_queue(q)}

    def test_disjoint_subsets_in_different_folders_keep_their_ranges(self):
        core = [r for r in self.rows if r["pack_id"] == "ind-hi-fw2"]
        full = self.tmp / "full" / "q.jsonl"
        self.assertEqual(self.make(full)[0], 0)
        want = self.shard_ranges(full)
        a, b = self.tmp / "m1" / "x.jsonl", self.tmp / "m2" / "other-name.jsonl"
        self.assertEqual(self.make(a, [core[3]])[0], 0)
        self.assertEqual(self.make(b, [core[1], core[4]])[0], 0)
        got = {**self.shard_ranges(a), **self.shard_ranges(b)}
        for part, rng in got.items():
            self.assertEqual(rng, want[part], part)
        self.assertEqual(len(got), 3)
        spans = sorted((f, f + m) for f, m in got.values())
        self.assertTrue(all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)), spans)
        # reverse order and a renamed queue: the same ranges
        c = self.tmp / "m3" / "renamed.jsonl"
        self.assertEqual(self.make(c, [core[4], core[1]])[0], 0)
        self.assertEqual(self.shard_ranges(c), {k: want[k] for k in self.shard_ranges(c)})

    def test_a_part_the_catalog_does_not_number_is_refused(self):
        extra = dict(self.rows[0], path="ind-hi-fw2/new.txt")
        rc, _, err = self.make(self.tmp / "n" / "q.jsonl", [self.rows[0], extra])[0:3]
        self.assertEqual(rc, 2)
        self.assertIn("canonical allocation catalog", err)
        self.assertFalse((self.tmp / "n" / "q.jsonl").exists())

    def test_the_reviewers_repro_on_the_committed_catalog(self):
        """Two one-row lists from different pinned ind-hi-fw2 files, the real CLI in separate folders: the ranges must not collide."""
        sup = HERE.parent / "supply"
        rows = [r for r in csv.DictReader(open(sup / "source_list_v1_files.csv")) if r["pack_id"] == "ind-hi-fw2"]
        self.assertGreaterEqual(len(rows), 3)
        out = []
        for i, r in enumerate((rows[0], rows[2])):
            d = self.tmp / f"rep{i}"
            d.mkdir()
            self.write_list(d / "one.csv", [r])
            shutil.copy(sup / "source_list_v1.csv", d / "source_list_v1.csv")
            q = d / "queue.jsonl"
            rc, _, err = cli(["make-queue", "--source-list", d / "one.csv", "--pack", "ind-hi-fw2", "--registry", HERE.parent / "registry" / "source_registry_v1.csv",
                              "--lanes", sup / "source_list_v1_caps_1t.csv", "--out", q])
            self.assertEqual(rc, 0, err)
            out.append(sv.read_queue(q)[0])
        self.assertNotEqual(out[0]["first_shard"], out[1]["first_shard"])
        self.assertEqual((out[0]["first_shard"], out[1]["first_shard"]), (0 * out[0]["max_shards"], 2 * out[1]["max_shards"]))

    def test_text_pieces_and_row_groups_keep_their_ranges_in_a_subset(self):
        big = dict(self.rows[0], path="ind-hi-fw2/big.txt", bytes=1000, sha256="0" * 64)
        pq = dict(self.rows[1], path="ind-hi-fw2/big.parquet", bytes=1000, sha256="1" * 64)
        self.write_list(self.catalog_csv, [self.rows[2], big, pq])
        footers = lambda url, n: [(100, 10)] * 6          # six row groups of 100 compressed bytes, 10 rows each
        places = sv.canonical_places(self.cat, {"ind-hi-fw2"}, split_bytes=250, piece_bytes=400, footers=footers)
        full = sv.queue_from_source_list(self.catalog_csv, split_bytes=250, piece_bytes=400, footers=footers, places=places, sources=self.tmp / "source_list_v1.csv")
        sub_csv = self.write_list(self.tmp / "sub" / "one.csv", [big])
        sub = sv.queue_from_source_list(sub_csv, split_bytes=250, piece_bytes=400, footers=footers, places=places, sources=self.tmp / "source_list_v1.csv")
        by = {p["part"]: (p["first_shard"], p["max_shards"]) for p in full}
        self.assertGreater(len(sub), 1)
        for p in sub:
            self.assertEqual((p["first_shard"], p["max_shards"]), by[p["part"]])
        spans = sorted((f, f + m) for f, m in by.values())
        self.assertTrue(all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)))
        # the old numbering (sibling lists of the cut) would have started this subset at 0
        old = sv.queue_from_source_list(sub_csv, split_bytes=250, piece_bytes=400, footers=footers, sources=self.tmp / "source_list_v1.csv")
        self.assertNotEqual([p["first_shard"] for p in old], [p["first_shard"] for p in sub])

    def test_a_changed_splitter_policy_changes_the_allocation_identity(self):
        a = sv.allocation_identity(sv.canonical_places(self.cat, {"ind-hi-fw2"}), {"ind-hi-fw2"}, 0, 0)
        b = sv.allocation_identity(sv.canonical_places(self.cat, {"ind-hi-fw2"}, piece_bytes=30), {"ind-hi-fw2"}, 0, 30)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a["catalog_sha256"], b["catalog_sha256"])


class PK002Admission(Fixture):
    def setUp(self):
        super().setUp()
        self.q = self.tmp / "q" / "queue.jsonl"
        self.assertEqual(self.make(self.q)[0], 0)
        self.side = Path(str(self.q) + ".admission.json")
        self.stages = self.tmp / "stages.json"
        self.stages.write_text(json.dumps({"stages": [{"name": "x", "cmd": ["true"]}], "upload": ["*.json"]}))

    def run_worker(self, queue=None, extra=()):
        store = self.tmp / "store" / "corpus" / "shared"
        rc, out, err = cli(["run", "--queue", queue or self.q, "--stages", self.stages, "--store", store, "--worker-class", "shared",
                            "--work", self.tmp / "work", "--script-commit", "a" * 40, "--dry-run"] + list(extra))
        return rc, out, err, store

    def mutate(self, fn):
        parts = sv.read_queue(self.q)
        fn(parts)
        self.q.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in parts))

    def test_an_untouched_queue_passes_the_worker_check(self):
        rc, _, err, _ = self.run_worker()
        self.assertEqual(rc, 0, err)

    def test_the_four_negative_controls_refuse_before_any_io(self):
        def url(ps): ps[0]["files"][0]["url"] = "https://example.invalid/other"
        def sha(ps): ps[0]["files"][0]["sha256"] = "f" * 64
        def size(ps): ps[0]["files"][0]["bytes"] += 1
        def split(ps): ps[0]["split"] = "heldout"
        def newpart(ps): ps.append(dict(ps[0], part="ind-hi-fw2--new.txt", claim_file="new.txt", first_shard=9000))
        def shards(ps): ps[0]["first_shard"] += 1
        def maxs(ps): ps[0]["max_shards"] = 1000
        orig = self.q.read_text()
        for fn in (url, sha, size, split, newpart, shards, maxs):
            self.q.write_text(orig)
            self.mutate(fn)
            rc, _, err, store = self.run_worker()
            self.assertEqual(rc, 2, fn.__name__)
            self.assertRegex(err, "admitted record|no admitted record", fn.__name__)
            self.assertFalse(store.exists(), fn.__name__)                      # refused before the store was opened
            self.assertFalse((self.tmp / "work").exists(), fn.__name__)

    def test_a_relabelled_digest_does_not_authorize_new_content(self):
        man = json.loads(self.side.read_text())
        self.mutate(lambda ps: ps[0]["files"][0].update(url="https://example.invalid/x"))
        self.mutate(lambda ps: [p.update(admission=man["digest"]) for p in ps])
        self.assertEqual(self.run_worker()[0], 2)
        # a manifest edited in place no longer matches its own digest
        man["parts"][sv.read_queue(self.q)[0]["part"]] = "0" * 64
        self.side.write_text(json.dumps(man))
        rc, _, err, _ = self.run_worker()
        self.assertEqual((rc, "matching digest" in err), (2, True), err)

    def test_a_valid_subset_gets_its_own_membership_proof(self):
        sub = self.tmp / "sub" / "queue.jsonl"
        rc, out, err = cli(["select-queue", "--queue", self.q, "--out", sub, "--max-parts", 2])
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(sv.read_queue(sub)), 2)
        m, parent = json.loads(Path(str(sub) + ".admission.json").read_text()), json.loads(self.side.read_text())
        self.assertEqual(m["parent"], parent["digest"])
        self.assertNotEqual(m["digest"], parent["digest"])
        self.assertEqual(len(m["parts"]), 2)
        self.assertEqual(self.run_worker(sub)[0], 0)
        # a part outside the parent, or an edited part, is not carried into a subset
        foreign = self.tmp / "foreign" / "queue.jsonl"
        foreign.parent.mkdir()
        parts = sv.read_queue(self.q)
        parts[0]["files"][0]["bytes"] += 5
        foreign.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in parts))
        shutil.copy(self.side, str(foreign) + ".admission.json")
        rc, _, err = cli(["select-queue", "--queue", foreign, "--out", self.tmp / "foreign" / "out.jsonl"])
        self.assertEqual(rc, 2)
        self.assertFalse((self.tmp / "foreign" / "out.jsonl").exists())

    def test_the_bypass_is_refused_under_the_release_profile(self):
        self.assertEqual(cli(["run", "--queue", self.q, "--stages", self.stages, "--store", "x", "--worker-class", "shared", "--work", self.tmp / "w",
                              "--allow-unadmitted", "--release-profile"])[0], 2)
        rc, _, err = cli(["make-queue", "--sha256sums", self.tmp, "--worker-class", "shared", "--allow-unadmitted", "--release-profile", "--out", self.tmp / "z.jsonl"])
        self.assertEqual(rc, 2)
        self.assertIn("release-profile", err)


class Pk004Binding(Fixture):
    def test_the_pilot_ledger_id_is_in_the_manifest_and_the_worker_binds_it(self):
        q = self.tmp / "p" / "queue.jsonl"
        rc, _, err = self.make(q, packs=("ind-gu-fw2",))
        self.assertEqual(rc, 0, err)
        man = json.loads(Path(str(q) + ".admission.json").read_text())
        self.assertEqual(man["pilot_ledger_id"], pl.ledger_id(self.ledger))
        sv.bind_pilot_ledger(man, self.ledger)
        other = self.tmp / "other" / "pilot.json"
        pl.ledger_id(other)
        with self.assertRaises(sv.QueueRefused):
            sv.bind_pilot_ledger(man, other)
        with self.assertRaises(sv.QueueRefused):
            sv.bind_pilot_ledger(man, None)
        self.assertEqual(self.make(self.tmp / "p2" / "queue.jsonl", packs=("ind-gu-fw2",), ledger=False)[0], 2)   # no ledger, no PILOT queue


def exe(path, text):
    Path(path).write_text(text)
    Path(path).chmod(Path(path).stat().st_mode | stat.S_IEXEC)


class PK001Launcher(Fixture):
    """The real second_pack_queue.sh, start_workers.sh and upload/run_second_pack.sh against tiny local inputs."""

    def env(self, **kw):
        e = dict(os.environ, PY=sys.executable, SOURCE_LIST=str(self.catalog_csv), REGISTRY=str(self.reg), LANES=str(self.caps), ALLOCATION_CATALOG=str(self.cat),
                 PILOT_LEDGER=str(self.ledger), PACK="ind-hi-fw2", FREE_KB=str(10 ** 9), HEADROOM_GB="1", MAX_PARTS="3")
        shutil.copy(self.tmp / "source_list_v1.csv", self.cat / "source_list_v1.csv")
        e.update(kw)
        return e

    def sh(self, script, env, *args, cwd=REPO):
        return subprocess.run(["bash", str(script), *args], cwd=cwd, env=env, capture_output=True, text=True)

    def test_one_command_makes_queue_sidecar_and_sample_together(self):
        q = self.tmp / "run" / "queue.jsonl"
        e = self.env(QUEUE=str(q))
        r = self.sh(HERE / "second_pack_queue.sh", e)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        side, sample = Path(str(q) + ".admission.json"), q.with_name("verify_sample.json")
        self.assertTrue(q.is_file() and side.is_file() and sample.is_file())
        self.assertEqual(len(sv.read_queue(q)), 3)                                  # MAX_PARTS bounded the FINAL queue
        self.assertEqual(json.loads(sample.read_text())["queue_sha256"], hashlib.sha256(q.read_bytes()).hexdigest())   # the sample is bound to the final queue
        sv.check_admission(sv.read_queue(q), sv.load_admission(side))
        self.assertIn("QUEUE_ADMISSION=" + json.loads(side.read_text())["digest"], r.stdout)
        # the same invocation again: the same identities, nothing rebuilt
        before = (q.read_bytes(), side.read_bytes(), sample.read_bytes())
        r2 = self.sh(HERE / "second_pack_queue.sh", e)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("reusing", r2.stdout)
        self.assertEqual(before, (q.read_bytes(), side.read_bytes(), sample.read_bytes()))

    def test_a_refusal_leaves_nothing_in_place(self):
        q = self.tmp / "run" / "queue.jsonl"
        r = self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q), PACK="pk-nope"))
        self.assertEqual(r.returncode, 2)
        self.assertEqual([p.name for p in q.parent.iterdir()], [])
        r = self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q), LANES=str(self.tmp / "missing.csv")))
        self.assertEqual(r.returncode, 2)
        self.assertEqual([p.name for p in q.parent.iterdir()], [])

    def worker_env(self, q, sample):
        stages = HERE / "stages_top1m_v14.json"
        work = REPO / "out" / f"v3pk-{os.getpid()}-{time.time_ns()}"
        self.addCleanup(shutil.rmtree, work, True)
        return dict(os.environ, QUEUE=str(q), STORE=str(self.tmp / "corpus" / "shared"), WORK_ROOT=str(work.relative_to(REPO)), STAGES_TEMPLATE=str(stages),
                    VERIFY_SAMPLE=str(sample), DICT_DIR=str(self.tmp), ENCODER="/bin/true", DATASET_VERSION="corpus-v1", BYTE_TABLE_DIR=str(self.tmp),
                    BYTE_TABLE_SHA256="0" * 64, SCRIPT_COMMIT="a" * 40, VCPU="2", PREFIX="t", DRY="1", PILOT_LEDGER=str(self.ledger)), work

    def test_start_workers_takes_the_made_queue_and_refuses_a_sample_of_another_queue(self):
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q))).returncode, 0)
        sample = q.with_name("verify_sample.json")
        e, work = self.worker_env(q, sample)
        r = self.sh(HERE / "start_workers.sh", e, "start", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        log = work / "logs" / "t-w1.log"
        for _ in range(100):
            if log.exists() and "done markers pin" in log.read_text():
                break
            time.sleep(0.1)
        self.assertIn("done markers pin", log.read_text())                           # the worker's admission check passed and the dry run ran
        # a sample made from another queue
        q2 = self.tmp / "run2" / "queue.jsonl"
        self.assertEqual(self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q2), MAX_PARTS="2")).returncode, 0)
        e2, _ = self.worker_env(q, q2.with_name("verify_sample.json"))
        r = self.sh(HERE / "start_workers.sh", e2, "start", "1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("not this queue's sample", r.stderr)

    def test_a_missing_sidecar_or_a_mutated_queue_stops_the_worker_before_a_download(self):
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q))).returncode, 0)
        base = [sys.executable, "-I", str(HERE / "stream_v1.py"), "run", "--queue", str(q), "--stages", str(self.tmp / "s.json"), "--store",
                str(self.tmp / "corpus" / "shared"), "--worker-class", "shared", "--work", str(self.tmp / "w"), "--script-commit", "a" * 40, "--dry-run"]
        (self.tmp / "s.json").write_text(json.dumps({"stages": [{"name": "x", "cmd": ["true"]}], "upload": ["*.json"]}))
        side = Path(str(q) + ".admission.json")
        keep = side.read_bytes()
        side.unlink()
        r = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("admission manifest", r.stderr)
        side.write_bytes(keep)
        parts = sv.read_queue(q)
        parts[0]["files"][0]["url"] = "https://example.invalid/evil.parquet"
        q.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in parts))
        r = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("admitted record", r.stderr)
        self.assertFalse((self.tmp / "corpus").exists())

    def test_allow_unadmitted_is_a_boolean(self):
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.sh(HERE / "second_pack_queue.sh", self.env(QUEUE=str(q))).returncode, 0)
        Path(str(q) + ".admission.json").unlink()                       # an unadmitted queue
        outcome = {}
        for val in (None, "0", "1"):
            e, work = self.worker_env(q, q.with_name("verify_sample.json"))
            e.pop("ALLOW_UNADMITTED", None)
            if val is not None:
                e["ALLOW_UNADMITTED"] = val
            r = self.sh(HERE / "start_workers.sh", e, "start", "1")
            self.assertEqual(r.returncode, 0, r.stderr)
            log = work / "logs" / "t-w1.log"
            for _ in range(100):
                if log.exists() and log.read_text().strip():
                    time.sleep(0.2)
                    break
                time.sleep(0.1)
            outcome[val] = log.read_text()
        self.assertIn("admission manifest", outcome[None])
        self.assertIn("admission manifest", outcome["0"])               # "0" does NOT enable the bypass
        self.assertNotIn("admission manifest", outcome["1"])
        e, _ = self.worker_env(q, q.with_name("verify_sample.json"))
        for bad in ({"ALLOW_UNADMITTED": "maybe"}, {"ALLOW_UNADMITTED": "1", "RELEASE_PROFILE": "1"}):
            self.assertEqual(self.sh(HERE / "start_workers.sh", dict(e, **bad), "start", "1").returncode, 2, bad)

    # ---- the real wrapper -----------------------------------------------------------------------------------------
    def wrapper_env(self, **kw):
        bin_ = self.tmp / "bin"
        bin_.mkdir(exist_ok=True)
        # the encoder pin and the byte table pin cannot be met by a tiny stub, so sha256sum answers for those two files only
        exe(bin_ / "sha256sum", '#!/bin/bash\ncase "$1" in *supertok_enc) echo "%s  $1";; *byte_table.sha256) echo "%s  $1";; *) exec /sbin/sha256sum "$@";; esac\n' % (FINAL_ENC_SHA, "5" * 64))
        d = self.tmp / "dict"
        d.mkdir(exist_ok=True)
        (d / "MANIFEST.json").write_text(json.dumps({"dictionary_sha256": FINAL_DICT_SHA}))
        (d / "byte_table.sha256").write_text("x")
        enc = d / "supertok_enc"
        exe(enc, "#!/bin/sh\n")
        e = self.env(DICT_DIR=str(d), ENCODER=str(enc), BYTE_TABLE_DIR=str(d), BYTE_TABLE_SHA256="5" * 64, SCRIPT_COMMIT="a" * 40, VCPU="2",
                     STOP_FILE=str(self.tmp / "queue" / "STOP"), BOX_TREE=str(REPO), NEED_KB="1", RESERVE_KB="1", HEADROOM_GB="0.001", WAIT_MAX_S="5",
                     PATH=f"{bin_}:{os.environ['PATH']}", **kw)
        e.pop("QUEUE", None)
        return e

    def wrapper(self, **kw):
        run_id = f"v3pk-{os.getpid()}-{time.time_ns()}"
        self.addCleanup(shutil.rmtree, REPO / "out" / "second_pack" / run_id, True)
        return run_id, self.sh(HERE / "upload" / "run_second_pack.sh", self.wrapper_env(RUN_ID=run_id, **kw))

    def test_the_actual_wrapper_builds_the_queue_sidecar_and_sample_and_starts_the_worker(self):
        run_id, r = self.wrapper(DRY="1")
        base = REPO / "out" / "second_pack" / run_id
        self.assertTrue((base / "queue.jsonl").is_file() and (base / "queue.jsonl.admission.json").is_file() and (base / "verify_sample.json").is_file(), r.stdout + r.stderr)
        self.assertNotIn("REFUSED", r.stdout + r.stderr)
        log = (base / "logs" / "ke2-w1.log").read_text()
        self.assertNotIn("refused", log)
        self.assertIn("done markers pin", log)                                      # the worker accepted the sidecar and the sample
        self.assertFalse((base / "LEASE").exists())                                  # ownership released at the end of the run
        self.assertTrue((base / "STATE").read_text().startswith(("failed", "done")))
        self.assertIn("RUN_ID=" + run_id, r.stdout)

    def test_an_early_failure_after_the_lease_records_failed_and_releases_ownership(self):
        run_id, r = self.wrapper(PACK="pk-nope")                                       # the queue step refuses, after the lease
        base = REPO / "out" / "second_pack" / run_id
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse((base / "LEASE").exists())
        self.assertTrue((base / "STATE").read_text().startswith("failed"))
        self.assertFalse((base / "queue.jsonl").exists())                              # no half-made queue

    def test_the_wrapper_has_no_unadmitted_path(self):
        text = (HERE / "upload" / "run_second_pack.sh").read_text()
        self.assertNotIn("--allow-unadmitted", text)
        self.assertIn("unset ALLOW_UNADMITTED", text)
        self.assertIn("RELEASE_PROFILE=1", text)
        self.assertIn("second_pack_queue.sh", text)


if __name__ == "__main__":
    unittest.main()
