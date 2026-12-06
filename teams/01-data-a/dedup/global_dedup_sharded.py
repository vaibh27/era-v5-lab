r"""R2b: the global drop list of a streamed run, sharded so no step holds the corpus (TSAI, 5 Dec).

The same per-part signature files and the same drop list as global_dedup.py (its drop_list.csv and
global_dedup_summary.json, so shards/reconcile_drop_list.py and its --stamp work unchanged), in TSAI's scope of 5 Dec:
  - H2, near duplicates, WITHIN each lane only (web, code, math, science, each Indic language): every lane is deduplicated
    as if it were the whole corpus, exactly as global_dedup.py would deduplicate that lane's parts alone;
  - H1, exact copies (the same H1-key sha256), ACROSS all lanes, once: a byte-identical document in web and math is
    one cluster, and dedup.py's rules keep one copy.
The lane of a part, and the lane's cap, come from the stream's queue (each entry's "lane" and optional "lane_cap_b"),
because the lane shares are not final. The job never reads text, and it never holds every document: each step works on
one bucket of documents or one range of pairs, written to and read from the work folder.

STEPS (each a list of independent jobs; a job that finished is not run again, so a stopped run resumes)
  0. plan     the store and the queue as global_dedup.py checks them (every queued part done, its part manifest, its
              signature files and their sha256, one format, settings and library versions), plus the lane of every part.
              Every document gets the row global_dedup.py would give it (parts in its order), so pairs are (row, row).
  1. H1       per group of parts, (sha, row, lane) of every document into `buckets` files by sha; per bucket, sorted:
              exact groups, their star edges (lowest row first, as global_dedup.py), and per lane the group's lowest row
              (the lane's representative for LSH) and its members (to expand a representative pair, as global_dedup.py).
  2. LSH      band by band, per lane: (band key, row) of every eligible document into `buckets` files by key; per bucket,
              sorted: same-key runs give the pairs global_dedup.py's band_pairs gives (all pairs, or a star from the lowest
              row above max_bucket). Code-token signatures the same, for code documents with >= 20 nonblank lines. A band's
              files are deleted once its pairs are out (scratch is one band's keys, 16 bytes a document).
  3. verify   per lane and range of rows: unique candidate pairs; the exact Jaccard of the stored word 5-gram hashes,
              each representative pair expanded to every lane member of both exact groups, then global_dedup.py's rules
              (prose >= 0.80 and both >= 50 words; math >= 0.90 and identical numbers; code >= 0.85 token Jaccard).
              A text/code pair cannot be decided without text (a streamed run has none): it is counted, not dropped.
  4. drop list  the qualifying pairs, H1 first (by row) and H2 after (by pair), with the documents in them and every
              train document of a pack whose licence is not usable, go to dedup.py unchanged (rules 0 to 4); rule 2's url
              comes from the has-url bytes. drop_list.csv as global_dedup.py writes it.

PROOF OF EQUIVALENCE (tests): with one lane holding every part, drop_list.csv is byte-identical to global_dedup.py's on
the same store; with several lanes it is byte-identical to global_dedup.py run on each lane alone for H2 plus its H1
over all parts, put through dedup.py together.

NOT APPLIED: H3 (translations), as in global_dedup.py (TSAI, 4 Dec). Not in this scope: near duplicates across lanes.

    python teams/01-data-a/dedup/global_dedup_sharded.py --config <config.json>

CONFIG (JSON; keys starting with "_" are comments; paths relative to the repository root, outputs inside out/)
  store, queue    the streamed run (as global_dedup.py); every queue entry needs "lane" (a name, e.g. "web", "code",
                  "indic-hi"); "lane_cap_b" (billions of tokens) is optional and must be the same for a lane's entries
  out             output folder                                                     (default out/global_dedup_sharded)
  work            work folder for the steps' files (inside out/)                              (default <out>/work)
  splits, bands, rows_per_band, max_bucket, expected_packs, cross_pack, pack_order, licence_usable,
  default_licence_usable   as global_dedup.py
  expected_lanes  if not empty, the queue's lanes must be exactly these                        (default [])
  lanes_file      if set, the approved caps table (#1406: teams/02-data-b/supply/source_list_v1_caps_1t.csv, columns
                  pack_id, lane, lane_cap_b): every queued part's pack must be in it with the queue's lane, and each
                  lane's cap in the queue must be the table's. A queue may hold only some of its lanes   (default "")
  buckets         files per step (memory per job is about one bucket); 0 = one per 20 M documents  (default 0)
  parts_per_job   parts read by one job of steps 1 and 2                                       (default 16)
  workers         jobs run at once, in that many processes (1: in this process)                      (default 1)
  keep_work       keep step 2's band files (default false: deleted once their pairs are out)

WHAT IT WRITES (in out): drop_list.csv, global_dedup_summary.json (as global_dedup.py, with "scope", "per_lane" and
"jobs": per step and lane the jobs, seconds and largest peak memory), overlap/ and dedup/ (dedup.py's input and output
over the documents in pairs; dedup/'s per-pack counts cover those documents only, the summary's per_pack every
document), work/ (the steps' files and one .done file per finished job).
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, math, os, platform, time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dedup  # noqa: E402
import global_dedup as gd  # noqa: E402
import part_signature  # noqa: E402
from h1_sha256 import write_csv  # noqa: E402
from minhash_overlap import exact_jaccard, mix, peak_rss_mb, sha256_file  # noqa: E402
from overlap_rules import THRESHOLDS, domain  # noqa: E402

REPO = HERE.parents[2]
Fatal = gd.Fatal
DEFAULTS = {"store": "", "queue": "", "out": "out/global_dedup_sharded", "work": "", "splits": ["train", "heldout"],
            "bands": 32, "rows_per_band": None, "max_bucket": 2000, "expected_packs": [], "expected_lanes": [],
            "lanes_file": "", "buckets": 0, "parts_per_job": 16, "workers": 1, "keep_work": False,
            "cross_pack": True, "pack_order": None, "licence_usable": {}, "default_licence_usable": True}
DEDUP_KEYS = ("cross_pack", "pack_order", "licence_usable", "default_licence_usable")
DOCS_PER_BUCKET = 20_000_000
SCOPE = ("H2 (near duplicates) within each lane, from the queue; H1 (exact copies) across all lanes once "
         "(TSAI, 5 Dec)")


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = sorted(k for k in raw if not k.startswith("_") and k not in DEFAULTS)
    if unknown:
        raise Fatal(f"unknown keys in {path}: {unknown}")
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if not k.startswith("_")}}
    if not cfg["store"] or not cfg["queue"]:
        raise Fatal("store and queue are required: the lanes come from the streamed run's queue")
    cfg["work"] = cfg["work"] or str(Path(cfg["out"]) / "work")
    for k in ("store", "queue", "out", "work", "lanes_file"):
        if Path(cfg[k]).is_absolute():
            raise Fatal(f"{k} must be relative to the repository root")
    for k in ("out", "work"):
        if not (REPO / cfg[k]).resolve().is_relative_to((REPO / "out").resolve()):
            raise Fatal(f"{k} must be inside out/ in the repository root, not {cfg[k]}")
    for name in ("bands", "max_bucket", "parts_per_job", "workers"):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise Fatal(f"{name} must be a positive integer")
    if type(cfg["buckets"]) is not int or cfg["buckets"] < 0:
        raise Fatal("buckets must be an integer >= 0 (0: one per 20 M documents)")
    if cfg["rows_per_band"] is not None and (type(cfg["rows_per_band"]) is not int or cfg["rows_per_band"] <= 0):
        raise Fatal("rows_per_band must be a positive integer or null")
    if type(cfg["keep_work"]) is not bool:
        raise Fatal("keep_work must be true or false")
    if (not isinstance(cfg["splits"], list) or not cfg["splits"] or len(set(cfg["splits"])) != len(cfg["splits"])
            or any(s not in ("train", "heldout") for s in cfg["splits"])):
        raise Fatal("splits must be train and/or heldout")
    if not isinstance(cfg["pack_order"], list) or not cfg["pack_order"]:
        raise Fatal("pack_order is required (source_priority_v1.md rule 4)")
    return cfg


def read_lanes(queue):
    """{part id: lane} and {lane: cap or None} from the queue's entries."""
    lanes, caps = {}, {}
    for n, line in enumerate(Path(queue).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        e = json.loads(line)
        if not isinstance(e, dict) or "part" not in e:
            raise Fatal(f"{queue}: line {n} is not a queue entry ({{\"part\": ...}})")
        lane = e.get("lane")
        if not isinstance(lane, str) or not lane.strip() or "/" in lane or "\\" in lane:
            raise Fatal(f"{queue}: line {n} ({e.get('part')}) has no lane: every queue entry needs \"lane\" (TSAI, 5 Dec: "
                        "the lanes and caps come from the queue)")
        cap = e.get("lane_cap_b")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)
                                or cap < 0):
            raise Fatal(f"{queue}: line {n}: lane_cap_b must be a finite number >= 0 (billions of tokens), not {cap}")
        if lane in caps and caps[lane] != cap:
            raise Fatal(f"{queue}: lane {lane} has two caps ({caps[lane]} and {cap})")
        caps[lane] = cap
        lanes[e["part"]] = lane
    return lanes, caps


def read_lanes_file(path):
    """{pack: lane} and {lane: cap or None} from the approved caps table (#1406), checked: one lane per pack, one cap
    per lane (a blank and a number count as two), caps finite numbers >= 0, lane names without a slash or backslash."""
    import csv
    lane_of, caps = {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"pack_id", "lane", "lane_cap_b"} <= set(rows[0]):
        raise Fatal(f"{path}: needs the columns pack_id, lane and lane_cap_b (#1406's caps table)")
    for n, r in enumerate(rows, 2):
        pack, lane, raw = r["pack_id"].strip(), r["lane"].strip(), r["lane_cap_b"].strip()
        if not pack or not lane or "/" in lane or "\\" in lane:
            raise Fatal(f"{path}: line {n}: a row needs a pack_id and a lane name without / or \\")
        try:
            cap = None if raw == "" else float(raw)
        except ValueError:
            cap = math.nan
        if cap is not None and (not math.isfinite(cap) or cap < 0):
            raise Fatal(f"{path}: line {n}: lane_cap_b must be blank or a finite number >= 0, not {raw!r}")
        if lane_of.setdefault(pack, lane) != lane:
            raise Fatal(f"{path}: pack {pack} is in two lanes ({lane_of[pack]} and {lane})")
        if lane in caps and caps[lane] != cap:
            raise Fatal(f"{path}: lane {lane} has two caps ({caps[lane]} and {cap})")
        caps[lane] = cap
    return lane_of, caps


def check_lanes_file(cfg, parts, caps):
    """The queue's lanes and caps against the approved table: (path, sha256) for the summary, or None."""
    if not cfg["lanes_file"]:
        return None
    path = REPO / cfg["lanes_file"]
    lane_of, table_caps = read_lanes_file(path)
    unknown = sorted({p["lane"] for p in parts} - set(table_caps))
    if unknown:
        raise Fatal(f"queue lanes {unknown} are not in {cfg['lanes_file']} (its lanes: {sorted(table_caps)})")
    for p in parts:
        if lane_of.get(p["pack"]) != p["lane"]:
            raise Fatal(f"{p['rel']}: pack {p['pack']} is in lane {lane_of.get(p['pack'])} in {cfg['lanes_file']}, "
                        f"not {p['lane']} as in the queue")
    for lane in sorted({p["lane"] for p in parts}):
        q, t = caps.get(lane), table_caps[lane]
        if (q is None) != (t is None) or (q is not None and abs(q - t) > 1e-9):
            raise Fatal(f"lane {lane}: lane_cap_b {q} in the queue, {t} in {cfg['lanes_file']} (a queue made from "
                        "another caps table?)")
    return {"path": cfg["lanes_file"], "sha256": sha256_file(path), "lanes": sorted(table_caps)}


# ------------------------------------------------------------------------------------------------- job running

def own_peak_mb():
    """This process's peak resident memory in MB (a job runs in a process of its own when workers > 1); None where the
    platform does not say (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _job_record(t0):
    return {"seconds": round(time.time() - t0, 3), "peak_rss_mb": own_peak_mb()}


def run_jobs(fn, jobs, pool=None):
    """Run fn(job) for every job whose .done file is missing (job["done"]); each job writes its outputs, then its .done.
    With a pool (workers > 1) the jobs run in its processes; a job's peak memory is then its process's peak so far."""
    todo = [j for j in jobs if not Path(j["done"]).is_file()]
    if pool is None or len(todo) <= 1:
        for j in todo:
            fn(j)
    else:
        for _ in pool.imap_unordered(fn, todo):
            pass
    return [json.loads(Path(j["done"]).read_text(encoding="utf-8")) for j in jobs]


def _save(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _save_npy(path, arr):
    """One .npy file, written whole or not at all (a later step memory-maps it and reads only its slice)."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _done(job, record):
    Path(job["done"]).parent.mkdir(parents=True, exist_ok=True)
    gd.write_atomic(Path(job["done"]), lambda f: f.write(json.dumps(record) + "\n"))


# ------------------------------------------------------------------------------------------------- step 1: H1

def h1_map(job):
    import numpy as np
    t0 = time.time()
    P = job["buckets"]
    out = defaultdict(lambda: ([], [], []))
    for part in job["parts"]:
        z = np.load(part["stem"] + ".docs.npz", allow_pickle=True)
        sha = z["sha"]
        rows = part["offset"] + np.arange(len(sha), dtype=np.int64)
        b = np.frombuffer(sha.tobytes(), dtype=np.uint64)[::4] % np.uint64(P) if len(sha) else np.zeros(0, np.uint64)
        for k in np.unique(b).tolist():
            m = b == k
            out[k][0].append(sha[m]); out[k][1].append(rows[m]); out[k][2].append(np.full(int(m.sum()), part["lane_id"], np.int32))
    for k, (s, r, l) in out.items():
        _save(Path(job["dir"]) / f"b{k:05d}" / f"c{job['chunk']:05d}.npz",
              sha=np.concatenate(s), row=np.concatenate(r), lane=np.concatenate(l))
    _done(job, _job_record(t0))


def h1_reduce(job):
    import numpy as np
    t0 = time.time()
    files = sorted(Path(job["dir"]).glob("c*.npz"))
    if files:
        got = []
        for f in files:
            with np.load(f) as z:
                got.append((z["sha"], z["row"], z["lane"]))
        sha, row, lane = (np.concatenate([x[k] for x in got]) for k in range(3))
    else:
        sha, row, lane = np.zeros(0, "S32"), np.zeros(0, np.int64), np.zeros(0, np.int32)
    o = np.argsort(row, kind="stable")
    o = o[np.argsort(sha[o], kind="stable")]           # by sha, rows ascending inside a group
    sha, row, lane = sha[o], row[o], lane[o]
    new = np.r_[True, sha[1:] != sha[:-1]] if len(sha) else np.zeros(0, bool)
    gid = np.cumsum(new) - 1
    size = np.bincount(gid) if len(gid) else np.zeros(0, np.int64)
    multi = size[gid] > 1 if len(gid) else np.zeros(0, bool)
    first = row[np.flatnonzero(new)][gid] if len(gid) else np.zeros(0, np.int64)
    edge = multi & (row != first)
    # per lane: the lowest row of a group in the lane represents it there; the members expand its pairs
    g, r, l = gid[multi], row[multi], lane[multi]
    o = np.lexsort((r, l, g))
    g, r, l = g[o], r[o], l[o]
    run = np.r_[True, (g[1:] != g[:-1]) | (l[1:] != l[:-1])] if len(g) else np.zeros(0, bool)
    rid = np.cumsum(run) - 1
    rep = r[np.flatnonzero(run)][rid] if len(rid) else np.zeros(0, np.int64)
    rsize = np.bincount(rid)[rid] if len(rid) else np.zeros(0, np.int64)
    keep = rsize > 1
    _save(job["out"], h1_a=first[edge], h1_b=row[edge], nonrep=r[rep != r], grp_rep=rep[keep], grp_mem=r[keep],
          groups=np.array([int((size > 1).sum())]))
    _done(job, _job_record(t0))


# ------------------------------------------------------------------------------------------------- step 2: LSH

def band_keys(sig, cols, rows_per_band):
    """global_dedup.py's (minhash_overlap.band_pairs') band key of every column of a hash-major signature array."""
    import numpy as np
    v = np.array(sig[cols, :]).T
    h = np.zeros(len(v), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(rows_per_band):
            h = mix(h ^ v[:, j].astype(np.uint64) ^ np.uint64(j + 1) * np.uint64(0x9E3779B97F4A7C15))
    return h


def lsh_map(job):
    import numpy as np
    t0 = time.time()
    P, r, band = job["buckets"], job["rows_per_band"], job["band"]
    cols = slice(band * r, (band + 1) * r)
    nonrep = np.load(Path(job["h1"]) / "nonrep.npy", mmap_mode="r") if job["kind"] == "word" else None
    hs, rows = [], []
    for part in job["parts"]:
        z = np.load(part["stem"] + ".docs.npz", allow_pickle=True)
        if job["kind"] == "word":
            n = len(z["row"])
            g = part["offset"] + np.arange(n, dtype=np.int64)
            lo, hi = np.searchsorted(nonrep, [part["offset"], part["offset"] + n])
            ok = (z["shingles"] > 0) & ~np.isin(g, np.asarray(nonrep[lo:hi]))
            sig = np.load(part["stem"] + ".sig.npy", mmap_mode="r")
        else:
            g = part["offset"] + z["code_row"].astype(np.int64)
            ok = (z["code_lines"] >= 20) & (z["code_size"] > 0)
            sig = np.load(part["stem"] + ".csig.npy", mmap_mode="r")
        if len(g) and ok.any():
            hs.append(band_keys(sig, cols, r)[ok]); rows.append(g[ok])
        del sig
    if hs:
        h, g = np.concatenate(hs), np.concatenate(rows)
        b = h % np.uint64(P)
        for k in np.unique(b).tolist():
            m = b == k
            _save(Path(job["dir"]) / f"q{k:05d}" / f"c{job['chunk']:05d}.npz", h=h[m], row=g[m])
    _done(job, _job_record(t0))


def lsh_reduce(job):
    """band_pairs' pairs of one bucket of one band, cut by the row range of their first row (step 3's jobs)."""
    import numpy as np
    t0 = time.time()
    files = sorted(Path(job["dir"]).glob("c*.npz"))
    stats = {"buckets_2_or_more": 0, "largest_bucket": 0, "star_buckets": 0, "pairs_before_dedup": 0}
    A, B = [], []
    if files:
        hs_, gs_ = [], []
        for f in files:
            with np.load(f) as z:          # closed at once: the files are deleted below (Windows keeps open files)
                hs_.append(z["h"]); gs_.append(z["row"])
        h, g = np.concatenate(hs_), np.concatenate(gs_)
        o = np.lexsort((g, h))
        hs, members = h[o], g[o]
        starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        sizes = np.diff(np.r_[starts, len(hs)])
        multi = sizes >= 2
        stats["buckets_2_or_more"] = int(multi.sum())
        stats["largest_bucket"] = int(sizes.max()) if len(sizes) else 0
        for size in np.unique(sizes[multi]).tolist():
            st = starts[sizes == size]
            grp = members[st[:, None] + np.arange(size)[None, :]]
            if size > job["max_bucket"]:
                stats["star_buckets"] += len(st)
                a, b = np.repeat(grp[:, 0], size - 1), grp[:, 1:].ravel()
            else:
                iu, ju = np.triu_indices(size, 1)
                a, b = grp[:, iu].ravel(), grp[:, ju].ravel()
            stats["pairs_before_dedup"] += len(a)
            A.append(a); B.append(b)
    a = np.concatenate(A) if A else np.zeros(0, np.int64)
    b = np.concatenate(B) if B else np.zeros(0, np.int64)
    q = np.searchsorted(np.asarray(job["cuts"], np.int64), a, side="right") - 1
    o = np.lexsort((b, a, q))
    a, b, q = a[o], b[o], q[o]
    # pairs as one (n, 2) .npy, sorted by row range, and the ranges' bounds: a verify job maps the file and reads only
    # its own slice, so every pair is read once in step 3, not once per range
    _save_npy(job["out"] + ".pairs.npy", np.stack([a, b], axis=1) if len(a) else np.zeros((0, 2), np.int64))
    _save_npy(job["out"] + ".bounds.npy", np.searchsorted(q, np.arange(len(job["cuts"]) + 1)))
    _done(job, {**_job_record(t0), "stats": stats})
    if not job["keep_work"]:      # only once the pairs and the .done are written: a rerun never sees a bucket half gone
        for f in files:
            f.unlink()


# ------------------------------------------------------------------------------------------------- step 3: verify

class Parts:
    """What a verify job needs of the documents in its pairs, and nothing else: per part, only those rows' fields (each
    array read once from the part's docs.npz), held as arrays sorted by row (about 50 bytes a row), and their word or code
    hashes (read from the memory-mapped files when asked)."""

    def __init__(self, parts, rows, kind):
        import numpy as np
        self.np, self.parts, self.kind = np, parts, kind
        offsets = np.array([p["offset"] for p in parts], np.int64)
        self.rows = np.unique(np.asarray(rows, np.int64))
        n = len(self.rows)
        self.part = np.searchsorted(offsets, self.rows, side="right") - 1
        self.start, self.size = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.nwords = np.zeros(n, np.int64)
        self.digest = np.zeros(n, "S16" if kind == "word" else "S32")    # number digest (word) or sha (code)
        self.domains = [domain(p["pack"]) for p in parts]
        self.maps = {}
        for i in np.unique(self.part).tolist():
            at = np.flatnonzero(self.part == i)
            local = self.rows[at] - parts[i]["offset"]
            p = parts[i]
            with np.load(p["stem"] + ".docs.npz", allow_pickle=False) as z:
                if kind == "word":
                    sh = z["shingles"]
                    self.start[at] = np.r_[0, np.cumsum(sh)][:-1][local]
                    self.size[at] = sh[local]
                    self.nwords[at] = z["words"][local]
                    self.digest[at] = np.load(p["stem"] + ".numd.npy", mmap_mode="r")[local]
                else:
                    code_row, cs = z["code_row"], z["code_size"]
                    c = np.searchsorted(code_row, local)        # code_row is ascending (the signer's order)
                    if not (c < len(code_row)).all() or not (code_row[np.minimum(c, len(code_row) - 1)] == local).all():
                        raise Fatal(f"{p['rel']}: a code pair names a document that is not a code document")
                    self.start[at] = np.r_[0, np.cumsum(cs)][:-1][c]
                    self.size[at] = cs[c]
                    self.digest[at] = z["sha"][local]

    def _at(self, g):
        return int(self.np.searchsorted(self.rows, g))

    def _map(self, i):
        if i not in self.maps:
            if len(self.maps) >= 256:          # keep at most 256 files open
                self.maps.pop(next(iter(self.maps)))
            sfx = ".wsh.npy" if self.kind == "word" else ".code.npy"
            self.maps[i] = self.np.load(self.parts[i]["stem"] + sfx, mmap_mode="r")
        return self.maps[i]

    def hashes(self, g):
        k = self._at(g)
        lo = int(self.start[k])
        return self.np.asarray(self._map(int(self.part[k]))[lo:lo + int(self.size[k])])

    def words(self, g):
        return int(self.nwords[self._at(g)])

    def numd(self, g):
        return bytes(self.digest[self._at(g)])

    def dom(self, g):
        return self.domains[int(self.part[self._at(g)])]

    def sha(self, g):
        return bytes(self.digest[self._at(g)])


def verify(job):
    import numpy as np
    t0 = time.time()
    A, B = [], []
    for f in job["pair_files"]:
        bounds = np.load(f + ".bounds.npy")
        lo, hi = int(bounds[job["q"]]), int(bounds[job["q"] + 1])
        if hi > lo:
            pairs = np.load(f + ".pairs.npy", mmap_mode="r")
            A.append(np.array(pairs[lo:hi, 0])); B.append(np.array(pairs[lo:hi, 1]))
            del pairs
    a = np.concatenate(A) if A else np.zeros(0, np.int64)
    b = np.concatenate(B) if B else np.zeros(0, np.int64)
    if len(a):
        o = np.lexsort((b, a))
        a, b = a[o], b[o]
        u = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
        a, b = a[u], b[u]
    rows, unresolved, stats = [], 0, {"candidate_pairs_representatives": int(len(a)), "candidate_pairs": 0}
    if job["kind"] == "word":
        grp_rep = np.load(Path(job["h1"]) / "grp_rep.npy", mmap_mode="r")
        grp_mem = np.load(Path(job["h1"]) / "grp_mem.npy", mmap_mode="r")

        def members(x):
            lo, hi = np.searchsorted(grp_rep, x, side="left"), np.searchsorted(grp_rep, x, side="right")
            return np.asarray(grp_mem[lo:hi]) if hi > lo else np.array([x], np.int64)
        def is_rep(v):                            # grp_rep is sorted: a binary search, no copy of it
            if not len(grp_rep):
                return np.zeros(len(v), bool)
            at = np.minimum(np.searchsorted(grp_rep, v), len(grp_rep) - 1)
            return np.asarray(grp_rep[at]) == v
        ends = np.unique(np.r_[a, b])
        reps = ends[is_rep(ends)]                 # only documents with exact copies in the lane bring their members
        P = Parts(job["parts"], np.concatenate([ends] + [members(x) for x in reps.tolist()]), "word")
        score = np.empty(len(a))
        for n, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
            score[n] = exact_jaccard(P.hashes(x), P.hashes(y))[0]
        # a pair of two documents without exact copies in the lane stays as it is; a pair with copies on either side is
        # expanded to every lane member of both groups (global_dedup.py's expansion), the same score for each
        multi = is_rep(a) | is_rep(b)
        xa, xb, xs = [a[~multi]], [b[~multi]], [score[~multi]]
        for x, y, s in zip(a[multi].tolist(), b[multi].tolist(), score[multi].tolist()):
            mx, my = members(x), members(y)
            p, q = np.repeat(mx, len(my)), np.tile(my, len(mx))
            xa.append(np.minimum(p, q)); xb.append(np.maximum(p, q)); xs.append(np.full(len(p), s))
        wa, wb, ws = np.concatenate(xa), np.concatenate(xb), np.concatenate(xs)
        o = np.lexsort((wb, wa))
        wa, wb, ws = wa[o], wb[o], ws[o]
        stats["candidate_pairs"] = int(len(wa))
        for x, y, s in zip(wa.tolist(), wb.tolist(), ws.tolist()):
            types = {P.dom(x), P.dom(y)}
            if types == {"code"}:
                continue
            threshold = max(THRESHOLDS[t] for t in types if t != "code")
            if s < threshold or ("prose" in types and min(P.words(x), P.words(y)) < 50):
                continue
            if "math" in types and P.numd(x) != P.numd(y):
                continue
            if "code" in types:      # needs the text document's code tokens: no text in a streamed run
                unresolved += 1
                continue
            rows.append((x, y, s, math.nan))
    else:
        stats["candidate_pairs"] = int(len(a))
        P = Parts(job["parts"], np.r_[a, b], "code")
        for x, y in zip(a.tolist(), b.tolist()):
            if P.sha(x) == P.sha(y):
                continue
            cs = exact_jaccard(P.hashes(x), P.hashes(y))[0]
            if cs >= THRESHOLDS["code"]:
                rows.append((x, y, math.nan, cs))
    arr = np.array(rows, dtype=float).reshape(-1, 4)
    _save(job["out"], a=arr[:, 0].astype(np.int64), b=arr[:, 1].astype(np.int64), ws=arr[:, 2], cs=arr[:, 3])
    _done(job, {**_job_record(t0), "stats": {**stats, "qualifying": len(rows), "unresolved": unresolved}})


# ------------------------------------------------------------------------------------------------- the run

def _verify_part(args):
    return part_signature.verify(*args)


def plan(cfg, pool=None):
    """Check the store, the queue and every part's files (their sha256 in parallel with a pool); give every part its
    lane and its first row."""
    store, queue = REPO / cfg["store"], REPO / cfg["queue"]
    lanes_of, caps = read_lanes(queue)
    found, want, checked = gd.find_stream_parts(store, queue, cfg["splits"])
    verified = pool.map(_verify_part, [(root, rel) for _, _, _, rel, root in found], chunksize=1) if pool else None
    records, settings, lib = gd.check_records(found, verified)
    manifest_checked = gd.check_stream_records(found, records, want, checked)
    lanes = sorted({lanes_of[want[rel]["upload"]] for _, _, _, rel, _ in found})
    if cfg["expected_lanes"] and set(lanes) != set(cfg["expected_lanes"]):
        raise Fatal(f"lanes in the queue {lanes} are not expected_lanes {sorted(cfg['expected_lanes'])}")
    parts, offset = [], 0
    for (split, part, stem, rel, _), rec in zip(found, records):
        lane = lanes_of[want[rel]["upload"]]
        parts.append({"i": len(parts), "split": split, "part": part, "rel": rel, "stem": str(stem), "lane": lane,
                      "lane_id": lanes.index(lane), "docs": rec["documents"], "offset": offset, "pack": rec["pack_id"],
                      "url_column": rec["url_column"], "upload": want[rel]["upload"]})
        offset += rec["documents"]
    lanes_file = check_lanes_file(cfg, parts, caps)
    hashes = settings["hashes"]
    r = cfg["rows_per_band"] or hashes // cfg["bands"]
    if cfg["rows_per_band"] is None and hashes % cfg["bands"]:
        raise Fatal(f"hashes ({hashes}) must be a multiple of bands ({cfg['bands']}), or set rows_per_band")
    if cfg["bands"] * r > hashes:
        raise Fatal(f"bands x rows_per_band ({cfg['bands']} x {r}) exceeds the files' {hashes} hashes")
    if offset < 2:
        raise Fatal(f"{offset} document(s); nothing to compare")
    P = cfg["buckets"] or max(1, math.ceil(offset / DOCS_PER_BUCKET))
    fingerprint = hashlib.sha256(json.dumps({
        "queue": sha256_file(queue), "parts": [(p["rel"], p["lane"], rec["cleaned_part_sha256"], rec["files"])
                                               for p, rec in zip(parts, records)],
        "cfg": {k: cfg[k] for k in ("splits", "bands", "rows_per_band", "max_bucket", "parts_per_job")}, "buckets": P,
        "lanes_file": lanes_file and lanes_file["sha256"]},
        sort_keys=True).encode()).hexdigest()
    return {"parts": parts, "records": records, "settings": settings, "versions": lib, "lanes": lanes, "caps": caps,
            "lanes_file": lanes_file, "N": offset, "rows_per_band": r, "buckets": P, "fingerprint": fingerprint,
            "manifest_checked": manifest_checked}


def run(cfg):
    t0 = time.time()
    out, work = REPO / cfg["out"], REPO / cfg["work"]
    seconds = {}

    t = time.time()
    pool = None
    if cfg["workers"] > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(processes=cfg["workers"])
    try:
        return _run(cfg, plan(cfg, pool), pool, t0, t, out, work, seconds)
    finally:
        if pool is not None:
            pool.terminate()


def _run(cfg, pl, pool, t0, t, out, work, seconds):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    parts, N, P, r, lanes = pl["parts"], pl["N"], pl["buckets"], pl["rows_per_band"], pl["lanes"]
    work.mkdir(parents=True, exist_ok=True)
    mark = work / "plan.json"
    if mark.is_file() and json.loads(mark.read_text(encoding="utf-8")).get("fingerprint") != pl["fingerprint"]:
        raise Fatal(f"{cfg['work']} holds the steps of another run (other parts, lanes or settings): remove it, or set "
                    "another work folder")
    gd.write_atomic(mark, lambda f: f.write(json.dumps({"fingerprint": pl["fingerprint"], "N": N, "buckets": P,
                                                          "lanes": lanes}, indent=1) + "\n"))
    seconds["plan"] = round(time.time() - t, 1)
    per_lane_parts = {lane: [p for p in parts if p["lane"] == lane] for lane in lanes}
    chunk = lambda ps: [ps[i:i + cfg["parts_per_job"]] for i in range(0, len(ps), cfg["parts_per_job"])]
    cuts = [N * k // P for k in range(P)]
    jobs_report = {}

    def report(step, lane, recs):
        e = jobs_report.setdefault(step, {}).setdefault(lane, {"jobs": 0, "seconds": 0.0, "max_peak_rss_mb": 0.0})
        e["jobs"] += len(recs)
        e["seconds"] = round(e["seconds"] + sum(x["seconds"] for x in recs), 3)
        e["max_peak_rss_mb"] = max([e["max_peak_rss_mb"]] + [x["peak_rss_mb"] or 0 for x in recs])

    # 1. H1 over every lane
    t = time.time()
    h1dir = work / "h1"
    jobs = [{"parts": c, "chunk": n, "buckets": P, "dir": str(h1dir / "map"), "done": str(h1dir / "map" / f"c{n:05d}.done")}
            for n, c in enumerate(chunk(parts))]
    report("h1_map", "all", run_jobs(h1_map, jobs, pool))
    jobs = [{"dir": str(h1dir / "map" / f"b{k:05d}"), "out": str(h1dir / "reduce" / f"b{k:05d}.npz"),
             "done": str(h1dir / "reduce" / f"b{k:05d}.done")} for k in range(P)]
    report("h1_reduce", "all", run_jobs(h1_reduce, jobs, pool))
    h1_path = h1dir / "h1"          # step 1's merged arrays, one .npy each (later steps memory-map them)
    if not (h1_path / "h1.done").is_file():
        zs = [np.load(j["out"]) for j in jobs]
        cat = lambda k: np.concatenate([z[k] for z in zs])
        ha, hb = cat("h1_a"), cat("h1_b")
        o = np.argsort(hb, kind="stable")
        gr, gm = cat("grp_rep"), cat("grp_mem")
        og = np.lexsort((gm, gr))
        h1_path.mkdir(parents=True, exist_ok=True)
        for name, arr in (("h1_a", ha[o]), ("h1_b", hb[o]), ("nonrep", np.sort(cat("nonrep"))), ("grp_rep", gr[og]),
                          ("grp_mem", gm[og]), ("groups", np.array([int(cat("groups").sum())]))):
            np.save(h1_path / f"{name}.npy", arr)
        _done({"done": str(h1_path / "h1.done")}, {})
    h1 = {k: np.load(h1_path / f"{k}.npy", mmap_mode="r") for k in ("h1_a", "h1_b", "groups")}
    seconds["h1"] = round(time.time() - t, 1)

    # 2. LSH, band by band, per lane (word and code signatures)
    t = time.time()
    lsh_stats = {lane: {k: Counter() for k in ("word", "code")} for lane in lanes}
    pair_files = defaultdict(list)
    for band in range(cfg["bands"]):
        maps, reds = [], []
        for li, lane in enumerate(lanes):
            for kind in ("word", "code"):
                d = work / "lsh" / f"l{li:03d}" / kind / f"band{band:03d}"
                for n, c in enumerate(chunk(per_lane_parts[lane])):
                    maps.append({"parts": c, "chunk": n, "buckets": P, "rows_per_band": r, "band": band, "kind": kind,
                                 "h1": str(h1_path), "dir": str(d / "map"), "lane": lane,
                                 "done": str(d / "map" / f"c{n:05d}.done")})
                for k in range(P):
                    reds.append({"dir": str(d / "map" / f"q{k:05d}"), "max_bucket": cfg["max_bucket"], "cuts": cuts,
                                 "keep_work": cfg["keep_work"], "lane": lane, "kind": kind,
                                 "out": str(d / "pairs" / f"q{k:05d}"), "done": str(d / "pairs" / f"q{k:05d}.done")})
        for j, rec in zip(maps, run_jobs(lsh_map, maps, pool)):
            report("lsh_map", j["lane"], [rec])
        for j, rec in zip(reds, run_jobs(lsh_reduce, reds, pool)):
            report("lsh_reduce", j["lane"], [rec])
            s = lsh_stats[j["lane"]][j["kind"]]
            for k2, v in rec["stats"].items():
                s[k2] = max(s[k2], v) if k2 == "largest_bucket" else s[k2] + v
            pair_files[(j["lane"], j["kind"])].append(j["out"])
    seconds["lsh"] = round(time.time() - t, 1)

    # 3. verify, per lane and range of first rows
    t = time.time()
    vjobs = []
    for li, lane in enumerate(lanes):
        for kind in ("word", "code"):
            d = work / "verify" / f"l{li:03d}" / kind
            for q in range(P):
                vjobs.append({"kind": kind, "q": q, "lane": lane, "pair_files": pair_files[(lane, kind)], "parts": parts,
                              "h1": str(h1_path), "out": str(d / f"q{q:05d}.npz"), "done": str(d / f"q{q:05d}.done")})
    vrecs = run_jobs(verify, vjobs, pool)
    verify_stats = {lane: {k: Counter() for k in ("word", "code")} for lane in lanes}
    for j, rec in zip(vjobs, vrecs):
        report("verify", j["lane"], [rec])
        verify_stats[j["lane"]][j["kind"]].update(rec["stats"])
    seconds["verify"] = round(time.time() - t, 1)

    # 4. dedup.py over the documents in pairs, then the drop list
    t = time.time()
    rule_rows = [(a, b, "H1", 1.0, "") for a, b in zip(h1["h1_a"].tolist(), h1["h1_b"].tolist())]
    for kind in ("word", "code"):
        zs = [np.load(j["out"]) for j in vjobs if j["kind"] == kind]
        a = np.concatenate([z["a"] for z in zs]); b = np.concatenate([z["b"] for z in zs])
        ws = np.concatenate([z["ws"] for z in zs]); cs = np.concatenate([z["cs"] for z in zs])
        o = np.lexsort((b, a))
        for x, y, w, c in zip(a[o].tolist(), b[o].tolist(), ws[o].tolist(), cs[o].tolist()):
            rule_rows.append((x, y, "H2", "" if math.isnan(w) else w, "" if math.isnan(c) else c))
    usable = lambda p: cfg["licence_usable"].get(p, cfg["default_licence_usable"])
    want_rows = defaultdict(set)
    offsets = np.array([p["offset"] for p in parts], np.int64)
    for x in {v for a, b, *_ in rule_rows for v in (a, b)}:
        i = int(np.searchsorted(offsets, x, side="right") - 1)
        want_rows[i].add(x - parts[i]["offset"])
    cols = defaultdict(list)
    per_pack, has_url_of = Counter(), {}
    for i, p in enumerate(parts):
        per_pack[p["pack"]] += p["docs"]
        take = set(want_rows.get(i, ()))
        if p["split"] == "train" and p["docs"] and not usable(p["pack"]):
            take |= set(range(p["docs"]))     # rule 1: every train document of a pack whose licence is not usable
        if not take:
            continue
        z = np.load(p["stem"] + ".docs.npz", allow_pickle=True)
        idx = np.array(sorted(take), np.int64)
        hu = np.load(p["stem"] + ".url.npy")
        for k in idx.tolist():
            has_url_of[p["offset"] + k] = bool(hu[k])
        cols["row"].append(p["offset"] + idx)
        cols["doc_id"] += z["doc_id"][idx].tolist(); cols["pack"] += [p["pack"]] * len(idx)
        cols["split"] += [p["split"]] * len(idx); cols["part"] += [p["part"]] * len(idx)
        cols["row_in_part"].append(z["row"][idx]); cols["words"].append(z["words"][idx])
        cols["shingles"].append(z["shingles"][idx])
    packs = sorted(per_pack)
    if cfg["expected_packs"] and set(packs) != set(cfg["expected_packs"]):
        raise Fatal(f"pack inventory mismatch: missing={sorted(set(cfg['expected_packs']) - set(packs))}, "
                    f"unexpected={sorted(set(packs) - set(cfg['expected_packs']))}")
    missing_rank = sorted(set(packs) - set(cfg["pack_order"]))
    if missing_rank:
        raise Fatal(f"pack_order has no rank for {missing_rank}")
    ov = out / "overlap"
    ov.mkdir(parents=True, exist_ok=True)
    (out / "global_dedup_summary.json").unlink(missing_ok=True)
    cat = lambda k: np.concatenate(cols[k]) if cols[k] else np.zeros(0, np.int64)
    pq.write_table(pa.table({"row": cat("row"), "id": [f"{a}-{b}" for a, b in zip(cols["pack"], cols["doc_id"])],
                             "doc_id": cols["doc_id"], "pack": pa.array(cols["pack"], pa.string()),
                             "split": pa.array(cols["split"], pa.string()), "part": pa.array(cols["part"], pa.string()),
                             "row_in_part": cat("row_in_part"), "words": cat("words"), "shingles": cat("shingles")}),
                   ov / "overlap_docs.parquet", compression="zstd")
    pack_of_row = {}
    for x, pk in zip(cat("row").tolist(), cols["pack"]):
        pack_of_row[x] = pk

    def match_rows():
        for a, b, rule, ws, cs in rule_rows:
            stage = "within_pack" if pack_of_row[a] == pack_of_row[b] else "cross_pack"
            yield [a, b, rule, stage, pack_of_row[a], pack_of_row[b], ws, cs]
    write_csv(ov / "overlap_matches.csv", ["row_a", "row_b", "rule", "stage", "pack_a", "pack_b", "word_jaccard",
                                           "code_jaccard"], match_rows())
    files = {f: {"bytes": (ov / f).stat().st_size, "sha256": sha256_file(ov / f)}
             for f in ("overlap_matches.csv", "overlap_docs.parquet")}
    (ov / "overlap_summary.json").write_text(json.dumps({"status": "complete", "method": "global_dedup_sharded",
                                                         "documents_all": N, "outputs": files}, indent=2) + "\n",
                                             encoding="utf-8")
    without_url_column = {p["rel"] for p in parts if not p["url_column"]}
    dcfg = {**dedup.DEFAULTS, **{k: cfg[k] for k in DEDUP_KEYS},
            "results": str(Path(cfg["out"]) / "overlap"), "inputs": "", "out": str(Path(cfg["out"]) / "dedup")}
    dcfg.pop("h3", None)

    def urls_of(docs):
        prts = {(d["split"], d["part"]) for d in docs.values()}
        missing = sum(f"{sp}/{pt}"[: -len(".parquet")] in without_url_column for sp, pt in prts)
        return {row: "url" if has_url_of[row] else "" for row in docs}, len(prts), missing
    dedup.run(dcfg, urls_of=urls_of)
    drops, by_reason, by_pack = gd.drop_list_from_dedup(out)
    seconds["dedup"] = round(time.time() - t, 1)

    dd = out / "dedup"
    unresolved = sum(v["word"]["unresolved"] for v in verify_stats.values())
    records = pl["records"]
    invariants = {
        "documents_in_equals_sum_of_part_records": N == sum(x["documents"] for x in records),
        "drop_list_rows_equal_dedup_remove_list": len(drops) == sum(1 for _ in open(dd / "remove_list.csv", encoding="utf-8")) - 1,
        "documents_in_equal_manifest_rows": N == pl["manifest_checked"]["rows"],
        "no_heldout_dropped": not any(d[1] == "heldout" for d in drops),
        "drop_list_unique": len({tuple(d[:4]) for d in drops}) == len(drops),
        "no_kept_copy_dropped": not ({tuple(map(str, d[9:13])) for d in drops if d[9] != ""}
                                     & {tuple(map(str, d[:4])) for d in drops}),
        "h2_pairs_within_one_lane": all(parts[int(np.searchsorted(offsets, a, side="right") - 1)]["lane"]
                                        == parts[int(np.searchsorted(offsets, b, side="right") - 1)]["lane"]
                                        for a, b, rule, *_ in rule_rows if rule == "H2"),
    }
    lane_docs = Counter()
    for p in parts:
        lane_docs[p["lane"]] += p["docs"]
    drop_lane = Counter()
    lane_of_part = {(p["split"], p["part"]): p["lane"] for p in parts}
    for d_ in drops:
        drop_lane[lane_of_part[(d_[1], d_[2])]] += 1
    sig_bytes = Counter()
    for p in parts:
        sig_bytes[p["lane"]] += sum(Path(p["stem"] + s).stat().st_size for s in part_signature.SUFFIXES + (".json",))
    per_lane = {lane: {"cap_b": pl["caps"].get(lane), "parts": len(per_lane_parts[lane]), "documents": lane_docs[lane],
                       "signature_bytes": sig_bytes[lane], "dropped": drop_lane[lane],
                       "lsh": {k: dict(v) for k, v in lsh_stats[lane].items()},
                       "verify": {k: dict(v) for k, v in verify_stats[lane].items()},
                       "jobs": {step: v[lane] for step, v in jobs_report.items() if lane in v}} for lane in lanes}
    summary = {
        "status": "complete" if all(invariants.values()) else "failed_invariants",
        "method": "global_dedup_sharded (R2b) from per-part signature files; no text read",
        "scope": SCOPE,
        "manifest_checked": pl["manifest_checked"],
        "text_reread": {"documents": 0, "parts": 0},
        "config": cfg, "signature_settings": pl["settings"], "buckets": P,
        "documents_in": N, "documents_dropped": len(drops), "documents_kept": N - len(drops),
        "dropped_by_reason": dict(by_reason),
        "per_pack": {pk: {"in": per_pack[pk], "dropped": by_pack[pk], "kept": per_pack[pk] - by_pack[pk]} for pk in packs},
        "per_lane": per_lane,
        "lanes_file": pl["lanes_file"],
        "jobs": {step: v["all"] for step, v in jobs_report.items() if "all" in v},
        "qualifying_pairs_by_rule": dict(Counter(x[2] for x in rule_rows)),
        "h1_exact_groups": int(h1["groups"][0]),
        "lsh": {"bands": cfg["bands"], "rows_per_band": r,
                "p_found_at": {f"{x:.2f}": 1 - (1 - x ** r) ** cfg["bands"] for x in (0.7, 0.8, 0.85, 0.9)}},
        "mixed_code_text_pairs_unresolved": unresolved,
        "not_applied": {**gd.NOT_APPLIED, "H2 across lanes": "not in TSAI's scope of 5 Dec: near duplicates are found "
                                                            "within each lane only; exact copies across lanes are"},
        "rule2_url_from": "signature files (has-url bytes)",
        "same_as_single_machine_path": unresolved == 0 and r * cfg["bands"] == pl["settings"]["hashes"]
                                       or "not guaranteed: " + "; ".join(
                                           ([f"{unresolved} text/code pairs unresolved (no text in a streamed run)"]
                                            if unresolved else [])
                                           + ([f"{cfg['bands']}x{r} uses {cfg['bands'] * r} of "
                                               f"{pl['settings']['hashes']} hashes"]
                                              if r * cfg["bands"] != pl["settings"]["hashes"] else [])),
        "single_machine_path": "global_dedup.py on each lane's parts for H2, with its H1 over all parts, through one "
                               "dedup.py run",
        "invariants": invariants,
        "dedup_summary_sha256": sha256_file(dd / "dedup_summary.json"),
        "signature_parts": [{"part": x["part"], "documents": x["documents"], "cleaned_part_sha256": x["cleaned_part_sha256"],
                             "files": x["files"], "lane": p["lane"]} for p, x in zip(parts, records)],
        "stage_seconds": seconds, "wall_seconds": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pyarrow": pa.__version__},
        "outputs": {"drop_list.csv": {"rows": len(drops), "sha256": sha256_file(out / "drop_list.csv")}},
    }
    gd.write_atomic(out / "global_dedup_summary.json", lambda f: f.write(json.dumps(summary, indent=2, default=str) + "\n"))
    if summary["status"] != "complete":
        raise Fatal(f"invariant check failed: {invariants}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    try:
        s = run(load_config(a.config))
    except (Fatal, dedup.Fatal) as e:
        sys.exit(f"ERROR: {e}")
    print(json.dumps({k: s[k] for k in ("documents_in", "documents_dropped", "documents_kept", "dropped_by_reason",
                                        "qualifying_pairs_by_rule", "mixed_code_text_pairs_unresolved", "buckets",
                                        "invariants", "stage_seconds", "wall_seconds", "peak_rss_mb")}, indent=1))
    for lane, v in s["per_lane"].items():
        print(f"{lane}: {v['documents']} documents in {v['parts']} parts, {v['dropped']} dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
