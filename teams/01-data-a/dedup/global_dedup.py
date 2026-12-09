r"""Global dedup from the per-part signature files: ONE drop list of exact and near duplicates (TSAI production R2).

Reads only the signature files part_signature.py writes in the cleaning pass. It does not read cleaned text, and it
rewrites no part and no shard: the loader (or the shard step) leaves out the documents in drop_list.csv.

HOW IT WORKS (minhash_overlap.py's steps 2 to 5 and dedup.py, with the text read replaced by the stored hashes)
  1. Load every part's signature files and check each against its .json (sha256 of every file, the same settings).
  2. H1: documents with the same H1-key sha256 are exact copies (star edges per group).
  3. LSH over all packs and both splits: `bands` bands of hashes/bands rows; one representative per H1 group for words,
     every code document with >= 20 nonblank lines for code tokens; buckets above `max_bucket` give star edges.
  4. Every candidate is scored with the EXACT Jaccard of its stored word 5-gram hashes (and code-token hashes), and
     overlap.py's H1/H2 rules decide: prose >= 0.80 and both >= 50 words; math >= 0.90 and identical numbers; code >= 0.85
     token Jaccard and both >= 20 nonblank lines; mixed domains must pass both. MinHash picks candidates; it never decides.
     A text/code pair needs the text document's code tokens under the code pack's lexer, which no signature file holds:
     with "inputs" (the cleaned parts) those few documents are read again, as minhash_overlap.py does; without it such
     pairs are not removed and are counted ("mixed_code_text_pairs_unresolved").
  5. The qualifying pairs go to dedup.py unchanged (overlap_docs.parquet and overlap_matches.csv in its format): clusters,
     the source_priority_v1.md rules 0 to 4 (held-out first, licence, url, longer, pack order), empty documents set aside.
  6. drop_list.csv: dedup.py's remove list, each row with why it is dropped and which copy is kept.

NOT APPLIED: H3 (the same text in another language, h3.py). This job reads only signature files, never text, and TSAI's
decision of 4 Dec is that the per-document drop list covers H1 and H2 only. So corpus-v1's hi-en removal (rule 0: a
train document that translates a held-out one, #860) is not in this drop list. The summary says so ("not_applied").

    python teams/01-data-a/dedup/global_dedup.py --config <config.json>

CONFIG (JSON; keys starting with "_" are comments; paths relative to the repository root, outputs inside out/)
  signatures      root of the signature files (one set per part, under <split>/...)  (required, unless "store")
  store           a streamed run instead (stream_v1.py, R7): the run's store synced to a local folder. Each queued part's
                  upload is out/<part id>/ (its part manifests parts/<split>/<pack>/<part>.parquet.json and its
                  signature files minhash/<split>/<pack>/<part>.*), and done/<part id>.json marks it finished. The part
                  manifests take the place of the cleaned manifest: every part they name must have signature files made
                  from that exact cleaned part (same sha256, rows and files), and nothing else is read. Needs "queue";
                  not with "signatures", "manifest" or "allow_no_manifest"
  queue           the stream's queue.jsonl (one {"part": id, ...} per line): every queued part must be done and have its
                  part manifests, and no other upload may be in the store, so a part that never streamed stops the job
  out             output folder                                                              (default out/global_dedup)
  splits          ["train", "heldout"]
  bands           LSH bands                                                                           (default 32)
  rows_per_band   hashes per band; bands x rows_per_band must not exceed the files' hashes; LSH uses the first
                  bands x rows_per_band (so 21 x 6 runs on 128-hash files without signing again)  (default hashes / bands)
  manifest        the clean job's cleaned_manifest.json (required): every part it lists (in splits) must have
                  signature files made from that exact part (same sha256 and rows), and no other part may be present.
                  The manifest must come from a complete clean run and list each part once.
  allow_no_manifest  true only for a test or a hand-picked subset of parts: runs without a manifest, and the summary
                  says the parts were not checked                                                     (default false)
  max_bucket      bucket size above which a bucket gives star edges only                              (default 2000)
  workers         processes for the optional text re-read (0 = all cores)                             (default 0)
  expected_packs  if not empty, the packs found must be exactly these                                 (default [])
  inputs          cleaned parts, for rule 2's url and mixed text/code pairs; "" = none. With it, the job reads the
                  text of the few prose documents in a text/code candidate pair again (counted in the summary,
                  "text_reread"); without it those pairs are not dropped ("mixed_code_text_pairs_unresolved")
                                                                                                      (default "")
  cross_pack, pack_order, licence_usable, default_licence_usable, gold_dirs   as dedup.py (pack_order required)

WHAT IT WRITES (in out)
  drop_list.csv         ONE row per dropped document: pack_id, split, part, row_in_part, doc_id, reason (H1 / H2 /
                        licence), priority_rule, similarity, stage, kept_pack_id, kept_split, kept_part, kept_row_in_part,
                        kept_doc_id (empty when no copy is kept, rule 1)
  global_dedup_summary.json   documents in / dropped / kept, per pack and per reason, the invariant checks, settings,
                        every signature file's sha256, stage times, peak memory, output sha256
  overlap/              overlap_docs.parquet, overlap_matches.csv, overlap_summary.json (dedup.py's input format)
  dedup/                dedup.py's own outputs (remove_list.csv, dedup_log.jsonl, dedup_groups.csv, ...)
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, json, os, platform, time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import dedup  # noqa: E402
import store_layout  # noqa: E402  (a part's upload folder comes from its done marker's keys, #1604)
import part_signature  # noqa: E402
from h1_sha256 import write_csv  # noqa: E402
from minhash_overlap import band_pairs, exact_jaccard, mixed_code_job, peak_rss_mb, sha256_file  # noqa: E402
from overlap_rules import THRESHOLDS, domain  # noqa: E402

REPO = HERE.parents[2]
NOT_APPLIED = {
    "H3": "not applied: H3 (the same text in another language, dedup/h3.py) compares text with an encoder, and this job "
          "reads only signature files. TSAI's decision of 4 Dec: the per-document drop list covers H1 (exact) and H2 "
          "(near) duplicates only. So corpus-v1's hi-en removal (rule 0: a train document that translates a held-out "
          "one, #860) is not in this drop list; h3.py is unchanged and is not run."}
DEFAULTS = {"signatures": None, "store": "", "queue": "", "out": "out/global_dedup", "splits": ["train", "heldout"], "bands": 32,
            "rows_per_band": None, "manifest": "", "allow_no_manifest": False,
            "max_bucket": 2000, "workers": 0, "expected_packs": [], "inputs": "",
            "cross_pack": True, "pack_order": None, "licence_usable": {}, "default_licence_usable": True, "gold_dirs": []}
DEDUP_KEYS = ("cross_pack", "pack_order", "licence_usable", "default_licence_usable", "gold_dirs")
MAX_ROWS = 3_037_000_499   # band_pairs keys a pair as a*N + b in int64: N*N must stay below 2**63


class Fatal(Exception):
    pass


def write_atomic(path, write):
    """write(f) into a temporary file next to path, flushed to disk, then renamed over path: a reader sees the old file or
    the whole new one, never part of it, and a run that stops leaves no partial file under path's name."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = sorted(k for k in raw if not k.startswith("_") and k not in DEFAULTS)
    if unknown:
        raise Fatal(f"unknown keys in {path}: {unknown}")
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if not k.startswith("_")}}
    if cfg["store"]:
        if cfg["signatures"] or cfg["manifest"] or cfg["allow_no_manifest"]:
            raise Fatal("store (a streamed run) reads the signature files and the part manifests from the store: do not "
                        "set signatures, manifest or allow_no_manifest with it")
        if not cfg["queue"]:
            raise Fatal("store needs queue (the stream's queue.jsonl): every queued part must be in the drop list's input")
    elif not cfg["signatures"]:
        raise Fatal("signatures is required (or store, for a streamed run)")
    elif cfg["queue"]:
        raise Fatal("queue is for a streamed run (store)")
    for k in ("signatures", "store", "queue", "out", "inputs", "manifest"):
        if cfg[k] and Path(cfg[k]).is_absolute():
            raise Fatal(f"{k} must be relative to the repository root")
    if not (REPO / cfg["out"]).resolve().is_relative_to((REPO / "out").resolve()):
        raise Fatal(f"out must be inside out/ in the repository root, not {cfg['out']}")
    if type(cfg["allow_no_manifest"]) is not bool:
        raise Fatal("allow_no_manifest must be true or false")
    if not cfg["store"] and not cfg["manifest"] and not cfg["allow_no_manifest"]:
        raise Fatal("manifest is required (the clean job's cleaned_manifest.json); set allow_no_manifest: true only for "
                    "a test or a hand-picked subset of parts")
    for name in ("bands", "max_bucket"):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise Fatal(f"{name} must be a positive integer")
    if cfg["rows_per_band"] is not None and (type(cfg["rows_per_band"]) is not int or cfg["rows_per_band"] <= 0):
        raise Fatal("rows_per_band must be a positive integer or null")
    if type(cfg["workers"]) is not int or cfg["workers"] < 0:
        raise Fatal("workers must be an integer >= 0")
    if (not isinstance(cfg["splits"], list) or not cfg["splits"] or len(set(cfg["splits"])) != len(cfg["splits"])
            or any(s not in ("train", "heldout") for s in cfg["splits"])):
        raise Fatal("splits must be train and/or heldout")
    if not isinstance(cfg["pack_order"], list) or not cfg["pack_order"]:
        raise Fatal("pack_order is required (source_priority_v1.md rule 4)")
    return cfg


def rss_now_mb():
    """{"anon": MB, "file": MB}: resident memory now, split into anonymous memory (what the job holds) and file pages
    (memory-mapped signature files, which the kernel can drop). Linux only (/proc/self/status); None elsewhere."""
    try:
        f = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in open("/proc/self/status") if ":" in ln)
             if k in ("RssAnon", "RssFile")}
        return {"anon": round(f["RssAnon"] / 1024, 1), "file": round(f["RssFile"] / 1024, 1)}
    except (OSError, KeyError, ValueError):
        return None


def find_parts(root, splits):
    """[(split, part under the split, stem, record)] in minhash_overlap.py's order: splits in config order, parts sorted."""
    out = []
    for split in splits:
        base = root / split
        if not base.is_dir():
            raise Fatal(f"missing split folder in signatures: {base}")
        for meta in sorted(base.rglob("*.json")):
            rel = meta.relative_to(root).as_posix()[: -len(".json")]
            out.append((split, meta.relative_to(base).as_posix()[: -len(".json")] + ".parquet", root / rel, rel))
        unfinished = sorted(p.relative_to(root).as_posix()[: -len(".sig.npy")] for p in base.rglob("*.sig.npy")
                            if not p.with_name(p.name[: -len(".sig.npy")] + ".json").exists())
        if unfinished:
            raise Fatal(f"{len(unfinished)} part(s) have signature files but no .json (not finished): {unfinished[:5]}")
    if not out:
        raise Fatal(f"no signature files under {root} in splits {splits}")
    return out


def find_stream_parts(store, queue, splits):
    """A streamed run: [(split, part, stem, rel, root)] in find_parts' order, {rel: expected} from the part manifests, and
    what was checked. Refuses a queued part that is not done or has no part manifest, an upload that is not queued, a part
    name found in two uploads, and a part manifest without its signature files."""
    ids = []
    for n, line in enumerate(Path(queue).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                ids.append(json.loads(line)["part"])
            except (ValueError, KeyError, TypeError):
                raise Fatal(f"{queue}: line {n} is not a queue entry ({{\"part\": ...}})")
    if not ids:
        raise Fatal(f"{queue}: no parts")
    if len(ids) != len(set(ids)):
        raise Fatal(f"{queue}: a part id is queued twice: {sorted(k for k, v in Counter(ids).items() if v > 1)[:5]}")
    uploads = {p.name for p in (store / "out").iterdir() if p.is_dir()} if (store / "out").is_dir() else set()
    not_done = sorted(i for i in ids if not (store / "done" / f"{i}.json").is_file())
    not_up = sorted(i for i in ids if i not in uploads)
    extra = sorted(uploads - set(ids))
    if not_done or not_up or extra:
        raise Fatal(f"the store does not match the queue: queued but not done={not_done[:5]} ({len(not_done)}), queued but "
                    f"no upload={not_up[:5]} ({len(not_up)}), uploaded but not queued={extra[:5]} ({len(extra)})")
    found, want, seen = [], {}, {}
    for i in ids:
        manifests = []
        up, _, key_problems = store_layout.upload_dir(store, i)  # the folder the done marker's keys name; a stale attempt's folder is not read
        if key_problems:
            raise Fatal("; ".join(key_problems))
        for path in sorted((up / "parts").rglob("*.json")):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                raise Fatal(f"{path.relative_to(store).as_posix()} is not valid JSON")
            if isinstance(m, dict) and m.get("schema") == "part-provenance-v1":
                manifests.append(m)
        if not manifests:
            raise Fatal(f"out/{i}: no part manifest (parts/<split>/<pack>/<part>.parquet.json), so its part is unknown")
        for m in manifests:
            split, part = m["part"]["split"], m["part"]["part"].replace("\\", "/")
            if split not in splits:
                continue
            rel = f"{split}/{part}"[: -len(".parquet")]
            if rel in seen:
                raise Fatal(f"{rel}: in two uploads (out/{seen[rel]} and out/{i}): two source files under one part name")
            seen[rel] = i
            mh = m.get("minhash") or {}
            if not mh.get("files") or mh.get("path") != f"minhash/{rel}":
                raise Fatal(f"out/{i}: the part manifest of {rel} names no signature files at minhash/{rel}")
            root = up / "minhash"
            want[rel] = {"output_sha256": m["clean"]["cleaned_part_sha256"], "output_rows": m["clean"]["summary"]["output_rows"],
                         "files": {k: v for k, v in mh["files"].items() if k != ".json"}, "upload": i}
            found.append((split, part, root / rel, rel, root))
    if not found:
        raise Fatal(f"no part of splits {splits} in the store's part manifests")
    order = {s: n for n, s in enumerate(splits)}
    found.sort(key=lambda f: (order[f[0]], f[3]))
    return found, want, {"queue_parts": len(ids), "queue_sha256": sha256_file(Path(queue)), "parts": len(found)}


def check_records(found, verified=None):
    """(records, settings, library versions) of every part: its files match its .json, it is a part's record in its
    split, signed in this format with the same settings and library versions as every other part. `verified`: each part's
    part_signature.verify result, when the caller has checked the files already (in parallel)."""
    records, settings, lib = [], None, None
    for n, (split, part, stem, rel, root) in enumerate(found):
        rec = part_signature.verify(root, rel) if verified is None else verified[n]
        if rec is None:
            try:   # name the usual cause: files signed in an older format (part_signature.py's FORMAT is the only one read)
                fmt = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8")).get("format")
            except (OSError, ValueError, AttributeError):
                fmt = None
            if fmt and fmt != part_signature.FORMAT:
                raise Fatal(f"{rel}: format {fmt}, sign again with /{part_signature.FORMAT.rsplit('/', 1)[1]} "
                            f"({part_signature.FORMAT}: the clean job with \"minhash\" on, or part_signature.py's back-fill)")
            raise Fatal(f"signature files of {rel} are missing or do not match their .json")
        if rec["part"].replace("\\", "/")[: -len(".parquet")] != rel:
            raise Fatal(f"{rel}.json is not a part's record: it maps onto {rec['part']} (a leftover file, such as a "
                        "format-1 .nums.json? remove it)")
        if rec["split"] != split:
            raise Fatal(f"{rel}: recorded split {rec['split']} differs from its folder")
        if settings is None:
            settings, lib = rec["settings"], rec["versions"]
        elif rec["settings"] != settings:
            raise Fatal(f"{rel}: settings {rec['settings']} differ from {settings}")
        elif rec["versions"] != lib:
            raise Fatal(f"{rel}: signed with library versions {rec['versions']}, other parts with {lib} (code tokens "
                        "depend on pygments): sign every part with the same versions")
        records.append(rec)
    return records, settings, lib


def check_stream_records(found, records, stream_want, stream_checked):
    """A streamed run: every part's signature files match its part manifest (cleaned sha256, rows, files); what was
    checked, for the summary."""
    stale = sorted(rec_rel for rec_rel, rec in ((f[3], r) for f, r in zip(found, records))
                   if rec["cleaned_part_sha256"] != stream_want[rec_rel]["output_sha256"]
                   or rec["documents"] != stream_want[rec_rel]["output_rows"]
                   or rec["files"] != stream_want[rec_rel]["files"])
    if stale:
        raise Fatal(f"signature files do not match their part manifests (other cleaned sha256, rows or files): "
                    f"{stale[:5]} ({len(stale)})")
    return {"part_manifests": stream_checked["parts"], "queue_parts": stream_checked["queue_parts"],
            "queue_sha256": stream_checked["queue_sha256"], "rows": sum(w["output_rows"] for w in stream_want.values())}


def drop_list_from_dedup(out):
    """Write out/drop_list.csv from dedup.py's remove list and log in out/dedup: one row per dropped document, with why
    and which copy is kept. Returns (rows, per reason, per pack)."""
    dd = out / "dedup"
    log = {}
    with (dd / "dedup_log.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            log[(e["removed_pack_id"], e["removed_split"], e["removed_part"], int(e["removed_row_in_part"]))] = e
    drops, by_reason, by_pack = [], Counter(), Counter()
    with (dd / "remove_list.csv").open(newline="", encoding="utf-8") as f:
        for r_ in csv.DictReader(f):
            k = (r_["pack_id"], r_["split"], r_["part"], int(r_["row_in_part"]))
            e = log.get(k, {})
            reason = e.get("rule") or "licence"
            drops.append([r_["pack_id"], r_["split"], r_["part"], r_["row_in_part"], r_["doc_id"], reason,
                          e.get("priority_rule", 1), "" if e.get("similarity") is None else e["similarity"], e.get("stage", ""),
                          *("" if e.get(f) is None else e[f] for f in ("kept_pack_id", "kept_split", "kept_part", "kept_row_in_part",
                                                                         "kept_id"))])
            by_reason[reason] += 1; by_pack[r_["pack_id"]] += 1
    def drop_list(f):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pack_id", "split", "part", "row_in_part", "doc_id", "reason", "priority_rule", "similarity", "stage",
                    "kept_pack_id", "kept_split", "kept_part", "kept_row_in_part", "kept_doc_id"])
        w.writerows(drops)
    write_atomic(out / "drop_list.csv", drop_list)
    return drops, by_reason, by_pack


def run(cfg):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    times, rss, now = {}, {}, {}
    out = REPO / cfg["out"]
    if cfg["store"]:
        found, stream_want, stream_checked = find_stream_parts(REPO / cfg["store"], REPO / cfg["queue"], cfg["splits"])
    else:
        root = REPO / cfg["signatures"]
        found = [(*f, root) for f in find_parts(root, cfg["splits"])]
        stream_want = stream_checked = None

    # 1. Load and check every part's files.
    t = time.time()
    records, settings, lib = check_records(found)
    hashes = settings["hashes"]
    r = cfg["rows_per_band"] or hashes // cfg["bands"]
    if cfg["rows_per_band"] is None and hashes % cfg["bands"]:
        raise Fatal(f"hashes ({hashes}) must be a multiple of bands ({cfg['bands']}), or set rows_per_band")
    if cfg["bands"] * r > hashes:
        raise Fatal(f"bands x rows_per_band ({cfg['bands']} x {r}) exceeds the files' {hashes} hashes")
    manifest_checked = None
    if cfg["manifest"]:
        mpath = REPO / cfg["manifest"]
        if not mpath.is_file():
            raise Fatal(f"manifest {cfg['manifest']} not found (the clean job writes cleaned_manifest.json)")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("parts"), list):
            raise Fatal(f"{cfg['manifest']} is not a clean job's cleaned_manifest.json (no \"parts\" list)")
        if manifest.get("complete_sample") is not True:
            raise Fatal(f"{cfg['manifest']} is not from a complete clean run (complete_sample is not true); a global drop list "
                        "needs every part")
        listed = [p["part"].replace("\\", "/")[: -len(".parquet")] for p in manifest["parts"] if p["split"] in cfg["splits"]]
        if len(listed) != len(set(listed)):
            raise Fatal(f"{cfg['manifest']} lists a part more than once")
        want = {p["part"].replace("\\", "/")[: -len(".parquet")]: p for p in manifest["parts"]
                if p["split"] in cfg["splits"]}
        have = {rel: rec for (_, _, _, rel, _), rec in zip(found, records)}
        missing = sorted(set(want) - set(have))
        extra = sorted(set(have) - set(want))
        stale = sorted(k for k in set(want) & set(have)
                       if have[k]["cleaned_part_sha256"] != want[k]["output_sha256"]
                       or have[k]["documents"] != want[k]["output_rows"])
        if missing or extra or stale:
            raise Fatal(f"signature files do not match {cfg['manifest']}: missing={missing[:5]} ({len(missing)}), "
                        f"not in the manifest={extra[:5]} ({len(extra)}), other part sha256 or rows={stale[:5]} ({len(stale)})")
        manifest_checked = {"parts": len(want), "rows": sum(p["output_rows"] for p in want.values()),
                            "manifest_sha256": sha256_file(REPO / cfg["manifest"])}
    if stream_want is not None:  # a streamed run: the part manifests are what the cleaned manifest is otherwise
        manifest_checked = check_stream_records(found, records, stream_want, stream_checked)
    cols = defaultdict(list)
    part_offset, part_docs, code_maps, word_maps, numd, has_url = [], [], [], [], [], []
    code_global, code_lines, code_size, code_part, code_start, word_start = [], [], [], [], [], []
    offset = 0
    for (split, part, stem, rel, _), rec in zip(found, records):
        z = np.load(stem.with_suffix(".docs.npz"), allow_pickle=True)
        n = len(z["row"])
        if n != rec["documents"]:
            raise Fatal(f"{rel}: {n} documents, its .json says {rec['documents']}")
        part_offset.append(offset); part_docs.append(n)
        for name in ("row", "doc_id", "pack", "words", "shingles", "sha"):
            cols[name].append(z[name])
        cols["split"].append(np.full(n, split, dtype=object)); cols["part"].append(np.full(n, part, dtype=object))
        code_global.append(z["code_row"] + offset); code_lines.append(z["code_lines"]); code_size.append(z["code_size"])
        code_part.append(np.full(len(z["code_row"]), len(code_maps), np.int64))
        code_start.append(np.r_[0, np.cumsum(z["code_size"])][:-1].astype(np.int64))
        code_maps.append(np.load(stem.with_suffix(".code.npy"), mmap_mode="r"))
        word_start.append(np.r_[0, np.cumsum(z["shingles"])][:-1].astype(np.int64))
        word_maps.append(np.load(stem.with_suffix(".wsh.npy"), mmap_mode="r"))
        nd = np.load(stem.with_suffix(".numd.npy"))
        if len(nd) != n:
            raise Fatal(f"{rel}: {len(nd)} number digests for {n} documents")
        numd.append(nd)
        hu = np.load(stem.with_suffix(".url.npy"))
        if len(hu) != n:
            raise Fatal(f"{rel}: {len(hu)} has-url bytes for {n} documents")
        has_url.append(hu)
        offset += n
    N = offset
    if N < 2:
        raise Fatal(f"{N} document(s); nothing to compare")
    if N > MAX_ROWS:
        raise Fatal(f"{N} documents: pair keys would overflow int64 above {MAX_ROWS} (#1143 review point 1); "
                    "split the run by pack or move the pair keys to two 64-bit ids first")
    D = {k: np.concatenate(v) for k, v in cols.items()}
    numd = np.concatenate(numd)
    has_url = np.concatenate(has_url).astype(bool)
    without_url_column = {rel for (_, _, _, rel, _), rec in zip(found, records) if not rec["url_column"]}
    packs = sorted(set(D["pack"].tolist()))
    if cfg["expected_packs"] and set(packs) != set(cfg["expected_packs"]):
        raise Fatal(f"pack inventory mismatch: missing={sorted(set(cfg['expected_packs']) - set(packs))}, "
                    f"unexpected={sorted(set(packs) - set(cfg['expected_packs']))}")
    dom = np.array([domain(p) for p in D["pack"].tolist()], dtype=object)
    sizes, words = D["shingles"], D["words"]
    w_part = np.concatenate([np.full(n, i, np.int64) for i, n in enumerate(part_docs)])
    w_start = np.concatenate(word_start)
    code_global = np.concatenate(code_global); code_lines = np.concatenate(code_lines)
    code_size = np.concatenate(code_size); code_part = np.concatenate(code_part); code_start = np.concatenate(code_start)
    code_pos = {int(r): i for i, r in enumerate(code_global.tolist())}

    def word_set(g):
        lo = int(w_start[g])
        return np.asarray(word_maps[w_part[g]][lo:lo + int(sizes[g])])

    def code_tokens(i):
        lo = int(code_start[i])
        return np.asarray(code_maps[code_part[i]][lo:lo + int(code_size[i])])

    times["load"] = round(time.time() - t, 1); rss["load"] = peak_rss_mb(); now["load"] = rss_now_mb()

    # 2. H1 (star edges per group of the same key sha256).
    t = time.time()
    _, inv, counts = np.unique(D["sha"], return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    first = order[np.r_[0, np.cumsum(counts)[:-1]]]
    h1_a = first[inv]
    h1_mask = (counts[inv] > 1) & (np.arange(N) != h1_a)
    H1 = np.stack([h1_a[h1_mask], np.arange(N)[h1_mask]], axis=1)
    times["h1"] = round(time.time() - t, 1)

    # 3. LSH, from the stored signatures (band_pairs is minhash_overlap.py's).
    t = time.time()
    stems = [s for _, _, s, _, _ in found]
    is_rep = h1_a == np.arange(N)
    word_keys, word_stats = band_pairs([s.with_suffix(".sig.npy") for s in stems], N, cfg["bands"], r,
                                       (sizes > 0) & is_rep, cfg["max_bucket"])
    code_ok = (code_lines >= 20) & (code_size > 0)
    if len(code_global):
        ck, code_stats = band_pairs([s.with_suffix(".csig.npy") for s in stems], len(code_global), cfg["bands"], r,
                                    code_ok, cfg["max_bucket"])
        ca, cb = code_global[ck // len(code_global)], code_global[ck % len(code_global)]
    else:
        ca = cb = np.zeros(0, np.int64); code_stats = {}
    ra, rb = word_keys // N, word_keys % N
    csame = D["sha"][ca] == D["sha"][cb] if len(ca) else np.zeros(0, bool)
    ca, cb = ca[~csame], cb[~csame]
    times["lsh"] = round(time.time() - t, 1); rss["lsh"] = peak_rss_mb(); now["lsh"] = rss_now_mb()

    # 4a. Exact word Jaccard from the stored hashes; expand representative pairs to every member of both H1 groups.
    t = time.time()
    rs = np.empty(len(ra)); ri = np.empty(len(ra), np.int64)
    for i, (x, y) in enumerate(zip(ra.tolist(), rb.tolist())):
        rs[i], ri[i] = exact_jaccard(word_set(x), word_set(y))
    starts_g = np.r_[0, np.cumsum(counts)[:-1]]
    single = (counts[inv[ra]] == 1) & (counts[inv[rb]] == 1)
    xa, xb, xs = [ra[single]], [rb[single]], [rs[single]]
    for x, y, sc in zip(ra[~single].tolist(), rb[~single].tolist(), rs[~single].tolist()):
        mx = order[starts_g[inv[x]]:starts_g[inv[x]] + counts[inv[x]]]
        my = order[starts_g[inv[y]]:starts_g[inv[y]] + counts[inv[y]]]
        p, q = np.repeat(mx, len(my)), np.tile(my, len(mx))
        xa.append(np.minimum(p, q)); xb.append(np.maximum(p, q)); xs.append(np.full(len(p), sc))
    wa, wb, scores = (np.concatenate(v) for v in (xa, xb, xs))
    o = np.argsort(wa * N + wb, kind="stable")
    wa, wb, scores = wa[o], wb[o], scores[o]
    times["verify_words"] = round(time.time() - t, 1); rss["verify_words"] = peak_rss_mb(); now["verify_words"] = rss_now_mb()

    # 4b. The rules (minhash_overlap.py step 4b), numbers and code tokens from the signature files.
    t = time.time()
    rule_rows = [(a, b, "H1", 1.0, "") for a, b in H1.tolist()]
    cands, lexers = [], defaultdict(set)
    for a, b, s in zip(wa.tolist(), wb.tolist(), scores.tolist()):
        types = {dom[a], dom[b]}
        if types == {"code"}:
            continue
        threshold = max(THRESHOLDS[x] for x in types if x != "code")
        if s < threshold or ("prose" in types and min(words[a], words[b]) < 50):
            continue
        cands.append((a, b, s))
        if "code" in types:
            cp = D["pack"][a] if dom[a] == "code" else D["pack"][b]
            for x in (a, b):
                if D["pack"][x] != cp:
                    lexers[x].add(cp)
    mixed, unresolved, reread = {}, 0, {"documents": 0, "parts": 0}
    if lexers and cfg["inputs"]:
        from concurrent.futures import ProcessPoolExecutor
        lx = np.array(sorted(lexers)); pl = np.searchsorted(np.r_[part_offset, N], lx, side="right") - 1
        inputs = REPO / cfg["inputs"]
        jobs = [(str(inputs / found[pi][3].split("/", 1)[0] / found[pi][1]),
                 {int(D["row"][g]): sorted(lexers[int(g)]) for g in lx[pl == pi]}) for pi in np.unique(pl)]
        reread = {"documents": int(len(lx)), "parts": int(len(jobs))}
        for (path, _), pi in zip(jobs, np.unique(pl)):  # the text must be the very part that was signed
            if not Path(path).is_file() or sha256_file(Path(path)) != records[pi]["cleaned_part_sha256"]:
                raise Fatal(f"inputs: {path} is missing or is not the part its signature files were made from")
        with ProcessPoolExecutor(max_workers=cfg["workers"] or os.cpu_count() or 1) as pool:
            for pi, res in zip(np.unique(pl), pool.map(mixed_code_job, jobs)):
                rowmap = {int(D["row"][g]): g for g in range(part_offset[pi], part_offset[pi] + part_docs[pi])}
                for (row, cp), v in res.items():
                    mixed[rowmap[row], cp] = v

    def code_set(x, pack):
        if D["pack"][x] == pack and x in code_pos:
            i = code_pos[x]
            return code_tokens(i), int(code_lines[i])
        if (x, pack) not in mixed:
            return None
        blob, lines = mixed[x, pack]
        return np.frombuffer(blob, dtype=np.uint64), lines

    for a, b, s in cands:
        types = {dom[a], dom[b]}
        if "math" in types and numd[a] != numd[b]:
            continue
        cs = ""
        if "code" in types:
            cp = D["pack"][a] if dom[a] == "code" else D["pack"][b]
            sa, sb = code_set(a, cp), code_set(b, cp)
            if sa is None or sb is None:
                unresolved += 1
                continue
            (xa_, la), (xb_, lb) = sa, sb
            if min(la, lb) < 20:
                continue
            cs = exact_jaccard(xa_, xb_)[0] if len(xa_) or len(xb_) else 0.0
            if cs < THRESHOLDS["code"]:
                continue
        rule_rows.append((a, b, "H2", s, cs))
    for a, b in zip(ca.tolist(), cb.tolist()):
        cs = exact_jaccard(code_tokens(code_pos[a]), code_tokens(code_pos[b]))[0]
        if cs >= THRESHOLDS["code"]:
            rule_rows.append((a, b, "H2", "", cs))
    times["rules"] = round(time.time() - t, 1); rss["rules"] = peak_rss_mb(); now["rules"] = rss_now_mb()

    # 5. dedup.py's input files, then dedup.py itself.
    t = time.time()
    ov = out / "overlap"
    ov.mkdir(parents=True, exist_ok=True)
    # the summary is the run's "complete" mark and names the drop list's sha256: an earlier run's summary goes before any
    # output of this run is written, so a run that stops midway never leaves an old "complete" next to new files
    (out / "global_dedup_summary.json").unlink(missing_ok=True)
    ids = [f"{p}-{d}" for p, d in zip(D["pack"].tolist(), D["doc_id"].tolist())]
    pq.write_table(pa.table({"row": np.arange(N), "id": ids, "doc_id": D["doc_id"].tolist(), "pack": D["pack"].tolist(),
                             "split": D["split"].tolist(), "part": D["part"].tolist(), "row_in_part": D["row"],
                             "words": words, "shingles": sizes}), ov / "overlap_docs.parquet", compression="zstd")
    def match_rows():   # minhash_overlap.py's own writer and row order, so the file is byte-identical to its
        for a, b, rule, ws, cs in rule_rows:
            stage = "within_pack" if D["pack"][a] == D["pack"][b] else "cross_pack"
            yield [a, b, rule, stage, D["pack"][a], D["pack"][b], ws, cs]
    write_csv(ov / "overlap_matches.csv", ["row_a", "row_b", "rule", "stage", "pack_a", "pack_b", "word_jaccard",
                                           "code_jaccard"], match_rows())
    files = {f: {"bytes": (ov / f).stat().st_size, "sha256": sha256_file(ov / f)}
             for f in ("overlap_matches.csv", "overlap_docs.parquet")}
    (ov / "overlap_summary.json").write_text(json.dumps({"status": "complete", "method": "global_dedup",
                                                         "outputs": files}, indent=2) + "\n", encoding="utf-8")
    dcfg = {**dedup.DEFAULTS, **{k: cfg[k] for k in DEDUP_KEYS},
            "results": str(Path(cfg["out"]) / "overlap"), "inputs": cfg["inputs"], "out": str(Path(cfg["out"]) / "dedup")}
    dcfg.pop("h3", None)   # H3 is not applied here (NOT_APPLIED): the drop list covers H1 and H2 only
    def urls_of(docs):
        """Rule 2's urls from the has-url bytes, in read_urls' shape: a known url is "url", an empty one "" (dedup.py only
        asks whether it is empty). Parts are counted as read_urls counts them, by the url column the cleaned part had."""
        parts = {(d["split"], d["part"]) for d in docs.values()}
        missing = sum(f"{sp}/{pt}"[: -len(".parquet")] in without_url_column for sp, pt in parts)
        return {row: "url" if has_url[row] else "" for row in docs}, len(parts), missing
    now["before_dedup"] = rss_now_mb()
    dedup.run(dcfg, urls_of=urls_of)
    times["dedup"] = round(time.time() - t, 1); now["dedup"] = rss_now_mb()

    # 6. ONE drop list, with the reason and the kept copy, from dedup.py's remove list and log.
    dd = out / "dedup"
    drops, by_reason, by_pack = drop_list_from_dedup(out)

    per_pack = Counter(D["pack"].tolist())
    dsum = json.loads((dd / "dedup_summary.json").read_text(encoding="utf-8"))
    invariants = {
        "documents_in_equals_sum_of_part_records": N == sum(r["documents"] for r in records),
        "drop_list_rows_equal_dedup_remove_list": len(drops) == sum(1 for _ in open(dd / "remove_list.csv", encoding="utf-8")) - 1,
        "documents_in_equal_manifest_rows": manifest_checked is None or N == manifest_checked["rows"],
        "no_heldout_dropped": not any(d[1] == "heldout" for d in drops),
        "drop_list_unique": len({tuple(d[:4]) for d in drops}) == len(drops),
        "no_kept_copy_dropped": not ({tuple(map(str, d[9:13])) for d in drops if d[9] != ""}
                                     & {tuple(map(str, d[:4])) for d in drops}),
    }
    summary = {
        "status": "complete" if all(invariants.values()) else "failed_invariants",
        "method": "global_dedup from per-part signature files (text read only for text/code pairs, and only with inputs)",
        "manifest_checked": manifest_checked or "not checked (allow_no_manifest: no manifest given)",
        "text_reread": reread,
        "config": cfg, "signature_settings": settings,
        "documents_in": N, "documents_dropped": len(drops), "documents_kept": N - len(drops),
        "dropped_by_reason": dict(by_reason),
        "per_pack": {p: {"in": per_pack[p], "dropped": by_pack[p], "kept": per_pack[p] - by_pack[p]} for p in packs},
        "qualifying_pairs_by_rule": dict(Counter(x[2] for x in rule_rows)),
        "h1_exact_groups": int((counts > 1).sum()),
        "lsh": {"bands": cfg["bands"], "rows_per_band": r, "word": word_stats,
                "code": {**code_stats, "candidate_pairs": int(len(ca)), "eligible_documents": int(code_ok.sum())},
                "word_candidate_pairs_representatives": int(len(ra)), "word_candidate_pairs": int(len(wa)),
                "p_found_at": {f"{x:.2f}": 1 - (1 - x ** r) ** cfg["bands"] for x in (0.7, 0.8, 0.85, 0.9)}},
        "mixed_code_text_pairs_unresolved": unresolved,
        "not_applied": NOT_APPLIED,
        "rule2_url_from": "cleaned parts (inputs)" if cfg["inputs"] else "signature files (has-url bytes)",
        "same_as_single_machine_path": unresolved == 0 and r * cfg["bands"] == hashes
                                       or "not guaranteed: " + "; ".join(
                                           ([f"{unresolved} text/code pairs unresolved (set inputs)"] if unresolved else [])
                                           + ([f"{cfg['bands']}x{r} uses {cfg['bands'] * r} of {hashes} hashes, unlike a "
                                               f"{cfg['bands'] * r}-hash signing"] if r * cfg["bands"] != hashes else [])),
        "invariants": invariants,
        "dedup_summary_sha256": sha256_file(dd / "dedup_summary.json"),
        "dedup_clusters_decided_by_rule": dsum.get("clusters_decided_by_rule"),
        "signature_parts": [{"part": r_["part"], "documents": r_["documents"], "cleaned_part_sha256": r_["cleaned_part_sha256"],
                             "files": r_["files"]} for r_ in records],
        "stage_seconds": times, "peak_rss_mb_after_stage": rss,
        "rss_now_mb_after_stage": now, "wall_seconds": round(time.time() - t0, 1),
        "peak_rss_mb": peak_rss_mb(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pyarrow": pa.__version__},
        "outputs": {"drop_list.csv": {"rows": len(drops), "sha256": sha256_file(out / "drop_list.csv")}},
    }
    write_atomic(out / "global_dedup_summary.json", lambda f: f.write(json.dumps(summary, indent=2, default=str) + "\n"))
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
                                        "qualifying_pairs_by_rule", "mixed_code_text_pairs_unresolved", "text_reread",
                                        "manifest_checked", "invariants",
                                        "stage_seconds", "wall_seconds", "peak_rss_mb")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
