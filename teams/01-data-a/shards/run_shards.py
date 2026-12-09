"""Write a shard for every part in a pipeline run's final folder: shard_writer.py once per part. Also the shards stage of a
streaming worker: --input is then the part's F2 output, or with --no-f2 (production: F2 not run by decision) the clean job's
output; see "Streaming provenance" below and provenance.py's STREAMING and NO-F2 modes.

  python -I teams/01-data-a/shards/run_shards.py --input <run>/final --manifest <run>/pipeline_manifest.json \
      --tokenizer <tokenizer.json> --vocab-size N --eos-id ID --tokenizer-sha256 SHA [--special-start ID] \
      --dataset-version corpus-v1 --out <dir> [--pack code-go ...] [--tokens N]
      [--split train|validation|all] [--validation-fraction F] [--validation-seed N] [--any-tokenizer]

Streaming provenance (R7): when --input is not the run's final folder (<run>/final, next to --manifest) but a streaming
worker's F2 output (teams/02-data-b/pipeline/stream_v1.py; f2_part.py writes <part>.f2.json next to each part), every part is
a streamed part. provenance.py checks it without overlap, dedup or apply (STREAMING MODE: <run>/cfg/clean.json, the clean
job's summary found from the F2 report, the F2 report and the pinned set; dedup deferred to the global drop list), and the
writer writes the part manifest <out>/parts/<split>/<pack>/<part>.json, which is uploaded with the shards. The mode is
recorded in the summary's settings ("provenance"). The shards are checked as in the full mode, against the parts under
--input and the pinned F2 set. The part must be on local disk while this runs: the
worker runs the stages before it uploads and deletes anything. A folder with no part in it is an error (exit 1), so a part
whose local file is gone is never recorded as done; after the upload, only reconcile_drop_list.py runs, on the uploaded
part manifests.

--input is the run's final folder: <input>/<split>/<pack>/<part>.parquet, the layout run_pipeline.py gives it. --split says
which of its folders are sharded (SPLITS): "train" (the default) the train parts, "validation" the heldout parts, "all" both.
Each such part is handed to shard_writer.py, which takes the split from the folder: a heldout part becomes validation
shards, <pack>-validation-<n>. A part in a folder of SPLIT_FOLDERS that --split leaves out (heldout with --split train,
train with --split validation, a validation or val folder) is reported as "not_sharded", which is not an error; a folder
with any other name goes to the writer, which refuses it ("failed"). --split validation writes a run's validation shards
into a folder of their own, after its train shards and without touching them. --validation-fraction F (default 1: every doc)
and --validation-seed N go to the writer for the heldout parts: their validation shards then hold a fixed-seed slice of each
pack (shard_writer.py, "Validation slice"), and the docs outside it are left out as not_in_slice (counted, not listed). Language, script, domain and lane come from the pack's row in pack_table.json (--pack-table
for another table, such as a job's; one that also gives "license" and "license_source" has both written into every manifest); a pack that is not in the
table, or has a null field, is not sharded (status "skipped").

Shard numbers run across the parts of a pack and split, in part order: the writer fills a shard up to --tokens and rolls
over into the next number, so a part gets one shard or several, and the next part starts at the number after its last.
Without a rollover, part-00000 gets <pack>-<split>-000000, part-00001 gets 000001, and so on.

A part with no document to write gets no shard (never a zero-token one) and an explicit status: "empty" when it has no
rows (dedup or F2 removed them all), "all_left_out" when the writer left out every row; the doc_ids it left out are in
the part's entry ("left_out_docs"), where reconcile_shards.py finds them. A part the writer stops on (a broken link in
its chain, ...) is recorded as "failed" and the run goes on. It exits 1 unless every part was written, not_sharded,
empty or all_left_out.

Restart: the writer publishes each shard's manifest last (written to .tmp and renamed), and the summary is saved before
the first shard and after every part, so a run that stops part-way can be run again with the same arguments into the
same --out. Parts the summary holds as done, whose shards are the next numbers of their pack and whose files have the sha256 their manifests give,
are kept as they are; the first part that is not is written again, after every file of its pack numbered from there on
(and any .tmp) is removed. A rerun with other settings (--tokens, --dataset-version, tokenizer, --split, the validation
fraction or seed) is refused, as is a
--out that holds shards of a pack but no summary.

When it is done it checks the shards that are in --out (verify_shards.py: files, hashes, format, counts, pack table, and the first
and last document of each shard against the final part), not only what it just wrote. A part whose shard fails a check becomes
"failed" with the reason; a problem that belongs to no part (cleaning_pipeline.json missing, a shard no part accounts for) goes
to "problems" in the summary; any problem makes the exit code 1. "verified" is true when the checks found nothing, false when
they did, and null when there was no shard to check, or when --no-verify was given: then nothing is checked here and no part is
marked failed for its files. run_pipeline.py gives it to this script because the pipeline runs the same checks itself, once,
after it (the shard files are then read once, and the pipeline keeps their hashes); on its own, leave the flag out.

Writes <out>/shards_summary.json: for each part its status; for a written part its shards (the part-to-shards map: each
shard_id with its docs, tokens and the rows first_row..rows_read-1 of the part it covers), the docs, tokens and rows read
summed over them, rows_in_part, "truncated" (rows_read < rows_in_part: never, now that the writer rolls over; kept as a
check) and the docs left out per reason, with the run_id and the sha256 of cleaning_pipeline.json. A second run into the same --out
with --pack adds to the summary; one made for another run_id is refused, and the writer refuses other processing part by part.
Needs what shard_writer.py needs.

One process per part: each part is written by a fresh process that ends when the part is done. It is started with spawn, as
clean_job.py does (this process holds threads from torch and pyarrow, which makes fork unsafe), so each part pays the imports,
about 4 s. Run in one process, the writer's memory grew from part to part (3.4 GB at the first part
to about 20 GB at the 48th in the 19 Nov rehearsal) because what a part used was never given back. A writer process that dies
(killed, out of memory) fails its part and the run goes on. On Linux a writer dies with this process: a run that is killed
leaves no writer behind to write into the folder while the run is started again. --in-process keeps the old behaviour, for the tests that break the
writer from inside.

The vocabulary size, EOS id, tokenizer sha256 and (optional) special start are arguments, as for shard_writer.py (verify_shards.py's
ShardSpec): they go to every writer, to verify_shards.verify(), and into the summary's settings, so a rerun into the same --out with
another EOS id or special start is refused. A summary made before they were recorded is accepted as it is: its shards are checked
against the values given when the run ends. R5: the writer puts the tokenizer's sha256 into each .bin header (slots 3-10), each
written part's entry records tokenizer_sha256, and the settings record header_sha256_slots; a summary without it was written
before R5, so a rerun into its --out is refused (one folder never mixes the two headers).

Several packs at once: --workers N (default 1) writes N packs at the same time. The unit is a pack with its parts in order,
because a pack's shard numbers continue from part to part; packs do not depend on each other. Each part is still written by a
process of its own, so N writers are alive at most, each peaking at 1 to 4 GB on the sample's parts. The largest pack sets the
shortest possible time, and the packs with the most data start first. The summary is saved by this process only, after
every part, in the same part order and with the same content whatever N is (apart from "seconds" and "peak_rss_mb"); a stopped
run is run again as before, each pack from its first part that is not complete. A part failing, or a writer dying, stops no other pack.
With N above 1 the tokenizer's own threads are limited to cores / N (RAYON_NUM_THREADS), unless that is set already.

Time and memory per part: every entry of a part that was written, left empty, left out whole or failed has "seconds" (wall
time of the part) and "peak_rss_mb" (the highest resident memory of the process that wrote it, that process alone; null where
the platform cannot say). With --in-process the process is this one, so the figure only grows. A part kept from an earlier run keeps its
earlier figures.
"""
import sys
sys.dont_write_bytecode = True

import argparse, contextlib, hashlib, io, itertools, json, multiprocessing as mp, os, re, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack_table  # noqa: E402
sys.path.insert(0, str(HERE.parent / "pipeline"))
import byte_table  # noqa: E402
import provenance  # noqa: E402
import shard_writer  # noqa: E402
import verify_shards  # noqa: E402

SUMMARY = "shards_summary.json"
SPLITS = {"train": ("train",), "validation": ("heldout",), "all": ("train", "heldout")}  # --split -> the final/ folders it shards
SPLIT_FOLDERS = ("train", "heldout", "validation", "val")  # the folders --split may leave out; any other one goes to the writer


def find_parts(final, packs=()):
    """[(split, pack, part file)] of <final>/<split>/<pack>/*.parquet, sorted; only `packs` if given."""
    found = []
    for path in sorted(Path(final).glob("*/*/*.parquet")):
        split, pack = path.parent.parent.name, path.parent.name
        if not packs or pack in packs:
            found.append((split, pack, path))
    return found


def shards_of(out, split, pack):
    """The manifests <pack>-<split>-<6 digits>.json already in out."""
    return sorted(p.name for p in Path(out).glob(f"{pack}-{split}-*.json")
                  if re.fullmatch(rf"{re.escape(pack)}-{re.escape(split)}-\d{{6}}\.json", p.name))


DONE = ("written", "empty", "all_left_out")  # a part with one of these needs nothing more
FILE = re.compile(r"(?P<pack>.+)-(?P<split>[^-]+)-(?P<n>\d{6})\.(bin|idx\.npy|docs\.parquet|json|quality_report\.json|dump\.md)(\.tmp)?")


def settings_of(a):
    """What every shard of one --out must share; a rerun with other settings is refused."""
    return {"tokens": a.tokens or 2 ** 26, "max_doc_bytes": a.max_doc_bytes, "dataset_version": a.dataset_version or "test",
            "tokenizer_sha256": shard_writer.sha(Path(a.dictionary) / "tokenizer_p1536.json") if a.dictionary else shard_writer.sha(a.tokenizer),
            # dictionary mode: the dictionary and the encoder binary are pins of their own (tokenizer_sha256 above is the p1536 file inside the dictionary)
            **({"dictionary_sha256": a.spec.tokenizer_sha256, "encoder_sha256": verify_shards.encoder_binary_sha(a.encoder)} if a.dictionary else {}), "split": a.split, "provenance": a.provenance, "f2": "not run by decision" if a.no_f2 else "run",
            "validation_fraction": a.validation_fraction, "validation_seed": a.validation_seed,
            "first_shard": a.first_shard, "max_shards": a.max_shards,
            "vocab_size": a.spec.vocab_size, "eos_id": a.spec.eos_id, "special_start": a.spec.special_start,
            "special_end": a.spec.special_end, "forced_rows": a.spec.forced_rows, "forced_start": a.spec.forced_start,
            "forced_placeholders_sha256": verify_shards.forced_placeholders_sha256(a.spec),
            # R5: the .bin header slots that hold the tokenizer's sha256; a summary without it was written before R5 and is refused
            "header_sha256_slots": [verify_shards.SHA_SLOTS.start, verify_shards.SHA_SLOTS.stop - 1]}


# What a summary written before a setting existed was made with: train parts only, and every held-out doc
OLD_SETTINGS = {"max_doc_bytes": shard_writer.DEFAULT_MAX_DOC_BYTES, "split": "train", "validation_fraction": 1.0, "validation_seed": shard_writer.VALIDATION_SEED, "provenance": "full", "f2": "run", "first_shard": 0, "max_shards": 0,
                "special_end": None, "forced_rows": 0,
                "forced_start": None, "forced_placeholders_sha256": None}  # before special_end existed, a reserved block ran to the end of the vocabulary
SPEC_SETTINGS = ("vocab_size", "eos_id", "special_start")  # a summary from before these were recorded has none: it is not refused for it


def save(path, summary):
    """Write the summary to a .tmp and rename it: a run stopped while saving leaves the previous one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def reusable(out, split, pack, entry, index):
    """True when entry (a part the summary holds) is done and its shards are <pack>-<split>-<index>, <index + 1>, ... with
    files whose sha256 is what their manifests give."""
    if not entry or entry.get("status") not in DONE:
        return False
    ids = [x["shard_id"] for x in entry.get("shards", [])]
    if ids != [f"{pack}-{split}-{k:06d}" for k in range(index, index + len(ids))]:
        return False
    for sid in ids:
        mfile = out / f"{sid}.json"
        if not mfile.is_file():
            return False
        m = json.loads(mfile.read_text(encoding="utf-8"))
        # ponytail: hashes each kept shard once more here (verify_written hashes them again); fine at 2^26-token shards
        for uri, key in (("payload_uri", "payload_sha256"), ("index_uri", "index_sha256"), ("sample_metadata_uri", "sample_metadata_sha256")):
            f = out / m.get(uri, "")
            if not f.is_file() or shard_writer.sha(f) != m.get(key):
                return False
    return True


def clear_from(out, split, pack, index):
    """Remove every file of pack's shards numbered index or more, and its .tmp files: what a stopped run left part-way."""
    for f in Path(out).glob(f"{pack}-{split}-*"):
        m = FILE.fullmatch(f.name)
        if m and m["pack"] == pack and m["split"] == split and (int(m["n"]) >= index or f.name.endswith(".tmp")):
            f.unlink()


def no_shard_entry(e):
    """The summary entry of a part the writer found nothing to write in (shard_writer.NoShard)."""
    return {"status": "empty" if e.rows == 0 else "all_left_out", "shards": [], "docs": 0, "tokens": 0, "rows_read": e.rows,
            "rows_in_part": e.rows, "truncated": False,
            "left_out": {k: len(v) for k, v in e.left_out.items()} | ({"not_in_slice": e.not_in_slice} if e.not_in_slice is not None else {}),
            "left_out_docs": e.left_out}


def peak_rss_mb():
    """Highest resident memory of this process so far, in MiB. Linux: VmHWM of /proc/self/status, the peak of this process
    alone: ru_maxrss is carried over exec, so a spawned child would report at least its parent's peak. Elsewhere ru_maxrss;
    None where the platform has neither (Windows)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / ((1 << 20) if sys.platform == "darwin" else 1024), 1)


def run_writer(argv):
    """shard_writer.main(argv) in this process. Returns ("written", [manifest, ...]), ("no_shard", rows, left_out, not_in_slice) or
    ("failed", why it stopped); plain values, so a child process can send it back."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the writer prints a JSON line per shard; the summary has it
            return "written", shard_writer.main(argv)
    except shard_writer.NoShard as e:
        return "no_shard", e.rows, e.left_out, e.not_in_slice
    except SystemExit as e:
        return "failed", str(e.code)
    except Exception as e:  # one bad part must not stop the others
        return "failed", f"{type(e).__name__}: {e}"


def die_with_parent(parent_pid):
    """Linux: have the kernel kill this process when the one that started it dies (prctl PR_SET_PDEATHSIG). Without it, a
    writer of a killed run (kill -9, a job stopped) goes on and writes its part's shards while the run is started again into
    the same folder. The signal is tied to the thread that started this process: here the one that waits for it to finish.
    If the parent died before the call, getppid() has changed and this process stops at once. Elsewhere nothing."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes, signal
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:  # 1 = PR_SET_PDEATHSIG
            return
    except (OSError, AttributeError):
        return
    if os.getppid() != parent_pid:
        os._exit(1)


def run_writer_in_child(argv, parent_pid):
    """What the child process runs: the writer, and the peak memory of the process that did it. It dies with its parent."""
    die_with_parent(parent_pid)
    return run_writer(argv), peak_rss_mb()


START_METHOD = "spawn"  # not fork: this process holds native threads from torch and pyarrow (the tests set fork, for speed)


def child_context():
    return mp.get_context(START_METHOD)


def write_one(path, a, row, index):
    """Run shard_writer on one part, its first shard numbered index, in a process of its own (in this one with
    a.in_process). Returns ([manifest, ...], None, peak MiB), (NoShard, None, peak MiB) or (None, why it stopped, peak MiB)."""
    argv = ["--input", str(path), "--manifest", str(a.manifest), *(["--dictionary", str(a.dictionary), "--threads", str(a.threads)] + (["--encoder", str(a.encoder)] if a.encoder else []) + (["--rt-check"] if a.rt_check else []) + byte_table.argv(a) if a.dictionary else ["--tokenizer", str(a.tokenizer)]), *(["--no-f2"] if a.no_f2 else []), "--out", str(a.out),
            "--language", row["language"], "--script", row["script"], "--domain", row["domain"], "--lane", row["lane"],
            "--index", str(index), *(["--max-shards", str(a.max_shards)] if a.max_shards else []), *verify_shards.spec_argv(a.spec)]
    if "license" in row:  # a table with licences (pack_table.LICENCE): both go into the manifest
        argv += ["--license", row["license"], "--license-source", row["license_source"]]
    if a.tokens:
        argv += ["--tokens", str(a.tokens)]
    argv += ["--max-doc-bytes", str(a.max_doc_bytes)]   # V3-PA-002: the writer applies the value the settings record
    if path.parent.parent.name == "heldout":  # the slice is the writer's to apply, to heldout parts only
        argv += ["--validation-fraction", repr(a.validation_fraction), "--validation-seed", str(a.validation_seed)]
    if a.any_tokenizer:
        argv.append("--any-tokenizer")
    if a.dataset_version:
        argv += ["--dataset-version", a.dataset_version]
    if a.in_process:
        result, rss = run_writer(argv), peak_rss_mb()
    else:
        try:
            with ProcessPoolExecutor(max_workers=1, mp_context=child_context()) as pool:
                result, rss = pool.submit(run_writer_in_child, argv, os.getpid()).result()
        except BrokenProcessPool:  # killed, or out of memory: this part fails, the others go on
            result, rss = ("failed", "the writer process died (killed or out of memory?) before it finished the part"), None
    if result[0] == "written":
        return result[1], None, rss
    if result[0] == "no_shard":
        return shard_writer.NoShard(result[1], result[2], result[3]), None, rss
    return None, result[1], rss


def entry_of(manifests, out):
    """The summary entry of a written part, from its shards' manifests and quality reports."""
    shards, left_out = [], {k: 0 for k in shard_writer.LEFT_OUT}  # plus not_in_slice, for a sliced heldout part
    for m in manifests:
        report = json.loads((out / f"{m['shard_id']}.quality_report.json").read_text(encoding="utf-8"))
        shards.append({"shard_id": m["shard_id"], "docs": m["doc_count"], "tokens": m["token_count"],
                       "first_row": report["first_row"], "rows_read": report["rows_read"]})
        for k, v in report["left_out"].items():
            left_out[k] = left_out.get(k, 0) + v
    rows_in_part = report["upstream"]["counts"]["final"]
    (tok_sha,) = {m["tokenizer_sha256"] for m in manifests}  # one writer process, one tokenizer: R5's per-part record of it
    return {"status": "written", "tokenizer_sha256": tok_sha, "shards": shards, "docs": sum(x["docs"] for x in shards),
            "tokens": sum(x["tokens"] for x in shards),
            "rows_read": shards[-1]["rows_read"], "rows_in_part": rows_in_part, "truncated": shards[-1]["rows_read"] < rows_in_part,
            "left_out": left_out}


def count(summary):
    """{status: number of parts} for every status, and how many parts are truncated."""
    entries = summary["parts"].values()
    counts = {s: sum(e["status"] == s for e in entries) for s in ("written", "empty", "all_left_out", "failed", "skipped", "not_sharded")}
    counts["truncated"] = sum(bool(e.get("truncated")) for e in entries)
    counts["shards"] = sum(len(e.get("shards", [])) for e in entries if e["status"] == "written")
    return counts


def verify_written(a, summary):
    """Check the shards in a.out against their files (verify_shards.py), for every part the summary calls written. A problem
    that names a shard fails that part; the others go to summary["problems"]. Sets summary["verified"]; returns the problems."""
    summary["verified"], summary["problems"] = None, []
    written = {x["shard_id"]: name for name, e in summary["parts"].items() if e["status"] == "written" for x in e["shards"]}
    if not written:
        return []
    if a.provenance == "streaming":  # no run manifest: the parts are under --input, and F2's set is the pinned one
        problems, _ = verify_shards.verify(a.out, None, a.tokenizer, a.pack_table, summary, spec=a.spec,
                                           final=a.input, f2_set="" if a.no_f2 else provenance.f2_pin(), dictionary=a.dictionary, encoder=a.encoder, threads=a.threads,
                                           byte_table_folder=a.byte_table, byte_table_sha256=a.byte_table_sha256,
                                           require_lineage=a.require_lineage)
    else:
        problems, _ = verify_shards.verify(a.out, a.manifest, a.tokenizer, a.pack_table, summary, spec=a.spec, dictionary=a.dictionary, encoder=a.encoder, threads=a.threads,
                                           byte_table_folder=a.byte_table, byte_table_sha256=a.byte_table_sha256, require_lineage=a.require_lineage)
    by_part = {}
    for problem in problems:
        name = next((n for sid, n in written.items() if problem.startswith(sid + ": ")), None)
        if name is None:
            summary["problems"].append(problem)
        else:
            by_part.setdefault(name, []).append(problem)
    for name, found in by_part.items():
        entry = summary["parts"][name]
        more = f" (and {len(found) - 3} more)" if len(found) > 3 else ""
        summary["parts"][name] = {"pack_id": entry["pack_id"], "shards": entry["shards"], "status": "failed",
                                  "reason": "verify_shards: " + "; ".join(found[:3]) + more}
    summary["verified"] = not problems
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="<input>/<split>/<pack>/<part>.parquet: the run's final folder (full chain), a streaming worker's F2 output, or with "
                         "--no-f2 its clean job's output")
    ap.add_argument("--manifest", type=Path, required=True, help="the run's pipeline_manifest.json")
    ap.add_argument("--tokenizer", type=Path, help="the tokenizer.json (production p1536: G3's frozen file); exactly one of --tokenizer and --dictionary")
    ap.add_argument("--dictionary", type=Path, help="top-1M dictionary directory; --tokenizer-sha256 is then its dictionary_sha256")
    ap.add_argument("--encoder", type=Path, help="supertok_enc binary (dictionary mode)")
    ap.add_argument("--threads", type=int, default=8, help="encoder threads per writer process (dictionary mode)")
    byte_table.add_arguments(ap)
    ap.add_argument("--no-f2", action="store_true", help="streaming mode: F2 was not run, by decision; --input is the clean job's output folder")
    ap.add_argument("--rt-check", action="store_true", help="dictionary mode, encoder v2: the Rust encoder checks the decode round trip itself (needs the v2 binary)")
    verify_shards.add_spec_arguments(ap)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", action="append", default=[], help="only this pack (repeatable)")
    ap.add_argument("--tokens", type=int, help="fill each shard up to this many tokens (shard_writer's default: 2^26)")
    ap.add_argument("--max-doc-bytes", type=int, default=shard_writer.DEFAULT_MAX_DOC_BYTES,
                    help=f"the byte budget of one document (default {shard_writer.DEFAULT_MAX_DOC_BYTES}, 32 MiB): a longer document is left out before it reaches the encoder (reason oversize, listed with n_bytes). "
                         "It bounds encoder memory and is not implied by --tokens: a document over it may fit a shard. It is part of the run's settings (a rerun with another value is refused) "
                         "and of each quality report; it must be a whole number of 1 or more (the guard cannot be turned off here)")
    ap.add_argument("--first-shard", type=int, default=0,
                    help="the number of the first shard of each pack (default 0). A streaming part gets a block of 64 numbers from the queue: first_shard = part place in its pack * the block (64, or 32 for a pack of more than 15,625 parts)")
    ap.add_argument("--max-shards", type=int, default=0,
                    help="refuse a part that needs more than this many shards (0: no limit; streaming: 64)")
    ap.add_argument("--split", choices=sorted(SPLITS), default="train",
                    help="which parts to shard: train (default), validation (the heldout parts, as validation shards) or all")
    ap.add_argument("--validation-fraction", type=float, default=1.0,
                    help="the share of each heldout part's docs in its validation shards, a fixed-seed slice (default 1: all)")
    ap.add_argument("--validation-seed", type=int, default=shard_writer.VALIDATION_SEED,
                    help=f"the seed of that slice (default {shard_writer.VALIDATION_SEED})")
    ap.add_argument("--require-lineage", action="store_true",
                    help="the release profile: verify_shards.py refuses a sample metadata file without the lineage columns (audit V2, PA-003); not part of the run's settings")
    ap.add_argument("--any-tokenizer", action="store_true", help="tests only: accept a tokenizer whose sha256 is not --tokenizer-sha256")
    ap.add_argument("--dataset-version", help="every manifest's dataset_version (e.g. sample, corpus-v1); required unless --any-tokenizer")
    ap.add_argument("--pack-table", type=Path, default=pack_table.TABLE)
    ap.add_argument("--workers", type=int, default=1,
                    help="packs written at the same time (default 1); each pack's parts stay in order, each part has a process of its own")
    ap.add_argument("--in-process", action="store_true",
                    help="write every part in this process instead of one process per part (the tests that break the writer from "
                         "inside; memory then grows from part to part)")
    ap.add_argument("--no-verify", action="store_true",
                    help="do not check the shards when done (verify_shards.py): the caller does, as run_pipeline.py does; "
                         "'verified' in the summary is then null")
    a = ap.parse_args(argv)
    a.spec = verify_shards.spec_from_args(a)
    if bool(a.tokenizer) == bool(a.dictionary):
        sys.exit("run_shards: give exactly one of --tokenizer and --dictionary")
    problem = byte_table.arguments_problem(a)
    if problem:
        sys.exit(f"run_shards: {problem}. Nothing was written")
    if a.dictionary:   # a wrong pin or a changed table fails here, once, not in every part
        try:
            byte_table.ByteTable.load(a.byte_table, a.byte_table_sha256, a.spec.vocab_size)
        except byte_table.ByteTableError as e:
            sys.exit(f"run_shards: {e}. Nothing was written")
    a.provenance = provenance.mode_of(a.input, a.manifest)  # streaming when --input is not <run>/final
    if a.no_f2 and a.provenance != "streaming":
        sys.exit(f"run_shards: --no-f2 works only in streaming mode; {a.input} is the run's final folder. Nothing was written")
    problem = shard_writer.tokenizer_file_problem(a.tokenizer, a.spec.tokenizer_sha256, a.any_tokenizer)
    if problem:  # before anything is hashed or written; no --tokenizer (dictionary mode) is not checked here
        sys.exit(f"run_shards: {problem}. Nothing was written")
    if a.max_doc_bytes < 1:
        sys.exit("run_shards: --max-doc-bytes must be a whole number of 1 or more: the document guard is a finite safety bound and is not turned off here")
    if a.workers < 1:
        sys.exit("run_shards: --workers must be a whole number >= 1")
    if a.workers > 1 and a.in_process:
        sys.exit("run_shards: --in-process writes in this process, one part at a time: it cannot go with --workers above 1")
    if a.first_shard < 0 or a.max_shards < 0 or a.first_shard + (a.max_shards or 1) > 10 ** 6:
        ap.error("--first-shard and --max-shards must not be negative, and first-shard + max-shards must not pass 1000000 (six digits)")
    problem = shard_writer.dataset_version_problem(a.dataset_version, a.any_tokenizer) or shard_writer.slice_problem(a.validation_fraction)
    if problem:  # before anything is read or written: every part would fail on it
        sys.exit(f"run_shards: {problem}")

    table = pack_table.load(a.pack_table)
    parts = find_parts(a.input, a.pack)
    if not parts:
        sys.exit(f"run_shards: no <split>/<pack>/<part>.parquet in {a.input}" + (f" for {a.pack}" if a.pack else ""))
    run_id = json.loads(a.manifest.read_text(encoding="utf-8")).get("run_id")
    summary_path = a.out / SUMMARY
    summary = {"parts": {}}
    settings = settings_of(a)
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["run_id"] != run_id:
            sys.exit(f"run_shards: {summary_path} is from another pipeline run ({summary['run_id']}) than {a.manifest} ({run_id}); use a new --out")
        if "header_sha256_slots" not in summary.get("settings", {}):
            sys.exit(f"run_shards: {summary_path} was written before R5: its shards have no tokenizer sha256 in the .bin header, "
                     "and these would. Nothing was written; use a new --out")
        if {**{k: settings[k] for k in SPEC_SETTINGS}, **OLD_SETTINGS, **summary.get("settings", settings)} != settings:
            sys.exit(f"run_shards: {summary_path} was made with {summary['settings']}, this run has {settings}. Nothing was "
                     "written; use a new --out")
    else:
        taken = [n for split, pack in sorted({(shard_writer.SHARD_SPLIT.get(s, s), p) for s, p, _ in parts
                                              if s not in SPLIT_FOLDERS or s in SPLITS[a.split]})
                 for n in shards_of(a.out, split, pack)]
        if taken:
            sys.exit(f"run_shards: already in {a.out}, with no {SUMMARY}: {', '.join(taken[:5])}{' ...' if len(taken) > 5 else ''}. "
                     "Nothing was written; use a new --out")
    summary["run_id"], summary["settings"] = run_id, settings
    a.out.mkdir(parents=True, exist_ok=True)
    save(summary_path, summary)  # before the first shard: a run stopped in its first part can be run again too

    names = [f"{split}/{pack}/{path.name}" for split, pack, path in parts]
    earlier = dict(summary["parts"])  # what earlier runs into this --out left: kept when it is complete and in place
    order = list(earlier) + [n for n in names if n not in earlier]  # the summary's part order, whatever order the parts finish in
    this_run, lock, stop = [], threading.Lock(), threading.Event()  # the parts this run handled; one writer at a time saves the summary

    def record(name, entry, kept):
        with lock:
            summary["parts"][name] = entry
            summary["parts"] = {n: summary["parts"][n] for n in order if n in summary["parts"]}
            save(summary_path, summary)  # after every part: a rerun picks up from here
            this_run.append(name)
            note = (f"{len(entry['shards'])} shard(s), {entry['docs']} docs, {entry['tokens']} tokens" + (" TRUNCATED" if entry["truncated"] else "")
                    + (f", {entry['seconds']} s, {entry['peak_rss_mb']} MiB peak" if entry.get("seconds") is not None and not kept else "")
                    + (" (kept from an earlier run)" if entry["status"] == "written" and kept else "")
                    if entry["status"] in DONE else entry["reason"])
            print(f"{entry['status']:8} {name}: {note}", file=sys.stderr if entry["status"] in ("failed", "skipped") else sys.stdout, flush=True)

    def write_pack(split, pack, pack_parts, row):
        """The parts of one pack, in order: the shard numbers continue across them."""
        index = a.first_shard  # the number of the pack's next shard
        split = shard_writer.SHARD_SPLIT.get(split, split)  # the split in the shard ids: heldout parts make <pack>-validation-<n>
        for name, path in pack_parts:
            if stop.is_set():  # another pack's writer raised: do not start more
                return
            kept = False
            entry = {"pack_id": pack}
            if reusable(a.out, split, pack, earlier.get(name), index):
                entry, kept = earlier[name], True  # done by an earlier run that stopped later
            else:
                clear_from(a.out, split, pack, index)
                began = time.monotonic()
                manifests, why, rss = write_one(path, a, row, index)
                spent = {"seconds": round(time.monotonic() - began, 1), "peak_rss_mb": rss}
                if why:
                    entry.update(status="failed", reason=why)
                    clear_from(a.out, split, pack, index)  # a refused or failed part leaves no shard of its own behind
                elif isinstance(manifests, shard_writer.NoShard):
                    entry.update(no_shard_entry(manifests))
                else:
                    entry.update(entry_of(manifests, a.out))
                entry.update(spent)
            index += len(entry.get("shards", []))
            record(name, entry, kept)

    jobs = []  # (split, pack, [(name, path)], pack table row): what has a writer to run
    for (split, pack), group in itertools.groupby(zip(names, parts), key=lambda x: (x[1][0], x[1][1])):
        group = [(name, path) for name, (_, _, path) in group]
        if split in SPLIT_FOLDERS and split not in SPLITS[a.split]:
            for name, _ in group:
                record(name, {"pack_id": pack, "status": "not_sharded", "reason": f"{split} parts are not sharded with --split {a.split}"}, False)
            continue
        try:
            row = pack_table.row(pack, table)
        except pack_table.PackTableError as e:
            for name, _ in group:
                record(name, {"pack_id": pack, "status": "skipped", "reason": str(e)}, False)
            continue
        jobs.append((split, pack, group, row))
    if a.workers == 1:
        for job in jobs:
            write_pack(*job)
    else:
        os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, len(getattr(os, "sched_getaffinity", lambda _: range(os.cpu_count() or 1))(0)) // a.workers)))
        jobs.sort(key=lambda j: -sum(p.stat().st_size for _, p in j[2]))  # the biggest pack first: it ends the run
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(write_pack, *job) for job in jobs]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                stop.set()  # the packs under way finish their part, no pack starts another
                raise

    pipeline = a.out / "cleaning_pipeline.json"  # written by the writer with the run's first shard
    summary = {"run_id": run_id, "settings": settings,
               "cleaning_pipeline_sha256": hashlib.sha256(pipeline.read_bytes()).hexdigest() if pipeline.is_file() else None,
               "parts": summary["parts"]}
    summary["counts"] = count(summary)
    if a.no_verify:
        summary["verified"], summary["problems"], problems = None, [], []
    else:
        problems = verify_written(a, summary)
    for name, e in summary["parts"].items():
        if e["status"] == "failed" and e["reason"].startswith("verify_shards: "):
            print(f"failed   {name}: {e['reason']}", file=sys.stderr)
    for problem in summary["problems"]:
        print(f"problem  {problem}", file=sys.stderr)
    summary["counts"] = count(summary)
    save(summary_path, summary)
    print(json.dumps(summary["counts"]))
    statuses = {summary["parts"][n]["status"] for n in this_run}  # this run's parts, not those an earlier run left in the summary
    return 0 if statuses <= {*DONE, "not_sharded"} and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
