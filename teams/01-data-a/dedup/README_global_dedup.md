# T01 R2: per-part MinHash signatures in the cleaning pass, and one global drop list

TSAI's production-readiness item R2: write each part's MinHash signatures in the same pass as cleaning, and run one global
LSH job that writes ONE drop list of exact and near duplicates, without rewriting shards.

## What runs where

| Step | Code | Reads | Writes |
|---|---|---|---|
| Cleaning pass | `pipeline/clean_job.py` with `"minhash": true` (or `{"hashes": 128, "seed": 20261122, "k": 5}`) | the raw part, once | the cleaned part, as before, and its signature files under `<output>/minhash/` |
| Back-fill for parts already cleaned | `dedup/part_signature.py --inputs <cleaned> --out <signatures>` | the cleaned parts | the same signature files |
| Global job | `dedup/global_dedup.py --config <config>` | the signature files and the clean job's `cleaned_manifest.json`; with `inputs`, also the text of the few prose documents in a text/code candidate pair | `drop_list.csv` and `global_dedup_summary.json` |

The shard step, or the loader, leaves out every document in `drop_list.csv`, matched on `(pack_id, split, part, row_in_part,
doc_id)`. No part and no shard is rewritten.

## What this drop list does not do: H3

**H3 (the same text in another language) is not applied.** The drop list holds H1 (exact) and H2 (near) duplicates only.

- **What is left out:** corpus-v1's hi-en removal. In the batch path, `dedup/h3.py` compares `ind-hi-fw2` and
  `en-fineweb-edu` with the LaBSE encoder, and `dedup.py` removes a train document that translates a held-out one
  (rule 0, hi-en only, #860). None of that happens here, so such a train document stays in the corpus.
- **Why:** this job reads only the signature files, never text, and H3 needs the text and an encoder. TSAI's decision of
  4 Dec is that the per-document drop list covers H1 and H2 only, with no H3 route in this job. `h3.py` is unchanged and
  is not run.
- **Where it shows:** every `global_dedup_summary.json` carries `"not_applied": {"H3": ...}` with this reason. A config
  with an `h3` key is refused (unknown key).

## Same decisions as today

Nothing about what counts as a duplicate changes. The signature files hold exactly what `minhash_overlap.py`'s step 1
computes from the same cleaned text (the H1 key's sha256, word 5-gram signatures, code-token signatures). They also hold
what that step later re-read the text for: the word 5-gram hashes (the exact Jaccard that decides every H2 pair) and a
16-byte digest of every document's numbers (the math rule applies whenever one side is math, so a prose document's
numbers count too). The global job then runs `minhash_overlap.py`'s LSH (`band_pairs`) and rules,
and hands the qualifying pairs to `dedup.py` unchanged: held-out first, licence, url, longer, pack order.

Byte-identical to `minhash_overlap.py` then `dedup.py` (`remove_list.csv`, `overlap_matches.csv`) on the 5-pack subset of
cleaned sample v0 with `inputs` set, on en-fineweb-edu + math-finemath without it, and (as reported in the #1298 review)
on all 38 packs, all at the default 32 x 4 bands. The summary's `same_as_single_machine_path` says `true` only when that
holds by construction (all hashes used, no unresolved text/code pair), and otherwise says why not.

## Signature files (one set per cleaned part)

`<stem>.sig.npy`, `.csig.npy`, `.docs.npz`, `.code.npy` (`minhash_overlap.py`'s work-file layout), `.wsh.npy` (word 5-gram
hashes), `.numd.npy` (number digests), `.url.npy` (one byte per document: 1 when its url is not empty), and
`<stem>.json`, written last, with the settings, the library versions, whether the part has a url column, the cleaned
part's sha256 and the sha256 of every file (format `part_signature/3`; format 2 files, without `.url.npy`, are refused:
sign them again). Rule 2 (prefer the copy with a url) needs only whether a url is empty, so the global job takes it from
`.url.npy` when `inputs` is not given, and from the cleaned parts' url column when it is: the same decision either way. Word and code hashes are spooled to disk
while signing, so a clean worker's memory does not grow with the part. The clean job records that `.json` in the part's
report, and a resume checks it again. The global job refuses a part whose files do not match their `.json`, that was
signed with other settings, or that has files but no `.json`; with `manifest`, it also refuses a part missing from the
signatures, one not in the manifest, one made from another version of the part, a manifest listing a part twice, and a
manifest from a partial clean run (`complete_sample: false`). With `inputs`, a part read again must have the sha256 its
signature files were made from. Each `.json` must be the record of the part at its own path (a leftover such as a format-1
`.nums.json` is refused, not read as a second part), and every part must have been signed with the same library versions
(code tokens depend on pygments). The manifest must have a `parts` list and `complete_sample: true`. The back-fill signs
a part again when its cleaned part changed. Spool files of a part that fails are removed; a resumed clean job and every
back-fill remove those of a killed worker.

## Signatures made in an older format must be made again

The global job reads only the current format (`part_signature/3`). A part signed in an older one is refused by name:
`<split>/<pack>/<part>: format part_signature/2, sign again with /3`. **Every part and run-of-record signature made with
`part_signature/2` (before #1390) must be signed again**; the global job never mixes formats, and it never reads a
format-2 part:

- cleaned parts still on disk: the back-fill,
  `python -I teams/01-data-a/dedup/part_signature.py --inputs <cleaned root> --out <signature root>`. It signs again
  every part whose `.json` is missing, in another format, or made from another version of the cleaned part;
- a clean run in progress: a resume stops and names each part whose signature files do not verify ("its MinHash signature
  files are missing or do not match the part"); delete that part and its report, as the message says, and resume: the
  part is cleaned and signed again in the current format;
- a streamed part (its cleaned part deleted after upload): stream it again with the current main, so its upload carries
  format-3 files. This includes the rehearsal part of the corpus-v1-stream-v13 run of record (#1382), whose committed
  record shows `part_signature/2`.

Part names are paths, so a sub-part cut from one source file (for example by row groups,
`<part>__rg0000-0004.parquet`, row groups 0 to 4) is a part like any other: it is signed, matched and listed under its own name
(`test_sub_parts_named_with_an_rg_suffix_are_parts_like_any_other`).

## A streamed run (R7)

In a streamed run (`teams/02-data-b/pipeline/stream_v1.py`) each worker cleans, filters and shards one part, uploads the
shards output to `out/<part id>/` in the run's store, and deletes its folder; the cleaned parts and the clean job's
manifest are gone. The shards stage keeps the part's signature files and a part manifest
(`parts/<split>/<pack>/<part>.parquet.json`, `part-provenance-v1`) in that output, so they are uploaded with the shards.
Sync the store to a local folder and give it as `store`, with the stream's `queue.jsonl` as `queue`, in place of
`signatures` and `manifest`:

- every queued part must have `done/<part id>.json` and an upload, and nothing else may be uploaded: a part that never
  streamed, or an upload from another queue, stops the job;
- the part manifests take the cleaned manifest's place: each part's signature files must have been made from the cleaned
  part it records (sha256, rows and every file's sha256), a part name may appear in one upload only, and a part manifest
  must name its signature files;
- the summary's `manifest_checked` gives the part manifests, the queued parts, the queue's sha256 and the rows.

Without the cleaned parts, `inputs` is `""`: rule 2 (url) is decided from the signature files' has-url bytes, exactly as
from the url column; only the rare text/code candidate pairs are counted as unresolved (`same_as_single_machine_path`
says so). The drop list is the same as the signature-folder run's on the same parts
(`test_a_streamed_run_gives_the_same_drop_list_as_the_signature_folder`). The run of record's config:
`jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json`. After it, `shards/reconcile_drop_list.py`
names the list in every part manifest.

## The sharded job, R2b (`global_dedup_sharded.py`)

For a run past one worker (the first 1T is about 422 M unique documents: `r2_scale_plan.md` sections 4 and 5).
TSAI's scope of 5 Dec: **near duplicates (H2) within each lane** (web, code, math, science, each Indic language), sharded
by signature bucket, **plus one exact-hash pass (H1) across all lanes**, so a byte-identical document in web and math is
removed once. Same signature files, same `drop_list.csv` and `global_dedup_summary.json`, so `reconcile_drop_list.py` and
its `--stamp` work unchanged.

- **Lanes come from the queue.** Every queue entry needs `"lane"` (and may carry `"lane_cap_b"`, billions of tokens,
  the same for a lane's entries), because the lane shares are not final; a queue without them is refused. With
  `lanes_file` (the job configs set #1406's `teams/02-data-b/supply/source_list_v1_caps_1t.csv`), every queued part's
  pack must be in that table with the queue's lane, and each lane's cap must be the table's: a one-lane `indic` queue, a
  misspelled lane or a queue made from another caps table is refused; a queue holding only some of its lanes runs. A
  NaN, infinite or negative cap is refused. `expected_lanes` pins the exact set when wanted.
- **Steps, each a list of resumable jobs** (a `.done` file per job; a stopped run starts where it stopped; another run's
  work folder is refused): plan (the store and every part's files, checked in parallel), H1 by sha bucket, LSH band by
  band per lane by key bucket (a band's files are deleted once its pairs are out), verify per lane and row range, then
  dedup.py over the documents in pairs. `buckets` sets the memory of a job (default one per 20 M documents), `workers`
  how many run at once.
- **Same decisions as the single-machine path, in this scope**: with one lane holding every part the drop list is
  byte-identical to `global_dedup.py`'s; with several lanes it is byte-identical to `global_dedup.py` run on each lane
  alone for H2, with its H1 over all parts, through one dedup.py run (`tests/test_global_dedup_sharded.py`). Bucket
  counts, job sizes, workers, star buckets and 21x6 do not change it.
- **Not in the scope**: near duplicates across lanes (the summary says so in `not_applied`), and H3 as before.
- **Memory**: no step holds the corpus. The last step holds the documents in qualifying pairs (0.17% of documents on
  sample v0 without its duplicated part, #1487; about 3 KB each with the pairs, measured in
  `jobs/logs/2026-12-05-r2b-21x6-sizing/`), over all lanes at once because H1 joins lanes.
- **Bands**: 21x6 (TSAI, 5 Dec), in the job's config: on the full sample it gives the same drop list as 32x4 with 14x
  fewer candidates (#1487).

Config of the rehearsal run: `jobs/2026-12-05-r2b-global-dedup-sharded/`; its log: `jobs/logs/2026-12-05-r2b-rehearsal/`.

**Limits of R2b, as built.**
- **Tested small.** Equivalence is proven on made-up parts and on the rehearsal stores (at most 294 documents); the
  per-lane RAM, disk and time for the first 1T are estimates from the full sample's measured sizes, not measured at
  scale. On the full sample (1,409,779 documents without its duplicated part, format 3, Linux) R2b equals
  `global_dedup.py` byte for byte at 32x4 and 21x6 (#1487).
- **The last step is one process.** dedup.py runs once over the documents in qualifying pairs of every lane (about 2.1 GB
  at the first 1T if 0.17% of documents are in pairs, as on sample v0 without its duplicated part, #1487, at 3.0 KB a
  document with the pairs included, measured; #1461's "about 14 GB" came from #1339's 3.4%, which counted a byte-copied
  part twice, at an assumed 1 KB; a corpus with more copies, or more pairs per document, needs more). Splitting it by connected
  component is designed (`r2_scale_plan.md`, section 3, stage 6), not built.
- **A verify job holds its pairs' documents.** About 50 bytes a document in its pairs, plus the pairs: the sizing's
  "largest job" counts step 2's buckets, and a verify job of a large lane can be larger. More buckets make both smaller.
- **One machine.** The jobs run in a local process pool, so the store (2.5 to 3.0 TB at the first 1T) is synced to that
  machine's disk, with about 50 GB of scratch. Running the jobs on several machines needs a shared work folder.
- **Many small files**: about 400,000 job files over a first-1T run (step 2's are deleted band by band). Fine on a local
  disk, slow on a network one.
- **Reads.** The plan step reads every signature file once (its sha256); step 2 reads the signatures again and step 3 the
  word and code hashes of the documents in pairs: about 1.2 reads in all, where the sizing counts one.

## The drop list's contract (for its readers, e.g. the loader in #1322)

- **Columns.** The first five are those of `dedup.py`'s `remove_list.csv`: `pack_id`, `split`, `part`, `row_in_part`,
  `doc_id`. More columns may be added after them (#1339 added `kept_split`, making 14); read columns by name.
- **Which document a row names: `(pack_id, split, part, doc_id)`.** `split` is `train` or `heldout`; `part` is the part's
  path under its split folder (`en-fineweb-edu/part-00000.parquet`), so `split + "/" + part` is the cleaned part's path,
  the `part` of the clean job's `cleaned_manifest.json`, and the `input_part` (`<split>/<pack>/<part>.parquet`) that
  the shard step writes in `<shard_id>.docs.parquet` (`pipeline/reconcile_shards.py`; `deduped/` and `final/` keep
  the same `<split>/<pack>/<file>.parquet` names, `run_pipeline.py`).
- **`doc_id` is unique within a cleaned part**: the clean job stops on a repeated `doc_id` in a part. So each row names
  exactly one document, and no two rows name the same one (`drop_list_unique`).
- **`row_in_part`** is the row in the cleaned part (the clean job's output), not in the final part after F2; it does not
  locate a document in a shard.
- **No held-out document is ever listed** (`no_heldout_dropped`). `reason` is `H1` (exact), `H2` (near) or `licence`
  (rule 1: a train document of a pack not usable under its licence; `kept_*` empty).
- **Apply it once.** The list names documents of the cleaned parts. Shards built after the pipeline's own dedup step
  (`deduped/`) no longer hold them, and every row would be unmatched there; the list is for shards built from parts that
  were not deduplicated, or for checking that a dedup step removed exactly these documents.

## Config (global job)

`signatures`, `out`, `splits`, `bands` (default 32), `rows_per_band` (default hashes / bands; 21 x 6 runs on 128-hash
files using the first 126 hashes, which are not the hashes a 126-hash signing draws, so its candidates differ from
`minhash_overlap.py` at 21 x 6; the rules on them are exact either way), `max_bucket`, `manifest` (the clean job's `cleaned_manifest.json`; required), `allow_no_manifest`
(default false; true only for a test or a hand-picked subset of parts), `expected_packs`,
`inputs` (cleaned parts, optional: the rare text/code pairs; rule 2's url comes from them or from `.url.npy`), and `dedup.py`'s `cross_pack`, `pack_order`,
`licence_usable`, `default_licence_usable`, `gold_dirs`. Example: `global_dedup.json`.

## Writing the outputs

`drop_list.csv` and `global_dedup_summary.json` are each written to a temporary file next to them, flushed to disk and
renamed over the old one, so a reader sees the old file or the whole new one, never part of it. The summary is written
last and names the drop list's sha256, so it is the run's "complete" mark; a rerun removes the old summary before it
writes anything, so a run that stops midway leaves no summary at all, never an old "complete" next to new files. (On
Windows the summary is now written with `\n` line ends, as `drop_list.csv` already was.)

## Limits

- **One machine, in memory.** The global job holds the document table and the candidate pairs in memory, as
  `minhash_overlap.py` does. It stops before LSH above 3,037,000,499 documents, where the int64 pair key overflows
  (#1143 review point 1). Past one worker, use the sharded job (above), which keys pairs by two rows and has no such
  limit. Sizes: `r2_scale_plan.md`. Peak RSS counts the memory-mapped signature
  pages; the summary's `rss_now_mb_after_stage` gives anonymous and file memory per stage (Linux), the part the job holds.
- **Signature files are larger than signatures.** The word 5-gram hashes are about 8 bytes per word of cleaned text.
- **Text/code pairs.** A pair of a code document and a prose document needs the prose document's code tokens under the
  code pack's lexer. With `inputs`, those few documents are read again, as today (`text_reread` counts documents and parts:
  6 documents in 1 part on the 5-pack subset); without it, such pairs are not dropped and are counted in
  `mixed_code_text_pairs_unresolved` (6 there: 1,190 dropped instead of 1,193).
- **New code packs.** `overlap_rules.domain` knows the six code packs of the 38; a new code pack needs its lexer there first.
