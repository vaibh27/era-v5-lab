# T02 R1: streaming pipeline orchestrator (stream_v1)

TSAI's production-readiness task 1 for Team 2 (3 Dec) asks for a streaming pipeline orchestrator:
- a queue of parts;
- per-part state and done markers in S3;
- an idempotent restart;
- the download of part N+1 overlapping the processing of part N;
- raw data deleted only after a verified upload;
- an idle shutdown.

It uses Team 1's stages, and its rehearsal runs on sample-1pct. The review repository (era-v5-review-team-02) holds no
file for this, so it is a standalone module with a function interface and CPU tests, as TSAI's delivery rules say.

## How it works

| TSAI's point | In `stream_v1.py` |
|---|---|
| queue of parts | A JSON-lines file, one part per line: `{"part", "worker", "files": [{"name", "url", "bytes", "sha256"}]}` (`worker`: the part's worker class, T02 R9). `make-queue` builds it from T02 R2's file list (#1295, `source_list_v1_files.csv`, one part per Hub file at its pinned revision) or from a folder's `SHA256SUMS` (sample-1pct: one part per shard). The file is read again when the parts in hand are done, so parts can be added while it runs (each part once: a part id that appears twice stops the run). |
| per-part state and done markers in S3 | `state/<part>.json` (status, attempt, outputs, error) and `done/<part>.json`, in the store: a local folder or `s3://bucket/prefix` (boto3, with credentials from the environment only). |
| idempotent restart | A part with a done marker is skipped. A part without one starts again from the download, and its leftover stage outputs are cleared; its `raw/` folder is kept, so a partial download resumes. The done marker is written last, after every upload is verified. |
| download N+1 while processing N | One background thread downloads the next part, and checks each file's bytes and sha256, while the stages run on the current one. At most two parts are on local disk. |
| delete raw only after verified upload | Each output is uploaded, then read back from the store: S3's own `ChecksumSHA256` (sent with the upload, read with `head_object`), or the file itself in a local store. The raw files and local outputs are deleted when every output of the part matches, and when the part is given up (T02 R9). Only the outputs on the stages file's `upload` list are uploaded (T02 R9). |
| idle shutdown | When no part is left for `--idle-shutdown` seconds, the run stops, and runs `--on-idle` (for example a shutdown command) if one is given. |
| Team 1's stages | The stages are commands from a JSON file, run in order with `{in}`, `{out}`, `{part}`, `{python}` and `{here}` filled in. `stages_team1_template.json` gives Team 1's per-part commands: `clean_job.py`, `f2_part.py` (fingerprint set v3.2, `6d579bdf`; the shards stage's provenance refuses `run_f2_v3.py`'s set v3) and `run_shards.py`. |
| AWS | `--dry-run` prints the plan: parts, bytes, stages and store keys. It reads and writes nothing; tested. |

## Rehearsal on sample-1pct (TSAI's zip, sha256 `59fa869f…`, 80 shards)

The rehearsal stage is `check_shard_v1.py`. Team 1's `verify_shards.py` needs the run's pipeline manifest and the
`.docs.parquet` files, and sample-1pct ships neither. For each shard, the stage checks the sha256 values against the
shard's manifest, the `.bin` header and size, the index (int64, from 0 to `token_count`, strictly increasing), and one
EOS at the end of every document and nowhere else. It writes the checked shard and a report as its output.

```bash
# since T02 R9: once per worker class (sample-1pct holds tsai-only packs too: code-*, en-dclm, en-nemotroncc*)
for c in shared:shared tsai-only:private; do
  python3 -I teams/02-data-b/pipeline/stream_v1.py make-queue --sha256sums <sample-1pct folder> \
      --worker-class ${c%%:*} --out queue-${c%%:*}.jsonl
  python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue queue-${c%%:*}.jsonl --worker-class ${c%%:*} \
      --stages teams/02-data-b/pipeline/stages_sample1pct.json --store store/corpus/${c##*:} --work work-${c%%:*} \
      --idle-shutdown 0 --poll 0
done
```

| Run | Result |
|---|---|
| queue | 80 parts, 240 files |
| first run | done 80, failed 0; 4.8 s on one Apple-silicon CPU; 80 done markers; 10,322,352 tokens checked, 0 problems; nothing left in the work folder |
| the same command again | done 0, skipped 80; the store is unchanged |
| killed (SIGKILL) after 30 done markers | 2 work folders left: the part being processed and the one being downloaded |
| the same command again | done 50, skipped 30; 80 done markers; the work folder is empty |
| one real Hub file over https (a 67,566-byte `cadj-commits` file of corpus v1, at its pinned revision) | downloaded, sha256 checked, processed, uploaded and verified |
| `--dry-run` on the queue of #1223 group 1 (Punjabi and Assamese, 19 files) to `s3://…` | the plan printed; nothing read or written |

This rehearsal ran before T02 R9. Since R9, `stages_sample1pct.json` uploads only the check report (`*.check.json`):
the check stage copies the shard to its output, and those copies have the downloaded files' sha256, which the upload
refuses.

## Not done here (needs a decision or a run on TSAI's side)

- **Team 1's cross-part stages.** Overlap, H3 and dedup compare parts with one another, so they do not run per part.
  In a stream they run once over the cleaned parts' hashes (the clean job's `text_hash`, #898), or over an incremental
  index. That is Team 1's and TSAI's decision, and the template leaves those stages out.
- **The production stage commands** need a Data A run folder (`cfg/clean.json`, `pipeline_manifest.json`) and the
  pinned tokenizer. One real part has run with Team 1's run of record (below, "One real raw part end to end"); the
  production run's own run folder is TSAI's.
- **One part at a time**, plus one download ahead, in each worker. To go faster, run several workers on the same queue
  and store, each with its own `--worker-id`: the part claims (below) keep them from doing the same part.
- **S3 uploads of up to 5 GiB** (one PUT). A bigger output is refused with a clear error. A multipart upload's checksum
  is not the file's sha256, so it is not used.

## Download retries with HTTP Range resume (TSAI's condition 3 on #1297)

The largest raw file is 26.66 GB, so a download that fails must continue where it stopped.
- **Resume.** An http(s) file is fetched with `fetch_resumable(url, dest, expected_bytes)`. If `dest` already holds
  part of the file, the request is `Range: bytes=<size>-` and the answer is appended (206). If the server ignores
  Range (200), the file is written again from byte 0. A 206 whose `Content-Range` does not start at the asked byte, or
  a 416 for a partial file, restarts the file. A local path is copied as before.
- **Retries.** A network error (reset, timeout, `URLError`, a short body), a 5xx or a 429 is retried after a wait that
  doubles from 2 s up to 60 s, from the bytes already on disk. A 4xx other than 416 and 429 (a 404, for example) fails
  at once. `--download-attempts N` (default 8) counts only consecutive tries that added no bytes: a try that wrote
  bytes resets the count, so a big file over a poor link still finishes. A full disk or a permission error is not
  retried.
- **Restart of the process.** The part's `raw/` folder is kept when the part starts again (a file in it that is not one
  of the part's files is deleted), so after a SIGKILL during a
  download the next run continues from the bytes on disk. A raw file that is already complete with the right sha256 is
  not fetched again. After a resume, the bytes and sha256 are checked as before. If the check fails after a resumed
  download, the file is deleted and fetched once more from byte 0 before the error is raised, because a resumed file
  can join two versions of the file at the server.
- **Bound of the loop.** Each try ends with an error, a short body or success. A try that leaves more bytes on disk
  than the one before resets the count. When a server ignores Range, each try starts at byte 0, so the count resets only
  if a try gets further than the last: a file that always drops at the same place fails after `--download-attempts`
  tries, and one whose drop point moves later keeps going until it is whole.
- **One failed download does not fail the run.** A part whose download still fails is marked failed and the run goes on
  with the next parts. `--part-retries N` (default 2) puts a part whose download failed back, to be tried again after
  the other parts, up to N more times in the same run; then it counts as failed. A part whose stage or upload fails is
  counted failed at once and is not tried again in the run (a stage that fails will fail again). The counts are
  `done`, `failed` (after the last try), `skipped` (already done) and `claimed_elsewhere`.

## Part claiming (TSAI's condition 4 on #1297)

Two workers on the same queue and store do not process the same part, as long as each worker's claim stays live (the
TTL and heartbeat rules below). If a claim does lapse, the worker that lost it stops at its next renewal, so the part
is never finished twice, though the work done up to then is wasted.
- **Claim.** Before a part is downloaded, the worker puts `claims/<part>.json` with a conditional put that fails if
  the key exists (`If-None-Match: *` on S3; a hard link on a local store). A part with a done marker is skipped before
  any claim.
- **The claim object:** `{"part", "worker", "run" (a random id of the process), "at" (UTC), "expires" (epoch seconds),
  "status": "claimed" | "released"}`.
- **Taking over.** If the claim exists, it is taken only when its status is `released`, or `expires` has passed, or it
  is this worker's own id (a restarted worker). The takeover is a put that carries the claim's etag (`If-Match`), so
  when two workers try at once, only one wins. Taking over a claim of the worker's own id that has not expired is
  logged as a warning: it is a restart of this worker, or a second process with the same id. Otherwise the part is
  "claimed elsewhere": it is skipped in this pass, it is not counted as failed, nothing is written for it, and it is
  looked at again in the next pass (the done marker or the claim's expiry decides).
- **Renewal.** The claim is renewed (a put with its own etag and a new `expires`) after the download, when the loop
  picks the part up (a downloaded part can wait behind the one being processed), after the stages (just before the
  upload), and once more right before the done marker is written. A done marker must stay after the last renewal. If a
  renewal fails, another worker took the part because the claim had run out: this worker stops on that part, writes no
  done marker, deletes the part's local folder and logs it. (If the outputs were already uploaded, they stay in the
  store: they are the same bytes the other worker will write.) The upload also stops before each file if the claim is
  no longer held. A put that was refused or failed is not taken to mean "lost" at once: the put may have applied while
  its answer was lost. The claim is read, and if its worker, run and status are ours, the put is tried once more with the
  etag read. A claim with our worker id but another run is not ours. The etag of our own write is kept from the store's
  answer (S3's `ETag`, or the sha256 of the bytes on a local store), and the claim is read back only when the store
  gives none.
- **Heartbeat.** A background thread also renews every claim this worker holds, every ttl/4 seconds, with one lock per
  part (the same lock is taken when a part is forgotten) so its renewals and the loop's do not race. It stops when the
  run ends. A part that is done is no longer renewed. So the TTL does not have to cover the longest phase (the download of the 26.66 GB file): it has to cover a
  gap in the heartbeat, which is a store outage of up to about three quarters of the TTL. A process that hangs
  without exiting (a stage that never ends) keeps its claim; kill it. Stuck S3 calls are bounded: `S3Store` makes a
  separate client for the claim calls, with `connect_timeout` 5 s, `read_timeout` 15 s and 3 attempts in all (`max_attempts` 2 retries), so a stuck claim call ends within about a minute (an injected
  client is used for both), so one stuck claim call ends in seconds and does not stall the heartbeat.
- **End.** A part whose download fails for the last time, or whose stage or upload fails, has its claim released, so
  another worker can try it. A part that is done keeps its claim, and its done marker is what skips it.
- **Flags.** `--worker-id`, `--claim-ttl` (seconds, default 240, must be more than 0).
- **Worker ids.** Use one `--work` folder per worker. Without `--worker-id`, the id is a random id made once and kept
  in `<work>/.worker-id`, so a worker that is killed and restarted with the same command takes back its own claims at
  once. Two live workers must not share an id or a work folder. If a worker is replaced on another machine or folder
  (a preempted instance), give each slot a stable `--worker-id` in the launcher. Never bake a `--work` folder with its
  `.worker-id` into a machine or container image (every copy would share one id); otherwise pass `--worker-id` per slot; with a new id, the parts the dead
  worker held wait for its claims to expire, at most `--claim-ttl` seconds after its last heartbeat.
- **Idle shutdown with parts held by others.** When the run stops idle, it logs each part that is not done and is held
  by another worker, with the claim's expiry, and the summary line shows the count and the first expiry. These parts
  are `claimed_elsewhere`; so done + failed + skipped + claimed_elsewhere does not exceed the queue. A dead worker's
  parts are taken over only by a worker that is still running when the claim expires, so `--idle-shutdown` should be
  longer than `--claim-ttl`. That is needed, but it is not enough: if the last holder dies late in a survivor's idle
  window, the survivor stops with that part still held. The part is then listed in the summary ("claimed by another
  worker N", with the claim's expiry), and a worker must be run again. The command line prints a warning, not an error,
  when `--idle-shutdown` is not longer than `--claim-ttl` (the defaults, 300 s and 240 s, do not give the warning).
- **IAM permissions for the worker's role** on the bucket and prefix: `s3:PutObject` (conditional writes use it),
  `s3:GetObject`, and `s3:ListBucket`. Without `s3:ListBucket`, a read or HEAD of a missing key answers 403, not 404,
  and the worker cannot tell "no claim" from "no access". No keys go in the code or the arguments.
- **boto3.** The conditional writes need `IfMatch` and `IfNoneMatch` on `PutObject`: botocore >= 1.35.69. `S3Store`
  checks the client's model at start and stops with a clear error if they are missing.
- **Errors.** An error from the claim step itself (a 503 or a 403 on the claim put, for example) writes no state. The
  part is asked for again on the next pass; after 3 passes it counts as failed (`FAILED to claim <part>` is logged), so
  a run in which every claim fails exits with 1. A store without `get_json_etag`, `put_json_if_absent` and
  `replace_json_if` is refused at the start with a `TypeError`.
- `--dry-run` prints, for each part, the claim it would make: `claims/<part>.json` with `If-None-Match`.

## Store guard (T02 R9, TSAI's review of 4 Dec)

TSAI found two ways for data to reach the wrong place. Both are refused now, and tested in both directions.
- **A tsai-only source on a shared store.** `make-queue` tags every queue line with its worker class (`"worker":
  "shared"` or `"tsai-only"`), from the `worker` column of `source_list_v1.csv` (next to the file list, or
  `--sources`). A pack that is not in the source list, or a worker value that is neither, is refused. A
  `--sha256sums` queue needs `--worker-class` and holds only that class's shards (a shard's class is its pack's in the
  source list; the others are counted as left out), so sample-1pct is queued once per class. `--sha256sums` is refused
  (exit 2, `refused: …`) if the repository's `source_list_v1.csv` cannot be found, or if a shard's pack is not in it
  (the first such shard and its pack are named): such a shard is never given the requested class. A source list that
  has a pack twice with different `worker` values is refused too (the same worker twice is fine). `run` needs `--worker-class shared|tsai-only`
  and a store whose key prefix (after the bucket) contains exactly one of `/corpus/shared/` (shared) and
  `/corpus/private/` (tsai-only); an S3 prefix with an empty, `.` or `..` segment is refused, and a local folder is
  resolved first (symlinks, `..`). Before the store is opened, and before `--dry-run` prints anything, the run is
  refused (exit 2, `refused: …` on stderr) if the store is not the class's, if any queue line has another class or
  none (a queue made before R9), or if a line's pack is not in the repository's `source_list_v1.csv` or has another
  class there (a queue tag edited by hand, or made with another `--sources`; a part id that names no pack is refused
  too, Lab 6). A pack of `new_langs_v1.csv` (#1223) that is not in `source_list_v1.csv` is refused until it is added
  there with its `worker` (make-queue cannot tag it before that either). Part ids must be file names and appear once. The queue
  is checked again each time the loop reads it, so a line added later stops the run before that part is claimed; the
  claims the run holds then are released, and the run exits 2 without running `--on-idle`. TSAI's case: `make-queue
  --pack code-go` writes 24 parts with `worker class: tsai-only 24`, and `run --store s3://…/corpus/shared/
  --worker-class shared`, with or without `--dry-run`, is refused.
- **Raw bytes in the store.** The stages file has an `upload` list and a `skip` list of file-name patterns: a fixed
  name, or `*` and a fixed ending. A stages file without `upload` is refused, and so is a pattern that matches any
  name (`*`, `*.*`) or holds a space. Of the last stage's output, the files that match `upload` are uploaded (to
  `out/<part>/<relative path>`); the files that match only `skip` are left out (listed in the log and in the part's
  state, `left_out`); any other file, a symlink, or anything that is not a regular file fails the part before anything
  is uploaded, so a list that misses an output shows up at once instead of losing the file. Before anything is
  uploaded, every file to upload is checked against the sha256 of the part's downloaded files (from the queue, or, for
  a source that publishes none, such as HPLT, computed right after the download, before any stage runs): if one is
  the same, the part fails and nothing of it is uploaded.
  - Team 1 template: `upload` is what `run_shards.py` writes in streaming mode: the shard files (`*.bin`,
    `*.idx.npy`, `*.docs.parquet`), the JSON files (shard manifest, quality report, part manifest,
    `cleaning_pipeline.json`, `shards_summary.json`), and the MinHash signature files that R2's global dedup reads
    (`*.sig.npy`, `*.csig.npy`, `*.docs.npz`, `*.code.npy`, `*.wsh.npy`, `*.numd.npy`, `*.url.npy`, from `part_signature.py`).
    `skip` keeps `*.dump.md` on the worker. `run_shards.py` runs strict `verify_shards.py` before the worker uploads
    anything, with the dumps and cleaned input still on local disk. Keep the dumps until the verifier finishes.
    The worker leaves them out of the upload and deletes them with the part work folder after the uploaded files pass
    read-back checks. If a later check needs a dump, regenerate it from the shard. The production template already skips
    dumps. A test checks the lists against Team 1's streamed part of record (`jobs/2026-12-04-corpus-v1-stream-v13`).
  - sample-1pct rehearsal: the check stage copies the shard to its output, so only the check report is uploaded
    (`*.check.json`), and the copies are on `skip`.
  - TSAI's case, a stage that copies its input: with `*.bin, *.json` the raw `rawfile.txt` is on neither list (the
    part fails, nothing is uploaded); with `*.txt` it is on the list but has the download's sha256 (refused, nothing
    is uploaded).
- **The raw files of a part given up are deleted.** When a part counts as failed for good (a stage or upload error,
  the last download try, or the claim step failing 3 times), its raw files and stage outputs are deleted; its stage
  logs (`<NN>-<stage>.log`, which the error names) stay. While a failed download may still be retried in the run, its
  `raw/` is kept, so the retry resumes with a Range request. A part that has a done marker (from any worker) has its
  local folder deleted when the run comes to it.

What the guard does not do: it trusts the `worker` column of the repository's source list and the store prefix. `run`
still goes on, with a warning in the log (`--dry-run` without one), if `stream_v1.py` runs without the repository's
`supply/source_list_v1.csv` next to its folder (a worker that has only the script is allowed, and `make-queue` has
already refused to tag a shard from a missing list); then only the queue tag is checked. The pack check reads the part id, not the file URL, so a
hand-edited queue line with another source's URL under a shared part id is not caught. A refusal in the middle of a run
releases the claims, but leaves the raw files of an in-progress part in the work folder, to be resumed or removed by
the next run. The bucket's own access rules (who may write `/corpus/private/`) are on TSAI's side. A stage that changes
the raw bytes in any way (compresses, truncates or re-encodes them) is not caught by the sha256 check; the upload list
is what keeps such files out, so it should name only the stage's real output types.

## Pins and counts in the done marker (TSAI's condition 2 on #1297)

`done/<part>.json` holds, next to `part`, `outputs` and `at`:
- `pins`: `tokenizer_sha256` (the dictionary), `cleaning_pipeline_sha256`, `cleaner_sha256` and
  `cleaner_config_sha256` (the clean.py that ran and its config), `f2` (`run` or `not run by decision`) and
  `f2_set_sha256`, and `script_commit` (the commit of this repository's code);
- `counts`: `shards`, `docs`, `tokens`, `rows_raw` (rows into the cleaner) and `rows_clean` (rows out of it).

`done_record()` reads them from the manifests that Team 1's `run_shards.py` writes in streaming mode: the shard
manifests (`shard-v1`) and the part manifest (`part-provenance-v1`, with the clean job's summary and the F2 record).
Every pin must be in every manifest that has the field, well formed (64 hex), and the same everywhere. An empty F2 set
is accepted only when every part manifest says F2 was "not run by decision" (Team 1's no-F2 mode, #1392). It runs
right after the stages, before the upload: when a pin or count is missing, the part fails (`state/<part>.json` names
what is missing), nothing is uploaded, and no done marker is written. The done marker is still the last write, after
the last claim renewal (Sourav's note on #1330).

Pins by value (Lab 6, section 4: "A part whose manifest names a different pin is refused"): `pins_v1.json` holds the
full sha256 of cleaner 1.3 (`cleaner_sha256`, `5136c82d…`) and of the frozen p1536 tokenizer (`tokenizer_sha256`,
`e6b93a93…`), with where each value comes from in Team 1's files. `run` reads it at the start (exit 2 if a value is
not 64 hex, or if `cleaner_sha256` or `tokenizer_sha256` is not there: an empty or partial file cannot switch the check
off) and gives it to `done_record()`: a part that records another value, or no cleaner, fails as above, with
nothing uploaded and no done marker, and the run exits 1. The dictionary (`457fea39`) and the encoder v2 (`f88045b1`)
are not in the file: no part manifest records them yet. The file's `to_add` line says how to add them.
`done_record()` called without the expected pins (Team 1's store checks) checks only the format, as before.
A part that already has a done marker is skipped only when the marker records the same two pins. A marker with another
value, or none (a store of a rehearsal before Lab 6), stops the run with exit 2 before it claims anything: a store
holds one pinned configuration, so a run with cleaner v1.4 (#1450) needs a new store (Team 1 on #1502). `pins_v1.json` names the current cleaner in `cleaner_sha256` from the pin move on; the cleaner v1.3 values in the examples below are the corpus-v1 run of record.

The piece's sha256 of a `.txt` part (TSAI on #1511): Team 4's converter (`teams/04-ke2/txt_pieces/txt_to_part.py`) writes
`piece_sha256`, the sha256 of the byte-range piece's own bytes as downloaded, into its claim; `clean_job.py` keeps it in
the claim it records, Team 1's `shards/provenance.py` copies it into the part manifest's `clean.claim`; and
`done_record()` puts it in the done marker as
`piece_sha256`, so the hash can be checked after download. Every part manifest of the part must give the same 64 hex, or
the part fails like a bad pin. A part whose claim has none (a parquet Hub file) gets no such key.

`script_commit` is `git rev-parse HEAD` of the checkout that runs. The run is refused (exit 2) when a tracked file has
changes that are not committed, because the commit would not name the code that runs. `--script-commit <40 hex>` names
it where there is no `.git` (a copied folder on a worker); anything else is refused.

## One real raw part end to end (TSAI's condition 1 on #1297)

The part is `ind-sa-fw2`'s only file in `supply/source_list_v1_files.csv`: FineWeb-2 `data/san_Deva/train/000_00000.parquet`
at revision `af9c1333`, 88,005,869 bytes, sha256 `4faaa641…`. It ran through `stream_v1.py` with a `LocalStore`, from
the repository root, on a laptop CPU, with Team 1's code on main:

| Stage | Command (stages file) | What it uses |
|---|---|---|
| part | `hub_to_part_v1.py` | the Hub file to one part with the week-1 columns (`doc_id` = first 16 hex of the text's sha256, as in the week-1 packs; the text byte for byte) and its `part-claim-v1` |
| clean | `clean_job.py --claim` (#1385) | cleaner v1.3 (`5136c82d`) with the run of record's `cfg/clean.json` (corpus-v1-stream-v13, #1382; config sha256 `fe9534f1…`), MinHash on |
| f2 (second run only) | `f2_part.py` | G9's fingerprint set v3.2 (`6d579bdf…`) |
| shards | `run_shards.py` (`--no-f2` in the first run, #1392) | G3's frozen p1536 tokenizer (`teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93…`), the run of record's `pipeline_manifest.json` and pack table; it checks the shards it wrote (`verify_shards.py`, including the first and last document against the part) before it exits 0 |

`hub_to_part_v1.py` now reads the Hub file and writes the part in 10k-row batches (TSAI, 5 Dec, on Sourav's
measurement): its peak memory stays flat at 0.5 to 0.6 GB, where the whole-file read peaked at 2.6 to 10.3 GB on 0.1
to 0.5 GB synthetic files (`mem_check_hub_to_part.py`). The part has the same columns, rows and `doc_id` in the same
order, but more row groups, so a different sha256 from the run below, which used the whole-file read.

```bash
python3 -I teams/02-data-b/pipeline/stream_v1.py make-queue --source-list teams/02-data-b/supply/source_list_v1_files.csv \
    --pack ind-sa-fw2 --registry teams/02-data-b/registry/source_registry_v1.csv \
    --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv --pilot-ledger out/r1/pilot_ledger.json --out out/r1/queue.jsonl
# make-queue refuses a pack that is not admitted (V2-PK-005) and writes out/r1/queue.jsonl.admission.json; run checks its digest
python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue out/r1/queue.jsonl --worker-class shared \
    --stages teams/02-data-b/pipeline/stages_fw2_part_nof2.json --store out/r1/corpus/shared --work out/r1/work \
    --worker-id r1-w1 --claim-ttl 20 --idle-shutdown 21 --poll 5
```

The Python environment needs Team 1's `tree-sitter==0.26.0` and `tree-sitter-language-pack==1.22.1`
(`jobs/2026-11-19-first-training/requirements_pipeline.txt`); without them `clean_job.py` stops at its start (the first
try here did, and the part failed with nothing uploaded and no done marker).

| Step | No F2 (`stages_fw2_part_nof2.json`, commit `fd5c6d0e`) | With F2 (`stages_fw2_part_f2.json`, commit `c5e614c8`) |
|---|---|---|
| download | 88,005,869 bytes in 11 s; sha256 = the pin | the same, 4 s |
| part | 21,453 rows; part sha256 `f000e83f…`, 135,401,492 bytes | the same part, byte for byte |
| clean | 64.3 s: 21,453 rows in, 20,808 out (keep 11,007, fix 9,801, drop 645), 0 errors | the same: 64.7 s, the same counts |
| f2 | not run by decision | 58.0 s (set load 3.0 s): 20,808 rows, 0 dropped, 0 errors |
| shards | writer 29.9 s: 1 shard (`ind-sa-fw2-train-000000`), 20,808 docs, 54,819,834 tokens; `verified: true`, no problems; `decontam_set_sha256` `""` | writer 30.0 s: the same `.bin`, `.idx.npy` and `.docs.parquet`, byte for byte (`16572d37…`, `b1d07256…`, `acec9190…`); `verified: true`, no problems; `decontam_set_sha256` `6d579bdf…`; `cleaning_pipeline_sha256` `487789af…`, the same as Team 1's streamed part of record |
| upload | 16 files uploaded and read back (the shard, its manifest, `.docs.parquet`, quality report, `cleaning_pipeline.json`, `shards_summary.json`, the part manifest, 8 MinHash files); `.dump.md` left out (skip list) | 16 files, the same names; `.dump.md` left out |
| claim to done marker | 108 s | 160 s |

Checks on the uploaded files (no-F2 run):
- `check_shard_v1.py` on the uploaded shard: no problem (20,808 documents, 54,819,834 tokens, one EOS at the end of
  each).
- Every document of the shard, decoded with the p1536 tokenizer, against the raw Hub text with the same `doc_id`
  (the file downloaded again, sha256 checked): 11,007 decode to the raw text exactly (after the tokenizer's NFC), which
  is the cleaner's `keep` count; the other 9,801 differ, which is its `fix` count; no `doc_id` is missing.
- This file holds no ZWJ or ZWNJ (0 in 21,453 documents), so this part does not test joiners.
- The same command again: done 0, skipped 1; the store is unchanged.
- The same command with `stream_v1.md` edited and not committed: refused (exit 2), nothing read or written.

The done marker of the no-F2 run (`outputs`: the 16 files, each with key, bytes and sha256):

```json
{
 "part": "ind-sa-fw2--data__san_Deva__train__000_00000.parquet",
 "outputs": "[16 entries: key, bytes, sha256]",
 "at": "2026-12-04T15:42:24Z",
 "pins": {
  "cleaner_config_sha256": "fe9534f145f5ea4584459fa3dbfce8ec08c68dec2dae966666b4607a32d0b32d",
  "cleaner_sha256": "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a",
  "cleaning_pipeline_sha256": "f6648e9448fee6286a0402c11580d221eedb11e8e51b1d3c267d8718fe077388",
  "f2": "not run by decision",
  "f2_set_sha256": "",
  "script_commit": "fd5c6d0eef511adf0005a31d9dc910e82336a189",
  "tokenizer_sha256": "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
 },
 "counts": {
  "docs": 20808,
  "rows_clean": 20808,
  "rows_raw": 21453,
  "shards": 1,
  "tokens": 54819834
 }
}
```

## Tests

`cd teams/02-data-b/pipeline && python3 test_stream_v1.py`: 191 CPU tests on tiny shards in a temporary
folder (no network except a server on 127.0.0.1, no AWS). They cover:
- every part done, every upload verified, the raw files deleted;
- a second run redoes nothing;
- a run killed during a download resumes; a worker stopped after the claim, during the download, during each stage,
  during the upload (one object stored half-written) or between the delete of the raw files and the done marker, and
  run again with the same command, leaves the same output bytes and done markers as a run never stopped (only the done
  marker's `at`, its time, differs), on a local store and on the S3 stub;
- a wrong sha256 fails only its part;
- a failing stage writes no done marker, is not tried again and has its raw files and outputs deleted (its log
  stays);
- the next download starts before the current part is done;
- the idle shutdown runs `--on-idle`;
- parts added to the queue while idle are picked up;
- a stage command may hold braces;
- the dry run reads and writes nothing;
- the queue from R2's file list builds the Hub URL at the pin;
- the S3 store, end to end with a stub client that checks `ChecksumSHA256`;
- the shard check finds a missing EOS;
- downloads against a local http server with injected faults: a dropped connection and the resume with the right Range
  offsets (byte-identical file, no byte sent twice), a server that ignores Range, 503 and 429, a 404 that fails at once,
  the no-progress limit, progress resetting the count, a 416, a wrong `Content-Range`, a sha256 mismatch after a resume
  (one fetch from zero), a restart from a partial raw file, a complete raw file not fetched again;
- one failing download in a run: the other parts finish, `--part-retries` retries it after them, and it ends failed or done;
- claims on a local store and on the S3 stub client (which honours `If-None-Match` and `If-Match` with ETags): create
  twice, a stale etag, racing writers (one wins), a live, expired, released and own claim, renewal, a lost claim stops
  the part without a done marker, release on the last failure;
- two workers in two threads on one queue and one store (local, and the S3 stub): every part is processed once and has
  a done marker;
- the worker id kept in the work folder: a killed worker restarted with the same command (no `--worker-id`) takes back
  its claim and finishes every part; the heartbeat keeps a claim live through a stage longer than the TTL, and does not
  race the loop's renewals; a claim lost during the download, the stages or after the upload removes the local files;
  the idle exit lists the parts held by others; the counts never exceed the queue; an error in the claim step writes no
  state and counts as failed after 3 passes; a stale file in `raw/` is not uploaded; `forget()` waits for a renewal in
  progress; a renewal whose answer was lost, and one whose read-back failed, is not reported as lost, while a claim of
  another run with the same worker id is; the upload stops when the claim is lost; the S3 stub's 409 retry, a replace of
  a missing key, the botocore check and the separate claims client; a network read error of any kind (SSL, `ENETRESET`)
  is retried with the right Range;
- T02 R9: make-queue tags each part with its pack's worker class and refuses an unknown pack or class; a tsai-only
  queue is refused on a shared store and a shared queue on a private one (run, dry run, the command line), and so is a
  mixed queue, a queue line without a class, a store with neither or both class folders, and a worker class that is not
  the store's; each class runs on its own store; a tsai-only line added while the run goes on stops it before that part
  is claimed, and the claims held then are released; a queue tag that disagrees with the repository's source list is
  refused (both id forms), and so is a pack that is not in it, tagged shared or tsai-only (both id forms, and an id of
  neither form), while without the list only the tag is checked; part ids must be file names and unique; S3 prefixes are read after the bucket, with no
  empty, `.` or `..` segment, and local ones resolved (symlink, `..`, relative); on the real file lists, every pack
  has a class and `--pack code-go` gives 24 tsai-only parts, refused on a shared store; only the outputs on the
  upload list are uploaded, those on the skip list are recorded in `left_out`, and an output on neither list, or a
  symlink, fails the part with nothing uploaded; a copy of the input is refused by its sha256 even under an allowed
  name; a file with no published sha256 is hashed before the stages run; bad lists are refused; the two stages files
  have valid lists; a `--sha256sums` queue holds only its class's shards (real pack ids) and each class runs on its
  own store, and is refused without the source list or for a shard whose pack is not in it; a source list with a pack
  twice and two workers is refused; the Team 1 template uploads every file of Team 1's streamed part of record and the MinHash
  files; a failed download's raw file is kept for its retries and deleted when the part is given up, also after
  failed claims; a part done elsewhere loses its leftover raw files.
- T02 R1 condition 2 (`DoneRecord`, 7 tests): a `.txt` piece's `piece_sha256` from the recorded claim goes into the done
  marker, a malformed one fails the part, and a parquet part gets none (#1511); the done marker holds the pins and counts read from the manifests of the
  last stage; a part whose part manifest lacks the tokenizer pin fails with nothing uploaded and no done marker; an F2
  set that is missing in one shard, an empty set without "not run by decision", a part manifest without its cleaner
  record, a shard without a token count, two different tokenizers, a commit that is not 40 hex, and an output with no
  manifest are each refused; a cleaner or tokenizer other than `pins_v1.json`'s, or no cleaner, is refused by value
  (the run exits 1, nothing uploaded, no done marker), and a pins file with a value that is not 64 hex stops the run
  at the start; `main()` refuses `--script-commit abc123` before the store is opened and pins a good one;
  `script_commit_of()` gives HEAD of a clean checkout (an untracked file is allowed) and refuses a changed tracked file
  and a folder that is not a checkout.
- #1502 follow-up (`PinsFollowUp`, 3 tests): a pins file with no pins, one pin, an empty value or no `pins` object is
  refused (exit 2, before the store is opened); done markers with another cleaner, or with no pins, stop the run
  (exit 2) with no claim, state or upload; done markers with the run's pins are skipped as before.

- Lanes (`Lanes`, 5 tests): `make-queue --lanes` gives every entry its pack's `lane` and the lane's `lane_cap_b`
  (none without the flag); a pack with no lane, two caps for one lane, a negative or `nan` cap, a lane with a `/`,
  and a pack in two lanes are refused, with no queue written; the queue passes the sharded global dedup's own
  `read_lanes` (#1456), which refuses a queue made without `--lanes`.

`python3 test_hub_to_part_v1.py`: 3 tests of the first stage of a real part: the week-1 columns, the text byte for
byte (with a ZWJ and a ZWNJ), the claim's sha256, bytes and rows; a Hub `test` folder becomes `heldout`; a bad part id
and a row without text stop the stage and leave no part file; read in batches, with row groups larger and smaller than
a batch, the part has the columns, rows and `doc_id` of a whole-file read.

## Files

| File | What |
|---|---|
| `stream_v1.py` | the orchestrator (standard library; boto3 only for an `s3://` store) |
| `pins_v1.json` | the full sha256 of the run's cleaner and tokenizer, which every part must record (Lab 6), and their sources |
| `check_shard_v1.py` | the rehearsal stage (numpy) |
| `stages_sample1pct.json` | the rehearsal's stage list and upload list |
| `stages_team1_template.json` | Team 1's per-part stages and upload list, to fill in and run on TSAI's side |
| `stages_fw2_part_nof2.json` | the stages of the real `ind-sa-fw2` part run (T02 R1 condition 1): part, clean, shards with `--no-f2` |
| `stages_fw2_part_f2.json` | the same with Team 1's per-part F2 (set v3.2) between clean and shards |
| `hub_to_part_v1.py` | the first of those stages: a raw Hub file to one week-1-schema part and its part claim |
| `test_stream_v1.py` | 198 tests |
| `test_hub_to_part_v1.py` | 3 tests |
| `mem_check_hub_to_part.py` | the peak memory of `hub_to_part_v1.py` before and after the batches, on synthetic files |


## Shard numbers (TSAI decision, 4 Dec; revised 5 Dec after Team 2 and Team 6 review)

Streamed parts of one pack must not number their shards from 000000 (two parts would write the same shard id, and the global drop list and the loader refuse that). Every queue part gets `first_shard` and `max_shards`. The stage command takes them as `{first_shard}` and `{max_shards}`: `run_shards.py ... --first-shard {first_shard} --max-shards {max_shards}`. The writer refuses a part that needs more than `max_shards` shards.

- The block is 64 shard numbers per part. The loader reads `<pack>-<split>-<6 digits>.json`, so a pack of up to 15,625 parts gets 64. A bigger pack gets the largest power of two that fits (27,938 files: 32; 1,000,000 files: 1). A pack of more than 1,000,000 parts is refused when the queue is made.
- `first_shard` is the part's position in its WHOLE pack times the block. `make-queue --source-list` reads the canonical catalog (the committed `teams/02-data-b/supply/source_list_v1_files*.csv`, or `--allocation-catalog`) to find that position, so a pack that spans several lists (en-dclm over five) is numbered once, and the number does not depend on `--pack`, on the order of the queue, on the queue's folder or file name, or on a registry cut (V3-PK-003). A part that the catalog does not number is refused. The admission manifest records the allocation identity (splitter policy and a hash of the canonical numbering), so a changed policy gives a new identity before anything is encoded.
- A queue made with `--sha256sums` numbers a pack in the order of that one queue. A pack's parts must come from one `make-queue` run.
- `--max-shards` is checked for each part file. One queue part is one Hub file, so this is exact for streaming.
- A stage that uses `{first_shard}` refuses a queue entry that has none (a queue made before the blocks). Make the queue again.

## Lanes in the queue (TSAI's follow-up on #1456, 5 Dec)

The sharded global dedup (#1456) removes near duplicates within each lane, and reads each part's lane, and the lane's cap, from the queue. It refuses a queue entry without a lane. `make-queue --lanes <caps file>` copies them in:

- `--lanes` takes a source list with the columns `pack_id`, `lane` and `lane_cap_b`: the first-1T caps file of #1406 (`../supply/source_list_v1_caps_1t.csv`). Every queue entry gets its pack's `"lane"`, and `"lane_cap_b"` (billions of tokens, a number) when the lane has a cap.
- The lanes come only from the file given with `--lanes`. `source_list_v1.csv` also has a `lane` column, but it holds one `indic` lane for all languages, and the dedup works per Indic language (`indic-hi`, `indic-pa`, ...). So nothing is copied from it by default.
- Refused, with no queue written: a queued pack with no lane in the file; one lane with two caps (a blank cap and a number count as two); a cap that is not a number >= 0; a lane name with `/` or `\`; a pack in two lanes. So a queue made with `--lanes` has a lane on every entry, as the dedup needs.
- Without `--lanes` the entries have no lane, as before. The dedup refuses such a queue, so a missing flag stops at the dedup's first check, not later.

```
python3 -I stream_v1.py make-queue --source-list ../supply/source_list_v1_files.csv \
    --lanes ../supply/source_list_v1_caps_1t.csv --out queue.jsonl
```

## Publication and restart (LD-001, LD-002; audit of 7 Dec)

- **Attempt keys.** A part's outputs go to `out/<part>/<attempt>/<relative path>`, where `<attempt>` is the process's run id (12 hex) and the part's attempt number. No attempt writes a key that another attempt's completion refers to, so a worker that was paused past its claim's expiry and then resumes cannot change the bytes of a committed completion. Its objects stay in the store under its own attempt prefix, unreferenced (orphans; delete `out/<part>/<attempt>/` of any attempt that is not named in `done/<part>.json`). **Readers must take the object keys from the done marker's `outputs` (`key`, `bytes`, `sha256`), not assume `out/<part>/<name>`.**
- **One conditional completion.** `done/<part>.json` is created with put-if-absent. The attempt that creates it wins; a stale attempt gets `PartCommitted` (logged, no marker, counted as left to another worker).
- **Fingerprint.** The done marker holds `fingerprint` (sha256 of the canonical identity), `identity` (the digest of each component: `part` = the queue entry with the source URL/revision, file sha256 and bytes, row groups or byte piece, pack, split, claim file and shard block; `stages` = the commands, with every argument that names a script, config or dictionary folder replaced by that file's content hash (a folder: its `MANIFEST.json`), and the value of `--threads`/`--workers`/`--jobs` blanked; `upload`, `skip`; `pins`), plus `attempt` and `worker`. Source revision, text column, filter, cleaner config, dictionary, encoder pin, shard allocation and stage code are therefore all in it.
- **Limit and code binding (V2-LD-001).** Only the files **named on a stage's command line** are hashed individually (scripts, configs, a dictionary's `MANIFEST.json`). A module a script imports is not, so the identity also holds a `code` component: the verified script commit (a clean git checkout, or `--script-commit`) and `code_bundle_digest()`, the hash of every `.py`, `.sh` and `.json` file of this folder (tests and `stages_*.json` left out; relative paths, so the same code at another path is the same digest). `main()` computes it once at start, not per part. A change in an imported helper therefore refuses reuse (`code changed`). Code outside this folder is covered by the commit only: with `--script-commit` on a tree that is not a git checkout, the caller vouches for it. An argument that ends in `.py`, `.json` or `.sh` must name an existing file, read from the folder the run started in (start from the repository root, or use an absolute path): otherwise the run stops with `StageFileMissing` (exit 2), because a script change would go unseen. **Outputs are told apart by position:** the value of a flag named `--out`, `--output`, `--report`, `--log`, `--summary`, `--result(s)`, `--save*`, `--write*`, `--dest*`, `--output-*` or `--*-out`/`--*-output` (as `--flag value` or `--flag=value`) is an output, neither hashed nor checked, so a file the stage creates cannot stop a run; every other such argument is an input (`stream_v1.is_output_arg`; a test checks every shipped `stages_*.json`).
- **Loader (V2-LD-004).** The training loader (`06-performance/dataio/mixture/shards.py`) now takes a synced store root (a folder with `done/`) and reads only each done part's committed prefix, through `01-data-a/pipeline/store_layout.py` (the module behind `store_roots`). The token ledger (`02-data-b/registry/token_ledger.py`) already counts only objects listed by done receipts. A raw `out/` tree that holds attempt folders and has no `done/` is refused with instructions, because it cannot be told which attempt won. The loader (`shards.catalog_of_roots`) and the ledger (`catalog_sha256` in its JSON) give the same `catalog_sha256` (sha256 of every done marker's output keys, bytes and sha256) for the same store. Give `reconcile_drop_list.py` the store with `--store` (`--parts` refuses a folder that has `done/`).
- **Strict store reading (V3-LD-002).** A done marker that cannot be read, lists no outputs or lists an output without key, bytes and sha256 is refused by the loader, the ledger and `store_layout.upload_dir_strict`; there is no fallback to `out/<part>/`. The loader takes its shard manifests from the keys the marker lists (each object must exist with the listed size, each manifest must have the listed sha256, and its payload sha256 must be the one the marker lists for the `.bin`). A file in a committed folder that no marker lists is not read.
- **Worker loss (V3-LD-003).** Each stage has a guardian process in its own session. The worker holds a pipe to it. When the worker ends by any means (SIGKILL, OOM kill), the guardian ends the stage's process group and every process of its session (SIGTERM, then SIGKILL), the encoder child included. On a normal end the worker tells the guardian to leave. Residual: a descendant that starts its own session and its own process group is outside this net; a cgroup on the host would close that, and none is set up.
- **Restart verification (V2-LD-010).** Workers on a node share receipts under `<work parent>/.verified/` (`VerifiedReceipts`). The first worker that verifies a completed part reads its objects back (`store.stat`) under a per-part `flock` and writes a receipt; the others wait and reuse it, so W workers and N objects cost N checks, not W*N. A receipt is used only with the same fingerprint and outputs, younger than `--verify-ttl` (default 3600 s), and, for a local store, an unchanged file identity (size, mtime, ctime, inode). S3 has no free identity: its objects are written once under their own attempt prefix, and only the ttl bounds trust there. A changed or missing object, an expired receipt or `--reverify` gives the full read-back, as before.
- **Reuse.** At the start of every pass, once per part and run, a done marker is reused only if its fingerprint equals this run's and every object it lists is in the store with the listed size and sha256 (S3: the object's own checksum). Otherwise the run stops with `StoreIdentityRefused` (exit 2) naming what changed: use a new store, or restore the inputs. Markers written before this change have no fingerprint: they are refused unless `--accept-unfingerprinted-done` is given (then reused unverified, their objects still read back).
- **Live-process guard.** One live process per `--work` folder (`<work>/.worker.lock`; `WorkerBusy`, exit 2); a claim whose worker id belongs to a live process on this host is not taken over before it expires; `start_workers.sh` refuses to start an id whose pid file names a live process. A different host reusing a worker id cannot be seen: give hosts distinct `PREFIX`es.

## One launch makes queue, admission and sample (AUDIT-V3 PK-001, PK-002)

`second_pack_queue.sh` (run from the repository root) is the one supported way to make a run's queue: `make-queue` (registry, caps file, pilot ledger) writes `queue.jsonl.all` and its sealed sidecar, `select-queue` cuts the bounded final queue (`--free-kb`, `--max-parts`, `--min-bytes`, `--pick-smallest`) with its own sealed sidecar that names the parent digest, and `verify_sample.py plan` writes the sample from the FINAL queue. The three files move into place together. A re-run with the same paths reuses them.

The sidecar `<queue>.admission.json` is sealed over the compiled queue: it holds, per part, the sha256 of the part's whole record (url, size, sha256, split, worker class, row groups or piece, claim file, `first_shard`, `max_shards`, lane). A worker (`run`, `check-queue`) refuses a part that is not in the sidecar or whose record differs in any byte, before the store is opened. `ALLOW_UNADMITTED` in `start_workers.sh` is a boolean (`0` is off); it is refused with `RELEASE_PROFILE=1`, and `run`/`make-queue` refuse `--allow-unadmitted --release-profile`. `upload/run_second_pack.sh` is the wrapper: it calls the script above, runs with the release profile, and records `failed` and releases its lease on any early exit.
A manifest with a PILOT pack also carries `pilot_ledger_id`; `run` calls `pilot_ledger.bind` before any download (V3-PK-004).
