"""Write one shard in the v1 format (shard_format_v1.md) from one cleaned pack part, check it, and describe it.

  python teams/01-data-a/shards/shard_writer.py --input <run>/final/train/code-go/part-00000.parquet \
      --manifest <run>/pipeline_manifest.json --tokenizer <tokenizer.json> \
      --vocab-size N --eos-id ID --tokenizer-sha256 SHA [--special-start ID] \
      --language go --script Latn --lane code --out <dir>

Streaming (R7): an --input that is not under <run>/final (a streaming worker's F2 output) is a streamed part, with the same
--manifest. provenance.load then checks its F2 report, the pinned F2 set, the clean job and <run>/cfg/clean.json, and needs
no overlap, dedup or apply record; dedup is deferred to the global drop list. cleaning_pipeline.json is provenance.streaming_record(), the same for every part of one config, and the
writer also writes the part manifest <out>/parts/<split>/<pack>/<part>.json (provenance.part_manifest): the raw part's sha256,
the clean and F2 records, the tokenizer's sha256 and the empty drop-list slot. It is written for every part that passes
provenance, with or without a shard, so the part can be traced to its raw file after that file is deleted.

Input: one part of the pipeline's final folder (run_pipeline.py: clean, dedup, then F2), and the run's pipeline_manifest.json.
provenance.py checks the part's chain back to the raw sample part (F2 report, apply, remove list, clean job) and stops
when a link breaks; what it returns checks cleaning_pipeline.json and goes into the quality report. The split comes from the
part's folder (SHARD_SPLIT): a train part gives train shards, a heldout part gives validation shards (<pack>-validation-<n>;
the format has train and validation only). Which parts are sharded is run_shards.py's --split. --domain defaults to
clean.py's family of the pack.

Validation slice (B4, a fixed-seed slice per pack): with --validation-fraction F below 1, a heldout part's doc goes into its
validation shard only when it is in the slice (in_slice, SLICE_RULE): the first 8 bytes of sha256("<seed>:<pack_id>:<doc_id>")
as a fraction of 2^64 are below F, with --validation-seed (default VALIDATION_SEED; validation_slice.py). Each doc is decided
alone, so the slice does not depend on row order, parts or workers, and a larger F keeps every doc of a smaller one. The other
docs are left out as not_in_slice: counted in the quality report (which also records the fraction, seed and rule), never
listed, since at scale that would be most of every held-out part; reconcile_shards.py recomputes which they are.
F = 1 (the default) keeps every doc. A train part is never sliced.

Rollover: docs are taken in order into shard <pack>-<split>-<--index>; when the next doc would pass --tokens, that shard is
written and the doc opens the next one (--index + 1, ...), until every row of the part is read. A doc is never split, so
none is lost, repeated or cut. Shard k holds rows first_row..rows_read-1 of the part (its quality report gives both).
main() returns the manifests in shard order; run_shards.py numbers the shards of a pack across its parts.

Tokenizer: nothing about it is wired into the code. --vocab-size, --eos-id and --tokenizer-sha256 are required (verify_shards.py's
ShardSpec; the production values are G3's frozen tokenizer, train/p1536_s0_manifest.json), and --special-start is optional: the
first id of a block of reserved ids, up to the end of the vocabulary, that may not occur inside a doc (without it, only the tokens
the tokenizer marks special, and the EOS). The tokenizer.json given must have that sha256 and that vocabulary size, or it is
refused, and so is one whose token at the EOS id is not named <|endoftext|> (verify_shards.EOS_NAME); only --any-tokenizer (tests
only) accepts another sha256 or another EOS name: the shard is marked dataset_version "test".
--dataset-version (the corpus release in the manifest, e.g. sample or corpus-v1) is required otherwise: it is never guessed.
Docs are encoded with encode_batch(add_special_tokens=False); each doc ends with one EOS, the id --eos-id (G3, G10).
No BOS and no language tag. The normalizer is inside tokenizer.json, so no normalizer is applied here.

A doc is left out, counted, and listed by doc_id in the quality report when:
  - secret:     a credential pattern matches its text: AWS, PEM private key header, GitHub (also fine-grained), Google AIza, sk- and Stripe
                live keys, Slack tokens and webhook URLs, JWTs. This backstop covers keys only; email policy is separate.
  - empty:      it encodes to no tokens (a doc of its EOS alone would add nothing to training);
  - special:    a special id appears inside it (tokenizers turns a literal "<|im_start|>" in the text into a special id; the
                cleaner should have removed the string, so this is the backstop: the id cannot go into a shard);
  - roundtrip:  decode(ids) is not the tokenizer-normalized text;
  - oversize:   it alone (with its EOS) is more than --tokens, so it fits in no shard (listed with its n_tokens);
  - not_in_slice: a heldout doc outside the validation slice (only with --validation-fraction below 1; checked first;
                counted, not listed).
A left-out doc is in the report of the shard whose rows it is in. A part with no doc to write (empty, or every row
left out) gets no shard: main() raises NoShard with its row count and left-out doc_ids.
Header: write_payload() writes the .bin byte for byte as G6's write_shard() does (magic, version 2, token count, then
zeros, then the ids as little-endian uint32), but bounded by --vocab-size, not by G6's 131,072 (a top-1M dictionary has ids
above it; Capstone 6); the writer then puts the tokenizer file's sha256 (the manifest's tokenizer_sha256) into header slots 3-10 (R5, verify_shards.SHA_SLOTS), before the payload's
sha256 is taken. The version stays 2: G6's loader reads slots 0-2 and the size only.
Checks after writing: G6's open_shard reads the .bin, sizes and index match the manifest, the header holds the tokenizer's sha256,
every id < --vocab-size, and the only special ids in the shard are the EOS at the end of each doc.
Writes, for each shard, <dir>/<shard_id>.{bin,idx.npy,docs.parquet,json}, cleaning_pipeline.json, <shard_id>.quality_report.json and <shard_id>.dump.md
(IDs and counts only, never text). docs.parquet has per doc n_tokens (EOS included), n_chars (characters of the stored
text), n_bytes (UTF-8 bytes of the tokenizer-normalized text: the bytes its tokens decode to) and n_raw_bytes (UTF-8
bytes of the stored, cleaned text before the normalizer: G9's bits-per-byte denominator). cleaning_pipeline.json describes the processing (clean.py, F2 set, remove list): run_pipeline.py's shard stage writes it
next to the manifest, and the writer checks it against what provenance.py derives and copies it, so every shard of one
run gets the same file; a --out that already holds one from other processing is refused. The quality report's
"upstream" block lists the doc_ids this part lost to dedup (with group and rule) and to F2 (with benchmark item IDs and
offsets). Needs numpy, pyarrow, tokenizers and torch (G6's dataio imports torch).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "teams" / "06-performance"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402
from validation_slice import SLICE_RULE, VALIDATION_SEED, in_slice, slice_problem  # noqa: E402,F401  (run_shards.py uses them from here)
from verify_shards import EOS_NAME, SHA_SLOTS, add_spec_arguments, forced_row_problems, header_sha, spec_from_args, special_ids  # noqa: E402  (the ShardSpec lives there, with the checks of a finished shard)
from dataio.loader import HEADER_BYTES, MAGIC, VERSION, open_shard  # noqa: E402

BATCH = 256
LEFT_OUT = ("secret", "empty", "special", "roundtrip", "oversize")
SHARD_SPLIT = {"train": "train", "heldout": "validation"}  # the pipeline's split folder -> the manifest's split


# The credential formats of the backstop after cleaning. The first five are the old check's and are matched without regard to case, as before.
# The others are formats that cleaner v1.3 masks and the first five do not name (Google, GitHub fine-grained, Stripe live keys, JWTs) and Slack
# webhook URLs; they are matched exactly, like the cleaner's own patterns.
KEY_FORMS = (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"gh[pousr]_[A-Za-z0-9]{30,}", r"\bsk-[A-Za-z0-9_-]{20,}",
    r"xox[baprs]-[A-Za-z0-9-]{10,}",
    r"(?-i:\bAIza[0-9A-Za-z_-]{35})",
    r"(?-i:\bgithub_pat_[A-Za-z0-9_]{40,})",
    r"(?-i:\b[rs]k_live_[0-9A-Za-z]{16,})",
    r"(?-i:https://hooks\.slack\.com/services/T[A-Z0-9]{6,}/B[A-Z0-9]{6,}/[A-Za-z0-9]{16,})",
    r"(?-i:\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})",
)
KEY_PATTERN = re.compile("|".join(KEY_FORMS), re.IGNORECASE)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_version_problem(version, any_tokenizer):
    """Why this --dataset-version cannot go into a manifest, or None. --any-tokenizer shards are always "test"; any other
    run must name its corpus release (e.g. sample, corpus-v1), and never "test"."""
    if any_tokenizer:
        return None if version in (None, "test") else '--any-tokenizer shards are dataset_version "test"; leave out --dataset-version'
    if not version or version == "test":
        return '--dataset-version is required (e.g. sample, corpus-v1); "test" is only for --any-tokenizer'
    return None


def load_tokenizer(path, spec, any_tokenizer):
    """(tokenizer, sha256, special ids). Refuses a file whose sha256 is not spec.tokenizer_sha256 (unless any_tokenizer), one whose
    token at spec.eos_id is not named EOS_NAME (unless any_tokenizer), and one whose vocabulary is not spec.vocab_size."""
    got = sha(path)
    tok = Tokenizer.from_file(str(path))
    if not any_tokenizer:
        if got != spec.tokenizer_sha256:
            sys.exit(f"{path}: sha256 {got}, not the {spec.tokenizer_sha256} given with --tokenizer-sha256. --any-tokenizer is for tests only.")
        if tok.id_to_token(spec.eos_id) != EOS_NAME:
            sys.exit(f"{path}: the token at the EOS id {spec.eos_id} is {tok.id_to_token(spec.eos_id)!r}, not {EOS_NAME!r}. --any-tokenizer is for tests only.")
    if tok.get_vocab_size(with_added_tokens=True) != spec.vocab_size:
        sys.exit(f"{path}: vocab {tok.get_vocab_size(with_added_tokens=True)}, not the {spec.vocab_size} given with --vocab-size")
    problems = forced_row_problems(tok, spec)
    if problems:
        sys.exit(f"{path}: " + "; ".join(problems))
    return tok, got, special_ids(tok, spec)


def pack_family(pack_id):
    """clean.py's family of the pack (code, english, math, sci, indic), the shard's domain unless --domain says otherwise."""
    sys.path.insert(0, str(REPO / "teams" / "01-data-a" / "spec_v1"))
    try:
        import clean
    finally:
        sys.path.remove(str(REPO / "teams" / "01-data-a" / "spec_v1"))
    if pack_id not in clean._FAMILY:
        sys.exit(f"shard_writer: clean.py has no family for pack {pack_id!r}; give --domain")
    return clean._FAMILY[pack_id]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="a part of the pipeline's final folder: <run>/final/<split>/<pack>/<part>.parquet")
    ap.add_argument("--manifest", type=Path, required=True, help="the run's pipeline_manifest.json")
    ap.add_argument("--no-f2", action="store_true",
                    help="streaming only: --input is the clean job's output; F2 not run by decision, empty decontam set")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the tokenizer.json (production: G3's frozen p1536)")
    add_spec_arguments(ap)
    ap.add_argument("--language", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--lane", required=True, help="capability_lane")
    ap.add_argument("--domain", help="default: the pack's family in clean.py")
    ap.add_argument("--license", help="the pack's licence, written into the manifest (with --license-source)")
    ap.add_argument("--license-source", help="where that licence is recorded (with --license)")
    ap.add_argument("--index", type=int, default=0, help="number of the part's first shard within the pack and split")
    ap.add_argument("--max-shards", type=int, default=0,
                    help="refuse a part that needs more than this many shards (0: no limit). Streaming runs give each queue part a block of 64 shard numbers (TSAI, 4 Dec): --index first_shard, --max-shards the block")
    ap.add_argument("--tokens", type=int, default=2 ** 26, help="fill each shard up to this many tokens, then roll over")
    ap.add_argument("--any-tokenizer", action="store_true", help="tests only: accept a tokenizer whose sha256 is not --tokenizer-sha256")
    ap.add_argument("--dataset-version", help="the manifest's dataset_version (e.g. sample, corpus-v1); required unless --any-tokenizer")
    ap.add_argument("--validation-fraction", type=float, default=1.0,
                    help="heldout parts only: the share of docs in the validation slice (default 1: every doc)")
    ap.add_argument("--validation-seed", type=int, default=VALIDATION_SEED, help=f"the slice's seed (default {VALIDATION_SEED})")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.index < 0 or a.max_shards < 0 or a.index + (a.max_shards or 1) > 10 ** 6:
        sys.exit("shard_writer: --index and --max-shards must not be negative, and the shard numbers must stay below 1000000 (six digits)")
    problem = tokenizer_file_problem(a.tokenizer, None, True)
    if problem:
        sys.exit(f"shard_writer: {problem}")
    problem = slice_problem(a.validation_fraction)
    if problem:
        sys.exit(f"shard_writer: {problem}")
    if bool(a.license) != bool(a.license_source):
        sys.exit("shard_writer: --license and --license-source go together: a manifest names a licence with where it is recorded")
    problem = dataset_version_problem(a.dataset_version, a.any_tokenizer)
    if problem:
        sys.exit(f"shard_writer: {problem}")
    a.dataset_version = a.dataset_version or "test"

    try:
        info = provenance.load(a.input, a.manifest, no_f2=a.no_f2)
    except provenance.Stop as e:
        sys.exit(f"shard_writer: {e}")
    streaming = info["pipeline"].get("mode") == "streaming"
    pack_id, part_path = info["part"]["pack_id"], f"{info['part']['split']}/{info['part']['part']}"
    split = SHARD_SPLIT[info["part"]["split"]]  # provenance.load accepts only the pipeline's two split folders
    if split == "train" and a.validation_fraction < 1:
        sys.exit(f"shard_writer: {part_path} is a train part; --validation-fraction slices heldout parts only")
    sliced = {"fraction": a.validation_fraction, "seed": a.validation_seed, "rule": SLICE_RULE} \
        if split == "validation" and a.validation_fraction < 1 else None
    domain = a.domain or pack_family(pack_id)
    spec = spec_from_args(a)
    tok, tok_sha, specials = load_tokenizer(a.tokenizer, spec, a.any_tokenizer)
    norm = tok.normalizer.normalize_str if tok.normalizer is not None else (lambda t: t)  # a Sequence normalizer has len 0, so it is falsy
    pipeline = a.out / "cleaning_pipeline.json"
    if streaming:  # no run folder: the record is the same bytes for every part of one cleaner config and F2 set
        run_file = (json.dumps(info["record"], indent=2) + "\n").encode("utf-8")
        if pipeline.is_file() and pipeline.read_bytes() != run_file:
            sys.exit(f"shard_writer: {pipeline} describes other processing than this part (another clean.py, config or F2 set, "
                     "or a full-chain run); use a new --out")
    else:
        run_file = a.manifest.resolve().parent / "cleaning_pipeline.json"  # written by run_pipeline.py's shard stage
    if not streaming and not run_file.is_file():
        sys.exit(f"shard_writer: {run_file} not found: run_pipeline.py's shard stage writes it "
                 f"(or: python teams/01-data-a/shards/provenance.py --manifest {a.manifest} --write-record)")
    if not streaming and json.loads(run_file.read_text(encoding="utf-8")) != info["record"]:
        sys.exit(f"shard_writer: {run_file} is not what {a.manifest} and its stage outputs give now; write it again "
                 "(provenance.py --write-record)")
    if not streaming and pipeline.is_file() and pipeline.read_bytes() != run_file.read_bytes():
        sys.exit(f"shard_writer: {pipeline} describes other processing than {run_file} (another clean.py, F2 set or remove list); use a new --out")
    a.out.mkdir(parents=True, exist_ok=True)
    if streaming:  # the record and the part manifest exist for every part, with or without a shard
        publish_pipeline_record(run_file, pipeline)
        minhash = keep_signatures(info, a.out)
        write_json_atomic(provenance.part_manifest_path(a.out, info["part"]["split"], info["part"]["part"]),
                          provenance.part_manifest(info, tok_sha, sha(pipeline), minhash))
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ctx = {"info": info, "tok_sha": tok_sha, "spec": spec, "eos": tok.id_to_token(spec.eos_id), "specials": specials, "run_file": run_file, "pipeline": pipeline,
           "part_path": part_path, "pack_id": pack_id, "split": split, "domain": domain, "commit": commit, "slice": sliced}

    # The part is read BATCH rows at a time, and a doc's token ids are kept as a uint32 array (4 bytes a token, with the EOS
    # at its end), not a Python list of ints (about 36 bytes a token): a full shard held 2.4 GB of ints, plus the part's text.
    pf = pq.ParquetFile(a.input)
    n_rows = pf.metadata.num_rows
    special_ids_sorted = np.array(sorted(specials), dtype=np.uint32)
    manifests, index = [], a.index
    cur = new_shard(0)
    first_of_batch = 0
    for batch in pf.iter_batches(batch_size=BATCH, columns=["doc_id", "text", "lang_label"]):
        ids_col, texts, lang_col = (batch.column(i).to_pylist() for i in range(3))
        del batch
        chosen = [k for k in range(len(texts)) if not sliced or in_slice(a.validation_seed, pack_id, ids_col[k], a.validation_fraction)]
        encoded = dict(zip(chosen, tok.encode_batch_fast([texts[k] for k in chosen], add_special_tokens=False)))  # the slice only
        for k in range(len(texts)):
            row, text = first_of_batch + k, texts[k]
            doc_id, left_out = ids_col[k], cur["left_out"]
            if k not in encoded:
                cur["not_in_slice"] += 1  # counted, not listed: reconcile_shards.py recomputes them
                continue
            if KEY_PATTERN.search(text):
                left_out["secret"].append(doc_id)
                continue
            ids = encoded[k].ids
            if not ids:
                left_out["empty"].append(doc_id)
                continue
            doc = np.empty(len(ids) + 1, dtype=np.uint32)  # the doc's ids, then its EOS
            doc[:-1] = ids
            doc[-1] = spec.eos_id
            inside = sorted(set(doc[:-1][np.isin(doc[:-1], special_ids_sorted)].tolist()))
            if inside:
                left_out["special"].append({"doc_id": doc_id, "ids": inside})
                continue
            normed = norm(text)
            if tok.decode(ids, skip_special_tokens=False) != normed:
                left_out["roundtrip"].append(doc_id)
                continue
            n = len(ids) + 1
            if n > a.tokens:  # alone it would pass --tokens, and a doc is never split
                left_out["oversize"].append({"doc_id": doc_id, "n_tokens": n})
                continue
            if cur["total"] + n > a.tokens:  # roll over: this shard is full, the doc opens the next one
                if a.max_shards and index - a.index + 1 >= a.max_shards:
                    sys.exit(f"shard_writer: {a.input} needs more than --max-shards {a.max_shards} shards (its block of shard numbers {a.index} to "
                             f"{a.index + a.max_shards - 1} is full): make the part smaller or give it a bigger block")
                manifests.append(finish(a, ctx, f"{pack_id}-{split}-{index:06d}", cur, rows_end=row))
                index += 1
                cur = new_shard(row)
            cur["docs"].append(doc)
            cur["rows"].append({"doc_id": doc_id, "input_part": part_path, "input_row": row, "n_tokens": n,
                                "n_chars": len(text), "n_bytes": len(normed.encode("utf-8")), "n_raw_bytes": len(text.encode("utf-8")),
                                "lang_label": lang_col[k]})
            cur["total"] += n
        first_of_batch += len(texts)
    if first_of_batch != n_rows:
        sys.exit(f"shard_writer: {a.input} gave {first_of_batch} rows, its footer says {n_rows}")
    if not cur["docs"]:  # rollover only opens a shard with a doc in it, so this part has no doc to write at all
        raise NoShard(n_rows, cur["left_out"], cur["not_in_slice"] if sliced else None)
    manifests.append(finish(a, ctx, f"{pack_id}-{split}-{index:06d}", cur, rows_end=n_rows))
    return manifests


class NoShard(Exception):
    """A part with no document to write: empty (0 rows, e.g. emptied by dedup or F2) or every row left out. No shard (and no
    zero-token shard) is written; rows and left_out (the doc_ids per reason) say why, for run_shards.py's summary;
    not_in_slice is the count of docs outside the validation slice (None when the part was not sliced)."""

    def __init__(self, rows, left_out, not_in_slice=None):
        super().__init__(f"no document of this part goes into a shard: {rows} row(s), "
                         f"{sum(len(v) for v in left_out.values()) + (not_in_slice or 0)} left out")
        self.rows, self.left_out, self.not_in_slice = rows, left_out, not_in_slice


def new_shard(first_row):
    """An empty shard that starts at this row of the part. Left-out docs are reported by the shard whose rows they are in."""
    return {"docs": [], "rows": [], "total": 0, "first_row": first_row, "left_out": {k: [] for k in LEFT_OUT}, "not_in_slice": 0}


def stamp_tokenizer_sha(bin_path, tok_sha):
    """Write the tokenizer's sha256 (32 bytes) into header slots 3-10 of the .bin write_payload() wrote (G6's layout), which leaves them
    zero (verify_shards.SHA_SLOTS, R5). The header stays version 2: G6's loader reads slots 0-2 and the size only. Called
    before the payload's sha256 is taken, so the manifest's payload_sha256 covers it."""
    with open(bin_path, "r+b") as f:
        f.seek(4 * SHA_SLOTS.start)
        f.write(bytes.fromhex(tok_sha))


def tokenizer_file_problem(path, expected_sha256, any_tokenizer):
    """Why --tokenizer cannot be used, or None: not a file, or (unless any_tokenizer) not the sha256 given. None when no
    --tokenizer is given (dictionary mode, where the dictionary and encoder are checked by their own stage)."""
    if path is None:
        return None
    if not Path(path).is_file():
        return f"--tokenizer {path} is not a file"
    if not any_tokenizer and expected_sha256 is not None and sha(path) != expected_sha256:
        return f"{path} has sha256 {sha(path)[:12]}…, not the --tokenizer-sha256 {expected_sha256[:12]}… given"
    return None


def keep_signatures(info, out):
    """A streamed part's MinHash signature files (R2, the global dedup's input), copied from the clean job's output into
    <out>/minhash/<split>/<pack>/<part stem>.*, so they are uploaded with the shards before the worker deletes its folder.
    The clean job's report names them with their sha256; each copy is checked. None when the clean job signed nothing."""
    cleaned = info["clean"]["summary"].get("minhash") or {}
    if not cleaned.get("files"):
        return None
    rel = f"{info['part']['split']}/{info['part']['part']}"[: -len(".parquet")]
    src, dst = Path(info["local"]["clean_dir"]) / "minhash" / rel, out / "minhash" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for suffix in [*cleaned["files"], ".json"]:
        from_ = src.with_name(src.name + suffix)
        if not from_.is_file():
            sys.exit(f"shard_writer: the clean job's signature file {from_.name} is missing for {rel}")
        tmp = dst.with_name(f".{dst.name}{suffix}.{os.getpid()}.tmp")
        shutil.copyfile(from_, tmp)
        got = sha(tmp)
        if got != (cleaned["files"][suffix] if suffix in cleaned["files"] else sha(from_)):
            tmp.unlink()
            sys.exit(f"shard_writer: {from_.name} is not the file the clean job recorded (sha256 {got[:12]}…)")
        os.replace(tmp, dst.with_name(dst.name + suffix))
        files[suffix] = got
    return {"files": files, "path": f"minhash/{rel}"}


def write_json_atomic(path, data):
    """data as JSON in path, written to a .tmp and renamed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def publish_pipeline_record(run_file, pipeline):
    """The run's cleaning_pipeline.json in the shard folder, byte for byte. Writers of several packs run at once (run_shards.py
    --workers), each reads the file at its start and each would copy it: it is copied to a .tmp and renamed, so no reader
    ever sees a half-written file, and it is left alone when it is already there."""
    data = run_file if isinstance(run_file, bytes) else Path(run_file).read_bytes()  # streaming passes the record's bytes
    if pipeline.is_file() and pipeline.read_bytes() == data:
        return
    tmp = pipeline.with_name(f".{pipeline.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, pipeline)


def write_payload(path, tokens, vocab_size):
    """G6's write_shard() layout (dataio/prepare_fineweb.py): a 256 x int32 header (magic, version, count, zeros), then the
    ids as little-endian uint32. G6's own refuses ids >= 131,072 (its Brahmic vocabulary); this one takes the spec's."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or not len(tokens) or len(tokens) >= 2 ** 31 or tokens.dtype.kind not in "ui"             or (tokens < 0).any() or (tokens >= vocab_size).any():
        raise ValueError(f"expected a nonempty 1-D array of token ids in [0, {vocab_size})")
    header = np.zeros(HEADER_BYTES // 4, dtype="<i4")
    header[:3] = [MAGIC, VERSION, len(tokens)]
    with Path(path).open("wb") as f:
        header.tofile(f)
        tokens.astype("<u4", copy=False).tofile(f)


def finish(a, ctx, shard_id, cur, rows_end):
    """Write one shard (rows first_row..rows_end-1 of the part), its report, manifest and dump; check it; return the manifest."""
    info, specials, pipeline, part_path = ctx["info"], ctx["specials"], ctx["pipeline"], ctx["part_path"]
    docs, rows, left_out = cur["docs"], cur["rows"], cur["left_out"]
    starts = np.cumsum([0] + [r["n_tokens"] for r in rows]).astype("<i8")  # doc_count + 1 entries; the last is token_count
    bin_path, idx_path, meta_path = (a.out / f"{shard_id}{x}" for x in (".bin", ".idx.npy", ".docs.parquet"))
    write_payload(bin_path, np.concatenate(docs), ctx["spec"].vocab_size)
    stamp_tokenizer_sha(bin_path, ctx["tok_sha"])  # the file's own sha256, as in the manifest (also for --any-tokenizer)
    np.save(idx_path, starts)
    pq.write_table(pa.Table.from_pylist(rows), meta_path)
    publish_pipeline_record(ctx["run_file"], pipeline)  # the run's file, byte for byte: its sha256 is the manifest's cleaning_pipeline_sha256
    tpc = np.array([r["n_tokens"] / max(r["n_chars"], 1) for r in rows])
    worst = sorted(rows, key=lambda r: -r["n_tokens"] / max(r["n_chars"], 1))[:5]
    lo = {k: len(v) for k, v in left_out.items()}
    if ctx["slice"]:  # a count only: the docs are not listed (reconcile_shards.py recomputes them)
        lo["not_in_slice"] = cur["not_in_slice"]
    report = a.out / f"{shard_id}.quality_report.json"
    report.write_text(json.dumps({
        "shard_id": shard_id, "first_row": cur["first_row"], "rows_read": rows_end, "docs_in_shard": len(docs),
        "left_out": lo, "left_out_docs": left_out, **({"validation_slice": ctx["slice"]} if ctx["slice"] else {}),
        "tokens_per_char": {"min": round(float(tpc.min()), 3), "median": round(float(np.median(tpc)), 3),
                            "p99": round(float(np.percentile(tpc, 99)), 3), "max": round(float(tpc.max()), 3)},
        "most_tokens_per_char": [{"doc_id": r["doc_id"], "n_tokens": r["n_tokens"], "n_chars": r["n_chars"]} for r in worst],
        "upstream": {"input_part": part_path, "raw_input_sha256": info["raw_input"]["sha256"], "final_sha256": info["final"]["sha256"],
                     "run_id": info["pipeline"]["run_id"], "counts": info["counts"], "removed_by_dedup": info["dedup"]["removed"],
                     "dropped_by_f2": info["f2"]["dropped"]},  # the whole input part, whichever of its shards this is
    }, indent=2) + "\n", encoding="utf-8", newline="\n")

    token_count = int(starts[-1])
    payload_sha = sha(bin_path)  # once: it goes into the manifest and into the dump below
    manifest = {
        "schema_version": "shard-v1", "dataset_version": a.dataset_version, "shard_id": shard_id,
        "format": "brahmic_u32_v2+doc_index", "token_dtype": "uint32",
        "payload_uri": bin_path.name, "payload_sha256": payload_sha, "payload_bytes": bin_path.stat().st_size,
        "index_uri": idx_path.name, "index_sha256": sha(idx_path),
        "doc_count": len(docs), "token_count": token_count, "eos_token_id": ctx["spec"].eos_id,
        "tokenizer_sha256": ctx["tok_sha"],
        "pack_id": ctx["pack_id"], "language": a.language, "script": a.script, "domain": ctx["domain"], "capability_lane": a.lane,
        **({"license": a.license, "license_source": a.license_source} if a.license else {}),  # from the job's pack table
        "split": ctx["split"],
        "inputs_sha256": hashlib.sha256(f"{info['raw_input']['sha256']} {info['raw_input']['part']}\n".encode("utf-8")).hexdigest(),
        "cleaning_pipeline_sha256": sha(pipeline), "decontam_set_sha256": info["f2"]["set_sha256"],
        "sample_metadata_uri": meta_path.name, "sample_metadata_sha256": sha(meta_path),
        "quality_report_uri": report.name, "quality_report_sha256": sha(report),
        "created_by": ctx["commit"],
    }
    # Check the shard against its manifest, reading the .bin the way G6's loader does, before the manifest is published.
    tokens = open_shard(bin_path)
    idx = np.load(idx_path)
    meta = pq.read_table(meta_path)
    assert manifest["payload_bytes"] == HEADER_BYTES + 4 * token_count and len(tokens) == token_count <= a.tokens
    assert idx[0] == 0 and idx[-1] == token_count and len(idx) == len(docs) + 1 == meta.num_rows + 1
    assert meta.column("n_tokens").to_pylist() == np.diff(idx).tolist()
    assert int(tokens.max()) < ctx["spec"].vocab_size
    special_at = np.flatnonzero(np.isin(tokens, sorted(specials)))
    assert special_at.tolist() == (idx[1:] - 1).tolist(), "a special id other than the final EOS of a doc"
    assert (tokens[idx[1:] - 1] == ctx["spec"].eos_id).all()
    for k, d in enumerate(docs):
        assert np.array_equal(tokens[idx[k]:idx[k + 1]], d)
    del tokens

    header = np.fromfile(bin_path, dtype="<i4", count=HEADER_BYTES // 4)
    n, tok_sha = meta.num_rows, ctx["tok_sha"]
    assert header_sha(header) == tok_sha and not header[SHA_SLOTS.stop:].any(), "the header's tokenizer sha256 (slots 3-10)"
    lines = [f"# Shard `{shard_id}`\n\n",
             f"Written by `shard_writer.py` from `{part_path}`, after `clean.py`, "
             + (f"overlap, dedup and apply deferred to the global drop list (streaming; {info['counts']['cleaned']:,} docs cleaned)"
                if info["pipeline"].get("mode") == "streaming" else
                f"dedup ({info['counts']['removed_by_dedup']:,} of this part's {info['counts']['cleaned']:,} docs removed)") +
             (f" and no F2 ({provenance.F2_NOT_RUN}; empty decontam set)" if info["f2"].get("status") == provenance.F2_NOT_RUN else
                f" and F2 ({info['counts']['dropped_by_f2']:,} dropped; fingerprints `{info['f2']['set_sha256'][:12]}`)") +
             f": {n:,} docs from rows {cur['first_row']:,} to {rows_end - 1:,} of the part, "
             f"up to {a.tokens:,} tokens a shard.\n\n",
             f"Tokenizer `{tok_sha[:12]}`" + (" (**not the sha256 given: test only**)" if tok_sha != ctx["spec"].tokenizer_sha256 else " (the sha256 given)") +
             f"; EOS `{ctx['eos']}` id {ctx['spec'].eos_id} after each doc; no BOS, no language tag.\n\n",
             f"Left out: {lo['secret']} key-like, {lo['empty']} empty, {lo['special']} with a special id inside, "
             f"{lo['roundtrip']} not round-tripping, {lo['oversize']} longer than a shard"
             + (f", {lo['not_in_slice']} outside the validation slice (fraction {ctx['slice']['fraction']}, seed "
                f"{ctx['slice']['seed']})" if ctx["slice"] else "") +
             f" (doc_ids in `{shard_id}.quality_report.json`).\n\n",
             "| file | bytes | sha256 |\n|---|---:|---|\n",
             *(f"| `{p.name}` | {p.stat().st_size:,} | `{(payload_sha if p == bin_path else sha(p))[:16]}…` |\n" for p in (bin_path, idx_path, meta_path, pipeline, report)),
             f"\n## `{bin_path.name}`\n\n- header, {HEADER_BYTES:,} bytes = 256 little-endian int32: `{header[0]}` (magic), "
             f"`{header[1]}` (version), `{header[2]:,}` (token count), the tokenizer's sha256 `{tok_sha[:12]}…` "
             f"(slots {SHA_SLOTS.start}-{SHA_SLOTS.stop - 1}), then zeros\n"
             f"- then {token_count:,} little-endian uint32 token IDs; every doc ends with {ctx['spec'].eos_id}, and no other special id occurs\n"
             f"- tokens per character: median {np.median(tpc):.3f}, max {tpc.max():.3f}\n\n",
             f"## `{idx_path.name}`\n\nint64, {n + 1:,} entries (start of each doc, then token_count): "
             f"`{idx[:5].tolist()} … {idx[-2:].tolist()}`\n\n",
             f"## `{meta_path.name}`\n\nOne row per doc in shard order, IDs and counts only. First rows:\n\n"
             "| doc_id | input_part | input_row | n_tokens | n_chars | lang_label |\n|---|---|---:|---:|---:|---|\n",
             *(f"| `{r['doc_id']}` | `{r['input_part']}` | {r['input_row']:,} | {r['n_tokens']:,} | {r['n_chars']:,} | "
               f"{r['lang_label']} |\n" for r in rows[:5])]
    (a.out / f"{shard_id}.dump.md").write_text("".join(lines), encoding="utf-8", newline="\n")
    # The manifest is the shard's completion mark: written last, to a .tmp and renamed, so a shard without one (a run
    # stopped part-way) is incomplete, and run_shards.py writes it again.
    tmp = a.out / f"{shard_id}.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, a.out / f"{shard_id}.json")
    print(json.dumps({"shard_id": shard_id, "docs": n, "tokens": token_count, "first_row": cur["first_row"], "rows_read": rows_end,
                      "left_out": lo, "tokens_per_char_median": round(float(np.median(tpc)), 3), "tokenizer": tok_sha[:12]}))
    return manifest


if __name__ == "__main__":
    try:
        main()
    except NoShard as e:
        print(json.dumps({"no_shard": str(e), "rows": e.rows, "left_out": {k: len(v) for k, v in e.left_out.items()},
                          "not_in_slice": e.not_in_slice}))
