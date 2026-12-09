"""Check the shards in a folder against the files on disk, not against shards_summary.json alone.

  python -I teams/01-data-a/shards/verify_shards.py --out <shards dir> --manifest <run>/pipeline_manifest.json \
      --tokenizer <tokenizer.json> --vocab-size N --eos-id ID --tokenizer-sha256 SHA [--special-start ID] [--pack-table pack_table.json]

The vocabulary size, the EOS id and the tokenizer's sha256 are arguments (ShardSpec), not constants: nothing here is wired to one
tokenizer. The one fixed thing is EOS_NAME, the name of the token at the EOS id, which the writer requires and this checks for
every shard whose dataset_version is not "test" (the writer marks every --any-tokenizer shard "test"). --special-start (optional) is the first id of a block of reserved ids, up to the end of the vocabulary, that may not
occur in a document either; without it only the tokens the tokenizer marks special (and the EOS) are special.

verify() looks at every shard manifest (<shard_id>.json) in --out and returns the problems it found (an empty list: all
good) and the sha256 of the big files it read, so a caller does not have to hash them again.

For each shard:
  files      payload (.bin), index (.idx.npy), sample metadata (.docs.parquet), quality report, dump and the run's
             cleaning_pipeline.json exist; their sha256 are the manifest's (cleaning_pipeline.json: also the run's own copy)
  format     the manifest has every field of shard_manifest_v1.template.json and the fixed ones are right; the .bin header
             (magic, version, token count) and size agree with the manifest (1,024 + 4 x token_count); header slots 3-10
             hold the manifest's tokenizer_sha256 (R5; zero in a shard written before it, accepted only with
             --allow-no-header-sha, and never in a folder whose summary was written with R5) and slots 11-255 are zero;
             the index is int64,
             strictly increasing, from 0 to token_count, doc_count + 1 entries; every id is below the vocabulary; the only
             special ids are the EOS at the end of each document; the metadata has doc_count rows and n_tokens = the index steps
  pack       language, script, domain and capability_lane are the pack's row in pack_table.json
  run        the tokenizer is the one given (for a shard that is not dataset_version "test": its token at the EOS id is named
             <|endoftext|>), the F2 fingerprint set is the pipeline manifest's
  content    (skipped when the folder's cleaning_pipeline.json is not the run's own: other processing, other final data)
             the first and the last document of the shard: its row in the run's final part (found by input_part and
             input_row) has the doc_id the metadata says, its text encodes to the tokens in the .bin, followed by EOS, and
             decodes back to the normalized text, whose UTF-8 bytes are the metadata's n_bytes (and the text's, n_raw_bytes;
             both only in shards written since they were added). Checking every document is the writer's job; this ties the
             .bin to the final data at two points
With a summary (shards_summary.json in --out): the shards it lists as written are the shards in --out, with its docs and
tokens; a written part's tokenizer_sha256 (R5) is its shards' manifests' and the summary settings'. An entry written
before R5 has none; in a summary written with R5 (its settings record header_sha256_slots) a written part without one is
named. The summary's recorded settings (vocab size, EOS id, special start and end, forced rows with their start and strings, tokenizer
sha256) must be the spec given: a rerun of run_shards.py refuses other settings, and this check does the same later, on its own. A setting
the summary does not record (a summary from before it existed) is not compared. Needs numpy, pyarrow and tokenizers (no torch).
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, os, re, shutil
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack_table  # noqa: E402
sys.path.insert(0, str(HERE.parent / "pipeline"))
import byte_table  # noqa: E402  (top-1M dictionary mode: the pinned plain byte table)

MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024  # G6's .bin header: magic, version, token count (256 little-endian int32)
SHA_SLOTS = slice(3, 11)  # header slots 3-10 (bytes 12-43): the tokenizer's sha256, written by shard_writer.py (R5); 11-255 stay zero
SUMMARY, RECORD = "shards_summary.json", "cleaning_pipeline.json"
TEMPLATE = HERE / "shard_manifest_v1.template.json"
CHUNK = 1 << 24  # tokens looked at per step: a full shard is 2^26 tokens


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


EOS_NAME = "<|endoftext|>"  # the name of the token at the EOS id: G10's end-of-document marker, the same in every tokenizer a real run uses


def header_sha(header):
    """The tokenizer sha256 in a .bin header (its 256 little-endian int32 slots) as 64 hex digits, or None when slots 3-10 are
    all zero (a shard written before R5). The header stays version 2: G6's loader reads slots 0-2 and the size only."""
    slots = np.asarray(header[SHA_SLOTS], dtype="<i4")
    return slots.tobytes().hex() if slots.any() else None


class ShardSpec(NamedTuple):
    """What a shard is written and checked against: the tokenizer's vocabulary size, its EOS id and its sha256, and
    (optional) special_start, the first id of a block of reserved ids, and special_end, the id after its last one (None:
    the block runs to the end of the vocabulary). A dictionary whose reserved ids sit inside the vocabulary, with ordinary
    ids above them, gives both. forced_rows ids from forced_start on are forced rows, the placeholder text of masked data
    (TSAI, Lab 6; on indic3: 12 rows at 1,131,072 to 1,131,083, with Indic rows after them). The range is explicit, with no
    default: forced_start, forced_rows and forced_file (the dictionary's spec.json or MANIFEST.json, whose
    forced_placeholders list gives each row's text) are given together or not at all. forced_words is that list, read once
    by make_spec (a file that changes afterwards changes nothing here). They are ordinary ids: a document that holds one is
    written (forced_row_problems checks the tokenizer agrees)."""
    vocab_size: int
    eos_id: int
    tokenizer_sha256: str
    special_start: Optional[int] = None
    special_end: Optional[int] = None
    forced_rows: int = 0
    forced_start: Optional[int] = None
    forced_file: Optional[str] = None
    forced_words: tuple = ()


def forced_placeholders(path):
    """The strings of a dictionary's spec.json or MANIFEST.json (key forced_placeholders), in id order, or a ValueError."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"forced rows: {path}: {e}") from None
    words = data.get("forced_placeholders") if isinstance(data, dict) else None
    if not isinstance(words, list) or not words or not all(isinstance(w, str) and w for w in words) or len(set(words)) != len(words):
        raise ValueError(f"forced rows: {path}: forced_placeholders is not a list of distinct non-empty strings")
    return tuple(words)


def forced_placeholders_sha256(spec):
    """The sha256 of the spec's placeholder strings (a list as compact JSON, in order), or None when it has no forced rows. A run
    records this, not the file's path, so a rerun with other strings is refused."""
    if not spec.forced_rows:
        return None
    return hashlib.sha256(json.dumps(list(spec.forced_words), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def make_spec(vocab_size, eos_id, tokenizer_sha256, special_start=None, special_end=None, forced_rows=0, forced_start=None, forced_file=None):
    """A ShardSpec, or ValueError saying what is wrong with the values."""
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 2:
        raise ValueError(f"vocab size {vocab_size!r} is not an integer of at least 2")
    if not isinstance(eos_id, int) or isinstance(eos_id, bool) or not 0 <= eos_id < vocab_size:
        raise ValueError(f"EOS id {eos_id!r} is not an id below the vocab size {vocab_size}")
    if not isinstance(tokenizer_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", tokenizer_sha256):
        raise ValueError(f"tokenizer sha256 {tokenizer_sha256!r} is not 64 lowercase hex digits")
    if special_start is not None and (not isinstance(special_start, int) or isinstance(special_start, bool) or not 0 <= special_start < vocab_size):
        raise ValueError(f"special start {special_start!r} is not an id below the vocab size {vocab_size}")
    if special_end is not None and (special_start is None or not isinstance(special_end, int) or isinstance(special_end, bool)
                                    or not special_start < special_end <= vocab_size):
        raise ValueError(f"special end {special_end!r} needs a special start below it and may not pass the vocab size {vocab_size}")
    if special_end == vocab_size:  # the same block as no special_end: one spelling, so settings and summaries agree
        special_end = None
    if not isinstance(forced_rows, int) or isinstance(forced_rows, bool) or forced_rows < 0:  # no `or 0`: False, 0.0, "" or [] are not "none"
        raise ValueError(f"forced rows {forced_rows!r} is not a whole number, 0 or more")
    if forced_file is not None and (not isinstance(forced_file, (str, Path)) or not str(forced_file).strip()):
        raise ValueError(f"forced rows: the placeholders file {forced_file!r} is not a path (a non-empty string)")
    words = ()
    if not forced_rows:
        if forced_start is not None or forced_file is not None:
            raise ValueError("forced rows: --forced-start and --forced-placeholders are given without --forced-rows")
        forced_start = None
    else:
        if forced_start is None or forced_file is None:
            raise ValueError(f"forced rows {forced_rows}: they need the first id (--forced-start, in a pipeline config forced_start) and the "
                             "dictionary's spec.json or MANIFEST.json (--forced-placeholders, in a pipeline config forced_placeholders_file): "
                             "the range has no default, it is not 'the last ids'")
        if not isinstance(forced_start, int) or isinstance(forced_start, bool) or forced_start < 0 or forced_start + forced_rows > vocab_size:
            raise ValueError(f"forced rows {forced_rows}: the range from the start {forced_start!r} is not inside the vocabulary {vocab_size}")
        end = forced_start + forced_rows  # the id after the range
        block = (special_start, special_end or vocab_size) if special_start is not None else None
        if forced_start <= eos_id < end or (block and forced_start < block[1] and block[0] < end):
            raise ValueError(f"forced rows {forced_start} to {end - 1} overlap the EOS {eos_id} or the reserved block "
                             f"{block[0] if block else 'none'} to {block[1] - 1 if block else 'none'} (give --special-end below them)")
        words = forced_placeholders(forced_file)  # read once: the spec keeps these strings, whatever the file does afterwards
        if len(words) != forced_rows:
            raise ValueError(f"forced rows {forced_rows}: {forced_file} lists {len(words)} forced_placeholders")
        forced_file = str(forced_file)
    return ShardSpec(vocab_size, eos_id, tokenizer_sha256, special_start, special_end, forced_rows, forced_start, forced_file, words)


def add_spec_arguments(ap):
    """The four arguments of a ShardSpec (the same for the writer, run_shards.py and this checker); spec_from_args reads them."""
    ap.add_argument("--vocab-size", type=int, required=True, help="the tokenizer's vocabulary size, added tokens included")
    ap.add_argument("--eos-id", type=int, required=True, help="the id that ends every document")
    ap.add_argument("--tokenizer-sha256", required=True, help="the sha256 of the tokenizer.json the shards are made with")
    ap.add_argument("--special-start", type=int, default=None,
                    help="optional: the first id of a block of reserved ids, up to the end of the vocabulary, that may not occur in a "
                         "document (default: only the tokens the tokenizer marks special, and the EOS)")
    ap.add_argument("--special-end", type=int, default=None,
                    help="optional, with --special-start: the id after the block's last one, when ordinary ids follow the block "
                         "(a dictionary with its reserved ids inside the vocabulary); default: the end of the vocabulary")
    ap.add_argument("--forced-rows", type=int, default=0,
                    help="optional: how many forced rows there are, the placeholder text of masked data (production: 12); needs "
                         "--forced-start and --forced-placeholders. Each must be an ordinary id that the tokenizer encodes its own "
                         "text to, so masked documents are written")
    ap.add_argument("--forced-start", type=int, default=None,
                    help="with --forced-rows: the first forced-row id (no default: on indic3 the 12 rows are not the last ids)")
    ap.add_argument("--forced-placeholders", default=None,
                    help="with --forced-rows: the dictionary's spec.json or MANIFEST.json, whose forced_placeholders list gives "
                         "the text of each forced row, in id order")


def spec_from_args(a):
    try:
        return make_spec(a.vocab_size, a.eos_id, a.tokenizer_sha256, a.special_start, a.special_end, a.forced_rows,
                         a.forced_start, a.forced_placeholders)
    except ValueError as e:
        sys.exit(f"{Path(sys.argv[0]).name}: {e}")


def spec_argv(spec):
    """The command-line form of a ShardSpec (what add_spec_arguments reads): for a caller that starts the writer."""
    return ["--vocab-size", str(spec.vocab_size), "--eos-id", str(spec.eos_id), "--tokenizer-sha256", spec.tokenizer_sha256,
            *(["--special-start", str(spec.special_start)] if spec.special_start is not None else []),
            *(["--special-end", str(spec.special_end)] if spec.special_end is not None else []),
            *(["--forced-rows", str(spec.forced_rows), "--forced-start", str(spec.forced_start),
               "--forced-placeholders", spec.forced_file] if spec.forced_rows else [])]


def forced_row_problems(tok, spec):
    """Problems with the tokenizer's forced rows (spec.forced_rows ids from spec.forced_start, the strings of spec.forced_file in
    order): each must not be special (a document that holds one would be left out), must decode to the dictionary's string for
    that row (so a range that points at other rows, such as Indic rows, is named), and that text must encode back to the row
    alone (the encoder writes the row for the placeholder, never merged with a neighbour)."""
    problems, specials = [], {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    words, start = spec.forced_words, spec.forced_start or 0
    if len(words) != spec.forced_rows:  # make_spec keeps them equal; a spec built another way must not leave rows unchecked
        return [f"forced rows: the spec has {spec.forced_rows} forced rows and {len(words)} placeholder strings"]
    for i, want in zip(range(start, start + spec.forced_rows), words, strict=True):
        text = tok.decode([i], skip_special_tokens=False)
        if i in specials:
            problems.append(f"forced row {i} {text!r} is marked special: documents with masked data would be left out")
        elif not text:
            problems.append(f"forced row {i} decodes to no text")
        elif text != want:
            problems.append(f"forced row {i} decodes to {text!r}, the dictionary's forced_placeholders has {want!r}")
        elif tok.encode(text, add_special_tokens=False).ids != [i]:
            problems.append(f"forced row {i} {text!r} does not encode back to itself "
                            f"({tok.encode(text, add_special_tokens=False).ids[:8]})")
    return problems


def forced_row_problems_dictionary(table, tk, spec):
    """The same check as forced_row_problems for a dictionary (top-1M): the bytes of each forced row come from the pinned plain byte table (not from the tokenizers library, which does not
    know the unit rows, and not from the pickle), and the placeholder text must encode back to that row alone through the Rust encoder."""
    problems = []
    if not spec.forced_rows:
        return problems
    words = forced_placeholders(spec.forced_file)
    for i, want in zip(range(spec.forced_start or 0, (spec.forced_start or 0) + spec.forced_rows), words):
        got = table.row(i).decode("utf-8", errors="replace") if i < table.rows else None
        if got != want:
            problems.append(f"forced row {i} has the bytes {got!r} in the dictionary, forced_placeholders has {want!r}")
        elif [int(x) for x in tk.encode_batch([want])[0].ids][:len(tk.encode_batch([want])[0].ids) - (1 if tk.eos else 0)] != [i]:
            problems.append(f"forced row {i} {want!r} does not encode back to itself through the encoder")
    return problems


def special_ids(tok, spec):
    """Every id that may not occur inside a document: the added tokens marked special, the EOS, and the block from
    spec.special_start to spec.special_end, or to the end of the vocabulary (when there is one)."""
    block = range(spec.special_start, spec.special_end or spec.vocab_size) if spec.special_start is not None else ()
    return {i for i, t in tok.get_added_tokens_decoder().items() if t.special} | {spec.eos_id} | set(block)


RECORDED_SPEC_FIELDS = ("vocab_size", "eos_id", "special_start", "special_end", "forced_rows", "forced_start", "tokenizer_sha256")  # a ShardSpec's fields that run_shards.py records


def encoder_binary_sha(binary):
    """sha256 of the serve binary that makes the ids: --encoder, else $SUPERTOK_ENC, else supertok_enc on the PATH (as tokenize_stage.UnitTokenizer resolves it)."""
    b = str(binary or os.environ.get("SUPERTOK_ENC") or "supertok_enc")
    return sha256(Path(shutil.which(b) or b))


def settings_problems(summary, spec, dictionary_pins=None):
    """What the summary's recorded settings (run_shards.py's settings_of) say differently from the spec given, one line each. A
    setting the summary does not record (a summary from before it existed) is not compared; no summary, or no settings: none."""
    rec = summary.get("settings") if isinstance(summary, dict) else None
    if not isinstance(rec, dict):
        return []
    have = {**{k: getattr(spec, k) for k in RECORDED_SPEC_FIELDS}, "forced_placeholders_sha256": forced_placeholders_sha256(spec)}
    if dictionary_pins:  # dictionary mode: spec.tokenizer_sha256 is the dictionary's; the summary keeps the three pins in separate fields
        have.update(dictionary_pins)
    return [f"the summary's {k} is {rec[k]!r}, the spec given says {have[k]!r}" for k in have if k in rec and rec[k] != have[k]]


def summary_shards(summary):
    """{shard_id: its entry in its part's "shards" list (docs, tokens, rows)} of the parts the summary calls written; a part
    has one shard or several (rollover). The only place that knows the summary's layout."""
    return {x["shard_id"]: x for e in summary.get("parts", {}).values() if e.get("status") == "written" for x in e.get("shards", [])}


def read_row(path, row):
    """(doc_id, text) of one row of a Parquet file, reading only the row group that holds it; None if the row is not there."""
    pf = pq.ParquetFile(path)
    start = 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        if row < start + n:
            t = pf.read_row_group(g, columns=["doc_id", "text"])
            return t.column("doc_id")[row - start].as_py(), t.column("text")[row - start].as_py()
        start += n
    return None


def check_shard(out, sid, m, ctx, bad, hashes):
    """The checks of one shard (see the docstring). bad(sid, message) records a problem; hashes gets {file name: sha256}."""
    lacking = sorted(ctx["keys"] - set(m))  # without the licence fields: they are checked against the pack table below
    if lacking:
        return bad(sid, f"the manifest lacks {', '.join(lacking)}")
    for field, want in (("shard_id", sid), ("schema_version", "shard-v1"), ("format", "brahmic_u32_v2+doc_index"),
                        ("token_dtype", "uint32"), ("eos_token_id", ctx["spec"].eos_id)):
        if m[field] != want:
            bad(sid, f"{field} is {m[field]!r}, expected {want!r}")
    if m["split"] not in ("train", "validation") or not sid.startswith(f"{m['pack_id']}-{m['split']}-"):
        bad(sid, f"the shard id does not start with its pack and split ({m['pack_id']}-{m['split']}-)")
    try:
        row = pack_table.row(m["pack_id"], ctx["table"])
    except pack_table.PackTableError as e:
        bad(sid, str(e))
    else:
        for field, key in (("language", "language"), ("script", "script"), ("domain", "domain"), ("capability_lane", "lane")):
            if m[field] != row[key]:
                bad(sid, f"{field} is {m[field]!r}, pack_table.json says {row[key]!r} for {m['pack_id']}")
        for field in pack_table.LICENCE:  # both in the manifest when the table gives them, neither when it does not
            if m.get(field) != row.get(field):
                bad(sid, f"{field} is {m.get(field)!r}, the pack table says {row.get(field)!r} for {m['pack_id']}")
    if m["tokenizer_sha256"] != ctx["base_sha"]:
        bad(sid, f"tokenizer_sha256 {m['tokenizer_sha256'][:12]}…, the tokenizer given has {ctx['base_sha'][:12]}…")
    if ctx["dictionary"] and m.get("dictionary_sha256") != ctx["tok_sha"]:
        bad(sid, f"dictionary_sha256 {str(m.get('dictionary_sha256'))[:12]}…, the dictionary given has {ctx['tok_sha'][:12]}…")
    eos_name = ctx["tok"].id_to_token(ctx["spec"].eos_id)
    if m["dataset_version"] != "test" and eos_name != EOS_NAME:  # --any-tokenizer shards are always "test": the writer let them through
        bad(sid, f"the token at the EOS id {ctx['spec'].eos_id} is {eos_name!r}, not {EOS_NAME!r}")
    if ctx["f2_set"] == "" and m["decontam_set_sha256"] != "":  # a no-F2 run (settings "f2"): no set may be named
        bad(sid, f"decontam_set_sha256 {m['decontam_set_sha256'][:12]}…, but the folder's run has no F2 (not run by decision): "
                 "it must be empty")
    elif ctx["f2_set"] and m["decontam_set_sha256"] != ctx["f2_set"]:
        bad(sid, f"decontam_set_sha256 {str(m['decontam_set_sha256'])[:12] or 'empty'}…, the pipeline manifest's F2 set is {ctx['f2_set'][:12]}…")
    if ctx["record_sha"] and m["cleaning_pipeline_sha256"] != ctx["record_sha"]:
        bad(sid, f"cleaning_pipeline_sha256 {m['cleaning_pipeline_sha256'][:12]}…, {RECORD} in the folder has {ctx['record_sha'][:12]}…")

    files = {}
    for uri, sha_field in (("payload_uri", "payload_sha256"), ("index_uri", "index_sha256"),
                           ("sample_metadata_uri", "sample_metadata_sha256"), ("quality_report_uri", "quality_report_sha256")):
        name = m[uri]
        if not isinstance(name, str) or Path(name).name != name:
            bad(sid, f"{uri} {name!r} is not a plain file name in the folder")
            continue
        if not (out / name).is_file():
            bad(sid, f"{name} is missing")
            continue
        got = sha256(out / name)
        if got != m[sha_field]:
            bad(sid, f"{name}: sha256 {got[:12]}…, the manifest says {str(m[sha_field])[:12]}…")
        if uri != "quality_report_uri":
            hashes[name] = got
        files[uri] = out / name
    if not (out / f"{sid}.dump.md").is_file():
        bad(sid, f"{sid}.dump.md is missing")

    n, docs = m["token_count"], m["doc_count"]
    tokens = idx = None
    if "payload_uri" in files:
        path, size = files["payload_uri"], files["payload_uri"].stat().st_size
        header = np.fromfile(path, dtype="<i4", count=256)
        if len(header) != 256 or header[0] != MAGIC or header[1] != VERSION:
            bad(sid, f"{path.name}: not a G6 shard header (magic {MAGIC}, version {VERSION})")
        elif int(header[2]) != n:
            bad(sid, f"{path.name}: the header says {int(header[2]):,} tokens, the manifest {n:,}")
        if len(header) == 256:
            in_header = header_sha(header)
            if in_header is None:
                if ctx["r5_summary"]:  # run_shards.py never mixes the two headers in one folder, so this is a fault
                    bad(sid, f"{path.name}: no tokenizer sha256 in header slots 3-10, in a folder whose summary was written "
                             "with R5 (--allow-no-header-sha does not cover it)")
                elif not ctx["allow_no_header_sha"]:
                    bad(sid, f"{path.name}: no tokenizer sha256 in header slots 3-10 (a shard written before R5; "
                             "--allow-no-header-sha accepts it)")
            elif in_header != m.get("dictionary_sha256", m["tokenizer_sha256"]):
                bad(sid, f"{path.name}: header slots 3-10 hold tokenizer sha256 {in_header[:12]}…, the manifest "
                         f"{str(m['tokenizer_sha256'])[:12]}…")
            if header[SHA_SLOTS.stop:].any():
                bad(sid, f"{path.name}: header slots {SHA_SLOTS.stop}-255 are not all zero")
        if size != HEADER_BYTES + 4 * n or m["payload_bytes"] != size:
            bad(sid, f"{path.name}: {size:,} bytes, token_count {n:,} gives {HEADER_BYTES + 4 * n:,}, payload_bytes says {m['payload_bytes']:,}")
        elif n > 0:
            tokens = np.memmap(path, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(n,))
    if "index_uri" in files:
        try:
            idx = np.load(files["index_uri"])
        except Exception as e:  # not a .npy file
            bad(sid, f"{files['index_uri'].name} cannot be read ({type(e).__name__})")
        else:
            if idx.dtype != np.dtype("<i8") or idx.ndim != 1 or len(idx) != docs + 1 or idx[0] != 0 or idx[-1] != n \
                    or not (np.diff(idx) > 0).all():
                bad(sid, f"{files['index_uri'].name}: not an int64 index of {docs + 1:,} strictly increasing starts from 0 to {n:,}")
                idx = None
    meta = None
    if "sample_metadata_uri" in files:
        try:
            meta = pq.read_table(files["sample_metadata_uri"])
            need = {"doc_id", "input_part", "input_row", "n_tokens", "n_chars", "lang_label"}
            if not need <= set(meta.column_names):
                bad(sid, f"{files['sample_metadata_uri'].name}: no {', '.join(sorted(need - set(meta.column_names)))} column")
                meta = None
            elif meta.num_rows != docs:
                bad(sid, f"{files['sample_metadata_uri'].name}: {meta.num_rows:,} rows, doc_count is {docs:,}")
                meta = None
            else:
                for problem in lineage_problems(meta, ctx["require_lineage"]):
                    bad(sid, f"{files['sample_metadata_uri'].name}: lineage: {problem}")
        except Exception as e:  # not Parquet
            bad(sid, f"{files['sample_metadata_uri'].name} cannot be read ({type(e).__name__})")
    if meta is not None and idx is not None and meta.column("n_tokens").to_pylist() != np.diff(idx).tolist():
        bad(sid, "the metadata's n_tokens are not the steps of the index")
        meta = None

    if tokens is not None and idx is not None:
        special_at = []
        for a in range(0, n, CHUNK):
            chunk = np.asarray(tokens[a:a + CHUNK])
            if int(chunk.max()) >= ctx["spec"].vocab_size:
                return bad(sid, f"{files['payload_uri'].name}: a token id of {ctx['spec'].vocab_size} or more")
            special_at.append(np.flatnonzero(ctx["special"][chunk]) + a)
        special_at = np.concatenate(special_at)
        if special_at.shape != (docs,) or not (special_at == idx[1:] - 1).all() or not (tokens[idx[1:] - 1] == ctx["spec"].eos_id).all():
            bad(sid, "a special id other than the EOS at the end of each document, or a document without it")
        elif meta is not None and ctx["content"]:
            for k in sorted({0, docs - 1}):  # the first and the last document, against the final data
                check_document(sid, k, meta, tokens, idx, ctx, bad)


def check_document(sid, k, meta, tokens, idx, ctx, bad):
    """Document k of the shard is the tokens of its text in the run's final part."""
    doc_id, part, row = (meta.column(c)[k].as_py() for c in ("doc_id", "input_part", "input_row"))
    src = (ctx["final"] / part).resolve()
    if ctx["final"].resolve() not in src.parents or not src.is_file():
        return bad(sid, f"document {k} ({doc_id}): its input_part {part} is not a file under {ctx['final']}")
    got = read_row(src, row)
    if got is None or got[0] != doc_id:
        return bad(sid, f"document {k}: row {row} of {part} is {got[0] if got else 'not there'}, the metadata says {doc_id}")
    if ctx.get("tk") is not None:   # top-1M dictionary: the Rust encoder (EOS already appended), the rows' bytes for the decode check
        doc = ctx["tk"].encode_batch([got[1]])[0]; full = doc.ids.tolist(); ids = full[:-1]
        decoded_ok = byte_table.roundtrip_problem(ctx["byte_table"], ids, ctx["norm"](got[1]).encode("utf-8"), doc.n_bytes_nfc) is None   # the pinned byte table, not the encoder's word
    else:
        ids = ctx["tok"].encode_batch([got[1]], add_special_tokens=False)[0].ids; full = ids + [ctx["spec"].eos_id]
        decoded_ok = ctx["tok"].decode(ids, skip_special_tokens=False) == ctx["norm"](got[1])
    if tokens[idx[k]:idx[k + 1]].tolist() != full:
        bad(sid, f"document {k} ({doc_id}) is not the tokens of its text in {part}")
    elif not decoded_ok:
        bad(sid, f"document {k} ({doc_id}) does not decode to its normalized text")
    elif "n_bytes" in meta.column_names:  # a shard written before n_bytes was added has neither column
        want = (len(ctx["norm"](got[1]).encode("utf-8")), len(got[1].encode("utf-8")))
        have = (meta.column("n_bytes")[k].as_py(), meta.column("n_raw_bytes")[k].as_py())
        if have != want:
            bad(sid, f"document {k} ({doc_id}): n_bytes, n_raw_bytes are {have}, its text gives {want}")


LINEAGE_VERSION = 1   # shard_writer.LINEAGE_VERSION: the sidecar's lineage contract (audit V2, PA-003)
LINEAGE_COLUMNS = ("source_file", "source_row", "source_element", "source_id", "source_attrs", "source_family", "lineage_version")


# V3-PA-001: what the release profile (--require-lineage) needs in source_attrs of every document of a source, from the source's real columns
# (pack_converters_v1.json evidence). A source not listed needs none beyond the generic columns. An absent key refuses the shard.
REQUIRED_ATTRS = {
    "HuggingFaceCode/stack-v3-train": ("file_path", "language", "license_type", "detected_licenses", "repo_id", "repo_path", "commit_id", "source_parent"),
    "tokyotech-llm/swallow-code-v2": ("path", "language", "license_type", "detected_licenses", "repo_name", "source_parent"),
    "nvidia/Nemotron-Pretraining-Code-v2": ("language", "seed_source"),
    "OpenCoder-LLM/opc-annealing-corpus": ("lang",),
}


def lineage_problems(meta, required=False, required_attrs=None):
    """What is wrong with a sidecar's lineage columns, as texts (at most a few per kind). A sidecar with no lineage_version column is a
    legacy one: it passes, unless `required` (the release profile, --require-lineage), which also needs every column and, in every row,
    a source_file, a source_row and a source_family. A sidecar that has the column is checked whether required or not: the version
    must be LINEAGE_VERSION, source_file a non-empty text, source_row and source_element null or whole numbers of 0 or more,
    source_id and source_family null or texts, source_attrs null or the JSON of an object. Under `required`, a document of a source in
    `required_attrs` (default REQUIRED_ATTRS, keyed by source_family) also needs every attribute that source's schema names (V3-PA-001)."""
    required_attrs = REQUIRED_ATTRS if required_attrs is None else required_attrs
    names = set(meta.column_names)
    if "lineage_version" not in names:
        return ["the sidecar has no lineage columns (a legacy sidecar), and the release profile requires them"] if required else []
    out = [f"no {c} column" for c in LINEAGE_COLUMNS if c not in names]
    if out:
        return out
    cols = {c: meta.column(c).to_pylist() for c in LINEAGE_COLUMNS}
    for k in range(meta.num_rows):
        found = []
        if cols["lineage_version"][k] != LINEAGE_VERSION:
            found.append(f"lineage_version {cols['lineage_version'][k]!r}, not {LINEAGE_VERSION}")
        if not (isinstance(cols["source_file"][k], str) and cols["source_file"][k]):
            found.append("source_file is not a non-empty text")
        for c in ("source_row", "source_element"):
            v = cols[c][k]
            if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
                found.append(f"{c} {v!r} is not a whole number of 0 or more")
        for c in ("source_id", "source_family"):
            if cols[c][k] is not None and not isinstance(cols[c][k], str):
                found.append(f"{c} is not a text")
        attrs = cols["source_attrs"][k]
        if attrs is not None:
            try:
                good = isinstance(json.loads(attrs), dict)
            except (TypeError, ValueError):
                good = False
            if not good:
                found.append("source_attrs is not the JSON of an object")
        if required:
            found += [f"no {c}" for c in ("source_row", "source_family") if cols[c][k] is None]
            need = required_attrs.get(cols["source_family"][k]) or ()
            if need:
                try:
                    have = json.loads(attrs) if attrs is not None else {}
                except (TypeError, ValueError):
                    have = {}
                have = have if isinstance(have, dict) else {}
                absent = [a for a in need if a not in have]
                if absent:
                    found.append(f"source_attrs of {cols['source_family'][k]} lacks {', '.join(absent)}")
        if found:
            out.append(f"row {k}: " + "; ".join(found))
            if len(out) >= 3:
                break
    return out


def verify(out, manifest, tokenizer, table=pack_table.TABLE, summary=None, *, spec, allow_no_header_sha=False,
           final=None, f2_set=None, dictionary=None, encoder=None, threads=4, byte_table_folder=None, byte_table_sha256=None,
           require_lineage=False):
    """(problems, hashes). out: the shard folder; manifest: the run's pipeline_manifest.json (its final/ folder and F2 set);
    tokenizer: tokenizer.json; table: pack_table.json; summary: shards_summary.json as a dict, or None;
    spec: the ShardSpec (vocab size, EOS id, tokenizer sha256, optional special start) the shards must have;
    allow_no_header_sha: accept a .bin whose header slots 3-10 are zero (written before R5) instead of naming it; not in a
    folder whose summary was written with R5 (its settings record header_sha256_slots), where zeros are always named.
    hashes: {file name: sha256} of every .bin, .idx.npy and .docs.parquet it read.
    Streaming provenance (R7): manifest None, with final (the folder the parts are under) and f2_set (the pinned set the
    shards must name) given instead; there is no run-level cleaning_pipeline.json to compare the shard folder's with.
    require_lineage: the release profile (audit V2, PA-003): every sidecar must carry the lineage columns of lineage_problems()."""
    from tokenizers import Tokenizer
    if manifest is None and (final is None or f2_set is None):
        raise ValueError("verify: give the run's manifest, or final and f2_set (streaming provenance)")
    out = Path(out)
    problems, hashes = [], {}

    def bad(sid, message):
        problems.append(f"{sid}: {message}" if sid else message)

    run = Path(manifest).resolve().parent if manifest is not None else None
    pm = json.loads(Path(manifest).read_text(encoding="utf-8")) if manifest is not None else {}
    tk, dictionary_pins, byte_tab = None, None, None
    if dictionary:   # top-1M: the dictionary (one sha256 over every file) stands for the tokenizer; its p1536 file gives the normalizer and the specials; ids come from the Rust encoder
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
        from tokenize_stage import Dictionary, UnitTokenizer
        dic = Dictionary(dictionary, expect_sha=spec.tokenizer_sha256)
        tok, tok_sha = Tokenizer.from_file(str(dic.tokenizer_path)), dic.sha
        base_sha = sha256(dic.tokenizer_path)
        if dic.vocab_size != spec.vocab_size or dic.eos_id != spec.eos_id:
            bad(None, f"the dictionary has vocab {dic.vocab_size}, EOS {dic.eos_id}; the spec says {spec.vocab_size}, {spec.eos_id}")
        if byte_table_folder is None or byte_table_sha256 is None:
            raise ValueError("verify: a dictionary needs byte_table_folder and byte_table_sha256 (the pinned plain byte table the ids are decoded with)")
        byte_tab = byte_table.ByteTable.load(byte_table_folder, byte_table_sha256, dic.vocab_size)
        tk = UnitTokenizer(dic, threads=threads, binary=encoder)
        dictionary_pins = {"tokenizer_sha256": base_sha, "dictionary_sha256": tok_sha, "encoder_sha256": encoder_binary_sha(tk.binary)}
        for p in forced_row_problems_dictionary(byte_tab, tk, spec):
            bad(None, p)
    else:
        tok = Tokenizer.from_file(str(tokenizer))
        tok_sha = sha256(tokenizer)
        if tok_sha != spec.tokenizer_sha256:
            bad(None, f"the tokenizer given has sha256 {tok_sha[:12]}…, the spec says {spec.tokenizer_sha256[:12]}…")
        if tok.get_vocab_size(with_added_tokens=True) != spec.vocab_size:
            bad(None, f"the tokenizer given has a vocabulary of {tok.get_vocab_size(with_added_tokens=True)}, the spec says {spec.vocab_size}")
        for p in forced_row_problems(tok, spec):
            bad(None, p)
    special = np.zeros(spec.vocab_size, dtype=bool)
    special[sorted(i for i in special_ids(tok, spec) if i < spec.vocab_size)] = True
    record = out / RECORD
    r5_summary = isinstance(summary, dict) and "header_sha256_slots" in (summary.get("settings") or {})
    ctx = {"r5_summary": r5_summary, "keys": set(json.loads(TEMPLATE.read_text(encoding="utf-8"))) - set(pack_table.LICENCE),  # the licence fields are optional
           "table": pack_table.load(table), "tok": tok,
           "tok_sha": tok_sha, "base_sha": base_sha if dictionary else tok_sha, "dictionary": bool(dictionary), "spec": spec, "tk": tk, "byte_table": byte_tab, "special": special, "final": Path(final) if final is not None else run / "final",
           "norm": tok.normalizer.normalize_str if tok.normalizer is not None else (lambda t: t),
           "f2_set": f2_set if f2_set is not None else next((s.get("set_sha256") for s in pm.get("stages", []) if s.get("stage") == "f2"), None),
           "record_sha": sha256(record) if record.is_file() else None, "content": True, "allow_no_header_sha": allow_no_header_sha,
           "require_lineage": require_lineage}
    if ctx["record_sha"] is None:
        bad(None, f"{RECORD} is missing in {out}")
    elif run is not None and (run / RECORD).is_file() and sha256(run / RECORD) != ctx["record_sha"]:
        bad(None, f"{RECORD} in {out} is not the run's own ({run / RECORD}): the shards are from other processing, "
                  "so their documents are not compared with this run's final data")
        ctx["content"] = False

    manifests = {}
    for p in sorted(out.glob("*.json")):
        if p.name in (SUMMARY, RECORD) or p.name.endswith(".quality_report.json"):
            continue
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            bad(None, f"{p.name} is not valid JSON")
            continue
        if isinstance(m, dict) and m.get("schema_version") == "shard-v1":
            manifests[p.stem] = m
        else:
            bad(None, f"{p.name} is not a shard manifest")
    if not manifests:
        bad(None, f"no shard manifest in {out}")
    for sid, m in manifests.items():
        check_shard(out, sid, m, ctx, bad, hashes)

    if summary is not None:
        for p in settings_problems(summary, spec, dictionary_pins):
            bad(None, p)
        listed = summary_shards(summary)
        for sid in sorted(set(listed) - set(manifests)):
            bad(sid, "the summary lists it as written, but there is no shard manifest for it")
        for sid in sorted(set(manifests) - set(listed)):
            bad(sid, "there is a shard manifest for it, but the summary does not list it as written")
        for sid in sorted(set(listed) & set(manifests)):
            for key, field in (("docs", "doc_count"), ("tokens", "token_count")):
                if listed[sid].get(key) != manifests[sid].get(field):
                    bad(sid, f"the summary says {key} {listed[sid].get(key)}, the manifest {field} {manifests[sid].get(field)}")
        parts = sum(e.get("status") == "written" for e in summary.get("parts", {}).values())
        if summary.get("counts", {}).get("written") != parts:
            bad(None, f"the summary counts {summary.get('counts', {}).get('written')} written parts, and lists {parts}")
        run_sha = summary.get("settings", {}).get("tokenizer_sha256")
        for name, e in summary.get("parts", {}).items():
            if e.get("status") != "written":
                continue
            if "tokenizer_sha256" not in e:  # a part entry written before R5 has none; one in a summary written with R5 must
                if r5_summary:
                    bad(None, f"{name}: the summary was written with R5, but this written part has no tokenizer_sha256")
                continue
            got = str(e["tokenizer_sha256"])  # str(): a hand-edited null or number is a named problem, not a TypeError
            if run_sha and e["tokenizer_sha256"] != run_sha:
                bad(None, f"{name}: the summary gives the part tokenizer_sha256 {got[:12]}…, its settings {str(run_sha)[:12]}…")
            for x in e.get("shards", []):
                if x["shard_id"] in manifests and manifests[x["shard_id"]].get("tokenizer_sha256") != e["tokenizer_sha256"]:
                    bad(x["shard_id"], f"the summary gives its part {name} tokenizer_sha256 {got[:12]}…, "
                                       f"the manifest {str(manifests[x['shard_id']].get('tokenizer_sha256'))[:12]}…")
    return problems, hashes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the shard folder")
    ap.add_argument("--manifest", type=Path, help="the run's pipeline_manifest.json (not needed for a streamed folder)")
    ap.add_argument("--final", type=Path, help="a streamed folder (summary settings.provenance streaming): the folder the parts "
                                               "are under, the F2 output or, for a no-F2 folder (settings.f2), the clean output; "
                                               "the F2 set is then the pinned one, or empty for no-F2")
    ap.add_argument("--tokenizer", type=Path, help="the tokenizer.json the shards were made with (exactly one of --tokenizer and --dictionary)")
    ap.add_argument("--dictionary", type=Path, help="top-1M dictionary directory the shards were made with; --tokenizer-sha256 is then its dictionary_sha256")
    ap.add_argument("--encoder", type=Path, help="supertok_enc binary (dictionary mode)")
    ap.add_argument("--threads", type=int, default=4)
    byte_table.add_arguments(ap)
    add_spec_arguments(ap)
    ap.add_argument("--pack-table", type=Path, default=pack_table.TABLE)
    ap.add_argument("--require-lineage", action="store_true",
                    help="the release profile: every sample metadata file must carry the lineage columns (source_file, source_row, source_family, ...); "
                         "without it a legacy file passes, and a file that has them is checked either way")
    ap.add_argument("--allow-no-header-sha", action="store_true",
                    help="accept shards whose .bin header has no tokenizer sha256 in slots 3-10 (written before R5); "
                         "not in a folder whose summary was written with R5")
    a = ap.parse_args(argv)
    if bool(a.tokenizer) == bool(a.dictionary):
        sys.exit("verify_shards: give exactly one of --tokenizer and --dictionary")
    problem = byte_table.arguments_problem(a)
    if problem:
        sys.exit(f"verify_shards: {problem}")
    summary = a.out / SUMMARY
    data = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None
    streamed = ((data or {}).get("settings") or {}).get("provenance") == "streaming"
    if streamed and a.final is None:
        sys.exit(f"verify_shards: {summary} is a streamed folder: give --final <the F2 output its parts are under>")
    import provenance
    if not streamed and a.manifest is None:
        sys.exit("verify_shards: --manifest is required (the folder is not a streamed one)")
    no_f2 = ((data or {}).get("settings") or {}).get("f2") == provenance.F2_NOT_RUN  # the mode is read from the settings
    stream = {"final": a.final, "f2_set": "" if no_f2 else provenance.f2_pin()} if streamed else {}
    try:
        problems, _ = verify(a.out, None if streamed else a.manifest, a.tokenizer, a.pack_table, data, spec=spec_from_args(a),
                             allow_no_header_sha=a.allow_no_header_sha, dictionary=a.dictionary, encoder=a.encoder, threads=a.threads,
                             byte_table_folder=a.byte_table, byte_table_sha256=a.byte_table_sha256, require_lineage=a.require_lineage, **stream)
    except byte_table.ByteTableError as e:   # a wrong pin or a changed table: no shard is read
        sys.exit(f"verify_shards: {e}")
    for p in problems:
        print(p, file=sys.stderr)
    print(f"verify_shards: {len(problems)} problem(s) in {a.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
