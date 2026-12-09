#!/usr/bin/env python3
"""general_to_part_v1.py - stream_v1's first stage for any raw Hub file that is not FineWeb-2 shaped: turn the downloaded file
into one part with the week-1 pack columns, which Team 1's clean_job.py --claim cleans. The shape of hub_to_part_v1.py, with the
columns given on the command line.

    python -I teams/02-data-b/pipeline/general_to_part_v1.py --part {part} --hub-id <dataset> --split train --text-column text \\
        --id-column id --lang-label en --in {in} --out {out} [--url-column url] [--filter 'language=en' ...]

{part} is stream_v1's part id, <pack>--<Hub path with / as __> (make-queue --source-list), for example
en-fineweb-edu--data__CC-MAIN-2013-20__000_00000.parquet; the raw file is {in}/<last component of the Hub path>. Every
value below is a required argument with no default, so a stages file states what it reads (--url-column and --filter may be left out).

Formats, taken from the file name: .parquet, .jsonl, .jsonl.zst, .jsonl.gz, .json.gz (the last is one JSON object per line,
as allenai/peS2o ships it). A .jsonl.zst needs the `zstandard` package.

  --text-column   the document text (or the named mode @commit: one document per commitpackft row, see below). A column ("text"), a path into nested values ("repo.readme": dict keys joined by dots), or a
                  path with ONE list in it ("files[].content"): then every element of the list is a document (stack-v3 holds a
                  repository's files that way). Must be a string in every row; a row without one stops the stage.
  --id-column     the source's own id, kept in the row's meta as "_id". The path rules are the same; "files[].content_id" pairs each
                  element's id with its text, an id path with no list is repeated for every element. "-" for a source with no id.
  --lang-label    the lang_label column, as hub_to_part_v1 writes the config name (en, python, ...). Not read from the data.
  --url-column    optional: the column that holds the url (same path rules); else the url column is empty.
  --filter        optional, repeatable: COLUMN=VALUE keeps rows whose column, as a string, equals VALUE; COLUMN!=VALUE keeps the
                  others. All filters must hold. Rows left out are counted in the claim (filtered_rows), never silently.
  --meta-drop     optional, repeatable: a top-level column that is left out of meta (a large copy of the text, such as HPLT's xml or
                  swallow-code's rewrites). The text column itself is never in meta. The names are kept in the claim's settings.
  --heldout-name  optional, repeatable: a file whose name holds this text goes to heldout, whatever --split says (peS2o ships
                  validation-*.json.gz next to train-*.json.gz).
  --max-text-bytes  optional: a document whose UTF-8 text is longer is left out and counted in the claim (too_long_rows); 0 = no cap.
  --split         train or heldout: the folder of the part (hub_to_part_v1 takes it from the Hub path).

@commit (bigcode/commitpackft, one commit per row): the document is the commit message (the subject once: if the message already starts
with the subject, the message alone, else the subject, a blank line and the message), a blank line, then the header line
"--- old_file -> new_file" and the unified diff (3 lines of context) of old_contents to new_contents. Use --id-column commit,
--meta-drop old_contents --meta-drop new_contents and --max-text-bytes 65536.

Written:

  {out}/<split>/<pack>/part-<Hub path flattened, format suffix dropped>.parquet, one row per kept document, in file order:
    doc_id      the first 16 hex of the sha256 of the text (as in the week-1 packs)
    pack_id     <pack>
    source      "<hub id> | <Hub path>"
    lang_label  --lang-label
    url         the url column, or null
    text        the text, byte for byte (no normalisation)
    meta        JSON of the row's other top-level columns, "_id", "_row" (the row's place in the file), "_part": the Hub path and,
                for a list element, "_element": its other fields and "_element_index": its place in the list; for a sub-part or a byte
                piece of a big file, "_row_groups" ([first, last], as hub_to_part_v1) or "_piece" (pcNNNNNN): _row restarts in every piece
                (the shard sidecar's lineage columns, audit V2 PA-003)
  {out}/claim.json, the part-claim-v1 clean_job.py --claim checks the part against: part, sha256, bytes, rows, plus source_rows
  (rows read), filtered_rows, repeated_rows (a text that is already in the part: clean_job refuses a doc_id twice, so the first
  copy is the row and later copies are counted here), and the settings the part was made with.

The file is read and the part written in batches of BATCH_ROWS documents; the doc_ids seen so far are the only state that
grows (16 characters a document). Nothing else is dropped or changed here (cleaning is clean_job's); a file that cannot be read
as asked, a row that is not an object, a missing column or a text that is not a string stops the stage and leaves no part file.
"""
import argparse
import gzip
import hashlib
import re
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow is imported (its default pool crashed here)
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SPLITS = ("train", "heldout")
FORMATS = (".jsonl.zst", ".jsonl.gz", ".json.gz", ".jsonl", ".parquet")  # the longest suffix first
COLUMNS = ["doc_id", "pack_id", "source", "lang_label", "url", "text", "meta"]
SCHEMA = pa.schema([(c, pa.string()) for c in COLUMNS])
BATCH_ROWS = 10_000  # documents written at a time
NO_ID = "-"
COMMIT_MODE = "@commit"  # a named text mode: one document per commit row (bigcode/commitpackft)


class Stop(ValueError):
    """The stage cannot go on; the message names the file and the row."""


def sha256_of(path):
    """The file's sha256, read 1 MiB at a time."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_format(name):
    for suffix in FORMATS:
        if name.endswith(suffix):
            return suffix, name[: -len(suffix)]
    raise Stop(f"{name}: not one of {', '.join(FORMATS)}")


# ---- paths into a row -------------------------------------------------------------------------------------------------

def parse_path(spec):
    """'a.b[].c' -> ([("a", False), ("b", True), ("c", False)]); at most one list."""
    steps = []
    for tok in spec.split("."):
        many = tok.endswith("[]")
        name = tok[:-2] if many else tok
        if not name:
            raise Stop(f"column path {spec!r} has an empty step")
        steps.append((name, many))
    if sum(m for _, m in steps) > 1:
        raise Stop(f"column path {spec!r} has more than one list; only one []")
    return steps


def _walk(value, steps, spec, where):
    """The values at `steps` below `value`: one, or one per element of the path's list."""
    for i, (name, many) in enumerate(steps):
        if not isinstance(value, dict) or name not in value:
            raise Stop(f"{where}: no {name!r} for the column path {spec!r}")
        value = value[name]
        if many:
            if not isinstance(value, list):
                raise Stop(f"{where}: {name!r} is not a list for the column path {spec!r}")
            return [_walk(v, steps[i + 1:], spec, where)[0] if steps[i + 1:] else v for v in value]
    return [value]


def fan_out(steps):
    """Index of the list step, or None."""
    for i, (_, many) in enumerate(steps):
        if many:
            return i
    return None


def commit_text(row, where):
    """The document of one commitpackft row: the commit message (the subject first, once: commitpackft's message already starts with
    its subject), then a header line '--- old_file -> new_file' and the unified diff of old_contents to new_contents."""
    import difflib
    for k in ("subject", "message", "old_file", "new_file", "old_contents", "new_contents"):
        if not isinstance(row.get(k), str):
            raise Stop(f"{where}: commit mode needs a string {k!r}")
    subject, message = row["subject"].strip(), row["message"].strip()
    head = message if message.startswith(subject) else (subject + "\n\n" + message).strip()
    diff = list(difflib.unified_diff(row["old_contents"].splitlines(), row["new_contents"].splitlines(), lineterm="", n=3))
    body = "\n".join(diff[2:])  # the first two lines name the files: the header line below does that
    return f"{head}\n\n--- {row['old_file']} -> {row['new_file']}\n{body}\n"


def parse_filter(text):
    for op in ("!=", "="):
        if op in text:
            col, _, val = text.partition(op)
            if not col:
                raise Stop(f"--filter {text!r}: no column")
            return col, op, val
    raise Stop(f"--filter {text!r}: write COLUMN=VALUE or COLUMN!=VALUE")


def keeps(row, filters, where):
    for col, op, val in filters:
        got = _walk(row, parse_path(col), col, where)
        if len(got) != 1:
            raise Stop(f"{where}: --filter column {col!r} must not be a list")
        same = ("" if got[0] is None else str(got[0])) == val
        if same != (op == "="):
            return False
    return True


# ---- readers -----------------------------------------------------------------------------------------------------------

def iter_rows(path, suffix):
    """Dicts of the file's rows in file order. Parquet in record batches; the JSON formats line by line."""
    if suffix == ".parquet":
        with pq.ParquetFile(path, pre_buffer=False, buffer_size=1 << 20) as src:
            for batch in src.iter_batches(batch_size=BATCH_ROWS):
                yield from batch.to_pylist()
        return
    if suffix == ".jsonl.zst":
        try:
            import zstandard
        except ImportError as e:
            raise Stop(f"{path.name}: reading .zst needs the zstandard package (pip install zstandard)") from e
        raw = open(path, "rb")
        stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", newline="\n")
    elif suffix in (".jsonl.gz", ".json.gz"):
        raw = None
        stream = gzip.open(path, "rt", encoding="utf-8", newline="\n")
    else:
        raw = None
        stream = open(path, "r", encoding="utf-8", newline="\n")
    try:
        for n, line in enumerate(stream):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise Stop(f"{path.name}: line {n + 1} is not JSON ({e})") from e
            if not isinstance(row, dict):
                raise Stop(f"{path.name}: line {n + 1} is not a JSON object")
            yield row
    except UnicodeDecodeError as e:
        raise Stop(f"{path.name}: not UTF-8 ({e})") from e
    finally:
        stream.close()
        if raw is not None:
            raw.close()


# ---- the part ----------------------------------------------------------------------------------------------------------

def documents(row, n, text_steps, text_spec, id_steps, id_spec, url_steps, url_spec, where):
    """(text, id, url, element, index) of every document of one row: one, or one per element of the text path's list.
    index is the element's place in that list (None when the text path has no list), kept in meta as _element_index (lineage, audit V2 PA-003)."""
    if text_spec == COMMIT_MODE:
        texts, cut = [commit_text(row, where)], None
    else:
        texts = _walk(row, text_steps, text_spec, where)
        cut = fan_out(text_steps)

    def paired(steps, spec):
        got = _walk(row, steps, spec, where)
        if fan_out(steps) is None:
            return got * len(texts)
        if fan_out(steps) != cut or len(got) != len(texts):
            raise Stop(f"{where}: the column paths {text_spec!r} and {spec!r} must share one list")
        return got
    ids = paired(id_steps, id_spec) if id_steps else [None] * len(texts)
    urls = paired(url_steps, url_spec) if url_steps else [None] * len(texts)
    elements = []
    if cut is not None:  # the list's own elements, so a document keeps the other fields of its element
        holder = row
        for name, _ in text_steps[:cut + 1]:
            holder = holder[name]
        elements = holder
    for k, t in enumerate(texts):
        if not isinstance(t, str):
            raise Stop(f"{where}: the text ({text_spec}) is not a string")
        yield t, ids[k], urls[k], (elements[k] if cut is not None and k < len(elements) else None), (k if cut is not None else None)


def convert(part_id, hub_id, src_dir, out_dir, *, split, text_column, id_column, lang_label, url_column=None, filters=(), meta_drop=(), heldout_names=(), max_text_bytes=0, revision=None):
    """Write the part and its claim; returns the claim."""
    if split not in SPLITS:
        raise Stop(f"--split must be one of {', '.join(SPLITS)}")
    pack, sep, name = part_id.partition("--")
    # a sub-part (stream_v1 make-queue --split-bytes: --rg<first>-<last>) or a byte piece (--piece-bytes: --pc<NNNNNN>) of a big file: the raw file is
    # <stem>__rg<first>-<last>.parquet or <stem>__pc<NNNNNN><ext> (stream_v1.subpart_name, piece_name: no dot before rg or pc)
    mark = re.search(r"--(rg\d{4}-\d{4}|pc\d{6})$", name)
    if mark:
        name = name[: mark.start()]
    hub_path = name.replace("__", "/")
    if not sep or not pack or not hub_path:
        raise Stop(f"part {part_id!r}: expected <pack>--<Hub path with / as __>")
    file_name = hub_path.rsplit("/", 1)[-1]
    suffix, _ = file_format(file_name)
    _, flat = file_format(name)
    if mark:
        stem = file_name[: -len(suffix)]
        file_name = f"{stem}__{mark.group(1)}{suffix}"
        flat = f"{flat}__{mark.group(1)}"
        if mark.group(1).startswith("pc") and suffix not in (".jsonl", ".txt"):
            raise Stop(f"part {part_id!r}: byte pieces exist only for .jsonl and .txt files")
    if any(h and h in file_name for h in heldout_names):
        split = "heldout"
    rel = f"{split}/{pack}/part-{flat}.parquet"
    src = Path(src_dir) / file_name
    if not src.is_file():
        raise Stop(f"{src}: not there")
    text_steps = [] if text_column == COMMIT_MODE else parse_path(text_column)
    id_steps = None if id_column == NO_ID else parse_path(id_column)
    url_steps = parse_path(url_column) if url_column else None
    flt = [parse_filter(f) for f in filters]
    top_text = text_steps[0][0] if text_steps else None
    dest = Path(out_dir) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    seen, n_rows, n_read, n_filtered, n_repeated, n_long = set(), 0, 0, 0, 0, 0
    try:
        with pq.ParquetWriter(dest, SCHEMA) as writer:
            cols = {c: [] for c in COLUMNS}

            def flush():
                if cols["doc_id"]:
                    writer.write_table(pa.table({c: pa.array(cols[c], pa.string()) for c in COLUMNS}))
                    for c in COLUMNS:
                        cols[c].clear()
            for i, row in enumerate(iter_rows(src, suffix)):
                n_read += 1
                where = f"{file_name}: row {i}"
                if not keeps(row, flt, where):
                    n_filtered += 1
                    continue
                base = {k: v for k, v in row.items() if k != top_text and k not in meta_drop}
                for text, ident, url, element, element_index in documents(row, i, text_steps, text_column, id_steps, id_column, url_steps, url_column, where):
                    if max_text_bytes and len(text.encode("utf-8")) > max_text_bytes:
                        n_long += 1
                        continue
                    doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                    if doc_id in seen:
                        n_repeated += 1
                        continue
                    seen.add(doc_id)
                    meta = dict(base, _id=ident, _row=i, _part=hub_path)
                    if mark:  # the piece this row was read from: _row restarts in every piece, so (_part, piece, _row) is the source row (audit V2, PA-003)
                        if mark.group(1).startswith("rg"):
                            meta["_row_groups"] = [int(mark.group(1)[2:6]), int(mark.group(1)[7:11])]   # the key hub_to_part_v1 writes
                        else:
                            meta["_piece"] = mark.group(1)
                    if element_index is not None:   # the element of the row's list: with _row it names the source element
                        meta["_element_index"] = element_index
                    if isinstance(element, dict):
                        meta["_element"] = {k: v for k, v in element.items() if text_steps[-1][0] != k}
                    cols["doc_id"].append(doc_id)
                    cols["pack_id"].append(pack)
                    cols["source"].append(f"{hub_id} | {hub_path}")
                    cols["lang_label"].append(lang_label)
                    cols["url"].append(None if url is None else str(url))
                    cols["text"].append(text)
                    cols["meta"].append(json.dumps(meta, ensure_ascii=False, default=str))
                    n_rows += 1
                if len(cols["doc_id"]) >= BATCH_ROWS:
                    flush()
            flush()
    except BaseException:
        dest.unlink(missing_ok=True)  # no half-written part
        raise
    claim = {"schema": "part-claim-v1", "part": rel, "sha256": sha256_of(dest), "bytes": dest.stat().st_size, "rows": n_rows,
             "source_rows": n_read, "filtered_rows": n_filtered, "repeated_rows": n_repeated, "too_long_rows": n_long,
             "hub_id": hub_id, "revision": revision or os.environ.get("AXIOM_SOURCE_REVISION") or None,
             "settings": {"format": suffix, "split": split, "text_column": text_column, "id_column": id_column, "lang_label": lang_label,
                          "url_column": url_column, "filters": list(filters), "meta_drop": list(meta_drop), "heldout_names": list(heldout_names), "max_text_bytes": max_text_bytes}}
    (Path(out_dir) / "claim.json").write_text(json.dumps(claim, indent=1) + "\n", encoding="utf-8")
    return claim


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, help="stream_v1's part id: <pack>--<Hub path with / as __>")
    ap.add_argument("--hub-id", required=True, help="the Hub dataset, for the source column (HuggingFaceFW/fineweb-edu)")
    ap.add_argument("--split", required=True, choices=SPLITS, help="train or heldout")
    ap.add_argument("--text-column", required=True, help="the text: a column, a dotted path, or a path with one [] list (files[].content)")
    ap.add_argument("--id-column", required=True, help="the source's own id (same path rules); - for none")
    ap.add_argument("--lang-label", required=True, help="the lang_label column (en, python, ...)")
    ap.add_argument("--url-column", help="optional: the url column; else the url is empty")
    ap.add_argument("--filter", dest="filters", action="append", default=[], help="optional, repeatable: COLUMN=VALUE or COLUMN!=VALUE")
    ap.add_argument("--meta-drop", dest="meta_drop", action="append", default=[], help="optional, repeatable: a top-level column left out of meta")
    ap.add_argument("--heldout-name", dest="heldout_names", action="append", default=[], help="optional, repeatable: a file name holding this text goes to heldout")
    ap.add_argument("--max-text-bytes", dest="max_text_bytes", type=int, default=0, help="optional: leave out a longer document, counted in the claim")
    ap.add_argument("--in", dest="src", required=True, help="the folder with the downloaded file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", help="the Hub revision of the file (default: $AXIOM_SOURCE_REVISION, which stream_v1 sets), kept in the claim")
    a = ap.parse_args(argv)
    try:
        claim = convert(a.part, a.hub_id, a.src, a.out, split=a.split, text_column=a.text_column, id_column=a.id_column,
                        lang_label=a.lang_label, url_column=a.url_column, filters=a.filters, meta_drop=a.meta_drop, heldout_names=a.heldout_names, max_text_bytes=a.max_text_bytes, revision=a.revision)
    except (ValueError, OSError) as e:
        print(f"general_to_part_v1: {e}", file=sys.stderr)
        return 1
    print(json.dumps(claim, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
