r"""Special-token text in a SAMPLE of packs that are not downloaded yet (TSAI, 5 Dec, after Team 3's #1470 finding).

For each pack it takes files from Team 2's file lists (source_list_v1_files*.csv: the pinned Hub revision and path),
spread evenly over the pack's list, and reads only the first documents of each, streamed from the Hub, never the whole
file: Parquet row groups until --docs documents, JSON lines (.jsonl; .json.gz / .jsonl.gz through gzip; .jsonl.zst /
.json.zst through zstd, pyarrow's codec) until --docs lines, or, in a .txt file (IndicCorpV2: one document per non-empty
line, TSAI 5 Dec), the first --docs documents of each of 4 windows that start at 0, 1/4, 1/2 and 3/4 of the file, so a
pack of one large file is not read at its start only. Every string field of a JSON line is read; in Parquet, the `text`
column (or every string column when there is none); a .txt document is its line, as `text`. A file the file list does
not place on the Hub (HPLT's, on data.hplt-project.org) is streamed from its URL in the list, once the server's size for
it equals the list's bytes.

A line a reader cannot parse (not JSON, or not UTF-8) fails its file loudly: the record's status is "error", with the
line number (the byte offset in a .txt window), it is not retried as a network error is, and the run exits 1. A file
of a format there is no reader for fails the same way.

Two different measurements, kept apart in the output:
  * literal count (every document read): documents whose fields hold the literal text of any special added token of
    the release tokenizer, per token and per field (`docs_with_special`, `per_tag`, `fields`);
  * encoding check (the first --encode-max affected documents a file only): each field that holds a tag is encoded as
    the shard writer does (add_special_tokens=False, special tokens split) and the special ids it gives are recorded
    (`encoding_checked`, `encoding_confirmed`, `encoded`).
Per field, documents are also counted as nonempty, empty (whitespace only), null or missing, so a converter's field
mapping can be checked; `--field PACK=FIELD` names the field the converter takes (default `text`), and the summary
gives that field's own counts. IDs, counts and field names only: no text is written.

    python teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <out dir> --plan
    python teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <out dir> \
        --evidence teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/special_tags_reasoning_packs.json

Rule (TSAI, 5 Dec): whoever opens the PR that adds a pack runs this count and posts the numbers in that PR; Team 1
reviews them. The three NVIDIA packs (GATED) are not in the default list until TSAI says they can be counted.

Run from the repository root, logged in to the Hub (`hf auth login`); a file the account cannot read is reported as
"no access", not guessed. --plan prints the files and their full sizes and reads nothing. One JSON per file
in <out dir>. A rerun reuses a file's result only if it was read and was made with the same revision, tokenizer sha256,
--docs and --encode-max; a failure (no access, network error, a line it cannot parse) is always tried again. summary.json
gathers the files of this run's plan only; --evidence writes the complete evidence JSON (summary plus every file's
record, no timings).
"""
import argparse, csv, gzip, hashlib, io, json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

PACKS = ["code-opc-annealing", "code-swallow-code-v2", "math-swallow-math-v2"]
# Not in the count list (TSAI, 5 Dec): gated; access is held by TSAI, who will say when they can be counted.
GATED = ["code-nemotron-code-v2", "code-nemotron-cc-code", "math-nemotron-cc-math"]
SUPPLY = Path("teams/02-data-b/supply")
TOKENIZER = Path("teams/03-tokenizer/release/tokenizer.json")
FORMAT = 5          # format 4 readers plus exact document counts for think/tool-call text
REASONING_TAGS = {"<think>", "</think>", "<|think_begin|>", "<|think_end|>", "<|think|>", "<|/think|>",
                  "<tool_call>", "</tool_call>", "<|tool_call|>", "<|/tool_call|>"}
TXT_WINDOWS = 4     # a .txt file is read in this many windows, spread evenly over it
OFF_HUB = {}        # (hub_id, path) -> URL, for the files the file lists place outside the Hub (filled by plan)


class ParseError(ValueError):
    """A line a reader cannot parse, or a file it has no reader for: the file fails at once, without a retry."""


def plan(packs, per_pack, file_list=None):
    """{pack: [(hub_id, revision, path, bytes)]}: per pack, per_pack files spread evenly over its file list (sorted by
    path, so over its subsets in proportion), first and last included. A file whose URL in the list is not on the Hub
    is noted in OFF_HUB, to be read from that URL."""
    files = defaultdict(set)
    OFF_HUB.clear()
    lists = [file_list] if file_list else sorted(SUPPLY.glob("source_list_v1_files*.csv"))
    for f in lists:
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["pack_id"] in packs:
                    files[r["pack_id"]].add((r["hub_id"], r["revision"], r["path"], int(r["bytes"] or 0)))
                    url = (r.get("url") or "").strip()
                    if url and not url.startswith("https://huggingface.co/"):
                        OFF_HUB[(r["hub_id"], r["path"])] = url
    out = {}
    for p in packs:
        fl = sorted(files[p], key=lambda x: x[2])
        k = min(per_pack, len(fl))
        out[p] = [fl[i] for i in dict.fromkeys(round(j * (len(fl) - 1) / max(k - 1, 1)) for j in range(k))]
    return out


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (int, float)):      # numbers and booleans are values, not empty
        yield str(v)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


def docs_of_parquet(fh, limit, *, all_fields=False):
    """Yields {field: str or None} a document (None: null)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(fh)
    names = [f.name for f in pf.schema_arrow if str(f.type) in ("string", "large_string")]
    cols = pf.schema_arrow.names if all_fields else ["text"] if "text" in names else names
    n = 0
    for batch in pf.iter_batches(batch_size=min(limit, 256), columns=cols):
        for row in batch.to_pylist():
            yield {k: (None if v is None else "\n".join(strings(v))) for k, v in row.items()}
            n += 1
            if n >= limit:
                return


def docs_of_jsonl(fh, limit):
    """Yields {field: str or None} a JSON line (None: null; nested values joined; a field absent from the line is
    absent from the dict). A line that is not UTF-8 or not JSON raises ParseError with its line number."""
    n = 0
    for i, raw in enumerate(fh, 1):
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ParseError(f"line {i}: not UTF-8") from None
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            raise ParseError(f"line {i}: not JSON ({getattr(e, 'msg', e)})") from None
        if not isinstance(rec, dict):
            rec = {"": rec}
        yield {k: (None if v is None else "\n".join(strings(v))) for k, v in rec.items()}
        n += 1
        if n >= limit:
            return


def docs_of_jsonl_gz(fh, limit):
    """A .json.gz or .jsonl.gz file: JSON lines through gzip, decompressed only as far as the documents read."""
    with gzip.GzipFile(fileobj=fh) as g:
        yield from docs_of_jsonl(g, limit)


class _ArrowRaw(io.RawIOBase):
    """A pyarrow input stream as a Python raw stream, so it can be buffered and read line by line."""
    def __init__(self, stream):
        self.stream = stream

    def readable(self):
        return True

    def readinto(self, b):
        data = self.stream.read(len(b))
        b[:len(data)] = data
        return len(data)


def docs_of_jsonl_zst(fh, limit):
    """A .jsonl.zst or .json.zst file (HPLT): JSON lines through zstd, pyarrow's codec, decompressed only as far as the
    documents read."""
    import pyarrow as pa
    with pa.CompressedInputStream(pa.PythonFile(fh, mode="r"), "zstd") as z:
        yield from docs_of_jsonl(io.BufferedReader(_ArrowRaw(z), 1 << 20), limit)


def docs_of_txt(fh, limit, windows=TXT_WINDOWS):
    """Yields {"text": line} for a .txt file's documents, one a non-empty line (IndicCorpV2; blank lines separate).
    The file is read in `windows` windows starting at 0, 1/w, 2/w ... of its size: each gives the first `limit`
    documents that start in it, and stops at the next window's start, so no document is read twice. A window that
    starts inside a line leaves that line to the window before. A line that is not UTF-8 raises ParseError with its
    byte offset."""
    size = fh.seek(0, io.SEEK_END)
    for w in range(windows):
        start, end = size * w // windows, size * (w + 1) // windows
        fh.seek(max(start - 1, 0))
        if start and fh.read(1) != b"\n":
            fh.readline()                               # the rest of the line the window starts in
        n = 0
        while n < limit and fh.tell() < end:
            at, raw = fh.tell(), fh.readline()
            if not raw:
                break
            try:
                line = raw.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError:
                raise ParseError(f"byte {at}: not UTF-8") from None
            if line.strip():
                yield {"text": line}
                n += 1


def reader_of(path):
    """The reader for a file of this name; a format without one fails loudly instead of being read as JSON lines."""
    if path.endswith(".parquet"):
        return docs_of_parquet
    if path.endswith((".json.gz", ".jsonl.gz")):
        return docs_of_jsonl_gz
    if path.endswith((".json.zst", ".jsonl.zst")):
        return docs_of_jsonl_zst
    if path.endswith((".jsonl", ".json")):
        return docs_of_jsonl
    if path.endswith(".txt"):
        return docs_of_txt
    raise ParseError(f"no reader for this format ({path.rsplit('/', 1)[-1]})")


def short_error(e):
    """The error's type and first line, without the Hub's per-request ids, so reruns give the same record."""
    msg = re.sub(r"\s*\(Request ID:[^)]*\)", "", str(e)).strip().splitlines()
    return f"{type(e).__name__}: {msg[0][:200] if msg else ''}"


def measure(fh, reader, docs, pattern, special, tok, encode_max):
    """One file's record: literal counts over every document read, field presence, and the encoding check of the
    first encode_max affected documents."""
    ids_of = set(special.values())
    n, per_tag, state, with_special = 0, Counter(), defaultdict(Counter), Counter()
    affected, encoded, reasoning = [], [], 0
    for fields in reader(fh, docs):
        n += 1
        for k, v in fields.items():
            state[k]["null" if v is None else "empty" if not v.strip() else "nonempty"] += 1
        hits = {k: sorted(c for c in special if c in v) for k, v in fields.items() if v and pattern.search(v)}
        if not hits:
            continue
        with_special.update(hits.keys())
        tags = set().union(*map(set, hits.values()))
        per_tag.update(tags)
        reasoning += bool(tags & REASONING_TAGS)
        affected.append(n)
        if len(encoded) < encode_max:
            encoded.append({"doc": n, "tags": hits,
                            "special_ids": {k: sorted({i for i in tok.encode(fields[k], add_special_tokens=False).ids
                                                       if i in ids_of}) for k in hits}})
    fields = {k: {"nonempty": c["nonempty"], "empty": c["empty"], "null": c["null"],
                  "missing": n - sum(c.values()), "docs_with_special": with_special[k]} for k, c in sorted(state.items())}
    return {"status": "read", "docs": n, "docs_with_special": len(affected), "per_tag": dict(sorted(per_tag.items())),
            "docs_with_think_or_tool_call": reasoning, "fields": fields, "affected_docs": affected, "encoding_checked": len(encoded),
            "encoding_confirmed": sum(1 for e in encoded if any(e["special_ids"].values())), "encoded": encoded}


def open_url(url, size):
    """A file outside the Hub, streamed from its URL in the file list, once the server's size for it equals the list's
    bytes (the list gives no git revision for it)."""
    import urllib.request
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "era-v5-lab-sample-special"}),
                               timeout=120)
    got = int(r.headers.get("Content-Length") or -1)
    if size and got != size:
        r.close()
        raise ValueError(f"the server has {got} bytes for this file, the source list {size}")
    return r


def read_file(fs, hub, rev, path, args, size=0, *, all_parquet_fields=False):
    """Opens and measures one file, one retry after a network error; access refusals and lines a reader cannot parse
    are not retried in the run. A file in OFF_HUB is opened from its URL, every other file on the Hub."""
    for attempt in (1, 2):
        try:
            reader = reader_of(path)
            if reader is docs_of_parquet and all_parquet_fields:
                from functools import partial
                reader = partial(reader, all_fields=True)
            url = OFF_HUB.get((hub, path))
            opened = open_url(url, size) if url else fs.open(f"datasets/{hub}@{rev}/{path}", "rb", block_size=4 << 20)
            with opened as fh:
                return measure(fh, reader, *args)
        except ParseError as e:     # the file fails loudly, with its line
            return {"status": "error", "error": f"ParseError: {e}"}
        except Exception as e:      # gated without access, missing file, network: reported, not guessed
            denied = any(s in str(e) for s in ("401", "403", "gated", "Gated", "Unauthorized"))
            if denied or attempt == 2:
                return {"status": "no access" if denied else "error", "error": short_error(e)}
            time.sleep(5)


def pack_summary(rs, field):
    read = [r for r in rs if r["status"] == "read"]
    tags, fields = Counter(), defaultdict(Counter)
    for r in read:
        tags.update(r["per_tag"])
        for k, c in r["fields"].items():
            fields[k].update(c)
    docs = sum(r["docs"] for r in read)
    for k in list(fields):          # a field some files have and others lack: missing in the others' documents
        fields[k]["missing"] += sum(r["docs"] for r in read if k not in r["fields"])
    s = {"files": len(rs), "files_read": len(read), "not_read": {r["path"]: r["status"] for r in rs if r["status"] != "read"},
         "docs": docs, "docs_with_special": sum(r["docs_with_special"] for r in read), "per_tag": dict(sorted(tags.items())),
         "docs_with_think_or_tool_call": sum(r["docs_with_think_or_tool_call"] for r in read),
         "encoding_checked": sum(r["encoding_checked"] for r in read),
         "encoding_confirmed": sum(r["encoding_confirmed"] for r in read),
         "fields": {k: dict(c) for k, c in sorted(fields.items())}, "converter_field": field}
    if read:
        c = fields[field] if field in fields else Counter()
        s["converter_field_counts"] = {"docs": docs, "nonempty": c["nonempty"],
                                       "empty_null_or_missing": docs - c["nonempty"],
                                       "docs_with_special": c["docs_with_special"]}
    return s


def main(argv=None, fs=None, *, tokenizer_path=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--packs", nargs="+", default=PACKS)
    ap.add_argument("--file-list", type=Path, help="reviewed file-list CSV for a pack outside the supply lists")
    ap.add_argument("--files-per-pack", type=int, default=4)
    ap.add_argument("--docs", type=int, default=2000, help="documents read from the start of each file")
    ap.add_argument("--encode-max", type=int, default=20, help="affected documents a file that are encoded")
    ap.add_argument("--field", action="append", default=[], metavar="PACK=FIELD",
                    help="the field the pack's converter takes (default text)")
    ap.add_argument("--all-parquet-fields", action="store_true", help="scan all Parquet fields, including nested fields")
    ap.add_argument("--evidence", help="also write the complete evidence JSON here")
    ap.add_argument("--plan", action="store_true", help="print the files and read nothing")
    a = ap.parse_args(argv)
    if a.docs <= 0 or a.files_per_pack <= 0 or a.encode_max < 0:
        ap.error("positive --docs and --files-per-pack and nonnegative --encode-max required")
    conv = {p: "text" for p in a.packs}
    conv.update(dict(f.split("=", 1) for f in a.field))
    files = plan(a.packs, a.files_per_pack, a.file_list) if a.file_list else plan(a.packs, a.files_per_pack)
    for p in a.packs:
        print(f"{p}: {len(files[p])} files")
        for hub, rev, path, size in files[p]:
            what = (f"the first {a.docs} documents of each of {TXT_WINDOWS} windows" if path.endswith(".txt") else
                    f"only the first {a.docs} documents")
            where = "; not on the Hub: from its URL" if (hub, path) in OFF_HUB else ""
            print(f"  {hub}@{rev[:12]}/{path} ({size / 1e9:.2f} GB in full; {what} are read{where})")
    if a.plan:
        return 0
    from tokenizers import Tokenizer
    if fs is None:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
    tokenizer_path = tokenizer_path or TOKENIZER
    tok_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(tokenizer_path))
    special = {t.content: i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    pattern = re.compile("|".join(re.escape(c) for c in sorted(special, key=len, reverse=True)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {p: [] for p in a.packs}
    for p in a.packs:
        for hub, rev, path, size in files[p]:
            key = {"format": FORMAT, "revision": rev, "tokenizer_sha256": tok_sha, "docs": a.docs, "encode_max": a.encode_max}
            if path.endswith(".txt"):
                key["txt_windows"] = TXT_WINDOWS        # documents a window: --docs; windows a file: this
            if a.all_parquet_fields and path.lower().endswith(".parquet"):
                key["all_parquet_fields"] = True
            url = OFF_HUB.get((hub, path))
            if url:
                key["off_hub_url_sha256"] = hashlib.sha256(url.encode("utf-8")).hexdigest()
            res = out / f"{p}__{path.replace('/', '__')}.json"
            old = json.loads(res.read_text(encoding="utf-8")) if res.exists() else None
            if (old and old.get("status") == "read" and old.get("key") == key
                    and (old.get("hub_id"), old.get("path"), old.get("file_bytes")) == (hub, path, size)):
                rows[p].append(old)
                continue
            t0 = time.time()
            rec = {"pack": p, "hub_id": hub, "revision": rev, "path": path, "file_bytes": size, "key": key}
            rec.update(read_file(fs, hub, rev, path, (a.docs, pattern, special, tok, a.encode_max), size,
                                 all_parquet_fields=a.all_parquet_fields))
            rec["seconds"] = round(time.time() - t0, 1)
            res.write_text(json.dumps(rec), encoding="utf-8")
            rows[p].append(rec)
            print(p, path, rec["status"], rec.get("docs"), rec.get("docs_with_special"), rec.get("per_tag"), flush=True)
    summary = {"tokenizer": TOKENIZER.as_posix(), "tokenizer_sha256": tok_sha, "special_added_tokens": len(special),
               "files_per_pack": a.files_per_pack, "docs_per_file": a.docs, "encode_max": a.encode_max,
               "packs": {p: pack_summary(rows[p], conv[p]) for p in a.packs}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if a.evidence:
        recs = [{k: v for k, v in r.items() if k != "seconds"} for p in a.packs for r in rows[p]]
        evidence = dict(summary, files=sorted(recs, key=lambda r: (r["pack"], r["path"])))
        Path(a.evidence).write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")
    for p, s in summary["packs"].items():
        share = f"{100 * s['docs_with_special'] / s['docs']:.2f}%" if s["docs"] else "-"
        line = (f"{p}: {s['docs_with_special']} of {s['docs']} documents ({share}) hold a special text, in "
                f"{s['files_read']} of {s['files']} files; {s['per_tag']}; encoding checked {s['encoding_checked']}, "
                f"confirmed {s['encoding_confirmed']}")
        line += f"; think/tool-call {s['docs_with_think_or_tool_call']} documents"
        if "converter_field_counts" in s:
            c = s["converter_field_counts"]
            line += (f"; field {s['converter_field']}: nonempty {c['nonempty']}, empty/null/missing "
                     f"{c['empty_null_or_missing']}, with a special text {c['docs_with_special']}")
        print(line + (f"; not read: {s['not_read']}" if s["not_read"] else ""))
    failed = [(p, r["path"], r["error"]) for p in a.packs for r in rows[p] if r["status"] == "error"]
    for p, path, err in failed:                 # loud: each failed file, its line, and a non-zero exit
        print(f"FAILED {p} {path}: {err}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
