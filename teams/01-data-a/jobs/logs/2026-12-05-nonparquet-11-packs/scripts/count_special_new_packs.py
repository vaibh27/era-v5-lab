r"""Special-token text in a sample of the 8 packs of this PR that #1474 did not read.

TSAI, 5 Dec 2026, 17:19 IST: before a pack is downloaded or tokenized, count the documents that hold any of the 356
special texts and post the number in the PR; a pack with the think or tool-call tags in more than 0.1% of its documents
goes to TSAI before the run.

The packs: IndicCorpV2 pa, as, ne, mai, gom, doi and brx (one .txt file each; a document is one non-empty line, TSAI
5 Dec) and sci-pes2o (22 .json.gz files; a document is a record, and its text is the "text" field). #1474 read the other
3 packs of this PR (code-opc-annealing, code-swallow-code-v2, math-swallow-math-v2).

The sample is streamed from the Hub at the pinned revisions of teams/02-data-b/supply/source_list_v1_files*.csv. No file
is downloaded whole, apart from a .txt file of 16 MB or less, which is read whole and counted in full:
- a larger .txt file: 4 windows, starting at 0, 1/4, 1/2 and 3/4 of the file; each takes the first 2,000 documents
  that start in it (HTTP range requests, 4 MB at a time; a line cut by the window's start or end is dropped);
- a .json.gz file: its first 2,000 records (gzip cannot be entered mid-file), for every file of the pack.
A file is used only when the Hub's size for it equals the source list's bytes.

Each document is checked for the literal text of every special added token of the release tokenizer (356), as #1472
does. A .json.gz record's other string fields are checked too and reported apart (`fields_with_special`), as #1474 does;
only "text" is the document. The documents that hold one are encoded as the shard writer encodes them
(add_special_tokens=False, special tokens split), and the special ids they give are recorded. Counts, positions and ids
only: no text is written. Batched: a window's documents are one Arrow array, matched with one regex call; only the
documents that hold a special text are looked at one by one (at most 20 encoded per window).

    S=teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts
    python3 -I $S/count_special_new_packs.py <out dir> --plan     # what is read; reads nothing
    python3 -I $S/count_special_new_packs.py <out dir>
    python3 -I $S/count_special_new_packs.py <out dir> --self-check --sample-v0 <sample v0 dir>   # control.json

The positive controls: --self-check runs known strings through both readers; --sample-v0 recounts tokenizer sample v0's
86 files (<pack>/<folder>/*.parquet), where #1472 found 10 documents. Both must match, or a count of 0 means nothing.
Run from the repository root. One JSON per window or file in <out dir> (a stopped run resumes), and summary.json.
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pj

PACKS = ["ind-pa-indiccorp", "ind-as-indiccorp", "ind-ne-indiccorp", "ind-mai-indiccorp", "ind-gom-indiccorp",
         "ind-doi-indiccorp", "ind-brx-indiccorp", "sci-pes2o"]
SUPPLY = "teams/02-data-b/supply/source_list_v1_files*.csv"
TOKENIZER = "teams/03-tokenizer/release/tokenizer.json"
DOCS, WINDOWS = 2000, 4           # documents per window or file; windows per larger .txt file
STEP, WHOLE = 4 << 20, 16 << 20    # bytes per range request; a .txt file up to this size is read whole
REASONING = re.compile("think|tool")  # the think and tool-call tags among the special texts (TSAI's 0.1% line)
HEADERS = {"User-Agent": "era-v5-lab-count-special"}


def files_of(packs):
    """{pack: [file]}: each file's hub id, pinned revision, path, bytes and URL, from Team 2's file lists."""
    out, seen = {p: [] for p in packs}, set()
    for name in sorted(glob.glob(SUPPLY)):
        with open(name, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["pack_id"] in out and (r["pack_id"], r["path"]) not in seen:
                    seen.add((r["pack_id"], r["path"]))
                    out[r["pack_id"]].append({"hub_id": r["hub_id"], "revision": r["revision"], "path": r["path"],
                                              "bytes": int(r["bytes"]), "url": r["url"].strip()})
    return {p: sorted(fl, key=lambda f: f["path"]) for p, fl in out.items()}


def plan(packs):
    """[(pack, file, how, window start, key)]: what is read."""
    out = []
    for p, fl in files_of(packs).items():
        for f in fl:
            name = f"{p}__{f['path'].replace('/', '__')}"
            if not f["path"].endswith(".txt"):
                out.append((p, f, "head", 0, f"{name}__head"))
            elif f["bytes"] <= WHOLE:
                out.append((p, f, "whole", 0, f"{name}__whole"))
            else:
                out += [(p, f, "window", f["bytes"] * w // WINDOWS, f"{name}__w{w}") for w in range(WINDOWS)]
    return out


def get(f, start=None, end=None):
    """The Hub's response for a file (bytes start..end when given), once its size there equals the source list's."""
    h = dict(HEADERS, **({"Range": f"bytes={start}-{end}"} if start is not None else {}))
    r = urllib.request.urlopen(urllib.request.Request(f["url"], headers=h), timeout=120)
    if start is not None and r.status != 206:
        r.close()
        raise ValueError(f"no range support: HTTP {r.status}")
    total = int(r.headers["Content-Range"].rsplit("/", 1)[1]) if start is not None else int(r.headers["Content-Length"])
    if total != f["bytes"]:
        r.close()
        raise ValueError(f"the Hub has {total} bytes, the source list {f['bytes']}")
    return r


def lines_of(data):
    """The non-empty lines of UTF-8 bytes as one Arrow array (blank lines are separators only)."""
    lines = pc.list_flatten(pc.split_pattern(pa.array([data.decode("utf-8")], pa.large_string()), "\n"))
    lines = pc.utf8_rtrim(lines, characters="\r")
    return lines.filter(pc.greater(pc.utf8_length(lines), 0))


def read_txt(f, start, whole):
    """(documents, record): a .txt window's first DOCS documents, or every document of a small file."""
    size, buf, pos, sha = f["bytes"], bytearray(), start, hashlib.sha256()
    while True:
        end = size if whole else min(pos + STEP, size)
        with get(f, pos, end - 1) as r:
            data = r.read()
        if len(data) != end - pos:
            raise ValueError(f"read {len(data)} bytes of {end - pos}")
        sha.update(data)
        buf += data
        pos = end
        nl = buf.find(b"\n")
        if start > 0 and nl < 0 and pos < size:
            continue                                        # the line cut by the window's start goes on
        cut = 0 if start == 0 else (nl + 1 if nl >= 0 else len(buf))
        last = len(buf) if pos == size else buf.rfind(b"\n") + 1
        docs = lines_of(bytes(buf[cut:max(cut, last)]))
        if pos == size or (not whole and len(docs) >= DOCS):
            break
    docs = docs if whole else docs[:DOCS]
    return docs, {"bytes_read": [start, pos], "sha256_of_bytes_read": sha.hexdigest()}


def read_gz(f):
    """(table, record): the first DOCS records of a .json.gz file, streamed and stopped there."""
    d, raw, out, n, sha = zlib.decompressobj(31), 0, bytearray(), 0, hashlib.sha256()
    with get(f) as r:
        while n < DOCS:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            raw += len(chunk)
            sha.update(chunk)
            piece = d.decompress(chunk)
            while d.eof and d.unused_data:                  # a file of several gzip members
                rest, d = d.unused_data, zlib.decompressobj(31)
                piece += d.decompress(rest)
            out += piece
            n += piece.count(b"\n")
    last = len(out) if raw == f["bytes"] else out.rfind(b"\n") + 1
    t = pj.read_json(io.BytesIO(bytes(out[:last])), read_options=pj.ReadOptions(block_size=64 << 20))
    return t.slice(0, DOCS), {"bytes_read": [0, raw], "sha256_of_bytes_read": sha.hexdigest()}


def count(texts, special, pattern, reasoning, tok):
    """Documents with a special text, per tag, with a think or tool-call tag, and the ids of the affected ones."""
    hit = pc.fill_null(pc.match_substring_regex(texts, pattern), False)
    idx = pc.indices_nonzero(hit)
    sub = texts.take(idx)
    per_tag, n_reasoning, affected = {}, 0, []
    if len(sub):
        # per tag: a loop over the 356 tags, each one call over the affected documents
        per_tag = {c: k for c in special if (k := pc.sum(pc.match_substring(sub, c)).as_py())}
        n_reasoning = pc.sum(pc.fill_null(pc.match_substring_regex(sub, reasoning), False)).as_py()
        ids = set(special.values())
        encs = tok.encode_batch(sub.slice(0, 20).to_pylist(), add_special_tokens=False)  # at most 20 a window
        affected = [{"doc": i, "special_ids_in_encoding": sorted(set(e.ids) & ids)}
                    for i, e in zip(idx.slice(0, 20).to_pylist(), encs)]
        affected += [{"doc": i} for i in idx.slice(20, 30).to_pylist()]
    return {"docs": len(texts), "docs_without_text": texts.null_count, "docs_with_special": len(sub),
            "docs_with_think_or_tool_tags": n_reasoning, "per_tag": per_tag, "affected": affected}


# Positive controls: a count of 0 is a result only if the same code finds the tags where they are.
CHECK = [("plain text, no tag: नमस्ते", []), ("a <think> b </think> c", [128512, 128601]),
         ("<tool_call> x", [130174]), ("end <|endoftext|> pad <|pad|>", [130726, 130822]),
         ("a < think > b: not a tag", [])]
CHECK_TAGS = {"<think>": 1, "</think>": 1, "<tool_call>": 1, "<|endoftext|>": 1, "<|pad|>": 1}  # ids: #1470, #1472
V0 = {"docs": 1444766, "docs_with_special": 10, "docs_with_think_or_tool_tags": 0,  # #1472, on the same 86 files
      "by_pack": {"code-python": 9, "cadj-notebooks": 1}, "per_tag": {"<|endoftext|>": 10, "<|pad|>": 2}}


def self_check(special, pattern, reasoning, tok):
    """Known strings through both readers (.txt lines and .json.gz records): 3 of 5 hold a special text, 2 a think or
    tool-call tag, with the special ids #1470 and #1472 give."""
    want = {"docs": 5, "docs_with_special": 3, "docs_with_think_or_tool_tags": 2, "per_tag": CHECK_TAGS,
            "affected": [{"doc": i, "special_ids_in_encoding": ids} for i, (_, ids) in enumerate(CHECK) if ids]}
    txt = lines_of("\n\n".join(t for t, _ in CHECK).encode("utf-8"))
    jsl = pj.read_json(io.BytesIO("\n".join(json.dumps({"id": str(i), "text": t}) for i, (t, _) in enumerate(CHECK))
                                  .encode("utf-8"))).column("text").combine_chunks()
    got = {"txt": count(txt, special, pattern, reasoning, tok), "json": count(jsl, special, pattern, reasoning, tok)}
    ok = all({k: g[k] for k in want} == want for g in got.values())
    return {"pass": ok, "want": want, "got": got}


def sample_v0(packs_dir, special, pattern, reasoning, tok):
    """The 86 files of tokenizer sample v0 (<pack>/<folder>/*.parquet), where #1472 found 10 documents."""
    import pyarrow.parquet as pq
    got = {"files": 0, "docs": 0, "docs_with_special": 0, "docs_with_think_or_tool_tags": 0, "by_pack": {},
           "per_tag": {}}
    for f in sorted(Path(packs_dir).glob("*/*/*.parquet")):
        got["files"] += 1
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):                    # a loop over row groups, not documents
            r = count(pf.read_row_group(g, columns=["text"]).column("text").combine_chunks(),
                      special, pattern, reasoning, tok)
            for k in ("docs", "docs_with_special", "docs_with_think_or_tool_tags"):
                got[k] += r[k]
            if r["docs_with_special"]:
                pack = f.parent.parent.name
                got["by_pack"][pack] = got["by_pack"].get(pack, 0) + r["docs_with_special"]
            for c, k in r["per_tag"].items():
                got["per_tag"][c] = got["per_tag"].get(c, 0) + k
    ok = got["files"] == 86 and all(got[k] == v for k, v in V0.items())
    return {"pass": ok, "want": dict(V0, files=86), "got": got}


def run_one(job, special, pattern, reasoning, tok, out):
    p, f, how, start, key = job
    res = out / f"{key}.json"
    if res.exists():
        return json.loads(res.read_text())
    rec = {"pack": p, "hub_id": f["hub_id"], "revision": f["revision"], "path": f["path"], "file_bytes": f["bytes"],
           "read": how, "window_start": start}
    for attempt in (1, 2, 3):
        t0 = time.time()
        try:
            if how == "head":
                t, info = read_gz(f)
                texts = t.column("text").combine_chunks()
                fields = {}
                for name in t.column_names:                 # the other string fields, reported apart (as #1474)
                    col = t.column(name).combine_chunks()
                    if name != "text" and str(col.type) in ("string", "large_string"):
                        k = pc.sum(pc.fill_null(pc.match_substring_regex(col, pattern), False)).as_py()
                        if k:
                            fields[name] = k
                info["fields_seen"] = t.column_names
                info["fields_with_special"] = fields
            else:
                texts, info = read_txt(f, start, how == "whole")
            rec.update(info, **count(texts, special, pattern, reasoning, tok), seconds=round(time.time() - t0, 1))
            break
        except Exception as e:                              # network or format: tried again, then reported, not guessed
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"{key}: try {attempt}: {rec['error']}", flush=True)
    if "docs" not in rec:
        return rec
    rec.pop("error", None)
    res.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(f"{key}: {rec['docs']} docs, {rec['docs_with_special']} with a special text "
          f"({rec['docs_with_think_or_tool_tags']} think/tool), {rec['seconds']} s", flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--plan", action="store_true", help="print what is read, and read nothing")
    ap.add_argument("--jobs", type=int, default=4, help="windows or files read at once")
    ap.add_argument("--self-check", action="store_true", help="positive control: known strings, both readers")
    ap.add_argument("--sample-v0", metavar="DIR", help="positive control: sample v0's 86 files, #1472's 10 documents")
    a = ap.parse_args(argv)
    jobs = plan(PACKS)
    if a.plan:
        for p in PACKS:
            mine = [j for j in jobs if j[0] == p]
            files = {j[1]["path"]: j[1]["bytes"] for j in mine}
            print(f"{p}: {len(files)} file(s), {sum(files.values()) / 1e9:.3f} GB in full")
            for _, f, how, start, key in mine:
                what = {"whole": "the whole file", "head": f"the first {DOCS} records",
                        "window": f"the first {DOCS} documents from byte {start:,}"}[how]
                print(f"  {f['hub_id']}@{f['revision'][:12]}/{f['path']}: {what}")
        print(f"{len(jobs)} reads in all")
        return 0
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    special = {t.content: i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    pattern = "|".join(re.escape(c) for c in sorted(special, key=len, reverse=True))
    reasoning = "|".join(re.escape(c) for c in sorted(special, key=len, reverse=True) if REASONING.search(c))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.self_check or a.sample_v0:
        res = {}
        if a.self_check:
            res["self_check"] = self_check(special, pattern, reasoning, tok)
        if a.sample_v0:
            res["sample_v0"] = sample_v0(a.sample_v0, special, pattern, reasoning, tok)
        res["wall_seconds"] = round(time.time() - t0, 1)
        (out / "control.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        for k, r in res.items():
            if k != "wall_seconds":
                print(f"{k}: {'PASS' if r['pass'] else 'FAIL'}", json.dumps(r["got"], ensure_ascii=False)[:600])
        print(f"{res['wall_seconds']} s wall")
        return 0 if all(r["pass"] for k, r in res.items() if k != "wall_seconds") else 1
    with ThreadPoolExecutor(a.jobs) as pool:
        recs = list(pool.map(lambda j: run_one(j, special, pattern, reasoning, tok, out), jobs))
    failed = [r for r in recs if "docs" not in r]
    packs = {}
    for p in PACKS:
        mine = [r for r in recs if r["pack"] == p and "docs" in r]
        docs = sum(r["docs"] for r in mine)
        reas = sum(r["docs_with_think_or_tool_tags"] for r in mine)
        tags = {}
        for r in mine:
            for c, k in r["per_tag"].items():
                tags[c] = tags.get(c, 0) + k
        spans = sorted((r["path"], r["bytes_read"][0], r["bytes_read"][1]) for r in mine if r["read"] == "window")
        overlap = any(x[0] == y[0] and x[2] > y[1] for x, y in zip(spans, spans[1:]))
        packs[p] = {"reads": len(mine), "reads_failed": sum(r["pack"] == p for r in failed), "docs": docs,
                    "docs_with_special": sum(r["docs_with_special"] for r in mine),
                    "docs_with_think_or_tool_tags": reas,
                    "think_or_tool_share_pct": round(100 * reas / docs, 4) if docs else None,
                    "over_0_1_pct": (100 * reas / docs > 0.1) if docs else None, "per_tag": tags,
                    "whole_file_counted": all(r["read"] == "whole" for r in mine) and bool(mine),
                    "windows_overlap": overlap,
                    "bytes_read": sum(r["bytes_read"][1] - r["bytes_read"][0] for r in mine)}
    summary = {"tokenizer": TOKENIZER, "tokenizer_sha256": hashlib.sha256(Path(TOKENIZER).read_bytes()).hexdigest(),
               "special_texts": len(special), "think_or_tool_tags": sorted(c for c in special if REASONING.search(c)),
               "docs_per_read": DOCS, "windows_per_txt": WINDOWS, "whole_txt_up_to_bytes": WHOLE,
               "wall_seconds": round(time.time() - t0, 1), "packs": packs,
               "failed": [{"pack": r["pack"], "path": r["path"], "window_start": r["window_start"], "error": r["error"]}
                          for r in failed]}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"{'pack':20s} {'reads':>5s} {'docs':>7s} {'special':>7s} {'think/tool':>10s} {'share %':>8s} over 0.1%")
    for p, s in packs.items():
        print(f"{p:20s} {s['reads']:5d} {s['docs']:7d} {s['docs_with_special']:7d} "
              f"{s['docs_with_think_or_tool_tags']:10d} {s['think_or_tool_share_pct']!s:>8s} {s['over_0_1_pct']}")
    print(f"{len(recs) - len(failed)} of {len(recs)} reads done, {summary['wall_seconds']} s wall")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
