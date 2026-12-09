#!/usr/bin/env python3
"""text_to_part_v1.py - stream_v1's first stage for a byte piece of a plain text file (.txt or .jsonl): the piece becomes one part with the week-1 pack columns,
which Team 1's clean_job.py --claim cleans. The piece is what stream_v1 extracted: {in}/<file name of the piece>, and {in}/piece.json (source path, piece index, byte range).

    python -I teams/02-data-b/pipeline/text_to_part_v1.py --part {part} --hub-id ai4bharat/IndicCorpV2 --lang hi --in {in} --out {out}   [--text-field text]

{part} is the piece's part id, <pack>--<source path with / as __>--pc<NNNNNN>, for example ind-hi-indiccorp--data__hi-3.txt--pc000012.
Documents: .txt: one document per NON-EMPTY line (measured on IndicCorpV2: every text line is followed by one blank line; blank lines are separators and are dropped).
.jsonl: one document per line, the text from --text-field (default "text"); every other field goes to meta. A line that is not valid JSON or has no text stops the stage.
Identical texts inside one piece: only the first is kept (clean_job.py stops on a repeated doc_id, and doc_id is the hash of the text); the count goes to stdout as dropped_repeated_lines (claim.json stays a plain part-claim-v1). Repeats across pieces are global dedup's job.
Written:
  {out}/train/<pack>/part-<stem>__pcNNNNNN.parquet, one row per document in file order, columns doc_id (first 16 hex of the sha256 of the text, as in the week-1 packs), pack_id, source
  ("<hub id> | <source file>"), lang_label (--lang), url (empty for a .txt, the field "url" of a .jsonl row if it has one), text (byte for byte, no newline), meta (JSON: for a .txt
  "_part" source path, "_piece" index, "_line" the line number inside the piece (1 based, blank lines counted), "_offset" the byte offset of the line in the SOURCE file; for a .jsonl the
  row's other fields plus the same four keys)
  {out}/claim.json, the part-claim-v1 that clean_job.py --claim checks: part, sha256, bytes, rows.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

COLUMNS = ["doc_id", "pack_id", "source", "lang_label", "url", "text", "meta"]
PIECE = re.compile(r"--pc(\d{6})$")


def convert(part_id, hub_id, lang, src_dir, out_dir, text_field="text", split="train"):
    pack, sep, name = part_id.partition("--")
    m = PIECE.search(name)
    if not sep or not m:
        raise ValueError(f"part {part_id!r}: expected <pack>--<path with / as __>--pc<NNNNNN>")
    idx = int(m.group(1)); source_path = name[:m.start()].replace("__", "/")
    stem0, ext = os.path.splitext(Path(source_path).name)
    if ext not in (".txt", ".jsonl"):
        raise ValueError(f"part {part_id!r}: a piece of a .txt or .jsonl file expected, not {ext!r}")
    file_name = f"{stem0}__pc{idx:06d}{ext}"
    info = json.loads((Path(src_dir) / "piece.json").read_text(encoding="utf-8")) if (Path(src_dir) / "piece.json").exists() else {}
    base = int(info.get("start", 0))
    data = (Path(src_dir) / file_name).read_bytes()
    cols = {c: [] for c in COLUMNS}
    seen, dropped = set(), 0
    off = 0
    for ln, raw in enumerate(data.split(b"\n"), 1):
        line_off = base + off
        off += len(raw) + 1
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if not raw.strip():
            continue
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"{file_name}: line {ln}: not UTF-8 ({e})") from None
        meta = {}
        url = ""
        if ext == ".jsonl":
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"{file_name}: line {ln}: not valid JSON") from None
            if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
                raise ValueError(f"{file_name}: line {ln}: no text in field {text_field!r}")
            text = row[text_field]
            meta = {k: v for k, v in row.items() if k != text_field}
            url = row.get("url") if isinstance(row.get("url"), str) else ""
        else:
            text = line
        if not text.strip():
            continue
        did = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        if did in seen:
            dropped += 1
            continue
        seen.add(did)
        cols["doc_id"].append(did)
        cols["pack_id"].append(pack)
        cols["source"].append(f"{hub_id} | {source_path}")
        cols["lang_label"].append(lang)
        cols["url"].append(url)
        cols["text"].append(text)
        cols["meta"].append(json.dumps(dict(meta, _part=source_path, _piece=idx, _line=ln, _offset=line_off), ensure_ascii=False, default=str))
    rel = f"{split}/{pack}/part-{stem0}__pc{idx:06d}.parquet"
    dest = Path(out_dir) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({c: pa.array(cols[c], pa.string()) for c in COLUMNS}), dest)
    claim = {"schema": "part-claim-v1", "part": rel, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "bytes": dest.stat().st_size, "rows": len(cols["text"])}
    (Path(out_dir) / "claim.json").write_text(json.dumps(claim, indent=1) + "\n", encoding="utf-8")
    return dict(claim, dropped_repeated_lines=dropped)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True); ap.add_argument("--hub-id", required=True); ap.add_argument("--lang", required=True, help="the lang_label of every row (for IndicCorpV2 hi: hi)")
    ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--text-field", default="text"); ap.add_argument("--split", default="train", choices=["train", "heldout"])
    a = ap.parse_args(argv)
    try:
        claim = convert(a.part, a.hub_id, a.lang, a.src, a.out, a.text_field, a.split)
    except (ValueError, OSError) as e:
        print(f"text_to_part_v1: {e}", file=sys.stderr)
        return 1
    print(json.dumps(claim, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
