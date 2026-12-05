"""T04 task 3, step 2: how often words in production text fall into raw bytes under p1536, by language, and which words and characters.

Text: ai4bharat/IndicCorpV2 (a production source; TSAI measured its .txt format on 5 Dec), pinned revision, one .txt file per
language. Two ranges of --bytes each per file, one at the start and one at the middle, read with HTTP range requests; the text stays
in memory and only counts are kept. Following TSAI's ruling of 5 Dec, a document is one non-empty line; a range is trimmed to whole
lines (the first line of a middle range and the last line of every range are dropped, since a range cut can split them).

Each token gets its kind from step 1 (partial_ids.py, from the exact bytes in the KE2 raw table). A character "falls into raw bytes"
when no token holds it whole: its bytes are spread over two or more tokens. For each such character the script records why:

  bytes    every token holding part of it is a lone byte or a fragment: the tokenizer wrote the character as raw bytes
  space    a token holding its first bytes also holds the space before it (a merge of the space with the start of a character),
           and the rest of the character is left as raw bytes
  chars    a token holding part of it also holds whole letters or signs (a merge that crosses a character boundary inside a word)

A word is a run of non-space characters; it "falls into raw bytes" when one of its characters does. Words are counted per cause
(a word can have several), and per language with their most frequent examples.

The script also records, for every range, whether the range cut fell inside a line and inside a character (the byte-range pieces of
the data run cut big files the same way).

    python teams/04-ke2/raw_bytes/words_in_bytes.py --tokenizer teams/03-tokenizer/release/tokenizer.json --json teams/04-ke2/raw_bytes/results/words_in_bytes_indiccorpv2.json
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from partial_ids import P1536_SHA, TABLES, classify, load_table, row, sha256_file, split_partial  # noqa: E402

REPO = "ai4bharat/IndicCorpV2"
REVISION = "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f"
# The run's Indic languages (source_list_v1.csv, corpus v1 and proposed), and English for contrast. hi-3.txt is the file TSAI measured.
FILES = {
    "as": "as.txt", "bn": "bn.txt", "gom": "gom.txt", "gu": "gu.txt", "hi": "hi-3.txt", "kn": "kn.txt", "mai": "mai.txt",
    "ml": "ml.txt", "mr": "mr.txt", "ne": "ne.txt", "or": "or.txt", "pa": "pa.txt", "sa": "sa.txt", "ta": "ta.txt",
    "te": "te.txt", "en": "en.txt",
}
BYTE_KINDS = {"lone_lead", "lone_cont", "lone_never", "fragment"}
CAUSES = ("bytes", "space", "chars")
WORD = re.compile(r"\S+")


def token_causes(raw_table: Path) -> dict[int, tuple[str, str]]:
    """id -> (kind, cause) for every partial id: cause "bytes" for a lone byte or fragment, "space" for a cut token whose whole
    characters are only whitespace, "chars" for a cut token that also holds whole letters or signs."""
    rows, lens, meta = load_table(raw_table)
    if meta.get("tokenizer_sha256") != P1536_SHA:
        raise SystemExit("raw table is not for p1536")
    out = {}
    for i in range(rows.shape[0]):
        raw = row(rows, lens, i)
        k = classify(raw)
        if k == "whole":
            continue
        if k in BYTE_KINDS:
            out[i] = (k, "bytes")
        else:
            middle = split_partial(raw)[1]
            out[i] = (k, "space" if middle.isspace() else "chars")
    return out


def split_positions(kind: str, s: int, e: int) -> list[int]:
    """Character positions a partial token holds only part of: all of its span for a lone byte or fragment, the last character
    for a cut tail, the first for a cut head."""
    if kind in BYTE_KINDS:
        return list(range(s, e))
    out = []
    if kind in ("cut_head", "cut_both"):
        out.append(s)
    if kind in ("cut_tail", "cut_both"):
        out.append(e - 1)
    return out


def url(path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{path}"


def file_size(path: str) -> int:
    req = urllib.request.Request(url(path), method="HEAD", headers={"User-Agent": "ke2-raw-bytes-sampler"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("x-linked-size") or r.headers["Content-Length"])


def fetch_range(path: str, start: int, n: int) -> bytes:
    req = urllib.request.Request(url(path), headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "ke2-raw-bytes-sampler"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise SystemExit(f"{path}: expected HTTP 206 for a range request, got {r.status}")
                data = r.read()
            if len(data) != n:
                raise SystemExit(f"{path}: asked for {n} bytes at {start}, got {len(data)}")
            return data
        except (TimeoutError, ConnectionError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def is_char_start(b: int) -> bool:
    return not (0x80 <= b <= 0xBF)


def trim_to_lines(data: bytes, at_file_start: bool) -> tuple[list[str], dict]:
    """Whole lines of a range, and where the range's two cuts fell.

    A file can itself start inside a character: IndicCorpV2's hi-1/hi-2/hi-3.txt are byte splits of one file, and hi-3.txt starts
    with the last byte of a character whose first two bytes end hi-2.txt. Such a first line is a fragment and is dropped too."""
    edge = {
        "start_mid_line": not at_file_start and data[:1] != b"\n",
        "start_mid_char": not is_char_start(data[0]),
        "end_mid_line": not data.endswith(b"\n"),
        "end_mid_char": False,
    }
    lead = len(data) - 1
    while lead >= 0 and not is_char_start(data[lead]):
        lead -= 1  # the last character start in the range
    if lead >= 0 and data[lead] >= 0x80:
        n = 2 if data[lead] < 0xE0 else 3 if data[lead] < 0xF0 else 4
        edge["end_mid_char"] = len(data) - lead < n
    first = 0 if at_file_start and not edge["start_mid_char"] else data.index(b"\n") + 1
    last = data.rindex(b"\n")
    lines = [ln for ln in data[first:last].decode("utf-8").split("\n") if ln.strip()]
    return lines, edge


def word_index(line: str) -> tuple[list[int], list[int]]:
    starts, ends = [], []
    for m in WORD.finditer(line):
        starts.append(m.start())
        ends.append(m.end())
    return starts, ends


def measure_lines(lines: list[str], tok, causes: dict[int, tuple[str, str]], top: int) -> dict:
    n_words = n_tokens = n_partial = 0
    split_words = 0
    words_with = Counter()            # words with at least one split character of each cause
    tokens_in = Counter()             # tokens of whole and of split words
    words_in = Counter()
    split_chars = Counter()           # split character occurrences, by cause
    top_words = {c: Counter() for c in CAUSES}
    top_chars = {c: Counter() for c in CAUSES}
    for enc, line in zip(tok.encode_batch(lines, add_special_tokens=False), lines, strict=True):
        starts, ends = word_index(line)
        n_words += len(starts)
        cover: dict[int, set[str]] = {}
        tok_word = Counter()
        for tid, (s, e) in zip(enc.ids, enc.offsets, strict=True):
            n_tokens += 1
            kc = causes.get(tid)
            if kc:
                n_partial += 1
                for p in split_positions(kc[0], s, e):
                    cover.setdefault(p, set()).add(kc[1])
            while s < e and line[s].isspace():
                s += 1
            if s < e:
                w = bisect.bisect_right(starts, s) - 1
                if w >= 0 and s < ends[w]:
                    tok_word[w] += 1
        word_causes: dict[int, set[str]] = {}
        for p, cs in cover.items():
            cause = "chars" if "chars" in cs else "space" if "space" in cs else "bytes"
            split_chars[cause] += 1
            top_chars[cause][line[p]] += 1
            w = bisect.bisect_right(starts, p) - 1
            if w >= 0 and p < ends[w]:
                word_causes.setdefault(w, set()).add(cause)
        for w in range(len(starts)):
            cs = word_causes.get(w)
            group = "split" if cs else "whole"
            words_in[group] += 1
            tokens_in[group] += tok_word[w]
            if cs:
                split_words += 1
                word = line[starts[w]:ends[w]]
                for c in cs:
                    words_with[c] += 1
                main = "bytes" if "bytes" in cs else "chars" if "chars" in cs else "space"
                top_words[main][word] += 1

    def char_row(ch: str, c: int) -> dict:
        return {"char": ch, "code_point": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, f"U+{ord(ch):04X}"), "count": c}

    return {
        "lines": len(lines), "words": n_words, "tokens": n_tokens,
        "partial_tokens": n_partial, "partial_token_share": n_partial / n_tokens if n_tokens else 0.0,
        "split_words": split_words, "split_word_share": split_words / n_words if n_words else 0.0,
        "words_with_cause": {c: words_with[c] for c in CAUSES},
        "word_share_with_cause": {c: words_with[c] / n_words for c in CAUSES} if n_words else {},
        "split_chars_by_cause": {c: split_chars[c] for c in CAUSES},
        "tokens_per_word": {g: tokens_in[g] / words_in[g] for g in words_in if words_in[g]},
        "top_words_by_cause": {c: top_words[c].most_common(top) for c in CAUSES},
        "top_chars_by_cause": {c: [char_row(ch, n) for ch, n in top_chars[c].most_common(top)] for c in CAUSES},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="p1536 tokenizer.json (sha256 e6b93a93...)")
    ap.add_argument("--raw-table", default=str(TABLES / "raw_table_P32.npz"))
    ap.add_argument("--langs", default=",".join(FILES))
    ap.add_argument("--bytes", type=int, default=1 << 20, help="bytes per range (two ranges per file)")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer

    tpath = Path(a.tokenizer)
    if hashlib.sha256(tpath.read_bytes()).hexdigest() != P1536_SHA:
        raise SystemExit("tokenizer is not p1536 (sha256 e6b93a93...)")
    tok = Tokenizer.from_file(str(tpath))
    causes = token_causes(Path(a.raw_table))
    per_lang = {}
    for lang in a.langs.split(","):
        path = FILES[lang]
        size = file_size(path)
        ranges = []
        lines: list[str] = []
        for start in (0, size // 2):
            data = fetch_range(path, start, a.bytes)
            got, edge = trim_to_lines(data, at_file_start=start == 0)
            ranges.append({"start": start, "bytes": len(data), "lines": len(got), **edge})
            lines += got
            del data
        m = measure_lines(lines, tok, causes, a.top)
        del lines
        per_lang[lang] = {"file": f"data/{path}", "file_bytes": size, "ranges": ranges, **m}
        ws = m["word_share_with_cause"]
        print(f"{lang:4s} lines {m['lines']:6d} words {m['words']:7d} | partial tokens {m['partial_token_share'] * 100:6.3f}% | "
              f"split words {m['split_word_share'] * 100:6.3f}% (bytes {ws['bytes'] * 100:.3f}%, space {ws['space'] * 100:.3f}%, "
              f"chars {ws['chars'] * 100:.3f}%)", flush=True)

    rep = {
        "what": "words of IndicCorpV2 text that fall into raw bytes under p1536, per language",
        "tokenizer_sha256": P1536_SHA,
        "raw_table": {"file": Path(a.raw_table).name, "file_sha256": sha256_file(Path(a.raw_table))},
        "source": {"repo": REPO, "revision": REVISION, "bytes_per_range": a.bytes, "ranges_per_file": 2,
                   "document": "one non-empty line (TSAI ruling, 5 Dec)", "text_kept": "none; counts only"},
        "partial_ids": len(causes),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "tokenizers": __import__("tokenizers").__version__},
        "per_language": per_lang,
    }
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
