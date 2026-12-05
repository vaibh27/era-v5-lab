"""T04 task 3, step 1: which p1536 ids are only part of a character, and how often the tokenizer's own training text uses them.

A token "falls into raw bytes" when its exact bytes are not valid UTF-8 on their own: the tokenizer had no merge for the whole
character, so it wrote the character as single-byte or cut pieces (Team 3 calls this byte fallback). This script reads the KE2
raw byte table (the exact bytes of every id, the table KAS reads) and classifies every id:

  whole        valid UTF-8 (whole characters)
  lone_lead    one byte, a UTF-8 lead byte (0xC2..0xF4): the start of a character
  lone_cont    one byte, a continuation byte (0x80..0xBF)
  lone_never   one byte that is never valid in UTF-8 (0xC0, 0xC1, 0xF5..0xFF)
  fragment     several bytes, no complete character inside (for example 2 of a character's 3 bytes)
  cut_tail     whole characters, then the first bytes of one more character
  cut_head     the last bytes of a character, then whole characters
  cut_both     both

For each partial id it records the script its bytes point at (``ke2.script_class``, the lead-byte hint), the script of the whole
characters inside it, how `decode([id])` treats it (the decode table replaces the bytes with U+FFFD, so ids collide there; the raw
table keeps them apart), and its count on the tokenizer's own training text (Team 3's p1536 counts, 144M tokens, 15 files).

    python teams/04-ke2/raw_bytes/partial_ids.py --json teams/04-ke2/raw_bytes/results/partial_ids_p1536.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TEAM = Path(__file__).resolve().parents[1]
LAB = TEAM.parents[1]
sys.path.insert(0, str(TEAM / "src"))
from ke2.script_class import script_class  # noqa: E402

P1536_SHA = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
TABLES = TEAM / "results" / "tables" / "p1536-s0"
COUNTS = LAB / "teams" / "03-tokenizer" / "counts"
KINDS = ("lone_lead", "lone_cont", "lone_never", "fragment", "cut_tail", "cut_head", "cut_both")
UFFFD = "�".encode()


def utf8_len(lead: int) -> int:
    """Length of the UTF-8 sequence a lead byte starts; 0 for a continuation or never-valid byte."""
    if lead < 0x80:
        return 1
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0


def split_partial(raw: bytes) -> tuple[int, str, int]:
    """(cut bytes at the head, the valid middle as text, cut bytes at the tail) of a byte string that is not valid UTF-8.

    Head: leading continuation bytes (the end of a character that started in the previous token). Tail: a lead byte at the end whose
    sequence is not finished. Raises ValueError if anything else is invalid (a never-valid byte inside a longer token)."""
    head = 0
    while head < len(raw) and 0x80 <= raw[head] <= 0xBF:
        head += 1
    rest = raw[head:]
    tail = 0
    for back in range(1, min(4, len(rest)) + 1):
        b = rest[-back]
        if 0x80 <= b <= 0xBF:
            continue
        n = utf8_len(b)
        if n > back:  # a lead byte whose sequence runs past the end of the token
            tail = back
        break
    middle = rest[: len(rest) - tail] if tail else rest
    return head, middle.decode("utf-8"), tail  # strict: raises on anything else


def classify(raw: bytes) -> str:
    try:
        raw.decode("utf-8")
        return "whole"
    except UnicodeDecodeError:
        pass
    if len(raw) == 1:
        n = utf8_len(raw[0])
        return "lone_lead" if n > 1 else ("lone_cont" if 0x80 <= raw[0] <= 0xBF else "lone_never")
    head, middle, tail = split_partial(raw)
    if not middle:
        return "fragment"
    return "cut_both" if head and tail else ("cut_head" if head else "cut_tail")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_table(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    z = np.load(path)
    meta = {k: z[k].item() for k in ("kind", "pos_dim", "tokenizer_sha256", "table_sha256", "n_truncated") if k in z.files}
    return z["bytes"], z["lengths"], meta


def row(rows: np.ndarray, lens: np.ndarray, i: int) -> bytes:
    return bytes(rows[i, : int(lens[i])])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-table", default=str(TABLES / "raw_table_P32.npz"))
    ap.add_argument("--decode-table", default=str(TABLES / "decode_table_P32.npz"))
    ap.add_argument("--counts", default=str(COUNTS / "p1536_counts.json"))
    ap.add_argument("--counts-by-source", default=str(COUNTS / "p1536_counts_by_source.json"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    raw_rows, raw_lens, raw_meta = load_table(Path(a.raw_table))
    dec_rows, dec_lens, dec_meta = load_table(Path(a.decode_table))
    for meta, name in ((raw_meta, "raw"), (dec_meta, "decode")):
        if meta.get("tokenizer_sha256") != P1536_SHA:
            raise SystemExit(f"{name} table is not for p1536 ({meta.get('tokenizer_sha256')})")
        if meta.get("n_truncated", 0) != 0:
            raise SystemExit(f"{name} table truncates rows; the classification needs exact bytes")
    counts = json.loads(Path(a.counts).read_text(encoding="utf-8"))
    by_source = json.loads(Path(a.counts_by_source).read_text(encoding="utf-8"))
    if counts["tokenizer_sha256"] != P1536_SHA or by_source["tokenizer_sha256"] != P1536_SHA:
        raise SystemExit("counts are not for p1536")
    total = counts["total"]
    special = set(counts["special_ids"])
    V = raw_rows.shape[0]

    dec_seen = Counter(row(dec_rows, dec_lens, i) for i in range(V))
    raw_unique = len({row(raw_rows, raw_lens, i) for i in range(V)})
    ids = []
    for i in range(V):
        raw = row(raw_rows, raw_lens, i)
        kind = "whole" if i in special else classify(raw)
        if kind == "whole":
            continue
        head, middle, tail = (0, "", 0) if kind.startswith("lone") else split_partial(raw)
        dec = row(dec_rows, dec_lens, i)
        ids.append({
            "id": i, "hex": raw.hex(" "), "bytes": len(raw), "kind": kind,
            "points_at": script_class(raw, detail=True).split("[", 1)[-1].rstrip("]"),
            "whole_chars": middle, "whole_chars_script": script_class(middle.encode()) if middle else None,
            "cut_head_bytes": head, "cut_tail_bytes": tail,
            "decode_has_ufffd": UFFFD in dec, "decode_collides": dec_seen[dec] > 1,
            "train_count": total[i],
        })

    part = {d["id"] for d in ids}
    all_tokens = sum(total)
    part_tokens = sum(d["train_count"] for d in ids)
    per_source = {}
    for src, cnt in by_source["by_source"].items():
        n = sum(cnt.values())
        p = sum(c for k, c in cnt.items() if int(k) in part)
        per_source[src] = {"tokens": n, "partial_tokens": p, "partial_share": p / n if n else 0.0}

    rep = {
        "what": "p1536 ids whose exact bytes are only part of a character (not valid UTF-8 alone), and their use in training text",
        "tokenizer_sha256": P1536_SHA,
        "raw_table": {"file": Path(a.raw_table).name, "file_sha256": sha256_file(Path(a.raw_table)), **raw_meta},
        "decode_table": {"file": Path(a.decode_table).name, "file_sha256": sha256_file(Path(a.decode_table)), **dec_meta},
        "counts": {"file": Path(a.counts).name, "file_sha256": sha256_file(Path(a.counts)), "tokens": all_tokens,
                   "sources": len(by_source["by_source"])},
        "vocab": V, "special_ids": len(special),
        "partial_ids": len(ids),
        "by_kind": {k: sum(1 for d in ids if d["kind"] == k) for k in KINDS},
        "by_points_at": dict(Counter(d["points_at"] for d in ids).most_common()),
        "whole_chars_script_of_cut_ids": dict(Counter(d["whole_chars_script"] for d in ids if d["whole_chars_script"]).most_common()),
        "decode_table_effect": {"partial_ids_with_ufffd": sum(d["decode_has_ufffd"] for d in ids),
                         "partial_ids_colliding": sum(d["decode_collides"] for d in ids),
                         "unique_rows": len(dec_seen)},
        "raw_table_unique_rows": raw_unique,
        "train_text": {"partial_tokens": part_tokens, "all_tokens": all_tokens, "partial_share": part_tokens / all_tokens,
                       "partial_ids_never_used": sum(1 for d in ids if d["train_count"] == 0),
                       "per_source": per_source},
        "top_partial_ids_by_train_count": sorted(ids, key=lambda d: -d["train_count"])[: a.top],
        "ids": ids,
    }
    short = {k: v for k, v in rep.items() if k not in ("ids", "top_partial_ids_by_train_count")}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
