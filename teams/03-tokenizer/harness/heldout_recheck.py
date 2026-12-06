"""T03 closure item 2: held-out set and chat-template recheck against the production tokenizer. CPU only.

Held-out set: Team 5's heldout_v1 (teams/05-architecture/heldout_v1/data/heldout_v1.jsonl, the fixed text every model
is scored on in bits per byte). Its text is frozen; ids made from it with an older tokenizer (C3, v0) are not valid for
p1536, so this re-encodes it with the production tokenizer and checks every document:

  - the files are the frozen ones: heldout_v1.jsonl and heldout_v1_sources.jsonl against heldout_v1/data/SHA256SUMS
    (ids, order and text_sha256 as Team 5 and Team 9 check them), the tokenizer against release/SHA256SUMS
  - decode(encode(text)) == p1536's normalized text, two ways: tokenizers' decode and the production byte table
    (v5.data.tokenizer_p1536.token_bytes when era-v5-review-team-03 is on PYTHONPATH, else an identical local copy)
  - plain text never makes a special id (the 356 ids in release/special_slots.json); every id < vocab size
  - new ids: the p1536 ids of every document, written as one uint32 little-endian file plus an offsets file, with
    their sha256. Encoded twice (one by one, then in a batch): the two sha256 must be equal (determinism).
  - per slice: docs, raw bytes, normalized bytes, docs changed by the normalizer, tokens, bytes per token, failures;
    compared field by field with Team 9's p1536 rows (teams/09-evaluation/results/metric_v1/tokenizer_units.json).
    Every difference is listed.

Chat-template recheck: the copies of the chat template (release/tokenizer_config.json, Team 10's chat_template.jinja,
Team 12's tokenizer/chat_template.jinja) must be byte-identical, and the R3 round trip (harness/chat_roundtrip.py, 39
cases: render -> encode -> decode -> parse) must pass on the same tokenizer.

Bytes: raw bytes are the UTF-8 bytes of the stored (NFC) text, the bits-per-byte denominator (TheAdmin, 28 Nov);
normalized bytes are after p1536's normalizer (NFC, Malayalam chillu, Bengali/Gurmukhi nukta join).

Run:  python teams/03-tokenizer/harness/heldout_recheck.py [--tokenizer PATH] [--out-dir DIR] [--json FILE]
      (PATH defaults to $V5_TOKENIZER, else teams/03-tokenizer/release/tokenizer.json)
Needs: tokenizers, jinja2, numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAM3 = HERE.parent
REPO = TEAM3.parents[1]
RELEASE = TEAM3 / "release"
HELDOUT_DIR = REPO / "teams" / "05-architecture" / "heldout_v1" / "data"
TEAM9_UNITS = REPO / "teams" / "09-evaluation" / "results" / "metric_v1" / "tokenizer_units.json"
TEAM12_TEMPLATE = REPO / "teams" / "12-quantization" / "tokenizer" / "chat_template.jinja"
COMPARE_FIELDS = ("docs", "raw_bytes", "normalized_bytes", "docs_changed_by_normalizer", "tokens",
                  "round_trip_failures")

_spec = importlib.util.spec_from_file_location("g3_chat_roundtrip", HERE / "chat_roundtrip.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["g3_chat_roundtrip"] = cr
_spec.loader.exec_module(cr)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def pinned(sums: Path, name: str) -> str:
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*").endswith(name):
            return parts[0]
    raise ValueError(f"{name} not listed in {sums}")


def read_heldout():
    """Documents and their slices, checked like Team 5 / Team 9 do."""
    heldout, sources = HELDOUT_DIR / "heldout_v1.jsonl", HELDOUT_DIR / "heldout_v1_sources.jsonl"
    for f in (heldout, sources):
        want = pinned(HELDOUT_DIR / "SHA256SUMS", f.name)
        if sha256_file(f) != want:
            raise ValueError(f"{f.name}: sha256 {sha256_file(f)[:12]}… != SHA256SUMS {want[:12]}…")
    docs = [json.loads(x) for x in heldout.read_text(encoding="utf-8").splitlines()]
    meta = [json.loads(x) for x in sources.read_text(encoding="utf-8").splitlines()]
    if [d["id"] for d in docs] != [m["id"] for m in meta]:
        raise ValueError("heldout and sources ids differ or are out of order")
    for d, m in zip(docs, meta):
        if sha256_bytes(d["text"].encode("utf-8")) != m["text_sha256"]:
            raise ValueError(f"{d['id']}: text_sha256 does not match the sources file")
    return docs, [m["slice"] for m in meta], sha256_file(heldout)


def special_ids() -> set:
    slots = json.loads((RELEASE / "special_slots.json").read_text(encoding="utf-8"))
    ids = {t["id"] for t in slots["tokens"]}
    if len(ids) != slots["special_count"]:
        raise ValueError(f"special_slots.json lists {len(ids)} ids, special_count says {slots['special_count']}")
    return ids


def encode_all(tok, texts, batch: bool):
    if batch:
        return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    return [tok.encode(t, add_special_tokens=False).ids for t in texts]


def ids_blob(all_ids) -> tuple[bytes, list]:
    flat = np.concatenate([np.asarray(x, dtype="<u4") for x in all_ids]) if all_ids else np.zeros(0, "<u4")
    offsets, start = [], 0
    for x in all_ids:
        offsets.append((start, len(x)))
        start += len(x)
    return flat.tobytes(), offsets


def team9_rows() -> dict:
    if not TEAM9_UNITS.exists():
        return {}
    d = json.loads(TEAM9_UNITS.read_text(encoding="utf-8"))
    return {r["slice"]: r for r in d["rows"] if r["tokenizer"] == "p1536"}, d.get("heldout_sha256"), \
        d["tokenizer_sha256"].get("p1536")


def recheck_heldout(tok_path: Path, out_dir: Path | None) -> dict:
    tok = cr._tokenizer(str(tok_path))                       # refuses a tokenizer not pinned in release/SHA256SUMS
    table, table_src = cr._byte_table(str(tok_path))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    specials = special_ids()
    norm = tok.normalizer.normalize_str if tok.normalizer is not None else (lambda s: s)
    docs, slices, heldout_sha = read_heldout()
    texts = [d["text"] for d in docs]

    ids1 = encode_all(tok, texts, batch=False)
    blob1, offsets = ids_blob(ids1)
    blob2, _ = ids_blob(encode_all(tok, texts, batch=True))
    sha1, sha2 = sha256_bytes(blob1), sha256_bytes(blob2)

    rows = defaultdict(lambda: defaultdict(int))
    failures = []
    for d, sl, ids in zip(docs, slices, ids1):
        text = d["text"]
        n = norm(text)
        r = rows[sl]
        r["docs"] += 1
        r["raw_bytes"] += len(text.encode("utf-8"))
        r["normalized_bytes"] += len(n.encode("utf-8"))
        r["docs_changed_by_normalizer"] += int(n != text)
        r["tokens"] += len(ids)
        bad = []
        if tok.decode(ids) != n:                               # Team 9's rule (skip_special_tokens default)
            bad.append("tokenizers decode != normalized text")
            r["round_trip_failures"] += 1
        try:
            if b"".join(table[i] for i in ids).decode("utf-8") != n:
                bad.append("token_bytes decode != normalized text")
        except (UnicodeDecodeError, IndexError) as e:
            bad.append(f"token_bytes decode failed: {type(e).__name__}")
        if any(i in specials for i in ids):
            bad.append(f"special id in plain text: {sorted({i for i in ids if i in specials})[:5]}")
        if ids and max(ids) >= vocab:
            bad.append(f"id {max(ids)} >= vocab {vocab}")
        if bad:
            r["docs_failing"] += 1
            failures.append({"id": d["id"], "slice": sl, "problems": bad})

    totals = defaultdict(int)
    for r in rows.values():
        for k, v in r.items():
            totals[k] += v
    for r in list(rows.values()) + [totals]:
        r["bytes_per_token"] = round(r["raw_bytes"] / r["tokens"], 4) if r["tokens"] else 0.0

    ref = team9_rows()
    diffs = []
    ref_rows, ref_heldout, ref_tok = ref if ref else ({}, None, None)
    if ref:
        if ref_heldout != heldout_sha:
            diffs.append(f"Team 9 measured heldout {str(ref_heldout)[:12]}…, this is {heldout_sha[:12]}…")
        if ref_tok != sha256_file(tok_path):
            diffs.append(f"Team 9 measured tokenizer {str(ref_tok)[:12]}…, this is {sha256_file(tok_path)[:12]}…")
        for sl in sorted(set(rows) | set(ref_rows)):
            for f in COMPARE_FIELDS:
                a = rows[sl].get(f, 0) if sl in rows else None
                b = ref_rows[sl].get(f, 0) if sl in ref_rows else None
                if a != b:
                    diffs.append(f"{sl}.{f}: here {a}, Team 9 {b}")

    out = {
        "tokenizer": {"path": str(tok_path), "sha256": sha256_file(tok_path), "vocab": vocab},
        "byte_table": table_src,
        "heldout": {"file": "teams/05-architecture/heldout_v1/data/heldout_v1.jsonl", "sha256": heldout_sha,
                    "docs": len(docs)},
        "new_ids": {"format": "uint32 little-endian, documents in file order, no BOS/EOS; offsets per doc",
                    "tokens": len(blob1) // 4, "sha256": sha1,
                    "offsets_sha256": sha256_bytes(json.dumps([[d["id"], s, n] for d, (s, n) in zip(docs, offsets)],
                                                              separators=(",", ":")).encode())},
        "determinism": {"one_by_one_sha256": sha1, "batch_sha256": sha2, "equal": sha1 == sha2},
        "rows": {k: dict(v) for k, v in sorted(rows.items())},
        "totals": dict(totals),
        "failures": failures,
        "team9_reference": "teams/09-evaluation/results/metric_v1/tokenizer_units.json" if ref else None,
        "differences_from_team9": diffs,
    }
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "heldout_v1.p1536.u32").write_bytes(blob1)
        (out_dir / "heldout_v1.p1536.offsets.json").write_text(
            json.dumps([[d["id"], s, n] for d, (s, n) in zip(docs, offsets)], separators=(",", ":")),
            encoding="utf-8")
        out["new_ids"]["written_to"] = str(out_dir)
    return out


def recheck_chat(tok_path: Path) -> dict:
    cfc, _ = cr._ctx()
    copies = {
        "release/tokenizer_config.json chat_template":
            json.loads((RELEASE / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"].encode(),
        "teams/10-post-training/chat-format/chat_template.jinja": cfc.TEMPLATE.read_bytes(),
        "teams/12-quantization/tokenizer/chat_template.jinja":
            TEAM12_TEMPLATE.read_bytes() if TEAM12_TEMPLATE.exists() else b"",
    }
    shas = {k: sha256_bytes(v) for k, v in copies.items()}
    rep = cr.run(str(tok_path))
    return {"template_copies": shas, "templates_identical": len(set(shas.values())) == 1,
            "roundtrip_passed": rep.passed, "roundtrip_cases": len(rep.results),
            "roundtrip_failures": [(n, r.problems) for n, r in rep.results if not r.ok]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T03 closure 2: held-out set and chat-template recheck")
    ap.add_argument("--tokenizer", help="tokenizer.json (default $V5_TOKENIZER, else release/tokenizer.json)")
    ap.add_argument("--out-dir", type=Path, help="write the new held-out ids here (uint32 file + offsets)")
    ap.add_argument("--json", type=Path, help="write the full result as JSON")
    args = ap.parse_args(argv)
    import tokenizers

    tok_path = cr.tokenizer_path(args.tokenizer)
    h = recheck_heldout(tok_path, args.out_dir)
    c = recheck_chat(tok_path)

    print(f"tokenizer   sha256 {h['tokenizer']['sha256'][:16]}…  vocab {h['tokenizer']['vocab']}  "
          f"(tokenizers {tokenizers.__version__})")
    print(f"byte table  {h['byte_table']}")
    print(f"heldout_v1  sha256 {h['heldout']['sha256'][:16]}…  {h['heldout']['docs']} docs")
    print(f"\n{'slice':6}{'docs':>6}{'raw bytes':>11}{'norm bytes':>11}{'norm Δ':>7}{'tokens':>9}{'B/tok':>8}"
          f"{'fail':>6}")
    for sl, r in h["rows"].items():
        print(f"{sl:6}{r['docs']:>6}{r['raw_bytes']:>11}{r['normalized_bytes']:>11}"
              f"{r['docs_changed_by_normalizer']:>7}{r['tokens']:>9}{r['bytes_per_token']:>8}"
              f"{r.get('docs_failing', 0):>6}")
    t = h["totals"]
    print(f"{'total':6}{t['docs']:>6}{t['raw_bytes']:>11}{t['normalized_bytes']:>11}"
          f"{t['docs_changed_by_normalizer']:>7}{t['tokens']:>9}{t['bytes_per_token']:>8}{t.get('docs_failing', 0):>6}")
    ok_docs = not h["failures"]
    print(f"\n[{'PASS' if ok_docs else 'FAIL'}] every document: tokenizers decode and token_bytes decode == normalized "
          f"text, no special id, ids < vocab ({len(h['failures'])} failing)")
    for f in h["failures"][:10]:
        print(f"       {f['id']}: {'; '.join(f['problems'])}")
    det = h["determinism"]["equal"]
    print(f"[{'PASS' if det else 'FAIL'}] determinism: one-by-one and batch encodes give the same ids "
          f"(sha256 {h['determinism']['one_by_one_sha256'][:16]}…)")
    print(f"[INFO] new p1536 ids: {h['new_ids']['tokens']} tokens, sha256 {h['new_ids']['sha256']}, "
          f"offsets sha256 {h['new_ids']['offsets_sha256'][:16]}…"
          + (f", written to {h['new_ids']['written_to']}" if "written_to" in h["new_ids"] else ""))
    same9 = not h["differences_from_team9"]
    if h["team9_reference"]:
        print(f"[{'PASS' if same9 else 'NOTE'}] Team 9 metric_v1 p1536 rows: "
              + ("identical on " + ", ".join(COMPARE_FIELDS) if same9 else f"{len(h['differences_from_team9'])} differences"))
        for d in h["differences_from_team9"][:20]:
            print(f"       {d}")
    tid = c["templates_identical"]
    print(f"[{'PASS' if tid else 'FAIL'}] chat template copies identical: "
          + ", ".join(f"{k} {v[:12]}…" for k, v in c["template_copies"].items()))
    rt = c["roundtrip_passed"] == c["roundtrip_cases"]
    print(f"[{'PASS' if rt else 'FAIL'}] R3 chat round trip: {c['roundtrip_passed']}/{c['roundtrip_cases']}")
    for n, p in c["roundtrip_failures"][:10]:
        print(f"       {n}: {'; '.join(p)}")

    if args.json:
        args.json.write_text(json.dumps({"heldout": h, "chat": c}, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = ok_docs and det and tid and rt
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
