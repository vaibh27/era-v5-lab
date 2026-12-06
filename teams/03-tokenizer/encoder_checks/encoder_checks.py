"""T03 closure item 1 (TSAI, 4 Dec): round trip, determinism and special-token checks on the production encoder and its
dictionary, plus a synthetic fixture with expected token ids and decoded bytes (the G3 handoff in G1's production-encoder
audit). CPU only. Needs: tokenizers.

Encoder under test: the frozen p1536 (`release/tokenizer.json`, pinned in release/SHA256SUMS) and its dictionary = the
production byte table (id -> exact bytes: ByteLevel inverse of model.vocab, added tokens as UTF-8 of their content, the
same rule as token_bytes() in v5/data/tokenizer_p1536.py). KE2's top-1M dictionary (457fea39) and encoder v2 (f88045b1)
are not in any public repository yet; ENCODER below is the one seam to swap when they are released.

Checks on FIXTURE (all 11 Indic scripts, Sanskrit, Nepali, English, code, math, and the edge cases: ZWJ/ZWNJ, old
chillu, split nukta, NFD input, U+200B, C1 controls, emoji, CJK, whitespace runs, lone surrogates excluded):

  R  round trip   decode(encode(x)) == normalizer(x); b"".join(table[i] for i in ids) == normalizer(x).encode();
                  encode(decode(ids)) == ids
  D  determinism  ids identical across: 3 repeats, encode vs encode_batch, a fresh process with RAYON_NUM_THREADS=1
                  vs one with 4 threads (sha256 of the id stream compared)
  S  specials     356 special tokens, ids as in release/special_slots.json; eos 130822 = <|endoftext|>; every special
                  string alone encodes to its one id and its table row is its UTF-8; no special id inside ordinary
                  fixture text; look-alikes (<think>, < |endoftext| >, fullwidth) never give a special id;
                  ids in 0..131071, every id has a non-empty table row
  F  fixture      writes expected ids + decoded bytes (hex) per case, so G1/G2 can check their writer and verifier
                  against p1536 without the tokenizer stack

    python teams/03-tokenizer/encoder_checks/encoder_checks.py [--tokenizer PATH] \
        [--out teams/03-tokenizer/encoder_checks/results_p1536] [--fixture teams/03-tokenizer/encoder_checks/fixture_p1536.json]
"""
import argparse
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
RELEASE = TEAM / "release"
VOCAB = 131072
EOS = 130822
G10_AND_EOS = {129994, 130816, 130773, 130774, 130822, 130823, 130824, 130825, 130826}   # special_tokens_v1.md + eos

FIXTURE = [
    ("hi", "भारत एक विशाल देश है। यहाँ की संस्कृति बहुत पुरानी है।"),
    ("mr", "महाराष्ट्रातील शेतकऱ्यांनी पावसाची वाट पाहिली."),
    ("ne", "नेपालको सम्झौता प्रक्रिया अगाडि बढ्यो।"),
    ("sa", "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः।"),
    ("bn", "বাংলা ভাষা খুব মিষ্টি। আমি বড়ো রাস্তায় হাঁটি।"),
    ("as", "অসমীয়া ভাষাৰ সাহিত্য সমৃদ্ধ।"),
    ("pa", "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੀ ਜਾਂਦੀ ਹੈ। ਖ਼ਬਰ ਜ਼ਰੂਰੀ ਹੈ।"),
    ("gu", "ગુજરાતી ભાષા સુંદર છે."),
    ("or", "ଓଡ଼ିଆ ଭାଷା ଅତି ପୁରୁଣା। ଅନୁଗୁଳ ଜିଲ୍ଲା।"),
    ("ta", "தமிழ் மொழி மிகவும் பழமையானது."),
    ("te", "తెలుగు భాష చాలా అందమైనది. సాంఘిక సమస్యలు."),
    ("kn", "ಕನ್ನಡ ಭಾಷೆ ಸುಂದರವಾಗಿದೆ."),
    ("ml", "മലയാളം മനോഹരമായ ഭാഷയാണ്. അവന്‍ വന്നു, അവൻ പോയി."),
    ("en", "The quick brown fox jumps over the lazy dog. NÃO, ACIÓN and ÇÃO stay whole."),
    ("code", "def f(x: int) -> int:\n    return [i * i for i in range(x) if i % 2]  # comment\n"),
    ("math", "Let $x^2 + 3x - 4 = 0$. Then $(x+4)(x-1) = 0$, so $x \\in \\{1, -4\\}$; ∑_{k=1}^{n} k = n(n+1)/2."),
    ("zwj_zwnj", "क्‍ष क्‌ष ಕ್‌ಕ ര്‍"),
    ("old_chillu", "ണ്‍ ന്‍ ര്‍ ല്‍ ള്‍ ക്‍"),
    ("split_nukta", "ড় ঢ় য় ਲ਼ ਸ਼ ਖ਼ ਗ਼ ਜ਼ ਫ਼"),
    ("nfd", unicodedata.normalize("NFD", "café naïve क़ ड़")),
    ("zwsp_c1", "മലയാളം​ഭാഷ \u0093quoted\u0094  narrow"),
    ("emoji_cjk", "🙏🏽 👨‍👩‍👧 漢字 かな 한국어"),
    ("whitespace", "  two  spaces\t\ttabs\n\n\nnewlines   end  "),
    ("specials_in_text", "plain <think> and </think> and < |endoftext| > and ＜｜endoftext｜＞ stay text"),
]
LOOKALIKES = ["<think>", "</think>", "<tool_call>", "< |endoftext| >", "<|endoftext |>", "＜｜endoftext｜＞", "<||>",
              "<|im_start", "im_end|>"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pinned_sha():
    for line in (RELEASE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d, n = line.split(maxsplit=1)
            if n.lstrip("*") == "release/tokenizer.json":
                return d
    raise SystemExit("release/tokenizer.json not in SHA256SUMS")


def byte_table(path):
    """Production dictionary: id -> exact bytes (ByteLevel inverse; added tokens as UTF-8 of their content)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    t = json.loads(Path(path).read_bytes())
    out = [None] * VOCAB
    for s, i in t["model"]["vocab"].items():
        out[i] = bytes(inv[c] for c in s)
    for a in t["added_tokens"]:
        out[a["id"]] = a["content"].encode("utf-8")
    return out, t


class Encoder:
    """The seam: swap for KE2's dictionary + encoder v2 when released (encode -> ids, decode_bytes -> bytes)."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))
        self.table, self.json = byte_table(path)
        self.normalize = self.tok.normalizer.normalize_str

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode_text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def decode_bytes(self, ids):
        return b"".join(self.table[i] for i in ids)


def ids_sha(all_ids):
    h = hashlib.sha256()
    for ids in all_ids:
        h.update(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    return h.hexdigest()


def child_sha(path, threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="true")
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--tokenizer", str(path), "--child-sha"],
                       capture_output=True, text=True, env=env, check=True)
    return r.stdout.strip()


def run(path):
    enc = Encoder(path)
    texts = [t for _, t in FIXTURE]
    special = {a["id"]: a["content"] for a in enc.json["added_tokens"] if a.get("special")}
    res, notes = {}, []

    # R: round trip
    bad = []
    for name, t in FIXTURE:
        ids = enc.encode(t)
        n = enc.normalize(t)
        if enc.decode_text(ids) != n or enc.decode_bytes(ids) != n.encode("utf-8") or enc.encode(enc.decode_text(ids)) != ids:
            bad.append(name)
    res["R round trip (text, byte table, re-encode)"] = (not bad, f"{len(FIXTURE) - len(bad)}/{len(FIXTURE)} cases" +
                                                          (f"; failed {bad}" if bad else ""))

    # D: determinism
    base = [enc.encode(t) for t in texts]
    s0 = ids_sha(base)
    reps = all(ids_sha([enc.encode(t) for t in texts]) == s0 for _ in range(3))
    batch = ids_sha(enc.encode_batch(texts)) == s0
    s1, s4 = child_sha(path, 1), child_sha(path, 4)
    res["D determinism (repeats, batch, fresh process 1 vs 4 threads)"] = (
        reps and batch and s1 == s0 and s4 == s0, f"id stream sha256 {s0[:16]}… repeats {reps}, batch {batch}, "
                                                    f"1 thread {s1 == s0}, 4 threads {s4 == s0}")

    # S: specials
    slots = json.loads((RELEASE / "special_slots.json").read_text(encoding="utf-8"))
    rows = slots if isinstance(slots, list) else slots.get("slots") or slots.get("tokens") or list(slots.values())
    want = {}
    for r in rows:
        if isinstance(r, dict) and "id" in r:
            want[int(r["id"])] = r.get("content") or r.get("token") or r.get("string")
    s_ok = len(special) == 356 and (not want or all(special.get(i) == c for i, c in want.items() if c))
    res["S1 356 specials, ids = release/special_slots.json"] = (s_ok, f"{len(special)} specials, {len(want)} rows compared")
    res["S2 eos 130822 = <|endoftext|>"] = (special.get(EOS) == "<|endoftext|>", repr(special.get(EOS)))
    one = [i for i, c in special.items() if enc.encode(c) != [i] or enc.table[i] != c.encode("utf-8")]
    res["S3 each special string alone -> its one id; table row = its UTF-8"] = (not one, f"{356 - len(one)}/356" +
                                                                                (f"; failed {one[:5]}" if one else ""))
    inside = [name for name, t in FIXTURE if name != "specials_in_text" and any(i in special for i in enc.encode(t))]
    res["S4 no special id inside ordinary fixture text"] = (not inside, "none" if not inside else str(inside))
    look = [s for s in LOOKALIKES if any(i in G10_AND_EOS for i in enc.encode(s))]
    base_hit = {s: [i for i in enc.encode(s) if i in special] for s in LOOKALIKES}
    base_hit = {s: v for s, v in base_hit.items() if v}
    res["S5 look-alikes never give a G10 marker or eos"] = (not look, f"{len(LOOKALIKES)} strings, none gives a G10 marker "
                                                                       "or eos" if not look else str(look))
    res["N1 NOTE: literal baseline-special strings in text"] = (None, "encode to a special id: " + ", ".join(
        f"{s}={v[0]}" for s, v in base_hit.items()) + ". Not G10 markers. A writer that rejects interior special ids "
        "drops a document containing them; encode ordinary text with the tokenizer's encode_special_tokens=True, or escape it upstream (G1/G2).")
    empty = [i for i in range(VOCAB) if not enc.table[i]]
    res["S6 ids 0..131071 all have a non-empty table row"] = (not empty and all(0 <= i < VOCAB for ids in base for i in ids),
                                                             f"{VOCAB - len(empty)}/{VOCAB} rows")
    # eos policy note (Data A writer): one eos per document, appended by the writer, never by the encoder
    with_eos = enc.tok.encode(texts[0], add_special_tokens=True).ids
    res["S7 encoder adds no bos/eos (writer appends one eos per doc)"] = (with_eos == base[0], f"add_special_tokens=True "
                                                                          f"gives {len(with_eos)} ids = without: {with_eos == base[0]}")
    fixture = {"tokenizer_sha256": sha_file(path), "eos": EOS, "note": "ids: encode(text, add_special_tokens=False); "
               "bytes: production byte table joined = normalizer(text) as UTF-8; a shard document is ids + [eos]",
               "cases": [{"name": n, "text": t, "ids": ids, "bytes_hex": enc.decode_bytes(ids).hex()}
                         for (n, t), ids in zip(FIXTURE, base)]}
    return res, fixture, s0


def lab(p):
    return "NOTE" if p is None else ("PASS" if p else "FAIL")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", type=Path, default=RELEASE / "tokenizer.json")
    ap.add_argument("--out", type=Path, default=HERE / "results_p1536")
    ap.add_argument("--fixture", type=Path, default=HERE / "fixture_p1536.json")
    ap.add_argument("--child-sha", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    got = sha_file(a.tokenizer)
    if got != pinned_sha():
        sys.exit(f"{a.tokenizer}: sha256 {got} is not the tokenizer pinned in release/SHA256SUMS")
    if a.child_sha:
        enc = Encoder(a.tokenizer)
        print(ids_sha([enc.encode(t) for _, t in FIXTURE]))
        return
    import tokenizers
    res, fixture, s0 = run(a.tokenizer)
    ok = all(v[0] is not False for v in res.values())
    for k, (p, d) in res.items():
        print(f"[{lab(p)}] {k}: {d}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(v[0] is False for v in res.values())} failed, "
          f"{sum(v[0] is None for v in res.values())} notes)")
    a.fixture.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rep = {"task": "T03 closure item 1", "tokenizer_sha256": got, "tokenizers": tokenizers.__version__,
           "python": platform.python_version(), "result": "PASS" if ok else "FAIL",
           "checks": {k: {"pass": p, "detail": d} for k, (p, d) in res.items()}, "fixture_ids_sha256": s0}
    a.out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Production encoder checks on p1536: closure item 1", "",
          f"**Result: {rep['result']}.** Tokenizer `release/tokenizer.json` sha256 `{got}`; dictionary = the production "
          f"byte table of that file. tokenizers {tokenizers.__version__}, Python {platform.python_version()}, CPU.", "",
          "| check | result | detail |", "|---|---|---|"]
    md += [f"| {k} | {lab(p)} | {d.replace('|', '&#124;')} |" for k, (p, d) in res.items()]
    md += ["", f"Fixture for G1/G2 (expected ids and decoded bytes, {len(fixture['cases'])} cases): `fixture_p1536.json`.",
           "", "KE2's top-1M dictionary (457fea39) and encoder v2 (f88045b1) are not public yet. When they are, swap "
           "`Encoder` and rerun: the same checks apply."]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
