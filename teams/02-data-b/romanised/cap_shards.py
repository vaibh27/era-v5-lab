#!/usr/bin/env python3
"""cap_shards.py - romanised cap and code-mix labels on the Indic token shards, per pack and per language.

Lab 5, Data B: task 3 (apply the romanised cap on the full corpus) and lead item 6 (what share of the text is
romanised or mixed with English; cap and label it). Results and their commands: romanised_cap_v3.md.

Every document gets one label, script_mix. The numbers are in codemix_thresholds_v1.json:
  romanised      doc_detector.decide(text) says romanised: more than half of all its words are in romanised segments
                 (word-list classifier, romanised_policy_v1.md)
  english_heavy  not romanised; the Latin-letter words outside romanised segments are more than english_heavy_min_share
                 of all words, and at least english_min_function_share of the Latin words are English function words
  latin_other    as english_heavy, with fewer English function words: another Latin-script language, or romanised Indic
                 that the word list misses
  code_mixed     none of the above; the Latin-letter words outside romanised segments are at least codemix_min_share of
                 all words and at least codemix_min_latin_words words
  native         everything else
Words, Latin-letter words and segments are doc_detector's words(), latin_words() and segments().

The cap (romanised_policy_v1.md, decided 16 Nov): per language, R = tokens of the romanised documents, T = all tokens.
If R / T > cap, the romanised documents are sorted by (doc_id, pack_id), shuffled with random.Random(seed) and dropped
in that order until R / T <= cap. A dropped document leaves both R and T.

Input, --shards-dir: shard-v1 shards (<shard_id>.json, .bin, .idx.npy, .docs.parquet) anywhere under it; only the
manifests with a pack_id starting "ind-" and split "train" are read. The script stops when the tokenizer or a manifest
does not have --tokenizer-sha256, a .bin, .idx.npy or .docs.parquet does not match its manifest, or a document does not
end with EOS or holds another special id. Token ids are decoded with the tokenizer's byte-level vocabulary (standard
library). Tokens are the shard's tokens, EOS included, as in the manifests' token_count.
Romanised segment tokens (for scale only, as in token_share.py): tokens of a document that overlap a segment the word
list marks romanised and that has Latin words.
Input, --sidecar-dir with --shards-dir: the <shard_id>.count.parquet files of waste/count_sidecar_v1.py (one count
pass, ids and counts only). Each document's label, tokens and segment tokens are read from it instead of decoding and
counting the text again; the outputs are the same files, byte for byte. The script stops when a sidecar is missing or
was made from another payload, doc list, tokenizer, thresholds file or counting code (code_sha256() below).
Input, --parts-dir instead (packs with no shard): <parts-dir>/ind-*/part-*.parquet with doc_id and text. Labels and
document counts only: there are no tokens, so no cap.

Outputs in --out-dir (ids and counts only, no text):
  romanised_token_share_v3.csv  per language and all: token_share.py's columns, then the cap result (shards only)
  codemix_share_v1.csv          per pack, per language and all: documents and tokens of each label, Latin-letter tokens
  script_mix_labels.csv         every document that is not native: pack_id, doc_id, script_mix, n_tokens, cap

Usage (python3 with numpy and pyarrow; about 90 s for the 18 sample-v0 shards, 135M tokens, on one core)
  python3 cap_shards.py --shards-dir shards --tokenizer tokenizer.json \
      --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
      --thresholds codemix_thresholds_v1.json --out-dir out
  python3 cap_shards.py --shards-dir shards --sidecar-dir sidecars --tokenizer-sha256 e6b93a93...a64b \
      --thresholds codemix_thresholds_v1.json --out-dir out
  python3 cap_shards.py --parts-dir train --thresholds codemix_thresholds_v1.json --out-dir out_parts
"""
import argparse
import csv
import hashlib
import inspect
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))  # doc_detector.py is next to this file (also under -I)
import doc_detector  # noqa: E402

SIDECAR = ".count.parquet"
LABELS = ["native", "code_mixed", "english_heavy", "latin_other", "romanised"]
MAGIC, HEADER_INTS = 20261025, 256  # .bin header: 256 little-endian int32, magic first (shard_format_v1.md)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def byte_map():
    """Character -> byte of byte-level BPE (the GPT-2 table): printable bytes stand for themselves, the other 68
    bytes for chr(256), chr(257), ... in byte order."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    out = {chr(b): b for b in keep}
    out.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)})
    return out


def load_vocab(path):
    """(bytes of each token id, None for special ids). Special ids are the added tokens marked special."""
    tok = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    special = {a["id"] for a in tok["added_tokens"] if a["special"]}
    plain = {a["id"]: a["content"].encode("utf-8") for a in tok["added_tokens"] if not a["special"]}
    cmap = byte_map()
    table = [None] * (max(vocab.values()) + 1)
    for s, i in vocab.items():
        if i not in special:
            table[i] = plain[i] if i in plain else bytes(cmap[c] for c in s)
    return table


def read_shard(mpath, tok_sha, n_vocab, is_special):
    """Check one shard against its manifest. Returns (manifest, tokens, starts, doc_ids)."""
    m = json.loads(mpath.read_text(encoding="utf-8"))
    f = {k: mpath.parent / Path(m[k]).name for k in ("payload_uri", "index_uri", "sample_metadata_uri")}
    errors = [k for k, path in (("payload_sha256", f["payload_uri"]), ("index_sha256", f["index_uri"]),
                                ("sample_metadata_sha256", f["sample_metadata_uri"])) if sha256(path) != m[k]]
    if m["tokenizer_sha256"] != tok_sha:
        errors.append("tokenizer_sha256")
    raw = np.fromfile(f["payload_uri"], dtype="<u4")
    header, tokens = raw[:HEADER_INTS].view("<i4"), raw[HEADER_INTS:]
    starts = np.load(f["index_uri"], allow_pickle=False)
    doc_ids = pq.read_table(f["sample_metadata_uri"], columns=["doc_id"]).column("doc_id").to_pylist()
    if header[0] != MAGIC or header[2] != len(tokens) or len(tokens) != m["token_count"]:
        errors.append("header or token_count")
    if starts[0] != 0 or starts[-1] != len(tokens) or len(starts) != len(doc_ids) + 1 or len(doc_ids) != m["doc_count"]:
        errors.append("index or doc_count")
    if not errors:
        ends = starts[1:] - 1
        inner = is_special[np.minimum(tokens, n_vocab - 1)] | (tokens >= n_vocab)
        if np.any(tokens[ends] != m["eos_token_id"]):
            errors.append("a document does not end with EOS")
        inner[ends] = False
        if inner.any():
            errors.append("a special or unknown id inside a document")
    if errors:
        raise SystemExit(f"{mpath}: check failed: {', '.join(errors)}")
    return m, tokens, starts, doc_ids


def classify(text, th):
    """(script_mix label, doc_detector.decide result) of one document; the rules are in the module docstring."""
    dec = doc_detector.decide(text)
    if dec["romanised"]:
        return "romanised", dec
    latin = [w for s in doc_detector.segments(text) for w in doc_detector.latin_words(s)]
    other = len(latin) - dec["romanised_words"]  # Latin-letter words outside romanised segments
    share = other / dec["words"] if dec["words"] else 0.0
    if share > th["english_heavy_min_share"]:
        runs = [r.lower() for r in doc_detector.WORD.findall(" ".join(latin))]
        fw = sum(r in th["function_words"] for r in runs) / len(runs)
        return ("english_heavy" if fw >= th["english_min_function_share"] else "latin_other"), dec
    if share >= th["codemix_min_share"] and other >= th["codemix_min_latin_words"]:
        return "code_mixed", dec
    return "native", dec


def count_doc(text, lens, th, where=""):
    """(script_mix, has a romanised segment with Latin words, its tokens): what main() needs from one document's text.
    lens None (raw parts, no tokens): the segment tokens are None."""
    label, dec = classify(text, th)
    seg = None
    if lens is not None and dec["contains"]:
        seg, n_seg = segment_tokens(text, lens)
        want = sum(1 for g in doc_detector.segments(text) if doc_detector.wordlist_segment(g) and doc_detector.latin_words(g))
        if n_seg != want:
            raise SystemExit(f"{where}: {n_seg} romanised segments found, doc_detector finds {want}")
    return label, dec["contains"], seg


def code_sha256():
    """sha256 of the code a sidecar's script_mix and segment tokens come from: count_doc, classify, segment_tokens and
    doc_detector.py. A sidecar made by other code is refused."""
    src = "".join(inspect.getsource(f) for f in (count_doc, classify, segment_tokens)).encode("utf-8")
    return hashlib.sha256(src + Path(doc_detector.__file__).read_bytes()).hexdigest()


def segment_tokens(text, lens):
    """(tokens that overlap a romanised segment with Latin words, number of such segments); lens: the UTF-8 byte
    length of each token. The segments are cut as doc_detector.segments() cuts them; URLs and the like are blanked,
    not removed, so the offsets stay those of the text."""
    masked = doc_detector.NOISE.sub(lambda m: " " * len(m.group()), text)
    ends = np.cumsum(lens)
    starts = ends - lens
    hit = np.zeros(len(lens), dtype=bool)
    pos, n_seg = 0, 0
    for gap in list(doc_detector.SPLIT.finditer(masked)) + [None]:
        a, b = pos, gap.start() if gap else len(masked)
        pos = gap.end() if gap else pos
        seg = masked[a:b].strip()
        if seg and doc_detector.wordlist_segment(seg) and doc_detector.latin_words(seg):
            a += len(masked[a:b]) - len(masked[a:b].lstrip())
            ba, bb = len(text[:a].encode("utf-8")), len(text[:a + len(seg)].encode("utf-8"))
            hit |= (starts < bb) & (ends > ba)
            n_seg += 1
    return int(hit.sum()), n_seg


def apply_cap(romanised, total, cap, seed):
    """romanised: [(doc_id, pack_id, tokens)] of one language; total: all its tokens. The documents to drop, in order."""
    order = sorted(romanised)
    random.Random(seed).shuffle(order)
    r, drop = sum(t for _, _, t in order), []
    for d in order:
        if r <= cap * total:
            break
        drop.append(d)
        r, total = r - d[2], total - d[2]
    return drop


def shard_docs(shards_dir, tokenizer, tok_sha):
    """Yield (pack_id, lang, doc_id, text, tokens with EOS, UTF-8 byte length of each token, Latin-letter tokens)."""
    if sha256(tokenizer) != tok_sha:
        raise SystemExit(f"{tokenizer}: sha256 is not {tok_sha}")
    table = load_vocab(tokenizer)
    is_special = np.array([b is None for b in table])
    lens = np.array([len(b or b"") for b in table])
    latin = np.array([any(65 <= c <= 90 or 97 <= c <= 122 for c in b or b"") for b in table])
    for mpath, _ in ind_train_manifests(shards_dir):
        t0 = time.time()
        m, tokens, starts, doc_ids = read_shard(mpath, tok_sha, len(table), is_special)
        for j, doc_id in enumerate(doc_ids):
            ids = tokens[starts[j]:starts[j + 1] - 1]
            text = b"".join(table[i] for i in ids.tolist()).decode("utf-8")
            yield m["pack_id"], m["language"], doc_id, text, len(ids) + 1, lens[ids], int(latin[ids].sum())
        print(f"{m['shard_id']} ({m.get('dataset_version')}, payload {m['payload_sha256'][:12]}): {len(doc_ids)} docs, "
              f"{len(tokens)} tokens ({time.time() - t0:.1f} s)", flush=True)


def ind_train_manifests(shards_dir):
    for mpath in sorted(p for p in Path(shards_dir).rglob("*.json") if not p.name.endswith(".quality_report.json")):
        head = json.loads(mpath.read_text(encoding="utf-8"))
        if str(head.get("pack_id", "")).startswith("ind-") and head.get("split") == "train":
            yield mpath, head


def sidecar_docs(shards_dir, sidecar_dir, tok_sha, th_sha):
    """Yield (pack_id, lang, doc_id, tokens with EOS, Latin-letter tokens, script_mix, contains, segment tokens) from
    the sidecars, as main() would count them from the text."""
    want_code = code_sha256()
    for mpath, m in ind_train_manifests(shards_dir):
        side = Path(sidecar_dir) / f"{m['shard_id']}{SIDECAR}"
        if not side.exists():
            raise SystemExit(f"{side}: no sidecar for {mpath.name}")
        t = pq.read_table(side, columns=["doc_id", "n_tokens", "latin_tokens", "script_mix", "contains", "seg_tokens"])
        meta = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
        want = {"payload_sha256": m["payload_sha256"], "sample_metadata_sha256": m["sample_metadata_sha256"],
                "tokenizer_sha256": tok_sha, "thresholds_sha256": th_sha, "code_sha256": want_code}
        bad = [k for k, v in want.items() if meta.get(k) != v]
        if m["tokenizer_sha256"] != tok_sha:
            bad.append("manifest tokenizer_sha256")
        if t.num_rows != m["doc_count"] or sum(t.column("n_tokens").to_pylist()) != m["token_count"]:
            bad.append("doc_count or token_count")
        if bad:
            raise SystemExit(f"{side}: sidecar does not match {mpath.name}: {', '.join(bad)}")
        for r in t.to_pylist():
            yield (m["pack_id"], m["language"], r["doc_id"], r["n_tokens"], r["latin_tokens"], r["script_mix"],
                   r["contains"], r["seg_tokens"] if r["contains"] else None)
        print(f"{m['shard_id']}: {t.num_rows} docs from {side.name}", flush=True)


def part_docs(parts_dir):
    """Yield documents of raw parts: no tokens."""
    for path in sorted(Path(parts_dir).glob("ind-*/part-*.parquet")):
        pack = path.parent.name
        for d in pq.read_table(path, columns=["doc_id", "text"]).to_pylist():
            yield pack, pack.split("-")[1], d["doc_id"], d["text"] or "", None, None, None
        print(f"{pack}/{path.name} read", flush=True)


def pct(a, b):
    return f"{a / b:.4%}" if b else ""


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--shards-dir", type=Path)
    src.add_argument("--parts-dir", type=Path)
    ap.add_argument("--sidecar-dir", type=Path, help="with --shards-dir: read the counts from count_sidecar_v1.py's sidecars")
    ap.add_argument("--tokenizer", type=Path, help="tokenizer.json of the shards (with --shards-dir)")
    ap.add_argument("--tokenizer-sha256", help="its frozen sha256; the tokenizer and every manifest must have it")
    ap.add_argument("--thresholds", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    start = time.time()
    th = json.loads(a.thresholds.read_text(encoding="utf-8"))
    rule = {"majority": doc_detector.MAJORITY, "seg_distinct": doc_detector.SEG_DISTINCT,
            "seg_iast": doc_detector.SEG_IAST}
    if th["romanised"] != rule:
        raise SystemExit(f"{a.thresholds}: romanised {th['romanised']} is not doc_detector.py's {rule}")
    th["function_words"] = set(th["english_function_words"].split())
    if a.sidecar_dir:
        if not (a.shards_dir and a.tokenizer_sha256):
            raise SystemExit("--sidecar-dir needs --shards-dir and --tokenizer-sha256")
        rows = sidecar_docs(a.shards_dir, a.sidecar_dir, a.tokenizer_sha256, sha256(a.thresholds))
    else:
        if a.shards_dir and not (a.tokenizer and a.tokenizer_sha256):
            raise SystemExit("--shards-dir needs --tokenizer and --tokenizer-sha256")
        docs = shard_docs(a.shards_dir, a.tokenizer, a.tokenizer_sha256) if a.shards_dir else part_docs(a.parts_dir)
        rows = ((pack, lang, doc_id, n, lat) + count_doc(text, lens, th, f"{pack} {doc_id}")
                for pack, lang, doc_id, text, n, lens, lat in docs)
    has_tokens = bool(a.shards_dir)

    stats = defaultdict(lambda: defaultdict(int))  # pack -> counter
    lang_of, labels, romanised = {}, [], defaultdict(list)
    for pack, lang, doc_id, n, lat, label, contains, seg in rows:
        s = stats[pack]
        lang_of[pack] = lang
        s["docs"] += 1
        s[label + "_docs"] += 1
        if has_tokens:
            s["tokens"] += n
            s["latin_tokens"] += lat
            s[label + "_tokens"] += n
            if contains:
                s["seg_tokens"] += seg
        s["contains_docs"] += contains
        if label != "native":
            labels.append({"pack_id": pack, "doc_id": doc_id, "script_mix": label, "n_tokens": n if has_tokens else ""})
        if label == "romanised" and has_tokens:
            romanised[lang].append((doc_id, pack, n))

    groups = {**{("pack", p): [p] for p in sorted(stats)},
              **{("lang", l): sorted(p for p in stats if lang_of[p] == l) for l in sorted(set(lang_of.values()))},
              ("all", "all"): sorted(stats)}
    total = {key: {k: sum(stats[p][k] for p in packs) for k in set().union(*(stats[p] for p in packs))}
             for key, packs in groups.items()}
    rows = []
    for (level, name), packs in groups.items():
        t = defaultdict(int, total[(level, name)])
        row = {"level": level, "name": name, "lang": lang_of[packs[0]] if level != "all" else "all",
               "packs": " ".join(packs), "docs": t["docs"], "docs_with_romanised_segments": t["contains_docs"]}
        if has_tokens:
            row.update({"tokens": t["tokens"], "latin_tokens": t["latin_tokens"],
                        "latin_token_share": pct(t["latin_tokens"], t["tokens"])})
        for lab in LABELS:
            row[f"{lab}_docs"] = t[f"{lab}_docs"]
            row[f"{lab}_doc_share"] = pct(t[f"{lab}_docs"], t["docs"])
            if has_tokens:
                row[f"{lab}_tokens"] = t[f"{lab}_tokens"]
                row[f"{lab}_token_share"] = pct(t[f"{lab}_tokens"], t["tokens"])
        rows.append(row)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(a.out_dir / "codemix_share_v1.csv", rows)

    drops = {name: apply_cap(romanised[name], total[(level, name)]["tokens"], th["cap"], th["seed"])
             for level, name in groups if level == "lang" and has_tokens}
    drop = {(d, p) for dropped in drops.values() for d, p, _ in dropped}
    if has_tokens:
        cap_rows = []
        for (level, name), packs in groups.items():
            if level == "pack":
                continue
            t = defaultdict(int, total[(level, name)])
            dropped = drops[name] if level == "lang" else [d for ds in drops.values() for d in ds]
            dt = sum(x for _, _, x in dropped)
            cap_rows.append({"lang": name, "packs": " ".join(packs), "docs": t["docs"], "tokens": t["tokens"],
                             "romanised_docs": t["romanised_docs"], "romanised_doc_tokens": t["romanised_tokens"],
                             "cap_share": pct(t["romanised_tokens"], t["tokens"]),
                             "docs_with_romanised_segments": t["contains_docs"],
                             "romanised_segment_tokens": t["seg_tokens"],
                             "segment_share": pct(t["seg_tokens"], t["tokens"]), "cap": f"{th['cap']:.2%}",
                             "dropped_docs": len(dropped), "dropped_tokens": dt,
                             "cap_share_after": pct(t["romanised_tokens"] - dt, t["tokens"] - dt)})
        write_csv(a.out_dir / "romanised_token_share_v3.csv", cap_rows)
        print(" | ".join(cap_rows[0]))
        for r in cap_rows:
            print(" | ".join(str(v) for v in r.values()))
    for r in labels:
        r["cap"] = ("drop" if (r["doc_id"], r["pack_id"]) in drop else "keep") if r["script_mix"] == "romanised" else ""
    labels.sort(key=lambda r: (r["pack_id"], LABELS.index(r["script_mix"]), r["doc_id"]))
    if labels:
        write_csv(a.out_dir / "script_mix_labels.csv", labels)
    keys = ["name", "docs"] + [f"{lab}_{u}" for lab in LABELS for u in (("doc_share", "token_share")
                                                                         if has_tokens else ("doc_share",))]
    print(" | ".join(keys))
    for r in rows:
        if r["level"] != "pack":
            print(" | ".join(str(r[k]) for k in keys))
    print(f"thresholds {a.thresholds} sha256 {sha256(a.thresholds)}; {len(labels)} documents not native; "
          f"{len(drop)} dropped by the cap")
    print(f"wall time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
