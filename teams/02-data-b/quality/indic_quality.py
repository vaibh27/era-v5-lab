#!/usr/bin/env python3
"""indic_quality.py - Lab 5 lead 5: a quality score for Indic text, and what it removes per language.

Four signals per document, each with a fixed line; a document is kept when every signal it can be measured on passes
(no weighted sum). Counts and IDs only: no step writes document text into a CSV (the writers refuse a text column).

  lid     language ID from the CSV of lang_label_check.py (#1061), both models (IndicLID lid_*, GlotLID lid2_*) or not at
          all. Fail only when BOTH models are judged (neither says 'other:') and both name the same other check language
          with a vote share >= 0.6. Not judged: verdict short, other_script or short_disagree, or either model says 'other:'.
          A model that names the pack's language, whatever its share, is never a fail; models that disagree are counted
          (lid_split), not removed. lid_conf (min over the models of the share for the pack's language, 1 - share for
          another one) is a reported score only.
  script  p = letters of the pack's script / all letters (Unicode L and M). Fail when all_letters >= 20 and p < 0.5.
  ppl     token-bigram interpolated Kneser-Ney (D = 0.75, numpy only), one model per language and fold, trained on the
          clean reference documents of our own Part_1 (both models say the language, p >= 0.9, bp < 0.5, >= 20 tokens).
          fold = int(sha256(doc_id)[:16], 16) % 2; a document is scored by the OTHER fold's model. ln ppl is taken over
          the positions whose token holds a letter of the pack's own script (the context token stays whatever it is), so
          Latin text does not raise it; under 20 such positions it is not judged. Per language
          z = (ln ppl - median) / (1.4826 MAD) over Part_1; fail when z > 4 (config; table also gives 3 and 5).
  bp      share of a document's line characters that are boilerplate: a line (whitespace collapsed, digits -> 0, Latin
          lower-cased) found in >= 3 other documents of the same pack (distinct texts, Part_1). Fail when bp >= 0.5.

Text is read as NFC and never changed (never NFKC; ZWJ and ZWNJ are kept) and is used for counting only.

  run     per pack: tokenise with the p1536 tokenizer, script purity, boilerplate; per language: the two perplexity models,
          z, the language-ID join, the combine -> <work-dir>/<pack>_quality.csv (one row per document), the models
          (<lang>_f0.npz, <lang>_f1.npz), <lang>_stats.json and <pack>_df.npz. --no-lid leaves the language-ID signal out.
  apply   the same scores for another set (the diagnosis packs) with the saved models and line counts of run, never
          fitting anything -> <work-dir>/<pack>_<set>_quality.csv
  table   what is removed, per language and per pack, per part (Part_1, Heldout, all); the removed document IDs
  harm    the harm test on the gold sets (and what readers labelled), counts only
  sample  about 20 removed Part_1 documents of one language, fixed seed, for a reader; excerpts go to the work dir only

  PY=<a python with numpy, pyarrow and tokenizers>
  $PY indic_quality.py run --cap1-dir <folder with ind-*/Part_1 and ind-*/Heldout> --lid-dir <folder of <pack>_lang.csv> --work-dir W
  $PY indic_quality.py run --cap1-dir ... --work-dir W --no-lid --packs ind-bn-fw2
  $PY indic_quality.py apply --work-dir W --parquet-dir <folder of <pack>.parquet or <pack>/<part>/part-*.parquet> --set-name diag --lid-dir <its lang csvs>
  $PY indic_quality.py table --work-dir W
  $PY indic_quality.py harm --work-dir W --gold-dir ../gold --labels-dir ../../../diagnosis/submissions
  $PY indic_quality.py sample --work-dir W --cap1-dir <folder>
Settings are in indic_quality_config.json (--config to use another).
"""
import argparse
import codecs
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN_PART = "Part_1"
SIGNALS = ("lid", "script", "ppl", "bp")

# The same ranges as lang_id.py of #1061 (c4989164) and D1 in filters/medicine.md, for the scripts of the Indic packs.
SCRIPT_RANGES = {
    "Devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF), (0x11B00, 0x11B5F)),
    "Bengali": ((0x0980, 0x09FF),),
    "Gurmukhi": ((0x0A00, 0x0A7F),),
    "Gujarati": ((0x0A80, 0x0AFF),),
    "Oriya": ((0x0B00, 0x0B7F),),
    "Tamil": ((0x0B80, 0x0BFF), (0x11FC0, 0x11FFF)),
    "Telugu": ((0x0C00, 0x0C7F),),
    "Kannada": ((0x0C80, 0x0CFF),),
    "Malayalam": ((0x0D00, 0x0D7F),),
}
LATIN_LETTER = re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]")  # as #1061's latin_share


def load_config(path=HERE / "indic_quality_config.json"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg["_dir"] = str(Path(path).resolve().parent)
    return cfg


def cfg_path(cfg, p):
    """A path from the config, relative to the config file's folder."""
    p = Path(p)
    return p if p.is_absolute() else Path(cfg["_dir"]) / p


def nfc(text):
    return unicodedata.normalize("NFC", text or "")


# ---------------------------------------------------------------- csv (counts and IDs only)
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


INDIC_BLOCKS = ((0x0900, 0x0DFF), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF))
TEXT_COLUMNS = {"text", "excerpt", "content", "body", "snippet", "document"}
LONG_OK_COLUMNS = {"doc_id", "failed", "disease_code", "removed_reader_verdicts", "removed_top_disease_codes"}
MAX_CELL = 120


def check_cells(rows, cols, where):
    """Refuse document text: a column named like text, a cell with a character of the Indic blocks, or a cell over
    120 characters (the known id and code columns may be longer). Checked on content, not only on names."""
    names = list(cols) + [k for r in rows for k in r]
    for c in names:
        if str(c).strip().lower() in TEXT_COLUMNS:
            raise ValueError(f"{where}: a '{c}' column is not written (counts and IDs only)")
    for r in [dict(zip(cols, cols))] + list(rows):  # the header is checked like a row
        for k, v in r.items():
            sv = str(v)
            if any(lo <= ord(ch) <= hi for ch in sv for lo, hi in INDIC_BLOCKS):
                raise ValueError(f"{where}: column '{k}' holds Indic-script text; only counts and IDs are written")
            if len(sv) > MAX_CELL and k not in LONG_OK_COLUMNS:
                raise ValueError(f"{where}: column '{k}' has a cell of {len(sv)} characters (limit {MAX_CELL})")


def write_csv(path, rows, cols):
    """Write rows, after check_cells: this folder never holds document text."""
    check_cells(rows, cols, str(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def md_table(rows, cols):
    check_cells(rows, cols, "md_table")
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def pct(n, d):
    return f"{100 * n / d:.2f}" if d else ""


# ---------------------------------------------------------------- signal: script purity
def letter_stats(text, script):
    """(letters of the pack's script, all letters, Latin letters) of the NFC text. A letter is a Unicode L or M
    character, as #1061 counts; digits, punctuation, dandas, spaces, symbols and ZWJ/ZWNJ are in none of the three."""
    ranges = SCRIPT_RANGES[script]
    own = total = latin = 0
    for ch, n in Counter(nfc(text)).items():
        if unicodedata.category(ch)[0] in "LM":
            total += n
            cp = ord(ch)
            if any(lo <= cp <= hi for lo, hi in ranges):
                own += n
            if LATIN_LETTER.match(ch):
                latin += n
    return own, total, latin


def script_purity(text, script):
    own, total, _ = letter_stats(text, script)
    return own / total if total else 0.0


def script_fails(letters, p, cfg):
    return letters >= cfg["script"]["min_letters"] and p < cfg["script"]["fail_below"]


# ---------------------------------------------------------------- signal: language-ID confidence
class RunError(Exception):
    """A missing input or a degenerate fit: the run stops with this message and a non-zero exit code."""


def lid_eval(row, lang, cfg):
    """(lid_conf, judged, fail, split) of one row of a #1061 <pack>_lang.csv, for a document of pack language lang.

    Not judged: verdict short, other_script or short_disagree, or either model's label is outside the check ('other:').
    Judged: fail when both models name the same other language, each with a share >= min_vote_share. A model that names
    the pack's language never fails the document, whatever its share. split = the models name different languages
    (reported, not removed). lid_conf is reporting only: the min over the voting models of s (pack's language) or 1 - s.
    A judged document without a result of either model is an error: a missing GlotLID run must not pass quietly."""
    c = cfg["lid"]
    if "verdict" not in row:
        raise RunError("language-ID row without a verdict column: not a lang_label_check.py CSV")
    if row["verdict"] in c["not_judged_verdicts"]:
        return None, False, False, False
    got = []
    for label_col, share_col in (("lid_lang", "vote_share"), ("lid2_lang", "lid2_share")):
        lab, share = (row.get(label_col) or "").strip(), row.get(share_col)
        if not lab or share in (None, ""):
            raise RunError(f"a judged document has no {label_col}/{share_col}: the {label_col.split('_')[0]} result is missing "
                           "(run lang_label_check.py with both models, GlotLID included)")
        got.append((lab, float(share)))
    votes = [s if lab == lang else 1.0 - s for lab, s in got if not lab.startswith(c["abstain_prefix"])]
    conf = min(votes) if votes else None
    if any(lab.startswith(c["abstain_prefix"]) for lab, _ in got):
        return conf, False, False, False
    (a, sa), (b, sb) = got
    line = c["min_vote_share"] - 1e-9
    fail = a == b and a != lang and sa >= line and sb >= line
    return conf, True, fail, a != b


def lid_conf(row, lang, cfg):
    return lid_eval(row, lang, cfg)[0]


def load_lid(path):
    """{doc_id: row} of a <pack>_lang.csv, the columns lid_eval needs. A file without the GlotLID columns is an error."""
    keep = ("verdict", "lid_lang", "vote_share", "lid2_lang", "lid2_share")
    rows = read_csv(path)
    have = set(rows[0]) if rows else set()
    missing = [k for k in ("doc_id",) + keep if k not in have]
    if missing:
        raise RunError(f"{path}: columns {missing} are missing (the second model, GlotLID, must be in the run: no --no-lid2)")
    return {r["doc_id"]: {k: r[k] for k in keep} for r in rows}


# ---------------------------------------------------------------- signal: boilerplate
_ND_TO_ZERO = {cp: "0" for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Nd"}
_LOWER = {cp: chr(cp).lower() for cp in
          list(range(0x41, 0x5B)) + list(range(0xC0, 0x250)) + list(range(0x1E00, 0x1F00)) if chr(cp).lower() != chr(cp)}
KEY_TABLE = {**_LOWER, **_ND_TO_ZERO}


def line_key(line):
    """64-bit key of a line: whitespace collapsed, every decimal digit (Unicode Nd) -> '0', Latin letters lower-cased.
    No other change: ZWJ and ZWNJ stay, a ligature such as U+FB01 stays."""
    s = " ".join(line.split()).translate(KEY_TABLE)
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def lines_of(text):
    """[(key, characters)] of the lines that have at least one letter. Characters are of the whitespace-collapsed line."""
    out = []
    for line in nfc(text).split("\n"):
        line = " ".join(line.split())
        if line and any(map(str.isalpha, line)):
            out.append((line_key(line), len(line)))
    return out


def text_hash(text):
    return hashlib.blake2b(nfc(text).encode("utf-8"), digest_size=8).digest()


class DocFreq:
    """Number of distinct document texts that contain each line key (sorted keys, counts)."""

    def __init__(self, keys, counts):
        self.keys = np.asarray(keys, dtype=np.uint64)
        self.counts = np.asarray(counts, dtype=np.int64)

    def count(self, keys):
        keys = np.asarray(keys, dtype=np.uint64)
        if not len(self.keys) or not len(keys):
            return np.zeros(len(keys), dtype=np.int64)
        idx = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return np.where(self.keys[idx] == keys, self.counts[idx], 0)

    def at_least(self, n):
        m = self.counts >= n
        return DocFreq(self.keys[m], self.counts[m])


def build_df(entries):
    """DocFreq from (text hash, line keys of the document): a text that is there twice counts once, and a line that
    is twice in one document counts once for it."""
    seen, parts = set(), []
    for h, keys in entries:
        if h in seen:
            continue
        seen.add(h)
        if len(keys):
            parts.append(np.unique(np.asarray(keys, dtype=np.uint64)))
    if not parts:
        return DocFreq([], [])
    k, c = np.unique(np.concatenate(parts), return_counts=True)
    return DocFreq(k, c)


def df_from_texts(texts):
    return build_df((text_hash(t), np.array([k for k, _ in lines_of(t)], dtype=np.uint64)) for t in texts)


def bp_from_lines(keys, chars, df, in_df, cfg):
    """Boilerplate share of a document's line characters. A line is boilerplate when at least min_other_docs OTHER
    documents have it: df minus the document itself when it is one of the documents df was built from."""
    if not len(keys):
        return 0.0
    chars = np.asarray(chars, dtype=np.int64)
    other = df.count(keys) - (1 if in_df else 0)
    return float(chars[other >= cfg["bp"]["min_other_docs"]].sum() / chars.sum())


def bp_of_text(text, df, in_df, cfg):
    lines = lines_of(text)
    return bp_from_lines(np.array([k for k, _ in lines], dtype=np.uint64), [n for _, n in lines], df, in_df, cfg)


def bp_fails(bp, cfg):
    return bp >= cfg["bp"]["fail_at"]


# ---------------------------------------------------------------- signal: perplexity (token-bigram Kneser-Ney)
def fold_of(doc_id, folds=2):
    return int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16], 16) % folds


def flat_prev(T, off, bos):
    """The previous token of every token of the concatenated documents (BOS at the start of each)."""
    prev = np.empty(len(T), dtype=np.int64)
    if len(T):
        prev[1:] = T[:-1]
        starts = off[:-1][off[1:] > off[:-1]]
        prev[starts] = bos
    return prev


def gather(T, off, idx):
    """The documents idx as one flat array and its offsets."""
    lens = off[idx + 1] - off[idx]
    flat = np.concatenate([T[off[i]:off[i + 1]] for i in idx]) if len(idx) else np.empty(0, dtype=T.dtype)
    return flat, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)


def chunks_of(lens, idx, max_tokens):
    """Split the document positions idx into runs of at most max_tokens tokens (one document may exceed it)."""
    run, size = [], 0
    for i in idx:
        if run and size + lens[i] > max_tokens:
            yield np.array(run, dtype=np.int64)
            run, size = [], 0
        run.append(i)
        size += lens[i]
    if run:
        yield np.array(run, dtype=np.int64)


def bigram_counts(docs, cfg, chunk_tokens=20_000_000):
    """(sorted bigram keys, counts) of token arrays; key = prev * key_base + cur, BOS before every document."""
    t = cfg["tokenizer"]
    K = np.empty(0, dtype=np.int64)
    C = np.empty(0, dtype=np.int64)
    lens = np.array([len(d) for d in docs], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    T = np.concatenate(docs).astype(np.int64) if len(docs) and off[-1] else np.empty(0, dtype=np.int64)
    for run in chunks_of(lens, np.arange(len(docs)), chunk_tokens):
        flat, o = gather(T, off, run)
        keys = flat_prev(flat, o, t["bos_id"]) * t["key_base"] + flat
        k, c = np.unique(keys, return_counts=True)
        if len(K):
            allk = np.concatenate([K, k])
            allc = np.concatenate([C, c])
            order = np.argsort(allk, kind="stable")
            allk, allc = allk[order], allc[order]
            first = np.concatenate([[True], allk[1:] != allk[:-1]])
            K, C = allk[first], np.add.reduceat(allc, np.flatnonzero(first))
        else:
            K, C = k, c
    return K, C


class KNModel:
    """Interpolated Kneser-Ney token-bigram model.

    P(w|v) = max(c(v,w) - D, 0) / c(v) + D * N1+(v.) / c(v) * P_cont(w); P_cont(w) when c(v) = 0.
    P_cont(w) = (N1+(.w) + 1) / (B + V): B bigram types, V the vocabulary, so it sums to 1 over the vocabulary."""

    def __init__(self, ukeys, ucnt, vocab, cfg):
        t = cfg["tokenizer"]
        self.base = t["key_base"]
        self.D = cfg["ppl"]["discount"]
        self.vocab = vocab
        self.ukeys = np.asarray(ukeys, dtype=np.int64)
        self.ucnt = np.asarray(ucnt, dtype=np.float64)
        prefix, w = self.ukeys // self.base, self.ukeys % self.base
        self.c_v = np.bincount(prefix, weights=self.ucnt, minlength=self.base)
        self.n1_v = np.bincount(prefix, minlength=self.base).astype(np.float64)
        n_w = np.bincount(w, minlength=self.base).astype(np.float64)
        self.pcont = (n_w + 1.0) / (len(self.ukeys) + vocab)

    def prob(self, prev, cur):
        prev = np.asarray(prev, dtype=np.int64)
        cur = np.asarray(cur, dtype=np.int64)
        keys = prev * self.base + cur
        if len(self.ukeys):
            idx = np.minimum(np.searchsorted(self.ukeys, keys), len(self.ukeys) - 1)
            c = np.where(self.ukeys[idx] == keys, self.ucnt[idx], 0.0)
        else:
            c = np.zeros(len(keys))
        cv, n1, pc = self.c_v[prev], self.n1_v[prev], self.pcont[cur]
        safe = np.maximum(cv, 1.0)
        return np.where(cv > 0, np.maximum(c - self.D, 0.0) / safe + self.D * n1 / safe * pc, pc)

    def save(self, path):
        np.savez(path, ukeys=self.ukeys, ucnt=self.ucnt, vocab=np.int64(self.vocab))

    @classmethod
    def load(cls, path, cfg):
        z = np.load(path, allow_pickle=False)
        return cls(z["ukeys"], z["ucnt"], int(z["vocab"]), cfg)


def train_kn(docs, vocab, cfg):
    k, c = bigram_counts(docs, cfg)
    return KNModel(k, c, vocab, cfg)


def _byte_to_unicode():
    """The byte-level BPE alphabet of the tokenizer (GPT-2's table): {byte: the character that stands for it}."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def bytes_own_script(b, script):
    """Does a token's byte string hold a letter (L or M) of the script? Complete characters are decoded; a character cut
    at the end of the token counts when its first two bytes (E0 + a second byte) fall in the script's block. A token that
    starts in the middle of a character, or holds only an E0 lead byte, cannot be told and counts as no."""
    dec = codecs.getincrementaldecoder("utf-8")(errors="ignore")
    text = dec.decode(b, final=False)
    ranges = SCRIPT_RANGES[script]
    if any(unicodedata.category(ch)[0] in "LM" and any(lo <= ord(ch) <= hi for lo, hi in ranges) for ch in text):
        return True
    pending = dec.getstate()[0]
    if len(pending) >= 2 and (pending[0] & 0xF0) == 0xE0:
        for lo, hi in ranges:
            for cp in range(lo, min(hi, 0xFFFF) + 1, 64):
                if pending[0] == 0xE0 | (cp >> 12) and pending[1] == 0x80 | ((cp >> 6) & 0x3F):
                    return True
    return False


def own_token_mask(tok, script, cfg):
    """bool array over token ids (and BOS): does the token hold a letter of the pack's own script."""
    t = cfg["tokenizer"]
    u2b = {c: b for b, c in _byte_to_unicode().items()}
    mask = np.zeros(t["key_base"], dtype=bool)
    for s, i in tok.get_vocab().items():
        try:
            b = bytes(u2b[ch] for ch in s)
        except KeyError:  # a special token
            continue
        if i < len(mask):
            mask[i] = bytes_own_script(b, script)
    return mask


def ln_ppl(model, doc, cfg, mask=None):
    """ln of the perplexity of one document: -(1/n) sum ln P(t_i | t_i-1), BOS first, over the positions i whose
    token is in mask (all positions when there is no mask). NaN under min_tokens such positions."""
    doc = np.asarray(doc, dtype=np.int64)
    use = np.ones(len(doc), dtype=bool) if mask is None else mask[doc]
    if int(use.sum()) < cfg["ppl"]["min_tokens"]:
        return float("nan")
    prev = np.concatenate([[cfg["tokenizer"]["bos_id"]], doc[:-1]])
    return float(-np.mean(np.log(model.prob(prev, doc))[use]))


def cross_fit_ppl(models, folds, T, off, cfg, mask=None, chunk_tokens=5_000_000):
    """(ln ppl, scored positions) of every document (flat tokens T with offsets off), each scored by the model of the
    OTHER fold, over the positions whose token is in mask (all when None). NaN when under min_tokens positions."""
    n_docs = len(off) - 1
    lens = off[1:] - off[:-1]
    out = np.full(n_docs, np.nan)
    counted = np.zeros(n_docs, dtype=np.int64)
    bos, min_n = cfg["tokenizer"]["bos_id"], cfg["ppl"]["min_tokens"]
    for f in range(len(models)):
        model = models[(f + 1) % len(models)]
        for run in chunks_of(lens, np.flatnonzero(np.asarray(folds) == f), chunk_tokens):
            flat, o = gather(T, off, run)
            if not len(flat):
                continue
            w = np.ones(len(flat)) if mask is None else mask[flat].astype(np.float64)
            lp = np.log(model.prob(flat_prev(flat, o, bos), flat)) * w
            cs, cn = np.concatenate([[0.0], np.cumsum(lp)]), np.concatenate([[0.0], np.cumsum(w)])
            n = cn[o[1:]] - cn[o[:-1]]
            with np.errstate(divide="ignore", invalid="ignore"):
                score = -(cs[o[1:]] - cs[o[:-1]]) / n
            out[run] = np.where(n >= min_n, score, np.nan)
            counted[run] = n.astype(np.int64)
    return out, counted


def fit_z(scores, cfg):
    """{'median', 'mad', 'n'} of the finite scores, or None when under min_docs_for_z of them or the MAD is 0."""
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) < cfg["ppl"]["min_docs_for_z"]:
        return None
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    return None if mad == 0.0 else {"median": med, "mad": mad, "n": int(len(s))}


def z_of(score, stats, cfg):
    if stats is None or score is None or not math.isfinite(score):
        return None
    return (score - stats["median"]) / (cfg["ppl"]["mad_scale"] * stats["mad"])


def ppl_fails(z, cfg):
    return z is not None and z > cfg["ppl"]["z_fail"]


# ---------------------------------------------------------------- features of a set of documents
def check_tokenizer(cfg, path):
    from tokenizers import Tokenizer  # noqa: PLC0415
    want = cfg["tokenizer"].get("sha256")
    if want:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise SystemExit(f"tokenizer {path}: sha256 {h.hexdigest()} is not the config's {want}")
    tok = Tokenizer.from_file(str(path))
    if tok.get_vocab_size() != cfg["tokenizer"]["vocab_size"]:
        raise SystemExit(f"tokenizer vocabulary is {tok.get_vocab_size()}, the config says {cfg['tokenizer']['vocab_size']}")
    return tok


def tokenizer_path(cfg, override=None):
    return Path(override) if override else cfg_path(cfg, cfg["tokenizer"]["path"])


def featurize(files, cfg, script, tok, batch_size=500):
    """Everything per document that does not need a model: tokens, letter counts, line keys. files = [(path, part)].
    Text never leaves this function."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    f = {"doc_id": [], "part": [], "fold": [], "n_tokens": [], "letters": [], "own": [], "latin": [], "hash": [],
         "keys": [], "chars": []}
    toks = []
    for path, part in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["doc_id", "text"]):
            ids = batch.column("doc_id").to_pylist()
            texts = [t or "" for t in batch.column("text").to_pylist()]
            for d, t, e in zip(ids, texts, tok.encode_batch(texts, add_special_tokens=False)):
                t = nfc(t)
                own, total, latin = letter_stats(t, script)
                lines = lines_of(t)
                toks.append(np.asarray(e.ids, dtype=np.int32))
                f["doc_id"].append(d)
                f["part"].append(part)
                f["fold"].append(fold_of(d, cfg["ppl"]["folds"]))
                f["n_tokens"].append(len(e.ids))
                f["letters"].append(total)
                f["own"].append(own)
                f["latin"].append(latin)
                f["hash"].append(text_hash(t))
                f["keys"].append(np.array([k for k, _ in lines], dtype=np.uint64))
                f["chars"].append(np.array([n for _, n in lines], dtype=np.int64))
    if len(set(f["doc_id"])) != len(f["doc_id"]):
        raise ValueError("a doc_id is in more than one place in the same pack")
    lens = np.array([len(t) for t in toks], dtype=np.int64)
    f["T"] = np.concatenate(toks).astype(np.int32) if len(toks) and lens.sum() else np.empty(0, dtype=np.int32)
    f["off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return f


STAGE1_ARRAYS = ("doc_id", "part", "fold", "n_tokens", "letters", "own", "latin", "bp", "T", "off")


def save_stage1(path, f):
    np.savez(path, **{k: np.asarray(f[k]) for k in STAGE1_ARRAYS})


def load_stage1(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in STAGE1_ARRAYS}


# ---------------------------------------------------------------- combine
QUALITY_COLS = ["doc_id", "part", "n_tokens", "all_letters", "p", "latin_share", "bp", "lid_verdict", "lid_conf", "lid_lang",
                "lid2_lang", "lid_split", "ppl_tokens", "ln_ppl", "z_ppl", "fail_lid", "fail_script", "fail_ppl", "fail_bp",
                "judged_lid", "judged_ppl", "n_failed", "failed", "keep"]


def fmt(x, nd=4):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def combine_rows(cfg, f, lids, ppl, stats, ppl_tokens):
    """One row per document from the features f, the language-ID rows lids (a list of dicts, or None when the signal is
    left out), the ln ppl and scored positions of each document and the language's z stats. Decisions use the unrounded
    values; the CSV holds p, bp and ln ppl with 4 decimals and z with 4."""
    rows = []
    for i, d in enumerate(f["doc_id"]):
        letters, own = int(f["letters"][i]), int(f["own"][i])
        p = own / letters if letters else 0.0
        lrow = lids[i] if lids is not None else None
        conf, judged, lid_fail, split = lid_eval(lrow, f["_lang"], cfg) if lrow is not None else (None, False, False, False)
        z = z_of(float(ppl[i]), stats, cfg)
        fails = {"lid": lid_fail, "script": script_fails(letters, p, cfg), "ppl": ppl_fails(z, cfg),
                 "bp": bp_fails(float(f["bp"][i]), cfg)}
        failed = [s for s in SIGNALS if fails[s]]
        rows.append({
            "doc_id": d, "part": str(f["part"][i]), "n_tokens": int(f["n_tokens"][i]), "all_letters": letters,
            "p": fmt(p), "latin_share": fmt(int(f["latin"][i]) / letters if letters else 0.0), "bp": fmt(float(f["bp"][i])),
            "lid_verdict": lrow["verdict"] if lrow else "", "lid_conf": fmt(conf),
            "lid_lang": lrow["lid_lang"] if lrow else "", "lid2_lang": lrow["lid2_lang"] if lrow else "", "lid_split": int(split),
            "ppl_tokens": int(ppl_tokens[i]), "ln_ppl": fmt(float(ppl[i])), "z_ppl": fmt(z, 4),
            **{f"fail_{s}": int(fails[s]) for s in SIGNALS},
            "judged_lid": int(judged), "judged_ppl": int(z is not None), "n_failed": len(failed),
            "failed": ";".join(failed), "keep": int(not failed)})
    return rows


# ---------------------------------------------------------------- run
def pack_files(cap1_dir, pack):
    files = sorted((Path(cap1_dir) / pack).glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"{pack}: no parquet under {Path(cap1_dir) / pack}")
    return [(p, p.parent.name) for p in files]


def stage1_worker(args):
    """One pack: features, line counts of Part_1 (distinct texts), boilerplate share of every document."""
    cfg, pack, cap1_dir, work_dir, tok_path = args
    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = check_tokenizer(cfg, tok_path)
    script = cfg["lang_script"][cfg["packs"][pack]]
    f = featurize(pack_files(cap1_dir, pack), cfg, script, tok)
    train = [i for i, p in enumerate(f["part"]) if p == TRAIN_PART]
    df = build_df((f["hash"][i], f["keys"][i]) for i in train)
    in_df = np.array([p == TRAIN_PART for p in f["part"]])
    f["bp"] = np.array([bp_from_lines(f["keys"][i], f["chars"][i], df, bool(in_df[i]), cfg) for i in range(len(in_df))])
    save_stage1(Path(work_dir) / f"{pack}_stage1.npz", f)
    keep = df.at_least(cfg["bp"]["min_other_docs"])  # all a later set needs: lines in at least that many documents
    np.savez(Path(work_dir) / f"{pack}_df.npz", keys=keep.keys, counts=keep.counts)
    print(f"  {pack}: {len(in_df)} docs, {int(f['off'][-1])} tokens, {len(df.keys)} line keys ({time.time() - t0:.0f}s)", flush=True)
    return pack, len(in_df), int(f["off"][-1])


def lang_worker(args):
    """One language: the two fold models on the clean reference documents of Part_1, z, the combine, the CSVs.
    A missing input or a degenerate fit stops the run (RunError), unless there is no language-ID signal (--no-lid, the
    smoke test): then the problems are written to <lang>_stats.json under 'warnings' and the run goes on."""
    cfg, lang, packs, work_dir, lid_dir, no_lid, tok_path = args
    t0 = time.time()
    work_dir = Path(work_dir)
    parts = [load_stage1(work_dir / f"{p}_stage1.npz") for p in packs]
    f = {k: np.concatenate([x[k] for x in parts]) for k in STAGE1_ARRAYS if k not in ("T", "off")}
    f["T"] = np.concatenate([x["T"] for x in parts])
    lens = np.concatenate([x["off"][1:] - x["off"][:-1] for x in parts])
    f["off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    f["_lang"] = lang
    sizes = [len(x["doc_id"]) for x in parts]
    lids = None
    if not no_lid:
        lids = []
        for p, x in zip(packs, parts):
            table = load_lid(Path(lid_dir) / f"{p}_lang.csv")
            ids = [str(d) for d in x["doc_id"]]
            missing = [d for d in ids if d not in table]
            if missing:
                raise RunError(f"{p}: {len(missing)} documents have no row in {p}_lang.csv, e.g. {missing[0]}")
            lids += [table[d] for d in ids]
    pc = cfg["ppl"]
    letters = f["letters"].astype(np.float64)
    purity = np.divide(f["own"], letters, out=np.zeros(len(letters)), where=letters > 0)
    ok = (f["part"] == TRAIN_PART) & (purity >= pc["ref_min_purity"]) & (f["bp"] < pc["ref_max_bp"]) & (f["n_tokens"] >= pc["min_tokens"])
    if lids is not None:
        ok &= np.array([r["lid_lang"] == lang and r["lid2_lang"] == lang for r in lids])
    problems = []
    models, ref_docs, ref_tokens = [], [], []
    for fold in range(pc["folds"]):
        idx = np.flatnonzero(ok & (f["fold"] == fold))
        docs = [f["T"][f["off"][i]:f["off"][i + 1]] for i in idx]
        if not docs:
            problems.append(f"{lang}: no reference documents in fold {fold}")
        m = train_kn(docs, cfg["tokenizer"]["vocab_size"], cfg)
        m.save(work_dir / f"{lang}_f{fold}.npz")
        models.append(m)
        ref_docs.append(int(len(idx)))
        ref_tokens.append(int(sum(len(d) for d in docs)))
    start, info = 0, {}
    for p, n in zip(packs, sizes):
        n_ref = int(ok[start:start + n].sum())
        info[p] = {"docs": int(n), "ref_docs": n_ref}
        if not n_ref:
            problems.append(f"{p}: no reference documents")
        start += n
    mask = own_token_mask(check_tokenizer(cfg, tok_path), cfg["lang_script"][lang], cfg)
    ppl, ppl_tokens = cross_fit_ppl(models, f["fold"], f["T"], f["off"], cfg, mask)
    stats = fit_z(ppl[f["part"] == TRAIN_PART], cfg)
    if stats is None:
        problems.append(f"{lang}: no z statistics (under {pc['min_docs_for_z']} scored Part_1 documents, or a MAD of 0)")
    summary = {"lang": lang, "packs": list(packs), "folds": pc["folds"], "ref_docs": ref_docs, "ref_docs_total": sum(ref_docs),
               "ref_tokens": ref_tokens, "bigram_types": [int(len(m.ukeys)) for m in models], "no_lid": bool(no_lid),
               "z_stats": stats, "z_fail": pc["z_fail"], "lid_1061_sha": cfg["lid_1061"]["sha"], "packs_info": info,
               "warnings" if no_lid else "errors": problems}
    start = 0
    out = []
    for p, n in zip(packs, sizes):
        sl = slice(start, start + n)
        fp = {k: f[k][sl] for k in f if k not in ("T", "off", "_lang")}
        fp["_lang"] = lang
        rows = combine_rows(cfg, fp, lids[sl] if lids is not None else None, ppl[sl], stats, ppl_tokens[sl])
        nj = sum(r["judged_ppl"] == 0 for r in rows)
        info[p].update(not_judged_ppl=nj, not_judged_ppl_pct=round(100 * nj / n, 2) if n else 0.0)
        out.append((p, rows))
        start += n
    (work_dir / f"{lang}_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if problems and not no_lid:
        raise RunError("; ".join(problems))
    for p, rows in out:
        write_csv(work_dir / f"{p}_quality.csv", rows, QUALITY_COLS)
    for w in problems:
        print(f"WARNING {w}", file=sys.stderr)
    print(f"  {lang}: reference docs {ref_docs}, z stats {stats and {k: round(v, 3) for k, v in stats.items()}} ({time.time() - t0:.0f}s)", flush=True)
    return lang


def pmap(fn, jobs, procs):
    if procs <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp  # noqa: PLC0415
    with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        return pool.map(fn, jobs, chunksize=1)


def run(cfg, cap1_dir, lid_dir, work_dir, packs=None, procs=4, no_lid=False, tokenizer=None):
    packs = list(packs or cfg["packs"])
    unknown = [p for p in packs if p not in cfg["packs"]]
    if unknown:
        raise SystemExit(f"not in the config: {unknown}")
    if not no_lid and lid_dir is None:
        raise SystemExit("--lid-dir is needed, or --no-lid to leave the language-ID signal out")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tokenizer_path(cfg, tokenizer)
    check_tokenizer(cfg, tok_path)
    print(f"stage 1: {len(packs)} packs, {procs} processes")
    pmap(stage1_worker, [(cfg, p, cap1_dir, work_dir, tok_path) for p in packs], procs)
    langs = defaultdict(list)
    for p in packs:
        langs[cfg["packs"][p]].append(p)
    print(f"stage 2: {len(langs)} languages")
    pmap(lang_worker, [(cfg, lang, ps, work_dir, lid_dir, no_lid, tok_path) for lang, ps in langs.items()], procs)


# ---------------------------------------------------------------- apply
def apply(cfg, work_dir, parquet_dir, set_name, lid_dir, no_lid, packs=None, tokenizer=None):
    """Score another set (<parquet_dir>/<pack>.parquet) with the models, z stats and line counts that run saved."""
    work_dir = Path(work_dir)
    tok = check_tokenizer(cfg, tokenizer_path(cfg, tokenizer))
    skipped = []
    for pack in packs or cfg["packs"]:
        src = Path(parquet_dir) / f"{pack}.parquet"
        if src.exists():
            files = [(src, set_name)]
        elif (Path(parquet_dir) / pack).is_dir():  # the Cap1 layout: <pack>/<part>/part-*.parquet, every file, all one set
            files = [(path, set_name) for path, _ in pack_files(parquet_dir, pack)]
        else:
            print(f"{pack}: no {src.name} (or {pack}/ folder) in {parquet_dir}, skipped", file=sys.stderr)
            skipped.append(pack)
            continue
        lang = cfg["packs"][pack]
        stats_file = work_dir / f"{lang}_stats.json"
        if not stats_file.exists():
            raise RunError(f"{stats_file} not found: run the full run step first")
        stats = json.loads(stats_file.read_text(encoding="utf-8"))["z_stats"]
        if stats is None:
            raise RunError(f"{stats_file} has no z statistics: the run that made it had none")
        models = [KNModel.load(work_dir / f"{lang}_f{k}.npz", cfg) for k in range(cfg["ppl"]["folds"])]
        z = np.load(work_dir / f"{pack}_df.npz", allow_pickle=False)
        df = DocFreq(z["keys"], z["counts"])
        f = featurize(files, cfg, cfg["lang_script"][lang], tok)
        f["bp"] = np.array([bp_from_lines(f["keys"][i], f["chars"][i], df, False, cfg) for i in range(len(f["doc_id"]))])
        f["_lang"] = lang
        lids = None
        if not no_lid:
            table = load_lid(Path(lid_dir) / f"{pack}_lang.csv")
            missing = [d for d in f["doc_id"] if d not in table]
            if missing:
                raise RunError(f"{pack}: {len(missing)} documents have no language-ID row, e.g. {missing[0]}")
            lids = [table[d] for d in f["doc_id"]]
        mask = own_token_mask(tok, cfg["lang_script"][lang], cfg)
        ppl, ppl_tokens = cross_fit_ppl(models, f["fold"], f["T"], f["off"], cfg, mask)
        write_csv(work_dir / f"{pack}_{set_name}_quality.csv", combine_rows(cfg, f, lids, ppl, stats, ppl_tokens), QUALITY_COLS)
    if skipped:  # a missing input is an error, not a quiet skip
        raise RunError(f"{len(skipped)} packs have no parquet in {parquet_dir} and were not scored: {', '.join(skipped)}")


# ---------------------------------------------------------------- table
PARTS = (TRAIN_PART, "Heldout", "all")
SUM_COLS = (["docs", "tokens_p1536", "removed_docs", "removed_pct", "removed_tokens", "removed_tokens_pct"]
            + [f"fail_{s}_{u}" for s in SIGNALS for u in ("docs", "tokens")] + [f"only_{s}_docs" for s in SIGNALS]
            + ["not_judged_lid", "lid_split_docs", "not_judged_ppl", "latin_025_050_kept"])


def summarise(rows, cfg):
    """The columns of by_lang and by_pack for a list of per-document rows (CSV strings)."""
    lo, hi = cfg["script"]["latin_report_low"], cfg["script"]["latin_report_high"]
    n_tok = sum(int(r["n_tokens"]) for r in rows)
    out = {"docs": len(rows), "tokens_p1536": n_tok}
    rem = [r for r in rows if r["keep"] == "0"]
    out.update(removed_docs=len(rem), removed_pct=pct(len(rem), len(rows)), removed_tokens=sum(int(r["n_tokens"]) for r in rem))
    out["removed_tokens_pct"] = pct(out["removed_tokens"], n_tok)
    for s in SIGNALS:
        hit = [r for r in rows if r[f"fail_{s}"] == "1"]
        out[f"fail_{s}_docs"] = len(hit)
        out[f"fail_{s}_tokens"] = sum(int(r["n_tokens"]) for r in hit)
        out[f"only_{s}_docs"] = sum(r["failed"] == s for r in rows)
    out["not_judged_lid"] = sum(r["judged_lid"] == "0" for r in rows)
    out["lid_split_docs"] = sum(r["lid_split"] == "1" for r in rows)
    out["not_judged_ppl"] = sum(r["judged_ppl"] == "0" for r in rows)
    out["latin_025_050_kept"] = sum(r["keep"] == "1" and lo <= float(r["latin_share"] or 0) < hi for r in rows)
    return out


SENS_COLS = ["lang", "part", "z_line", "removed_docs", "removed_pct", "removed_tokens", "removed_tokens_pct", "fail_ppl_docs"]
LID_COLS = ["lang", "part", "lid_verdict", "docs", "judged_lid_docs", "fail_lid_docs", "fail_lid_tokens", "lid_split_docs"]


def z_sensitivity(rows, lang, part, cfg):
    """Removed documents and tokens when the perplexity line is z > t, for each t of cfg ppl.z_sensitivity: a document
    is removed when it fails lid, script or bp, or is judged and has z_ppl > t (z as written, 4 decimals)."""
    out = []
    n_tok = sum(int(r["n_tokens"]) for r in rows)
    for t in cfg["ppl"]["z_sensitivity"]:
        hit = [r for r in rows if "1" in (r["fail_lid"], r["fail_script"], r["fail_bp"])
               or (r["judged_ppl"] == "1" and float(r["z_ppl"]) > t)]
        by_ppl = sum(r["judged_ppl"] == "1" and float(r["z_ppl"]) > t for r in rows)
        tok = sum(int(r["n_tokens"]) for r in hit)
        out.append({"lang": lang, "part": part, "z_line": f"{t:g}", "removed_docs": len(hit), "removed_pct": pct(len(hit), len(rows)),
                    "removed_tokens": tok, "removed_tokens_pct": pct(tok, n_tok), "fail_ppl_docs": by_ppl})
    return out


def lid_by_verdict(rows, lang, part):
    """Per #1061 verdict class (agree, mislabelled, uncertain, short, ...): how many documents fail the LID line."""
    out = []
    for v in sorted({r["lid_verdict"] for r in rows}):
        sel = [r for r in rows if r["lid_verdict"] == v]
        fail = [r for r in sel if r["fail_lid"] == "1"]
        out.append({"lang": lang, "part": part, "lid_verdict": v or "(no language-ID input)", "docs": len(sel),
                    "judged_lid_docs": sum(r["judged_lid"] == "1" for r in sel), "fail_lid_docs": len(fail),
                    "fail_lid_tokens": sum(int(r["n_tokens"]) for r in fail), "lid_split_docs": sum(r["lid_split"] == "1" for r in sel)})
    return out


REMOVED_COLS = ["pack", "part", "doc_id", "n_tokens", "lid_conf", "lid_lang", "lid2_lang", "p", "z_ppl", "bp", "failed"]


def table(cfg, work_dir, out_dir, packs=None, md_out=None):
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs = [p for p in (packs or cfg["packs"]) if (work_dir / f"{p}_quality.csv").exists()]
    if not packs:
        raise SystemExit(f"no <pack>_quality.csv in {work_dir}")
    by_pack, by_lang, removed, sens, by_verdict = [], [], [], [], []
    per_lang = defaultdict(list)
    for p in packs:
        lang = cfg["packs"][p]
        rows = read_csv(work_dir / f"{p}_quality.csv")
        per_lang[lang] += rows
        for part in PARTS:
            sel = rows if part == "all" else [r for r in rows if r["part"] == part]
            if sel or part == "all":
                by_pack.append({"lang": lang, "pack": p, "part": part, **summarise(sel, cfg)})
        removed += [{"pack": p, **r} for r in rows if r["keep"] == "0"]
    for lang, rows in per_lang.items():
        for part in PARTS:
            sel = rows if part == "all" else [r for r in rows if r["part"] == part]
            if sel or part == "all":
                by_lang.append({"lang": lang, "part": part, **summarise(sel, cfg)})
                sens += z_sensitivity(sel, lang, part, cfg)
                by_verdict += lid_by_verdict(sel, lang, part)
    write_csv(out_dir / "indic_quality_by_pack.csv", by_pack, ["lang", "pack", "part"] + list(SUM_COLS))
    write_csv(out_dir / "indic_quality_by_lang.csv", by_lang, ["lang", "part"] + list(SUM_COLS))
    write_csv(out_dir / "indic_quality_z_sensitivity.csv", sens, SENS_COLS)
    write_csv(out_dir / "indic_quality_lid_by_verdict.csv", by_verdict, LID_COLS)
    ids = out_dir / "indic_quality_removed_ids.csv"
    for stale in out_dir.glob("indic_quality_removed_ids_*.csv"):
        stale.unlink()
    write_csv(ids, removed, REMOVED_COLS)
    if ids.stat().st_size > cfg["removed_ids_max_bytes"]:  # over the repo's file-size line: one file per language
        ids.unlink()
        for lang in sorted(per_lang):
            write_csv(out_dir / f"indic_quality_removed_ids_{lang}.csv", [r for r in removed if cfg["packs"][r["pack"]] == lang], REMOVED_COLS)
    if md_out:
        cols = ["docs", "tokens_p1536", "removed_docs", "removed_pct", "removed_tokens_pct"] + [f"fail_{s}_docs" for s in SIGNALS]
        text = ("## By language\n\n" + md_table([r for r in by_lang if r["part"] == "all"], ["lang"] + cols)
                + "\n## By pack\n\n" + md_table([r for r in by_pack if r["part"] == "all"], ["pack"] + cols))
        Path(md_out).write_text(text, encoding="utf-8")  # md_table already refused any text
        print(f"wrote {md_out}")


# ---------------------------------------------------------------- harm
def harm_allowed(n, cfg):
    """harm_test_indic.py: a gold set may lose limit_pct percent of its documents or min_docs, whichever is more."""
    return max(cfg["harm"]["min_docs"], n * cfg["harm"]["limit_pct"] / 100)


def harm_result(removed, n, cfg):
    return "PASS" if removed <= harm_allowed(n, cfg) else "FAIL"


def harm(cfg, work_dir, gold_dir, labels_dir, out_dir, packs=None, set_name="diag"):
    """Per diagnosis pack: how many gold documents the score removes, and what the readers had said of the removed
    documents (verdict and disease codes, as counts). The result is reported, never tuned."""
    work_dir = Path(work_dir)
    for what, d in (("--gold-dir", gold_dir), ("--labels-dir", labels_dir)):
        if not Path(d).is_dir():
            raise RunError(f"{what} {d} does not exist: the harm test needs the gold sets and the readers' labels")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out, problems = [], []
    for pack in packs or cfg["packs"]:
        q = work_dir / f"{pack}_{set_name}_quality.csv"
        if not q.exists():
            continue
        rows = {r["doc_id"]: r for r in read_csv(q)}
        gold_file = Path(gold_dir) / f"{pack}_gold.csv"
        gold = {r["doc_id"] for r in read_csv(gold_file)} if gold_file.exists() else set()
        scored = gold & set(rows)
        gold_removed = [d for d in scored if rows[d]["keep"] == "0"]
        row = {"pack": pack, "lang": cfg["packs"][pack], "scored_docs": len(rows), "removed_docs": sum(r["keep"] == "0" for r in rows.values()),
               "gold_docs": len(gold), "gold_scored": len(scored), "gold_removed": len(gold_removed),
               "allowed": f"{harm_allowed(len(scored), cfg):g}" if gold else "",
               "result": harm_result(len(gold_removed), len(scored), cfg) if gold else "no gold set"}
        for s in SIGNALS:
            row[f"gold_removed_{s}"] = sum(rows[d][f"fail_{s}"] == "1" for d in scored)
        verdicts, codes, labelled, labelled_removed = Counter(), Counter(), set(), set()
        label_files = sorted((Path(labels_dir) / pack).glob("*/labels.csv"))
        if gold and not label_files:
            problems.append(pack)
        for f in label_files:
            for r in read_csv(f):
                d = r.get("doc_id")
                if d not in rows:
                    continue
                labelled.add(d)
                if rows[d]["keep"] == "0":
                    labelled_removed.add(d)
                    verdicts[r.get("verdict", "")] += 1
                    codes.update(c.strip() for c in (r.get("diseases") or "").replace(",", ";").split(";") if c.strip())
        row.update(labelled_docs=len(labelled), labelled_removed_docs=len(labelled_removed),
                   removed_reader_verdicts="; ".join(f"{k}:{n}" for k, n in verdicts.most_common()),
                   removed_top_disease_codes="; ".join(f"{k}:{n}" for k, n in codes.most_common(5)))
        out.append(row)
    cols = ["pack", "lang", "scored_docs", "removed_docs", "gold_docs", "gold_scored", "gold_removed", "allowed", "result",
            *[f"gold_removed_{s}" for s in SIGNALS], "labelled_docs", "labelled_removed_docs", "removed_reader_verdicts",
            "removed_top_disease_codes"]
    if problems:  # a gold set with no reader labels would report "0 labelled" as if it were a result
        raise RunError(f"no <pack>/<reader>/labels.csv under {labels_dir} for: {', '.join(problems)}")
    write_csv(Path(out_dir) / "indic_quality_harm.csv", out, cols)
    return out


# ---------------------------------------------------------------- sample
def pick_sample(work_dir, packs, lang, cfg, seed=None, per_signal=None, part=None):
    """[(signal, doc_id)]: removed documents of the language (training part), at most per_signal for each signal,
    fixed seed. The signal with the fewest candidates is filled first, so a rare one is not crowded out."""
    c = cfg["sample"]
    seed = c["seed"] if seed is None else seed
    per_signal = c["per_signal"] if per_signal is None else per_signal
    part = part or c["part"]
    cand = {s: [] for s in SIGNALS}
    for p in packs or [p for p, l in cfg["packs"].items() if l == lang]:
        f = Path(work_dir) / f"{p}_quality.csv"
        if cfg["packs"][p] != lang or not f.exists():
            continue
        for r in read_csv(f):
            if r["keep"] == "0" and r["part"] == part:
                for s in SIGNALS:
                    if r[f"fail_{s}"] == "1":
                        cand[s].append(r["doc_id"])
    rng, taken, out = random.Random(seed), set(), []
    for s in sorted(SIGNALS, key=lambda s: (len(cand[s]), s)):
        pool = sorted(set(cand[s]) - taken)
        rng.shuffle(pool)
        for d in pool[:per_signal]:
            taken.add(d)
            out.append((s, d))
    return out


REPO_ROOT = HERE.parents[2]


def write_private_excerpt(folder, doc_id, header, text, max_chars):
    """The one place document text is written: an excerpt for a reader, in a scratch folder. Never a repo file: a
    folder inside this repository is refused (the CSV and Markdown writers refuse text anyway)."""
    folder = Path(folder).resolve()
    if REPO_ROOT == folder or REPO_ROOT in folder.parents:
        raise ValueError(f"{folder} is inside the repository: excerpts go to a scratch folder only")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{doc_id}.txt").write_text(f"{header}\n\n{nfc(text)[:max_chars]}\n", encoding="utf-8")


def sample(cfg, work_dir, cap1_dir, out_dir, lang=None, seed=None, per_signal=None):
    """The reader's sheet (IDs and empty answer columns) to out_dir; the excerpts to <work_dir>/read_<lang>/ only."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    lang = lang or cfg["sample"]["lang"]
    picked = pick_sample(work_dir, None, lang, cfg, seed, per_signal)
    want = {d: s for s, d in picked}
    scores = {}
    packs = [p for p, lg in cfg["packs"].items() if lg == lang]
    for p in packs:
        f = Path(work_dir) / f"{p}_quality.csv"
        if f.exists():
            scores.update({r["doc_id"]: r for r in read_csv(f) if r["doc_id"] in want})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    folder = Path(work_dir) / f"read_{lang}"
    folder.mkdir(parents=True, exist_ok=True)
    found = set()
    for p in packs:
        for path, part in (pack_files(cap1_dir, p) if (Path(cap1_dir) / p).exists() else []):
            if part != cfg["sample"]["part"]:
                continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["doc_id", "text"]):
                for d, t in zip(batch.column("doc_id").to_pylist(), batch.column("text").to_pylist()):
                    if d in want:
                        r = scores[d]
                        head = "".join(f"{k}={r[k]}  " for k in ("signal", "n_tokens", "p", "lid_conf", "z_ppl", "bp", "failed") if k in r)
                        write_private_excerpt(folder, d, f"pack={p} signal={want[d]}  {head}", t, cfg['sample']['max_chars'])
                        found.add(d)
    if found != set(want):
        raise SystemExit(f"{len(set(want) - found)} sampled documents were not found under {cap1_dir}")
    rows = [{"doc_id": d, "signal": s, "removal_right": "", "disease_code": "", "reader": ""} for s, d in picked]
    write_csv(Path(out_dir) / f"indic_quality_{lang}_read.csv", rows, ["doc_id", "signal", "removal_right", "disease_code", "reader"])
    print(f"excerpts in {folder} (not for the repo)")


# ---------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=HERE / "indic_quality_config.json")
    ap.add_argument("--tokenizer", type=Path, help="a tokenizer.json other than the config's (its sha256 must match the config)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cap1-dir", type=Path, required=True)
    r.add_argument("--lid-dir", type=Path, help="folder of the <pack>_lang.csv files of lang_label_check.py run (#1061)")
    r.add_argument("--work-dir", type=Path, required=True)
    r.add_argument("--packs", help="comma-separated packs (default: all in the config)")
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--no-lid", action="store_true", help="leave the language-ID signal out (and out of the reference set)")
    a_ = sub.add_parser("apply")
    a_.add_argument("--work-dir", type=Path, required=True)
    a_.add_argument("--parquet-dir", type=Path, required=True, help="folder of <pack>.parquet (doc_id, text), or of <pack>/<part>/part-*.parquet (every file is read)")
    a_.add_argument("--set-name", default="diag")
    a_.add_argument("--lid-dir", type=Path)
    a_.add_argument("--no-lid", action="store_true")
    a_.add_argument("--packs")
    t = sub.add_parser("table")
    t.add_argument("--work-dir", type=Path, required=True)
    t.add_argument("--out-dir", type=Path, default=HERE)
    t.add_argument("--packs")
    t.add_argument("--md-out", type=Path, help="also the headline tables as Markdown")
    h = sub.add_parser("harm")
    h.add_argument("--work-dir", type=Path, required=True)
    h.add_argument("--gold-dir", type=Path, default=HERE.parent / "gold")
    h.add_argument("--labels-dir", type=Path, default=HERE.parents[2] / "diagnosis" / "submissions")
    h.add_argument("--out-dir", type=Path, default=HERE)
    h.add_argument("--set-name", default="diag")
    h.add_argument("--packs")
    s = sub.add_parser("sample")
    s.add_argument("--work-dir", type=Path, required=True)
    s.add_argument("--cap1-dir", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, default=HERE)
    s.add_argument("--lang")
    s.add_argument("--seed", type=int)
    s.add_argument("--per-signal", type=int)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    packs = a.packs.split(",") if getattr(a, "packs", None) else None
    try:
        dispatch(a, cfg, packs)
    except RunError as e:
        sys.exit(f"error: {e}")


def dispatch(a, cfg, packs):
    if a.cmd == "run":
        run(cfg, a.cap1_dir, a.lid_dir, a.work_dir, packs, a.procs, a.no_lid, a.tokenizer)
    elif a.cmd == "apply":
        apply(cfg, a.work_dir, a.parquet_dir, a.set_name, a.lid_dir, a.no_lid, packs, a.tokenizer)
    elif a.cmd == "table":
        table(cfg, a.work_dir, a.out_dir, packs, a.md_out)
    elif a.cmd == "harm":
        harm(cfg, a.work_dir, a.gold_dir, a.labels_dir, a.out_dir, packs, a.set_name)
    else:
        sample(cfg, a.work_dir, a.cap1_dir, a.out_dir, a.lang, a.seed, a.per_signal)


if __name__ == "__main__":
    main()
