"""Fill-in-the-middle (FIM) transform for one document of token ids, applied when the loader reads the document.

A selected document body (the ids before its EOS) is cut at two random points into prefix, middle, suffix and rewritten as
  PSM:  <fim_prefix> prefix <fim_suffix> suffix <fim_middle> middle
  SPM:  <fim_prefix> <fim_suffix> suffix <fim_middle> prefix middle      (Bavarian et al. 2022)
and the EOS is put back. The result is exactly 3 ids longer than the input. Selection, cut points and mode come from a key made of
(seed, pack, doc): the same document gives the same result in every epoch pass of the same run, on every rank, after every restart.
No rate, marker id or mode share has a default: the caller passes all of them.
"""
from __future__ import annotations

import hashlib

import numpy as np

EXTRA = 3  # the three marker ids a FIM document carries


def _rng(seed: int, pack: str, doc: int) -> np.random.Generator:
    h = hashlib.sha256(f"fim|{seed}|{pack}|{doc}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little"))


def _splitmix(x: np.ndarray) -> np.ndarray:
    """splitmix64 on a uint64 array: a cheap, well-mixed hash that vectorises over all documents of a pack."""
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def selected_mask(seed: int, pack: str, n_docs: int, rate: float) -> np.ndarray:
    """bool [n_docs]: which documents of a pack are rewritten. One value per document, from (seed, pack, doc) only."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"fim rate {rate} must be in [0, 1]")
    key = np.uint64(int.from_bytes(hashlib.sha256(f"fim-select|{seed}|{pack}".encode()).digest()[:8], "little"))
    u = _splitmix(np.arange(n_docs, dtype=np.uint64) ^ key)
    return (u >> np.uint64(11)).astype(np.float64) / float(1 << 53) < rate


def selected(seed: int, pack: str, doc: int, rate: float) -> bool:
    """True when this document is rewritten; the same value selected_mask gives for it."""
    return bool(selected_mask(seed, pack, doc + 1, rate)[doc])


def apply(doc_ids: np.ndarray, *, seed: int, pack: str, doc: int, prefix_id: int, suffix_id: int, middle_id: int, spm_rate: float, eos_id: int) -> np.ndarray:
    """doc_ids: the document's ids including its final EOS. Returns the FIM form (3 ids longer, EOS last)."""
    doc_ids = np.asarray(doc_ids, dtype=np.int64)
    if len(doc_ids) < 1 or int(doc_ids[-1]) != eos_id:
        raise ValueError(f"{pack} doc {doc}: a document must end with EOS {eos_id}")
    body = doc_ids[:-1]
    g = _rng(seed, pack, doc)
    n = len(body)
    a, b = sorted(int(x) for x in g.integers(0, n + 1, size=2))
    pre, mid, suf = body[:a], body[a:b], body[b:]
    spm = bool(g.random() < spm_rate)
    P, S, M = (np.array([x], dtype=np.int64) for x in (prefix_id, suffix_id, middle_id))
    out = np.concatenate([P, S, suf, M, pre, mid]) if spm else np.concatenate([P, pre, S, suf, M, mid])
    return np.concatenate([out, doc_ids[-1:]])


def apply_window(read, n_ids: int, lo: int, hi: int, *, seed: int, pack: str, doc: int, prefix_id: int, suffix_id: int, middle_id: int, spm_rate: float, eos_id: int, counter: list | None = None) -> np.ndarray:
    """Exactly apply(doc_ids, ...)[lo:hi], without building the whole rewritten document (V2-LD-007).

    read(a, b) returns the stored ids doc_ids[a:b] (the document including its final EOS); n_ids is len(doc_ids).
    The cut points and the mode come from the same RNG draws as apply. The output interval is cut from the few source
    segments, so the source ids read and copied are about hi - lo, not the document length. counter, if given, is a
    one-item list that gains the number of source ids read."""
    if n_ids < 1:
        raise ValueError(f"{pack} doc {doc}: a document must end with EOS {eos_id}")
    total = n_ids + EXTRA
    lo, hi = max(0, int(lo)), min(total, int(hi))
    out = np.empty(max(hi - lo, 0), dtype=np.int64)
    if hi <= lo:
        return out
    last = np.asarray(read(n_ids - 1, n_ids), dtype=np.int64)
    if counter is not None:
        counter[0] += 1
    if int(last[0]) != eos_id:
        raise ValueError(f"{pack} doc {doc}: a document must end with EOS {eos_id}")
    n = n_ids - 1
    g = _rng(seed, pack, doc)
    a, b = sorted(int(x) for x in g.integers(0, n + 1, size=2))
    spm = bool(g.random() < spm_rate)
    # segments of the output: ("lit", id) or ("src", start, end)
    if spm:
        segs = [("lit", prefix_id), ("lit", suffix_id), ("src", b, n), ("lit", middle_id), ("src", 0, a), ("src", a, b), ("lit", eos_id)]
    else:
        segs = [("lit", prefix_id), ("src", 0, a), ("lit", suffix_id), ("src", b, n), ("lit", middle_id), ("src", a, b), ("lit", eos_id)]
    pos = 0
    for sg in segs:
        ln = 1 if sg[0] == "lit" else sg[2] - sg[1]
        s0, s1 = max(lo, pos), min(hi, pos + ln)
        if s1 > s0:
            if sg[0] == "lit":
                out[s0 - lo] = sg[1]
            else:
                x = sg[1] + (s0 - pos)
                out[s0 - lo:s1 - lo] = read(x, x + (s1 - s0))
                if counter is not None:
                    counter[0] += s1 - s0
        pos += ln
        if pos >= hi:
            break
    return out
