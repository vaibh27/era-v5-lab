"""The D6 data sampler: batches whose TOKEN shares per lane follow a mix file, deterministic given the seed.

How a batch is made (rows x seq_len target tokens, e.g. 16 x 1,024 = 16,384):

1. Pieces. Every document (its tokens + EOS, as stored) is split into PIECES at fixed offsets from its start: tokens
   [0, L), [L, 2L), ... with L = seq_len. The offsets depend only on the document, never on the mix, so a piece is the
   same object in every arm. The first piece of a document is preceded by BOS; a later piece by the document's previous
   token (the same convention as metric_v1's windows: `bos_then_all_text_tokens_document_isolated`). Documents of fewer
   than 2 tokens are skipped.
2. Lane scheduling by quota debt (all lanes except Indic, see 2b). After step t a lane's cumulative target is share x batch tokens x t. The lane takes
   WHOLE pieces while the tokens it has taken so far are below that target; the overshoot (less than one piece) is not
   given back, it counts against the next step. So the tokens taken by a lane are within one piece (L tokens) above its
   cumulative target at every step and the long-run share is exact. Nothing is cut to meet a quota, so a lane's training
   context length does not depend on its weight (an earlier version cut a document at the lane quota and the cut tail
   restarted with one token of context: the larger a lane's weight, the longer its contexts).
2b. Indic keeps an exact per-batch quota: 8% of EVERY batch (floor of the cumulative target: 1,310 or 1,311 of 16,384
   tokens). Its weight is the same in every arm, so the context length that the old quota rule gives it (whole documents
   as segments, the document that does not fit is cut at the quota and its tail opens the next quota with one token of
   context) is the same in every arm and cannot confound a comparison. The other five lanes fill the rest of the batch
   (15,073 or 15,074 tokens) with the pieces of rule 2.
3. Pack inside a lane. A lane draws documents from its packs by deficit scheduling: the next document comes from the pack
   furthest below its target share of the lane's drawn tokens (target = the pack's token count among the lane's packs;
   Indic: the optional split csv instead). Each pack walks its documents in a seeded permutation (without replacement);
   an exhausted pack starts a new epoch with a new permutation (seed, pack, epoch). The order inside a pack depends only
   on (seed, pack, epoch), not on the mix, so two arms with the same seed see the same documents in the same order.
   If an Indic split csv is given and omits an Indic pack that is present in the shards and not excluded, the sampler
   refuses to start (a silent omission would change the Indic mix).
3b. Per-document weights (optional, `--doc-weights`, see DocWeights). A `doc_id -> weight` file thins a pack's walk: weight 0 drops
   the document; 0 < w < 1 keeps it in a given epoch of its pack with probability w, decided by a seeded hash of
   (seed, doc_id, epoch), so it depends neither on the mix nor on the other documents; w = 1 or a document missing from the file keeps
   it (w > 1 is refused). The seeded permutation of the pack is the SAME as without the file; dropped documents are skipped in it, so
   the kept documents keep their relative order. Lane shares are those of the mix file (the lane just draws from what is left); inside a lane the
   pack shares follow each pack's tokens AFTER the expected removals (token count minus sum of (1 - w) x length). Without the file nothing changes.
4. Batch. The five piece-lanes fill what Indic leaves of the batch from the pieces they have taken and not delivered yet: repeatedly the lane
   with the largest delivery debt (its cumulative target minus the tokens delivered so far, this batch included) gives
   its next piece. The picks are shuffled and cut at that size (the straddling piece is cut, its tail and the picks after it go back to their lanes). The Indic
   segments and the chosen pieces are put in a seeded random order and laid end to end in rows; a piece that crosses a row boundary is cut there too (the part in the next row starts with one token of context,
   as in plain packing). Nothing is padded: every position is a real target token.
5. Inputs are the targets shifted right inside a segment; the first input of a segment is BOS for a document start or
   the previous token of the document for a continuation. `seg` numbers the segments of the batch; attention is allowed
   only inside one segment (and causal), so nothing crosses a document boundary.

Delivered shares of the five piece-lanes (measured on the real D6 shards, 16 x 1,024 tokens per step): the tokens delivered per
lane follow the cumulative target loosely: there is no proven bound, and in full-length runs (about 6,100 steps, all 8 mixes, seed 1234) the cumulative
deviation reached about 1.5 pieces (largest 1.49, Aup english; L = 1,024; Indic is exact), a single batch up to about 2.04 pieces of a lane's
share (Eup, code), and the long-run share error stayed below 1e-5. A cut that does not favour any lane costs this: an earlier variant that cut the
piece of the lane with the largest debt kept deviations under 0.7 L but gave the small lanes about 5% shorter contexts.
Pieces are at most L tokens, so for a small lane the per-batch deviation is a large fraction of one batch's share; only
the cumulative share is exact. composition.jsonl logs, per step, the delivered tokens, segments, mean segment length and mean
visible context per lane, the epoch of every pack and `ready_tokens` (taken, not delivered).
"""
from __future__ import annotations

import csv
import hashlib
import math
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common import LANES, ShardInfo, open_shard, sha256_file

EXACT_LANE = "indic"  # the lane that keeps an exact per-batch quota (see ExactLaneStream)
MAX_EMPTY_EPOCHS = 1000  # with a doc-weights file: epochs in a row that may keep no document of a pack before the run is refused

try:
    import yaml
except ImportError as e:  # pragma: no cover
    raise SystemExit("pyyaml is required") from e


# --------------------------------------------------------------------------------------------------- the mix file
@dataclass(frozen=True)
class MixWeights:
    name: str
    lanes: dict
    indic_split: dict | None  # pack_id -> relative weight inside the Indic lane, or None (by token count)
    exclude_packs: tuple
    sha256: str
    path: str


def _read_indic_split(path, base: Path):
    """pack,weight  or  Data B's indic_share_v1.csv (lang,packs,...,share_of_batch_pct). Weights are relative."""
    p = Path(path)
    if not p.is_absolute():
        p = base / p
    rows = list(csv.DictReader(p.open(encoding="utf8")))
    if not rows:
        raise ValueError(f"{p}: empty split csv")
    out = {}
    if "pack" in rows[0] and "weight" in rows[0]:
        for r in rows:
            out[r["pack"]] = float(r["weight"])
    elif "packs" in rows[0] and "share_of_batch_pct" in rows[0]:
        # a language's share is given for the language; here it is split evenly over the packs it names.
        for r in rows:
            packs = r["packs"].split()
            for k in packs:
                out[k] = float(r["share_of_batch_pct"]) / len(packs)
    else:
        raise ValueError(f"{p}: need columns pack,weight or lang,packs,share_of_batch_pct")
    if any(v < 0 for v in out.values()) or sum(out.values()) <= 0:
        raise ValueError(f"{p}: weights must be >= 0 and not all 0")
    return out


def load_weights(path) -> MixWeights:
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf8"))
    lanes = {k: float(v) for k, v in d["lanes"].items()}
    if set(lanes) != set(LANES):
        raise ValueError(f"{path}: lanes must be exactly {sorted(LANES)}, got {sorted(lanes)}")
    if any(v < 0 for v in lanes.values()):
        raise ValueError(f"{path}: negative lane weight")
    if abs(sum(lanes.values()) - 1.0) > 1e-9:
        raise ValueError(f"{path}: lane weights sum to {sum(lanes.values())!r}, not 1.0")
    split = _read_indic_split(d["indic_split"], path.parent) if d.get("indic_split") else None
    return MixWeights(d.get("name", path.stem), lanes, split, tuple(d.get("exclude_packs") or ()),
                      sha256_file(path), str(path))


# --------------------------------------------------------------------------------------------- per-document weights
@dataclass(frozen=True)
class DocWeights:
    """`doc_id -> weight` in [0, 1]. 0 drops the document, 0 < w < 1 keeps it with probability w in each epoch of its pack
    (seeded hash of (seed, doc_id, epoch)), 1 or absent keeps it. Built by `load_doc_weights`."""
    weights: dict
    path: str
    sha256: str
    rows: int
    n_zero: int
    n_fractional: int
    n_one: int

    def counts(self) -> dict:
        return {"rows": self.rows, "weight_0": self.n_zero, "weight_between_0_and_1": self.n_fractional, "weight_1": self.n_one}


def _doc_weight_rows(path: Path):
    """(doc_id, weight) pairs of a csv (columns doc_id, weight) or a parquet file (same columns)."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415
        cols = set(pq.read_schema(path).names)
        if not {"doc_id", "weight"} <= cols:
            raise ValueError(f"{path}: need columns doc_id,weight, got {sorted(cols)}")
        t = pq.read_table(path, columns=["doc_id", "weight"])  # only these two: extra columns (text, scores) are not read
        ids = t["doc_id"].to_pylist()
        n_null = sum(1 for x in ids if x is None)
        if n_null:
            raise ValueError(f"{path}: {n_null} row(s) with a null doc_id")
        return zip((str(x) for x in ids), t["weight"].to_pylist())
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or not {"doc_id", "weight"} <= set(r.fieldnames):
            raise ValueError(f"{path}: need columns doc_id,weight, got {r.fieldnames}")
        return [(row["doc_id"], row["weight"]) for row in r]


def load_doc_weights(path) -> DocWeights:
    """Read a per-document weight file (csv or parquet, columns doc_id, weight). Refuses: no rows, an empty doc_id, a duplicate doc_id, a
    weight that is not a number, is negative, or is above 1 (no upweighting)."""
    path = Path(path).expanduser()
    out, dup, bad, over = {}, [], [], []
    rows = 0
    for doc_id, w in _doc_weight_rows(path):
        rows += 1
        try:
            wf = float(w)
        except (TypeError, ValueError):
            wf = float("nan")
        if not doc_id or doc_id.strip() != doc_id:
            bad.append((doc_id, w))
        elif not math.isfinite(wf) or wf < 0:
            bad.append((doc_id, w))
        elif wf > 1:
            over.append((doc_id, w))
        elif doc_id in out:
            dup.append(doc_id)
        else:
            out[doc_id] = wf
    if not rows:
        raise ValueError(f"{path}: no rows")
    if over:
        raise ValueError(f"{path}: {len(over)} weight(s) above 1 (no upweighting: use 1 to keep a document), e.g. {over[:3]}")
    if bad:
        raise ValueError(f"{path}: {len(bad)} row(s) with an empty/padded doc_id or a weight that is not a number >= 0, e.g. {bad[:3]}")
    if dup:
        raise ValueError(f"{path}: {len(dup)} doc_id(s) appear more than once, e.g. {dup[:3]}")
    n0 = sum(1 for v in out.values() if v == 0)
    n1 = sum(1 for v in out.values() if v == 1)
    return DocWeights(out, str(path), sha256_file(path), rows, n0, len(out) - n0 - n1, n1)


def _mix64(x):
    """splitmix64 finalizer on a uint64 array (wrap-around arithmetic)."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def doc_hash_key(doc_id: str) -> int:
    """64-bit key of a document id (blake2b), the same on every machine."""
    return int.from_bytes(hashlib.blake2b(doc_id.encode("utf8"), digest_size=8).digest(), "little")


def doc_uniform(keys: np.ndarray, seed: int, epoch: int) -> np.ndarray:
    """Uniform [0, 1) per document key, a seeded hash of (seed, doc_id, epoch): the document is kept in this epoch if it is < its weight.
    Depends on nothing else (not the mix, not the pack's other documents, not the order)."""
    salt = int.from_bytes(hashlib.blake2b(f"{int(seed)}|{int(epoch)}".encode(), digest_size=8).digest(), "little")
    h = _mix64(keys.astype(np.uint64) ^ np.uint64(salt))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def shard_doc_ids(shard) -> list:
    """doc_id of every document of a shard, in document order: row j of `<shard>.docs.parquet` is document j of idx.npy (checked
    against the row count and n_tokens)."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    if not Path(shard.docs_path).exists():
        raise FileNotFoundError(f"{shard.docs_path}: --doc-weights needs the shard's .docs.parquet beside it (it holds doc_id)")
    cols = ["doc_id", "n_tokens"]
    t = pq.read_table(shard.docs_path, columns=cols)
    ix = np.load(shard.idx_path, mmap_mode="r")
    if t.num_rows != len(ix) - 1 or not np.array_equal(np.diff(np.asarray(ix)), np.asarray(t["n_tokens"].to_pylist(), dtype=np.int64)):
        raise ValueError(f"{shard.shard_id}: docs.parquet rows do not line up with idx.npy (row count or n_tokens differ)")
    return [str(x) for x in t["doc_id"].to_pylist()]


# ------------------------------------------------------------------------------------------------------ one pack
class PackStream:
    """The documents of one pack (all its train shards), walked in seeded permutations, one epoch after another."""

    def __init__(self, pack_id, shards, seed, doc_weights: DocWeights | None = None):
        self.pack_id, self.seed = pack_id, seed
        self.shards = sorted(shards, key=lambda s: s.shard_id)
        self.tokens = [open_shard(s.bin_path) for s in self.shards]
        self.idx = [np.load(s.idx_path, mmap_mode="r") for s in self.shards]
        for s, t, ix in zip(self.shards, self.tokens, self.idx):
            if len(ix) != s.doc_count + 1 or int(ix[-1]) != len(t) or int(ix[0]) != 0:
                raise ValueError(f"{s.shard_id}: idx.npy does not match the manifest / .bin")
        counts = np.array([s.doc_count for s in self.shards], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(counts)])
        self.n_docs = int(self.cum[-1])
        self.token_count = int(sum(len(t) for t in self.tokens))
        if self.n_docs == 0:
            raise ValueError(f"pack {pack_id}: no documents")
        self.epoch, self.pos, self.perm = -1, 0, None
        self.tokens_served = 0
        self.doc_weights = doc_weights
        self.matched_ids = set()  # doc_ids of the weight file that are documents of this pack
        if doc_weights is not None:
            self._init_doc_weights(doc_weights)
        self._new_epoch()

    def _init_doc_weights(self, dw: DocWeights):
        """Per document: its weight (1 if the file does not name it), length, hash key. Sets `doc_w`, `doc_len`, `doc_key`, `frac_idx`
        and the two token counts below."""
        n = self.n_docs
        self.doc_w, self.doc_key = np.ones(n), np.zeros(n, dtype=np.uint64)
        self.doc_len = np.concatenate([np.diff(np.asarray(ix)) for ix in self.idx]).astype(np.int64)
        g = 0
        for s in self.shards:
            for doc_id in shard_doc_ids(s):
                w = dw.weights.get(doc_id)
                if w is not None:
                    self.matched_ids.add(doc_id)
                    self.doc_w[g] = w
                    if 0 < w < 1:
                        self.doc_key[g] = doc_hash_key(doc_id)
                g += 1
        self.frac_idx = np.flatnonzero((self.doc_w > 0) & (self.doc_w < 1))
        ok = self.doc_len >= 2  # documents of fewer than 2 tokens are never used
        self.doc_len_ok = np.where(ok, self.doc_len, 0)
        # Two expected token counts, equal except for documents of fewer than 2 tokens (never served; at most a handful per pack):
        #   available_tokens = token_count - sum((1 - w) x len) over ALL documents = sum(w x len) over all documents. It sets the pack's
        #       share inside its lane (the "tokens left after the removals" of the README), so the pack shares follow the tokens left.
        #   expected_tokens  = sum(w x len) over the SERVABLE documents only. It is what the repeat report and the "can this pack serve
        #       anything" check use (doc_report's `tokens_available_expected`).
        self.available_tokens = float(self.token_count) - float(np.sum((1.0 - self.doc_w) * self.doc_len))
        self.expected_tokens = float(np.sum(self.doc_w * self.doc_len_ok))
        if not np.any(self.doc_w[ok] > 0):
            raise ValueError(f"pack {self.pack_id}: the weight file drops every document of the pack")

    def doc_report(self) -> dict:
        """Counts for the log and the manifest. Documents of fewer than 2 tokens are never served, so they are counted apart; the others are
        dropped (weight 0), fractional (0 < w < 1) or full (w = 1 or not in the file). `tokens_available_expected` = sum of w x length over the
        servable documents; `*_epoch0` is what epoch 0 actually holds (the seeded hash decides the fractional ones)."""
        ok, w = self.doc_len >= 2, self.doc_w
        return {"docs": self.n_docs, "docs_under_2_tokens": int((~ok).sum()), "in_file": len(self.matched_ids),
                "docs_dropped": int((ok & (w == 0)).sum()), "docs_fractional": int((ok & (w > 0) & (w < 1)).sum()),
                "docs_full": int((ok & (w >= 1)).sum()), "docs_expected_kept": float(w[ok].sum()),
                "docs_kept_epoch0": self.epoch0_docs, "tokens_total": self.token_count,
                "tokens_dropped": int(self.doc_len[ok & (w == 0)].sum()),
                "tokens_available_expected": self.expected_tokens, "tokens_available_epoch0": self.epoch0_tokens}

    def _epoch_keep(self, epoch):
        """Boolean per document: used in this epoch (>= 2 tokens, weight > 0, and the seeded hash below the weight if 0 < w < 1)."""
        keep = (self.doc_w > 0) & (self.doc_len >= 2)
        f = self.frac_idx
        if len(f):
            keep[f] = keep[f] & (doc_uniform(self.doc_key[f], self.seed, epoch) < self.doc_w[f])
        return keep

    def _new_epoch(self):
        """Start the next epoch. Without a weight file this is the full permutation of the pack's documents. With one, the epoch keeps the
        documents the seeded hash lets through; if a pack of tiny fractional weights keeps none in an epoch (nothing to serve), the next
        epoch is started, up to MAX_EMPTY_EPOCHS in a row, then a clear error."""
        for _ in range(MAX_EMPTY_EPOCHS if self.doc_weights is not None else 1):
            self.epoch += 1
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, zlib.crc32(self.pack_id.encode()), self.epoch]))
            self.perm, self.pos = rng.permutation(self.n_docs).astype(np.int64), 0
            if self.doc_weights is None:
                return
            keep = self._epoch_keep(self.epoch)  # the permutation is the one without the file; dropped documents are skipped in it
            self.perm = self.perm[keep[self.perm]]
            if self.epoch == 0:
                self.epoch0_docs, self.epoch0_tokens = int(keep.sum()), int(self.doc_len[keep].sum())
            if len(self.perm):
                return
        raise ValueError(f"pack {self.pack_id}: {MAX_EMPTY_EPOCHS:,} epochs in a row kept no document: the weights in the file are too small "
                         f"to serve this pack (expected documents per epoch {float(self.doc_w[self.doc_len >= 2].sum()):.2g} of {self.n_docs:,})")

    def next_doc(self) -> np.ndarray:
        """Tokens (uint32 view, EOS last) of the next document of at least 2 tokens."""
        for _ in range(2 * self.n_docs + 2):
            if self.pos >= len(self.perm):
                self._new_epoch()
            g = int(self.perm[self.pos])
            self.pos += 1
            s = int(np.searchsorted(self.cum, g, side="right")) - 1
            ix = self.idx[s]
            j = g - int(self.cum[s])
            a, b = int(ix[j]), int(ix[j + 1])
            if b - a >= 2:
                self.tokens_served += b - a
                return self.tokens[s][a:b]
        raise ValueError(f"pack {self.pack_id}: no document of 2 or more tokens" + (" kept by the weight file" if self.doc_weights is not None else ""))


@dataclass
class Piece:
    """One piece of a document: `tokens` are targets (uint32), `prev` is the first input token (BOS for a document's
    first piece, else the document's previous token)."""
    tokens: np.ndarray
    prev: int
    pack: str
    lane: str


Segment = Piece  # older name


def split_into_pieces(doc: np.ndarray, piece_len: int, bos_id: int, pack: str, lane: str) -> list:
    """Cut a document at fixed offsets 0, L, 2L, ... from its start. Depends on the document only."""
    out = []
    for a in range(0, len(doc), piece_len):
        out.append(Piece(doc[a:a + piece_len], bos_id if a == 0 else int(doc[a - 1]), pack, lane))
    return out


class LaneStream:
    """Draws whole pieces from the packs of one lane. Packs by deficit scheduling (pack token shares follow `targets`),
    pieces by quota debt (`take_until`)."""

    def __init__(self, lane, packs: dict, targets: dict, bos_id, piece_len):
        self.lane, self.packs, self.bos, self.piece_len = lane, packs, bos_id, piece_len
        self.names = sorted(packs)
        tot = sum(targets[k] for k in self.names)
        self.target = np.array([targets[k] / tot for k in self.names])
        self.drawn = np.zeros(len(self.names))  # tokens of the documents drawn, per pack
        self.queue = deque()  # the remaining pieces of the document being served
        self.ready = deque()  # pieces taken by the quota rule and not delivered to a batch yet
        self.taken = 0  # cumulative tokens taken as pieces (the quota debt rule counts these)
        self.delivered = 0  # cumulative tokens delivered to batches

    def _next_pack(self):
        total = self.drawn.sum()
        deficit = self.target * (total + 1.0) - self.drawn
        return int(np.argmax(deficit))  # ties -> lowest index (names are sorted): deterministic

    def _draw_doc(self):
        j = self._next_pack()
        toks = self.packs[self.names[j]].next_doc()
        self.drawn[j] += len(toks)
        return toks, self.names[j]

    def _next_piece(self) -> Piece:
        if not self.queue:
            toks, pack = self._draw_doc()
            self.queue.extend(split_into_pieces(toks, self.piece_len, self.bos, pack, self.lane))
        piece = self.queue.popleft()
        self.taken += len(piece.tokens)
        return piece

    def take_until(self, cumulative_target: float):
        """Quota debt rule: take WHOLE pieces (into `ready`) while the cumulative tokens taken are below the cumulative
        target. The overshoot, less than one piece, stays taken and counts against the next step."""
        while self.taken + 1e-6 < cumulative_target:
            self.ready.append(self._next_piece())


class ExactLaneStream(LaneStream):
    """The lane with an exact per-batch quota (Indic: 8% of EVERY batch, within one token). `take(n)` returns whole
    documents as segments until n tokens; a document that does not fit is cut at the quota and its tail opens the lane's next
    quota with one token of context (the previous token). Its weight is the same in every arm, so the context
    length this causes is the same in every arm and does not confound the comparison."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.carry = None

    def take(self, n) -> list:
        out, need = [], n
        while need > 0:
            if self.carry is not None:
                seg, self.carry = self.carry, None
            else:
                toks, pack = self._draw_doc()
                seg = Piece(toks, self.bos, pack, self.lane)
            if len(seg.tokens) > need:
                self.carry = Piece(seg.tokens[need:], int(seg.tokens[need - 1]), seg.pack, self.lane)
                seg = Piece(seg.tokens[:need], seg.prev, seg.pack, self.lane)
            out.append(seg)
            need -= len(seg.tokens)
            self.taken += len(seg.tokens)
        return out


# ------------------------------------------------------------------------------------------------------- batches
@dataclass
class Batch:
    inputs: np.ndarray  # int64 [rows, seq]
    targets: np.ndarray  # int64 [rows, seq]
    seg: np.ndarray  # int32 [rows, seq] segment number (attention only inside equal numbers)
    lane_tokens: dict
    pack_tokens: dict
    docs_started: int = 0
    pack_epochs: dict = field(default_factory=dict)
    lane_segments: dict = field(default_factory=dict)  # segments per lane after the row cuts
    lane_seg_mean_len: dict = field(default_factory=dict)  # mean segment length (tokens) per lane
    lane_mean_ctx: dict = field(default_factory=dict)  # mean visible context per target token (positions attended, itself included)
    ready_tokens: int = 0  # tokens taken by the lanes by the quota rule but not delivered yet


class MixtureSampler:
    def __init__(self, shards, weights: MixWeights, *, seed, rows, seq_len, bos_id, eos_id=None,
                 doc_weights: DocWeights | None = None, max_unmatched_frac: float = 0.01):
        self.w, self.seed, self.rows, self.seq, self.bos = weights, seed, rows, seq_len, bos_id
        self.doc_weights = doc_weights
        self.n = rows * seq_len
        by_pack = {}
        for s in shards:
            if s.pack_id in weights.exclude_packs:
                continue
            by_pack.setdefault(s.pack_id, []).append(s)
        lane_of = {}
        for s in shards:
            lane_of.setdefault(s.pack_id, s.lane)
            if lane_of[s.pack_id] != s.lane:
                raise ValueError(f"pack {s.pack_id} has shards in two lanes")
        if weights.indic_split is not None:
            missing = sorted(k for k in by_pack if lane_of[k] == "indic" and k not in weights.indic_split)
            if missing:
                raise ValueError(f"the Indic split csv omits {len(missing)} Indic pack(s) that are in the shards and not "
                                 f"excluded: {missing}. List each with a weight (0 to leave it out) or add it to exclude_packs.")
        self.packs = {k: PackStream(k, v, seed, doc_weights) for k, v in sorted(by_pack.items())}
        self.unmatched_ids = 0
        if doc_weights is not None:
            matched = set().union(*(p.matched_ids for p in self.packs.values()))
            self.unmatched_ids = len(doc_weights.weights) - len(matched)
            frac = self.unmatched_ids / len(doc_weights.weights)
            if frac > max_unmatched_frac:
                raise ValueError(f"{doc_weights.path}: {self.unmatched_ids} of its {len(doc_weights.weights)} doc_ids ({frac:.2%}) match no document of "
                                 f"the train shards in use (limit {max_unmatched_frac:.2%}); wrong file, wrong shard set, or ids of another split. "
                                 f"Pass --allow-unmatched-doc-ids to run anyway.")
        self.lanes = {}
        for lane in LANES:
            w = weights.lanes[lane]
            names = [k for k in self.packs if lane_of[k] == lane]
            if lane == "indic" and weights.indic_split is not None:
                names = [k for k in names if weights.indic_split.get(k, 0) > 0]
                targets = {k: weights.indic_split[k] for k in names}
            elif doc_weights is not None:  # pack shares inside the lane follow the tokens left after the expected removals
                targets = {k: self.packs[k].available_tokens for k in names}
            else:
                targets = {k: float(self.packs[k].token_count) for k in names}
            if w > 0 and not names:
                raise ValueError(f"lane {lane} has weight {w} but no train shards")
            # (a lane left with no document cannot happen with a file: PackStream already refuses a pack whose every document is dropped)
            if w > 0:
                cls = ExactLaneStream if lane == EXACT_LANE else LaneStream
                self.lanes[lane] = cls(lane, {k: self.packs[k] for k in names}, targets, bos_id, seq_len)
        self.exact = self.lanes.pop(EXACT_LANE, None)  # Indic: exact quota per batch
        self.lane_w = {lane: weights.lanes[lane] for lane in self.lanes}
        self.exact_w = weights.lanes[EXACT_LANE] if self.exact else 0.0
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
        self.step = 0

    def _select(self, n_lanes) -> list:
        """Pieces of the five piece-lanes for this batch: n_lanes tokens from their ready pieces.

        Repeatedly the lane with the largest delivery debt (its cumulative target minus the tokens delivered so far, picks of
        this batch included) gives its next whole piece, until the picks hold at least n_lanes tokens. The picks are put in
        a seeded random order and the first n_lanes tokens are the batch: the piece that straddles the end is cut there (its
        head is in the batch, its tail goes back to the front of its lane with the previous token as context) and the picks
        after it go back whole. Where the cut falls is a position in a random order, so a lane is cut in proportion to its
        tokens: the cut does not favour a lane, and a lane's weight does not change its context length."""
        picks, here, total = [], {lane: 0 for lane in self.lanes}, 0
        while total < n_lanes:
            best, best_debt = None, None
            for lane, ls in self.lanes.items():
                if not ls.ready:
                    continue
                debt = self.lane_w[lane] * self.n * self.step - ls.delivered - here[lane]
                if best is None or debt > best_debt:
                    best, best_debt = lane, debt
            if best is None:  # cannot happen: the lanes have taken at least their share of n x step tokens in all
                raise RuntimeError("no lane has a piece ready")
            p = self.lanes[best].ready.popleft()
            picks.append(p)
            here[best] += len(p.tokens)
            total += len(p.tokens)
        picks = [picks[i] for i in self.rng.permutation(len(picks))]
        kept, used, giveback = [], 0, []
        for i, p in enumerate(picks):
            if used + len(p.tokens) <= n_lanes:
                kept.append(p)
                used += len(p.tokens)
                continue
            cut = n_lanes - used
            if cut > 0:
                kept.append(Piece(p.tokens[:cut], p.prev, p.pack, p.lane))
                giveback.append(Piece(p.tokens[cut:], int(p.tokens[cut - 1]), p.pack, p.lane))
            else:
                giveback.append(p)
            giveback += picks[i + 1:]
            break
        for p in reversed(giveback):
            self.lanes[p.lane].ready.appendleft(p)
        for p in kept:
            self.lanes[p.lane].delivered += len(p.tokens)
        return kept

    def next_batch(self) -> Batch:
        self.step += 1
        # Indic: exact quota, floor of the cumulative target (1,310 or 1,311 of 16,384)
        q = int(np.floor(self.exact_w * self.n * self.step + 1e-9)) - int(np.floor(self.exact_w * self.n * (self.step - 1) + 1e-9))
        pieces = self.exact.take(q) if self.exact and q > 0 else []
        for lane, ls in self.lanes.items():
            ls.take_until(self.lane_w[lane] * self.n * self.step)
        pieces = pieces + self._select(self.n - q)
        pieces = [pieces[i] for i in self.rng.permutation(len(pieces))]
        tgt = np.concatenate([p.tokens for p in pieces]).astype(np.int64)
        assert len(tgt) == self.n
        lens = np.array([len(p.tokens) for p in pieces])
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        prev = {int(a): int(p.prev) for a, p in zip(starts, pieces)}
        for r in range(1, self.rows):  # a row boundary inside a piece continues it with one token of context
            pos = r * self.seq
            if pos not in prev:
                prev[pos] = int(tgt[pos - 1])
        pos = np.array(sorted(prev), dtype=np.int64)
        inp = np.empty_like(tgt)
        inp[1:] = tgt[:-1]
        inp[pos] = np.array([prev[int(a)] for a in pos], dtype=np.int64)
        flag = np.zeros(self.n, dtype=np.int32)
        flag[pos] = 1
        seg = (np.cumsum(flag) - 1).astype(np.int32)
        # per-lane composition and context of this batch
        lane_names = list(LANES)
        lane_idx = np.repeat(np.array([lane_names.index(p.lane) for p in pieces]), lens)
        seg_start = pos[seg]  # first position of each token's segment
        ctx = np.arange(self.n) - seg_start + 1  # positions the token attends: its segment so far, itself included
        lane_tokens, lane_segments, lane_len, lane_ctx = {}, {}, {}, {}
        seg_lane = lane_idx[pos]
        for k, lane in enumerate(lane_names):
            m = lane_idx == k
            nt, ns = int(m.sum()), int((seg_lane == k).sum())
            lane_tokens[lane], lane_segments[lane] = nt, ns
            lane_len[lane] = nt / ns if ns else None
            lane_ctx[lane] = float(ctx[m].mean()) if nt else None
        pack_tokens = {}
        for p in pieces:
            pack_tokens[p.pack] = pack_tokens.get(p.pack, 0) + len(p.tokens)
        started = sum(1 for p in pieces if p.prev == self.bos)
        shape = (self.rows, self.seq)
        return Batch(inp.reshape(shape), tgt.reshape(shape), seg.reshape(shape), lane_tokens, pack_tokens, started,
                     {k: p.epoch for k, p in self.packs.items()}, lane_segments, lane_len, lane_ctx,
                     int(sum(len(p.tokens) for ls in self.lanes.values() for p in ls.ready)) + (len(self.exact.carry.tokens) if self.exact and self.exact.carry else 0))

    def doc_weights_report(self, total_tokens: int) -> dict:
        """Per pack and per lane: documents dropped / kept, tokens available after the weights, and whether the lane (pack) would repeat in a
        run of `total_tokens` tokens (tokens available < what it is asked for). A lane is asked for its mix share x total_tokens, a pack for its
        pack share of that. Repeats are counted on the expected available tokens (sum of w x length)."""
        if self.doc_weights is None:
            raise ValueError("no doc weights")
        lanes_all = {**self.lanes, **({EXACT_LANE: self.exact} if self.exact else {})}
        packs, lanes, warnings = {}, {}, []
        for lane, ls in lanes_all.items():
            asked_lane = self.w.lanes[lane] * total_tokens
            lane_rows = {"asked_tokens": asked_lane, "tokens_total": 0, "tokens_available_expected": 0.0, "tokens_available_epoch0": 0,
                         "docs_dropped": 0, "docs_fractional": 0, "docs_full": 0, "docs": 0, "packs": {}}
            pack_warn = []
            for k, share in zip(ls.names, ls.target):
                r = self.packs[k].doc_report()
                r["asked_tokens"] = asked_lane * float(share)
                r["repeats"] = bool(r["asked_tokens"] > r["tokens_available_expected"])
                packs[k] = r
                lane_rows["packs"][k] = r
                for f in ("tokens_total", "tokens_available_expected", "tokens_available_epoch0", "docs_dropped", "docs_fractional", "docs_full", "docs"):
                    lane_rows[f] += r[f]
                if r["repeats"]:
                    pack_warn.append(f"WARNING: pack {k} (lane {lane}) would repeat: it is asked for {r['asked_tokens']:,.0f} tokens but "
                                    f"{r['tokens_available_expected']:,.0f} are available after the weights ({r['tokens_total']:,} before)")
            lane_rows["repeats"] = bool(asked_lane > lane_rows["tokens_available_expected"])
            lane_rows["repeats_without_file"] = bool(asked_lane > lane_rows["tokens_total"])
            lane_rows["epochs_needed"] = asked_lane / lane_rows["tokens_available_expected"] if lane_rows["tokens_available_expected"] else None
            if lane_rows["repeats"]:
                warnings.append(f"WARNING: lane {lane} would REPEAT its documents: it is asked for {asked_lane:,.0f} tokens "
                                f"({self.w.lanes[lane]:.3f} x {total_tokens:,}) but only {lane_rows['tokens_available_expected']:,.0f} are available "
                                f"after the weights ({lane_rows['tokens_total']:,} before), {lane_rows['epochs_needed']:.2f} passes"
                                + (" (it would repeat without the file too)" if lane_rows["repeats_without_file"] else " (the file causes this repeat)"))
            if not lane_rows["repeats"]:  # a pack that repeats inside a lane that does not (an Indic split csv can do this)
                warnings += pack_warn
            lane_rows.pop("packs")
            lanes[lane] = lane_rows
        return {"total_tokens": total_tokens, "doc_ids_in_file": len(self.doc_weights.weights), "doc_ids_unmatched": self.unmatched_ids,
                "lanes": lanes, "packs": packs, "warnings": warnings}

    def summary(self) -> dict:
        return {"packs": {k: {"lane": p.shards[0].lane, "train_tokens": p.token_count, "docs": p.n_docs,
                               "epoch": p.epoch, "docs_into_epoch": p.pos, "tokens_served": p.tokens_served}
                          for k, p in self.packs.items()},
                "lane_target": dict(self.w.lanes),
                "lane_tokens_taken": {lane: ls.taken for lane, ls in self.lanes.items()},
                "lane_tokens_delivered": {lane: ls.delivered for lane, ls in self.lanes.items()},
                "exact_lane": {"lane": EXACT_LANE, "tokens": self.exact.taken if self.exact else 0},
                "piece_len": self.seq, "steps": self.step,
                "lane_pack_targets": {lane: dict(zip(ls.names, [float(x) for x in ls.target]))
                                      for lane, ls in {**self.lanes, **({EXACT_LANE: self.exact} if self.exact else {})}.items()}}
