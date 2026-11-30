"""Mixture-aware loader: whole document windows packed into rows in Team 5's five-field format (#890).

The state is one global ledger (batch number, skip list, and the plan below), the same on every rank, so a restore
at another world size gives the same global batch (Team 7 `ckpt/loader_contract.py`).

1. Shares: `always_on` entries in the weights select data (a lane, a language or a list of packs, from the
   manifests) and give each a share of every batch; an optional split CSV divides an entry by language, else its
   packs share by token count. All other data shares the rest by `lanes`, packs inside a lane by token count.
2. Pieces: each pack is its docs in a Philox order per (seed, pack, epoch). A doc (its tokens end with EOS) is cut
   into windows of at most L targets; inputs are BOS (first window) or the token before the window, then the
   targets shifted by one. Packing never cuts a window.
3. Order: windows are pulled down the weight tree (the child furthest behind its share next) into one pool per
   always-on entry and one for the rest; pool sizes, waits and spans are `packing` in the config.
4. Always on, in every batch: each entry gets its share of the batch's real (non-padding) tokens, counted over the
   run so far (a shortfall carries to the next batch). Its pieces are the subset of its pool closest to that budget
   (windows waiting 2 batches go first), packed tightly into rows; after the rest is filled, small pieces of an
   entry still short of its share top up the row ends.
5. Rows: the rest of each row takes the largest of the other pool's windows that still fits, until none fits; the
   remainder is padding (Team 5's BatchStream.next_packed rule). A window that has waited `pool` rows opens the
   next row, so none starves; a window waits while its doc is still pooled from an earlier epoch, so no doc is
   placed twice close together. The plan (stream positions, pools) is part of the state.
6. Ranks: data-parallel rank r gets global rows [r::dp_world] (pass the DP rank, not the global rank).
7. Caps per source (manifest source_id, else `sources_file`, else the pack id), counted on its most-read pack:
   max_source_passes in this run, max_dataset_epochs over all phases via prior_epochs. next() raises CapReached.
8. Resume: the state is one ledger, the same on every rank (position, skips, plan, the config fingerprint
   `config_sha256`, the manifest), plus the layout hashes of the next batches. A loader whose code, libraries or
   config would lay those out differently refuses the state; no version strings to bump.

`next()` returns int64 [rows_local, 5, seq_len]: input_ids, targets, byte_lengths, doc_ids, pos_ids (padding:
PAD, -100, 0, 0, 0). `fields` splits it as Team 5's trainer reads it (doc_ids and pos_ids int32).
"""
from __future__ import annotations

import atexit
import bisect
import hashlib
import json
import math
import os
import socket
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import NamedTuple
from pathlib import Path

import numpy as np
import torch

from dataio.loader import open_shard
from dataio.mixture.config import (CAP_KEYS, CONFIG_KEYS, CONFIG_REQUIRED, SHARD_KEYS, _leaves, check_keys, load_config,
                               mix_tree, pack_sources, pack_weights, read_byte_table, read_packing, read_sources_file,
                               read_weights, resolve_path)
from dataio.mixture.shards import cache_key, doc_tables, load_cached, manifest_sha256, mapped, read_shards

STATE_KEYS = {"position", "skip", "manifest", "config_sha256", "config", "stages", "plan", "next_layouts"}
IGNORE = -100
FIELDS = ("input_ids", "targets", "byte_lengths", "doc_ids", "pos_ids")


class CapReached(RuntimeError):
    """The next batch would read a pack or dataset past its cap."""


@dataclass(frozen=True)
class Stage:
    from_batch: int
    seq_len: int
    rows: int

    @property
    def tokens(self) -> int:
        return self.seq_len * self.rows


@dataclass
class Layout:
    """The global layout of one batch: its pieces in row order. Piece i is targets [off, off + length) of doc `doc`
    of pack index `pack`, at row `row`, column `col`."""
    n: int
    stage: Stage
    pack: np.ndarray
    doc: np.ndarray
    off: np.ndarray
    length: np.ndarray
    row: np.ndarray
    col: np.ndarray

    @property
    def tokens(self) -> int:
        return int(self.length.sum())


class Window(NamedTuple):
    """One window in a pool: targets [offset, offset + length) of doc `doc` of pack index `pack`, at stream token
    `start`; `pooled_at` is the plan's row count when it entered the pool (for the wait rules)."""
    pack: int
    start: int
    length: int
    doc: int
    offset: int
    pooled_at: int


@dataclass
class Plan:
    """Where the stream is at the start of batch n: rows laid out so far; per pack, stream tokens pulled (into a
    pool or rows) and placed in rows; one pool per group (-1 the rest, g an always-on entry) of windows (pack,
    stream start, length, doc, offset in doc, row count when pooled: Window), oldest first."""
    n: int
    rows: int
    pulled_tokens: list
    placed_tokens: list
    pools: dict

    @property
    def pool(self) -> list:
        return [it for g in sorted(self.pools) for it in self.pools[g]]

    def copy(self) -> "Plan":
        return Plan(self.n, self.rows, list(self.pulled_tokens), list(self.placed_tokens),
                    {g: list(v) for g, v in self.pools.items()})

    def to_json(self) -> dict:
        return {"n": self.n, "rows": self.rows, "pulled_tokens": list(self.pulled_tokens),
                "placed_tokens": list(self.placed_tokens),
                "pool": [[w.pack, w.start, w.length, w.pooled_at] for w in self.pool]}


# ---- counter-based randomness ------------------------------------------------------------------------------------

def _key(seed: int, *parts) -> np.ndarray:
    """A Philox key (2 x uint64) from the seed and a purpose: no state, no dependence on other packs."""
    digest = hashlib.sha256(json.dumps([int(seed), *parts]).encode()).digest()
    return np.frombuffer(digest[:16], dtype="<u8").copy()


def permutation(n: int, key: np.ndarray) -> np.ndarray:
    """A permutation of range(n) from raw Philox output (fixed by the Philox spec, not by numpy's samplers)."""
    return np.argsort(np.random.Philox(key=key).random_raw(n), kind="stable")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _diff(saved: dict, now: dict, where: str = "") -> list:
    """['packing.pool: 16 -> 8', ...]: what differs between two config summaries."""
    out = []
    for k in sorted(set(saved) | set(now)):
        a, b = saved.get(k), now.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _diff(a, b, f"{where}{k}.")
        elif a != b:
            if k.endswith("sha256"):
                what = {"pack_shares_sha256": "the per-pack shares (weights file, split CSV or packs read)",
                        "byte_table_sha256": "the byte table"}.get(k, k)
                out.append(f"{where}{what} changed")
            else:
                out.append(f"{where}{k}: {a!r} -> {b!r}")
    return out


def batch_sha256(batch) -> str:
    """sha256 of a batch tensor's bytes (the same bytes loader_contract hashes)."""
    return hashlib.sha256(batch.cpu().numpy().tobytes()).hexdigest()


CAN_PROBE_PIDS = os.name == "posix"   # signal 0 tests a pid only on POSIX; on Windows os.kill(pid, 0) terminates it

class MixtureLoader:
    """See the module docstring. Config keys: seed, shards {roots, split, tokenizer_sha256, eos_id, verify, missing},
    stages [{from_batch, seq_len, rows}], weights {lanes, always_on [...]} or {file}, sources_file,
    byte_table, packing {pool, always_on {min_windows, max_windows, span_batches, max_wait_batches}}, runtime
    {snapshot_every, max_open_shards}, caps {max_source_passes, max_dataset_epochs, prior_epochs}, total_batches."""

    def __init__(self, config, dp_rank: int = 0, dp_world: int = 1, log_path=None):
        cfg, base = load_config(config)
        if not 0 <= dp_rank < dp_world:
            raise ValueError(f"dp_rank {dp_rank} outside dp_world {dp_world}")
        check_keys(cfg, CONFIG_REQUIRED, "config", CONFIG_KEYS - CONFIG_REQUIRED)
        self.dp_rank, self.dp_world, self.seed = dp_rank, dp_world, int(cfg["seed"])
        self.packing, self.runtime = read_packing(cfg)
        always_on_cfg = self.packing["always_on"]
        self.pool_size = self.packing["pool"]          # rest pool, windows (Team 5's run.pack_pool)
        self._rest_wait_rows = self.pool_size         # rows a rest window may wait before it opens a row
        self.always_min, self.always_max = always_on_cfg["min_windows"], always_on_cfg["max_windows"]
        self.max_wait = always_on_cfg["max_wait_batches"]
        self.span = tuple(always_on_cfg["span_batches"])
        self.snap_every, self.max_open = self.runtime["snapshot_every"], self.runtime["max_open_shards"]
        self.resume_check = self.runtime["resume_check_batches"]
        cache = self.runtime["index_cache_dir"]
        if not CAN_PROBE_PIDS and (cache or log_path):   # Windows: stop before the cache or the log lock is touched
            raise ValueError("runtime.index_cache_dir and log_path are not supported on Windows (Linux and macOS "
                             "only): unset them, or run on Linux")
        self.cache = resolve_path(cache, base, "runtime.index_cache_dir") if cache else None
        self.stages = self._stages(cfg["stages"])
        for stage in self.stages:
            if stage.rows % dp_world:                    # AssertionError: the contract skips such a world size
                raise AssertionError(f"rows={stage.rows} (from batch {stage.from_batch}) is not divisible by "
                                     f"dp_world={dp_world}")
        self._stage_starts = [stage.from_batch for stage in self.stages]

        shard_cfg = check_keys(cfg["shards"], SHARD_KEYS, "shards")
        roots = [resolve_path(r, base, "shards.roots") for r in shard_cfg["roots"]]
        tok_sha, self.eos = str(shard_cfg["tokenizer_sha256"]), int(shard_cfg["eos_id"])
        shards = read_shards(roots, tokenizer_sha256=tok_sha, eos_id=self.eos, split=shard_cfg["split"],
                             verify=shard_cfg["verify"], cache=self.cache)
        self.manifest = manifest_sha256(shards)
        self.tables = doc_tables(shards, self.cache)
        self.byte_len, self.byte_table = read_byte_table(cfg["byte_table"], base, tok_sha)
        self.bos, self.pad = int(shard_cfg["bos_id"]), int(shard_cfg["pad_id"])
        if max(self.eos, self.bos, self.pad) >= len(self.byte_len):
            raise ValueError(f"special id {max(self.eos, self.bos, self.pad)} is outside the byte table "
                             f"({len(self.byte_len)} ids)")
        self.byte_len[self.eos] = 0                   # EOS stands for no text (#890)
        weights, wbase, self.weights_file = read_weights(cfg["weights"], base)
        self.tree, self.notes = mix_tree(weights, self.tables, wbase, shard_cfg["missing"])
        self.weights = pack_weights(self.tree)
        self.packs = sorted(self.weights)
        self.pack_ix = {p: i for i, p in enumerate(self.packs)}
        self.supply = {p: self.tables[p].tokens for p in self.packs}
        self._share_of = [self.weights[p] for p in self.packs]
        self._supply_of = [self.supply[p] for p in self.packs]
        self._group = [-1] * len(self.packs)         # always-on entry index of each pack, -1 for the rest
        self.always_on = []                           # [{name, select, share, packs}]
        self._group_nodes = []
        for key in sorted(k for k, v in self.tree.items() if v.get("always_on")):
            v = self.tree[key]
            packs = [pk for pk in _leaves(v["children"]) if pk in self.pack_ix]
            for pk in packs:
                self._group[self.pack_ix[pk]] = len(self.always_on)
            self.always_on.append({"name": v["always_on"], "select": v["select"], "share": v["w"], "packs": packs})
            self._group_nodes.append(self._tree_nodes(v["children"]))
        self._group_ix = [[self.pack_ix[pk] for pk in g["packs"]] for g in self.always_on]
        self._nodes_rest = self._tree_nodes({k: v for k, v in self.tree.items() if not v.get("always_on")})

        weights_sha = hashlib.sha256(_canon({p: repr(w) for p, w in self.weights.items()}).encode()).hexdigest()
        self.config = {"seed": self.seed, "packing": self.packing, "bos_id": self.bos, "pad_id": self.pad,
                       "byte_table_sha256": self.byte_table["sha256"], "pack_shares_sha256": weights_sha}
        self.config_sha256 = hashlib.sha256(_canon(self.config).encode()).hexdigest()   # stages: by position

        file_map, self.sources_file = read_sources_file(cfg.get("sources_file"), base)
        self.sources, notes = pack_sources(self.tables, self.packs, file_map)
        self.notes += notes
        self.source_packs: dict = {}
        for p in self.packs:
            self.source_packs.setdefault(self.sources[p], []).append(p)
        self.source_supply = {src: sum(self.supply[p] for p in ps) for src, ps in sorted(self.source_packs.items())}
        self.prior_epochs, self.caps = self._caps(cfg.get("caps") or {})
        self._cap_of = [(math.inf, "")] * len(self.packs)
        for name, _, cap, packs in self.caps:
            i = self.pack_ix[packs[0]]
            if cap < self._cap_of[i][0]:
                self._cap_of[i] = (cap, name)

        self.position, self.skip = 0, []
        self._mmaps, self._epochs, self._peek = OrderedDict(), {}, None
        self._snapshots = {0: Plan(0, 0, [0] * len(self.packs), [0] * len(self.packs),
                               {g: [] for g in range(-1, len(self.always_on))})}
        self._plan_next = self._plan_last = self._snapshots[0].copy()
        self._layouts: OrderedDict = OrderedDict()
        total = cfg.get("total_batches")
        if total is not None:                         # exact: batch_layout out (no token reads) up to the last batch
            try:
                self._plan_at(int(total))
            except CapReached as e:
                raise ValueError(f"total_batches={total} exceeds the caps ({e})") from None
        self._log = CompositionLog(log_path, self.header()) if (log_path and dp_rank == 0) else None

    @staticmethod
    def _stages(raw) -> list:
        if not raw:
            raise ValueError("config needs stages: [{from_batch: 0, seq_len, rows}]")
        if any(not isinstance(s, dict) or set(s) != {"from_batch", "seq_len", "rows"} for s in raw):
            raise ValueError(f"each stage is {{from_batch, seq_len, rows}}: {raw}")
        stages = sorted((Stage(int(s["from_batch"]), int(s["seq_len"]), int(s["rows"])) for s in raw),
                        key=lambda s: s.from_batch)
        if stages[0].from_batch != 0 or len({s.from_batch for s in stages}) != len(stages):
            raise ValueError("stages must start at from_batch 0, with distinct from_batch values")
        if any(s.seq_len < 1 or s.rows < 1 for s in stages):
            raise ValueError("seq_len and rows must be positive")
        return stages

    # ---- caps --------------------------------------------------------------------------------------------------

    def _caps(self, caps: dict):
        """Per-source cap rows (passes this run, epochs over all phases) and prior epochs."""
        unknown = sorted(set(caps) - CAP_KEYS)
        if unknown:
            raise ValueError(f"caps: unknown keys {unknown} (known: {sorted(CAP_KEYS)})")
        prior = {str(k): float(v) for k, v in (caps.get("prior_epochs") or {}).items()}
        unknown = sorted(set(prior) - set(self.source_packs))
        if unknown:
            raise ValueError(f"caps.prior_epochs: {unknown} not a source of this run ({sorted(self.source_packs)})")
        if any(v < 0 for v in prior.values()):
            raise ValueError(f"caps.prior_epochs must be >= 0: {prior}")
        prior = {src: prior.get(src, 0.0) for src in self.source_packs}
        out = []
        reads, ep = caps.get("max_source_passes"), caps.get("max_dataset_epochs")
        for src, packs in sorted(self.source_packs.items()):
            for p in packs:                        # a source's count is its most-read pack: one cap per pack
                S = self.supply[p]
                if reads is not None:
                    out.append((f"source {src} at {reads} passes (pack {p})", S, math.floor(float(reads) * S), [p]))
                if ep is not None:
                    left = max(0.0, float(ep) - prior[src])
                    out.append((f"source {src} at {ep} epochs, {prior[src]:g} before this run (pack {p})", S,
                                math.floor(left * S), [p]))
        return dict(sorted(prior.items())), out

    def passes(self, n: int) -> dict:
        """pack -> passes over its docs after batches 0..n-1."""
        used = self._plan_at(n).placed_tokens
        return {p: used[i] / self._supply_of[i] for i, p in enumerate(self.packs)}

    # ---- streams, windows and the plan ------------------------------------------------------------------------

    def stage(self, n: int) -> Stage:
        return self.stages[bisect.bisect_right(self._stage_starts, n) - 1]

    def _epoch(self, pack: str, e: int):
        """(doc order, prefix sums of doc lengths in that order) for epoch e of a pack; the last two are kept. With
        the index cache they are saved once and memory-mapped (shared by the ranks of a node)."""
        cache = self._epochs.setdefault(pack, OrderedDict())
        if e not in cache:
            t = self.tables[pack]
            files = None
            if self.cache is not None:
                key = cache_key(self.seed, pack, e, t.key)
                files = {n: self.cache / "epochs" / f"{pack}-{key}.{n}.npy" for n in ("order", "cum")}

            def ok(a):
                return (a["order"].dtype == np.int64 and a["cum"].dtype == np.int64
                        and a["order"].shape == (t.docs,) and a["cum"].shape == (t.docs + 1,)
                        and int(a["cum"][0]) == 0 and int(a["cum"][-1]) == t.tokens
                        and int(a["order"].min()) >= 0 and int(a["order"].max()) < t.docs)

            arrays = load_cached(files, ok) if files else None
            if arrays is None:
                perm = permutation(t.docs, _key(self.seed, "docs", pack, e)).astype(np.int64)
                cum = np.zeros(t.docs + 1, dtype=np.int64)
                np.cumsum(t.length[perm], out=cum[1:])
                arrays = mapped(files, {"order": perm, "cum": cum}) if files else {"order": perm, "cum": cum}
            cache[e] = (arrays["order"], arrays["cum"])
            while len(cache) > 2:
                cache.popitem(last=False)
        cache.move_to_end(e)
        return cache[e]

    def _locate(self, i: int, x: int):
        """(doc, offset in doc, doc length) of stream token x of pack index i."""
        pack = self.packs[i]
        e, o = divmod(x, self._supply_of[i])
        perm, cum = self._epoch(pack, e)
        j = int(np.searchsorted(cum, o, "right")) - 1
        d = int(perm[j])
        return d, o - int(cum[j]), int(self.tables[pack].length[d])

    def _tree_nodes(self, tree: dict) -> list:
        """The weight tree as [(share among siblings, pack indexes below, children or None, pack index or None)]."""
        total = sum(v["w"] for v in tree.values())
        out = []
        for name in sorted(tree):
            v = tree[name]
            if "children" in v:
                kids = self._tree_nodes(v["children"])
                if kids:
                    out.append((v["w"] / total, [i for k in kids for i in k[1]], kids, None))
            elif name in self.pack_ix:
                out.append((v["w"] / total, [self.pack_ix[name]], None, self.pack_ix[name]))
        return out

    def _pull(self, plan: Plan, L: int, g: int) -> bool:
        """The next window of one subtree (always-on entry g, or -1 the rest) into the pool, or False if every pack
        there is waiting:
        a pack waits while its next window's doc is still in the pool from an earlier epoch (no doc twice nearby)."""
        pool, older = plan.pools[g], {}
        for w in pool:
            if w.start // self._supply_of[w.pack] < plan.pulled_tokens[w.pack] // self._supply_of[w.pack]:
                older.setdefault(w.pack, set()).add(w.doc)
        waiting = {p for p, docs in older.items() if self._locate(p, plan.pulled_tokens[p])[0] in docs}
        nodes, i = (self._group_nodes[g] if g >= 0 else self._nodes_rest), None
        while i is None:
            best = None
            for share, packs, kids, leaf in nodes:
                if all(k in waiting for k in packs):
                    continue
                key = sum(plan.pulled_tokens[k] for k in packs) / share
                if best is None or key < best[0]:
                    best = (key, kids, leaf)
            if best is None:
                return False
            nodes, i = best[1], best[2]
        x = plan.pulled_tokens[i]
        d, off, dl = self._locate(i, x)
        m = min(L, dl - off)
        cap, name = self._cap_of[i]
        if x + m > cap:
            raise CapReached(f"batch {plan.n}: {name}")
        plan.pulled_tokens[i] = x + m
        pool.append(Window(i, x, m, d, off, plan.rows))
        return True

    def _fill(self, plan: Plan, L: int, g: int, tokens: int = 0) -> None:
        """Top up a pool: the rest to `pool` windows. Always-on entry g: at least 2 batches of its budget (share x
        tokens) or min_windows, whichever is more, but never more than 8 batches of budget (so its backlog stays
        short and close to arrival order) or max_windows (packing.always_on in the config)."""
        pool = plan.pools[g]
        if g < 0:
            while len(pool) < self.pool_size and self._pull(plan, L, g):
                pass
            return
        have, held = len(pool), sum(w.length for w in pool)
        budget = self.always_on[g]["share"] * tokens
        lo, hi = self.span[0] * budget, self.span[1] * budget
        while (have < 2 or (have < self.always_max and held < hi and (held < lo or have < self.always_min))) \
                and self._pull(plan, L, g):
            have, held = have + 1, held + pool[-1].length

    @staticmethod
    def _take(pool: list, k: int, seq_len: int):
        """Remove item k of a pool (at most L of it: a window longer than L after a stage change is split here, its
        rest stays in place) and return (pack, doc, offset, length)."""
        w = pool[k]
        take = min(w.length, seq_len)
        if w.length > take:
            pool[k] = w._replace(start=w.start + take, length=w.length - take, offset=w.offset + take)
        else:
            pool.pop(k)
        return w.pack, w.doc, w.offset, take

    def _positions_before(self, n: int) -> int:
        total = 0
        for k, stage in enumerate(self.stages):
            end = self.stages[k + 1].from_batch if k + 1 < len(self.stages) else n
            total += max(0, min(n, end) - stage.from_batch) * stage.tokens
        return total

    def _budget(self, plan: Plan, n: int, stage: Stage, g: int) -> int:
        """Tokens of always-on entry g for batch n: its share of the run's real tokens after this batch, minus what
        it has read."""
        before = self._positions_before(n)
        real = sum(plan.placed_tokens)
        fill = real / before if before else 1.0
        share = self.always_on[g]["share"]
        return int(round(share * (real + stage.tokens * fill) - sum(plan.placed_tokens[i] for i in self._group_ix[g])))

    def _choose(self, plan: Plan, n: int, stage: Stage, g: int) -> list:
        """Indexes into pool g of batch n's pieces of always-on entry g: windows that waited max_wait_batches, oldest
        first, while they fit the budget (the oldest one even if it does not, when the budget is positive, so none
        starves); then the subset of its other windows whose sum comes closest to the rest of the budget without
        passing it."""
        L = stage.seq_len
        self._fill(plan, L, g, stage.tokens)
        pool = plan.pools[g]
        indexes = range(len(pool))
        size = {k: min(pool[k].length, L) for k in indexes}
        cap = self._budget(plan, n, stage, g)
        chosen = []
        for k in indexes:
            overdue = plan.rows - pool[k].pooled_at >= self.max_wait * stage.rows
            if overdue and (size[k] <= cap or (not chosen and cap > 0)):
                chosen.append(k)
                cap -= size[k]
        free = [k for k in indexes if k not in chosen]
        if cap > 0 and free:
            mask = (1 << (cap + 1)) - 1
            reach = [1]
            for k in free:
                reach.append((reach[-1] | (reach[-1] << size[k])) & mask)
            t = reach[-1].bit_length() - 1
            for j in range(len(free), 0, -1):             # newest first: an older window is dropped last
                if not (reach[j - 1] >> t) & 1:
                    chosen.append(free[j - 1])
                    t -= size[free[j - 1]]
        return chosen

    def _step(self, plan: Plan, snapshot: bool = True) -> Layout:
        """Lay out batch plan.n and advance the plan to the next batch (snapshot=False for a plan not yet trusted)."""
        n = plan.n
        if snapshot and n % self.snap_every == 0 and n not in self._snapshots:
            self._snapshots[n] = plan.copy()
        stage = self.stage(n)
        L, R = stage.seq_len, stage.rows
        rows, free, where = [[] for _ in range(R)], [L] * R, {}
        size = lambda slot: min(plan.pools[slot[0]][slot[1]].length, L)
        picked = [(g, k) for g in range(len(self.always_on)) for k in self._choose(plan, n, stage, g)]
        for slot in sorted(picked, key=lambda slot: (-size(slot), slot)):
            fit = [r for r in range(R) if free[r] >= size(slot)]  # tightest row first: always-on pieces pack densely
            if fit:                                   # a piece that fits no row stays in its pool
                where[slot] = min(fit, key=lambda r: (free[r], r))
                free[where[slot]] -= size(slot)
        for g, k in sorted(where, reverse=True):      # take from the end so pool indexes stay valid
            rows[where[(g, k)]].append(self._take(plan.pools[g], k, L))
        for r in range(R):
            rows[r].sort(key=lambda q: -q[3])
        out = []
        for r in range(R):
            col = 0
            for i, d, off, m in rows[r]:
                out.append((i, d, off, m, r, col))
                plan.placed_tokens[i] += m
                col += m
            rest = plan.pools[-1]
            while True:
                self._fill(plan, L, -1)
                best = -1
                if col == 0 and rest and plan.rows - rest[0].pooled_at >= self._rest_wait_rows:
                    best = 0                          # the oldest window has waited long enough
                else:
                    for k, w in enumerate(rest):
                        m = min(w.length, L)
                        if m <= L - col and (best < 0 or m > min(rest[best].length, L)):
                            best = k
                if best < 0:
                    break
                i, d, off, m = self._take(rest, best, L)
                out.append((i, d, off, m, r, col))
                plan.placed_tokens[i] += m
                col += m
            free[r] = L - col
            plan.rows += 1
        for r in range(R):                            # top up row ends with pieces of entries short of their share
            while free[r] > 0 and self.always_on:
                real = sum(plan.placed_tokens)
                best = None
                for g, e in enumerate(self.always_on):
                    gap = e["share"] * real - sum(plan.placed_tokens[i] for i in self._group_ix[g])
                    if gap <= 0:
                        continue
                    self._fill(plan, L, g, stage.tokens)
                    for k, w in enumerate(plan.pools[g]):
                        m = min(w.length, L)
                        if m <= free[r] and m * (1 - e["share"]) <= 2 * gap and (best is None or m > best[2]):
                            best = (g, k, m)
                if best is None:
                    break
                i, d, off, m = self._take(plan.pools[best[0]], best[1], L)
                out.append((i, d, off, m, r, L - free[r]))
                plan.placed_tokens[i] += m
                free[r] -= m
        plan.n = n + 1
        out.sort(key=lambda q: (q[4], q[5]))
        cols = list(zip(*out)) if out else [[]] * 6
        pack, doc, off, length, row, col = (np.array(c, dtype=np.int64) for c in cols)
        return Layout(n=n, stage=stage, pack=pack, doc=doc, off=off, length=length, row=row, col=col)

    def _plan_at(self, n: int) -> Plan:
        """A copy of the plan at the start of batch n (replayed from the nearest snapshot)."""
        if n < 0:
            raise ValueError(f"batch {n} < 0")
        for p in (self._plan_next, self._plan_last):
            if p.n == n:
                return p.copy()
        k = max(s for s in self._snapshots if s <= n)
        plan = (self._plan_next if k <= self._plan_next.n <= n else self._snapshots[k]).copy()
        while plan.n < n:
            self._step(plan)
        return plan

    def layout(self, n: int) -> Layout:
        """The global packed layout of batch n (no tokens read)."""
        if n in self._layouts:
            self._layouts.move_to_end(n)
            return self._layouts[n]
        plan = self._plan_at(n)
        prev = plan.copy()
        batch_layout = self._step(plan)
        self._plan_last, self._plan_next = prev, plan
        self._layouts[n] = batch_layout
        while len(self._layouts) > 4:
            self._layouts.popitem(last=False)
        return batch_layout

    def _mmap(self, pack: str, shard: int):
        """An open shard; at most runtime.max_open_shards stay open (least recently used closed first)."""
        key = (pack, int(shard))
        if key not in self._mmaps:
            self._mmaps[key] = open_shard(self.tables[pack].shards[int(shard)].bin_path)
            while len(self._mmaps) > self.max_open:
                self._mmaps.popitem(last=False)       # the map closes when its last reference goes
        self._mmaps.move_to_end(key)
        return self._mmaps[key]

    def rows(self, batch_layout: Layout, which) -> np.ndarray:
        """int64 [len(which), 5, seq_len] (FIELDS) for global rows `which` of a layout."""
        L = batch_layout.stage.seq_len
        which = list(which)
        at = {k: i for i, k in enumerate(which)}
        out = np.zeros((len(which), 5, L), dtype=np.int64)
        out[:, 0] = self.pad
        out[:, 1] = IGNORE
        piece = {}
        for j in range(len(batch_layout.length)):
            r = int(batch_layout.row[j])
            if r not in at:
                continue
            i, piece[r] = at[r], piece.get(r, 0) + 1
            pack = self.packs[int(batch_layout.pack[j])]
            t, d = self.tables[pack], int(batch_layout.doc[j])
            off, m, c = int(batch_layout.off[j]), int(batch_layout.length[j]), int(batch_layout.col[j])
            shard_map, s = self._mmap(pack, t.shard[d]), int(t.start[d]) + off
            targets = np.asarray(shard_map[s:s + m], dtype=np.int64)
            out[i, 0, c] = self.bos if off == 0 else int(shard_map[s - 1])
            out[i, 0, c + 1:c + m] = targets[:-1]
            out[i, 1, c:c + m] = targets
            if int(targets.max()) >= len(self.byte_len):
                raise ValueError(f"{pack} doc {d}: token id {int(targets.max())} is outside the byte table")
            out[i, 2, c:c + m] = self.byte_len[targets]
            out[i, 3, c:c + m] = piece[r]
            out[i, 4, c:c + m] = np.arange(m)
        return out

    def batch(self, n: int) -> torch.Tensor:
        """This rank's rows of global batch n, without touching the state."""
        batch_layout = self.layout(n)
        return torch.from_numpy(self.rows(batch_layout, range(self.dp_rank, batch_layout.stage.rows, self.dp_world)))

    def global_batch(self, n: int) -> torch.Tensor:
        """All rows of global batch n."""
        batch_layout = self.layout(n)
        return torch.from_numpy(self.rows(batch_layout, range(batch_layout.stage.rows)))

    # ---- contract: state, peek, next, skip --------------------------------------------------------------------

    def _resolve(self) -> int:
        skip, n = set(self.skip), self.position
        while n in skip:
            n += 1
        return n

    def _get(self, n: int) -> torch.Tensor:
        if self._peek is None or self._peek[0] != n:
            self._peek = (n, self.batch(n))
        return self._peek[1]

    def next_batch_id(self) -> dict:
        """{"position": global batch number, "sha256": hash of the whole next global batch}, without consuming it.
        The same on every rank: the Checkpointer saves rank 0's and every rank checks its own against it at restore."""
        n = self._resolve()
        return {"position": n, "sha256": batch_sha256(self.global_batch(n))}

    def next_batch_full(self) -> torch.Tensor:
        """All rows of the next global batch, without consuming it."""
        return self.global_batch(self._resolve())

    def next(self) -> torch.Tensor:
        n = self._resolve()
        b = self._get(n)
        self.position, self._peek = n + 1, None
        self.skip = [x for x in self.skip if x > n]
        if self._log is not None:
            full = b if self.dp_world == 1 else self.global_batch(n)
            self._log.write(self.composition(n, batch_sha256(full), full))
        return b

    def add_skip(self, k: int) -> None:
        """Skip the next k global batch numbers that are not already skipped."""
        skip, n = set(self.skip), self.position
        while k > 0:
            if n not in skip:
                skip.add(n)
                k -= 1
            n += 1
        self.skip, self._peek = sorted(skip), None

    def _next_layouts(self, plan: Plan) -> list:
        """[{n, sha256}] of the layouts of the next runtime.resume_check_batches batches from `plan` (no token reads):
        a loader that would lay them out differently (other code, library or config) is refused on resume."""
        plan, out = plan.copy(), []
        for _ in range(self.resume_check):
            try:
                lay = self._step(plan, snapshot=False)
            except CapReached:
                break
            parts = [lay.pack, lay.doc, lay.off, lay.length, lay.row, lay.col]
            h = hashlib.sha256(json.dumps([lay.stage.seq_len, lay.stage.rows]).encode())
            for a in parts:
                h.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
            out.append({"n": lay.n, "sha256": h.hexdigest()})
        return out

    def state_dict(self) -> dict:
        """One global ledger, the same on every rank (no rank or world in it): position, skips, the plan there, and
        the layouts of the next batches (the resume check)."""
        plan = self._plan_at(self.position)
        return {"position": self.position, "skip": list(self.skip),
                "manifest": self.manifest, "config_sha256": self.config_sha256, "config": self.config,
                "stages": [asdict(s) for s in self.stages], "plan": plan.to_json(),
                "next_layouts": self._next_layouts(plan)}

    def load_state_dict(self, d: dict) -> None:
        """Raises ValueError on another shard list, another config, stages that differ before the saved position
        (stages from the saved position on may differ: that is how a later stage is added on resume), or when this
        loader lays out the next batches differently from the saved run (changed code, library or config)."""
        check_keys(d, STATE_KEYS, "state")
        if d.get("manifest") != self.manifest:
            raise ValueError(f"state manifest {d.get('manifest')!r} is not this loader's shard list {self.manifest}")
        if d.get("config_sha256") != self.config_sha256:
            raise ValueError("the saved run's config differs from this loader's: "
                             + ("; ".join(_diff(d.get("config") or {}, self.config)) or "config_sha256 differs"))
        pos = d["position"]
        if type(pos) is not int or pos < 0:
            raise ValueError("state position must be a nonnegative integer")
        saved_skip = d.get("skip")
        if (not isinstance(saved_skip, list)
                or any(type(n) is not int or n < pos for n in saved_skip)
                or saved_skip != sorted(set(saved_skip))):
            raise ValueError(
                "state skip must be a sorted list of distinct integer batch positions "
                "greater than or equal to the saved position"
            )
        before = lambda stages: [dict(s) for s in stages if int(s["from_batch"]) < pos]
        if before(d["stages"]) != before(asdict(s) for s in self.stages):
            raise ValueError(f"stages before position {pos} differ from the saved run's: {d['stages']}")
        p = d.get("plan") or {}
        k = len(self.packs)
        if not isinstance(p, dict):
            raise ValueError("state plan is malformed: expected a dictionary")
        if type(p.get("n")) is not int or p["n"] != pos:
            raise ValueError(f"state plan does not match position {pos} and {k} packs")
        rows, pulled, placed, pool = (p.get("rows"), p.get("pulled_tokens"),
                                      p.get("placed_tokens"), p.get("pool"))
        if (type(rows) is not int or rows < 0
                or not isinstance(pulled, list) or len(pulled) != k
                or not isinstance(placed, list) or len(placed) != k
                or any(type(v) is not int or v < 0 for v in pulled + placed)
                or not isinstance(pool, list)
                or any(not isinstance(w, list) or len(w) != 4
                       or any(type(v) is not int or v < 0 for v in w)
                       for w in pool)):
            raise ValueError("state plan is malformed: integer fields must be nonnegative ints")
        try:
            pools = {g: [] for g in range(-1, len(self.always_on))}
            for i, x, m, a in pool:
                doc, off, _ = self._locate(i, x)
                pools[self._group[i]].append(Window(i, x, m, doc, off, a))
            plan = Plan(pos, rows, list(pulled), list(placed), pools)
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise ValueError(f"state plan is malformed: {e!r}") from None
        saved, mine = d.get("next_layouts"), self._next_layouts(plan)
        if not isinstance(saved, list):
            raise ValueError("state next_layouts is not a list (the resume check)")
        if not saved and mine:
            raise ValueError("the saved run had reached its caps here, this loader has not (changed code, library or "
                             "config): refusing to resume")
        stage_then = lambda n: max((s for s in d["stages"] if int(s["from_batch"]) <= n),
                                   key=lambda s: int(s["from_batch"]))
        for k, then in enumerate(saved):
            if dict(stage_then(int(then["n"]))) != asdict(self.stage(int(then["n"]))):
                break                                 # a new stage from here on: nothing left to compare
            if k >= len(mine) or then != mine[k]:
                raise ValueError(f"this loader lays out batch {then['n']} differently from the saved run (changed "
                                 "code, library or config): refusing to resume")
        self._snapshots[pos], self._plan_next, self._plan_last = plan.copy(), plan, plan.copy()
        self._layouts = OrderedDict()
        self.position, self.skip, self._peek = pos, sorted(int(x) for x in d.get("skip", [])), None

    # ---- composition log --------------------------------------------------------------------------------------

    def header(self) -> dict:
        return {"manifest": self.manifest, "config_sha256": self.config_sha256,
                "seed": self.seed,
                "packing": self.packing, "runtime": self.runtime,
                "specials": {"bos_id": self.bos, "pad_id": self.pad, "eos_id": self.eos}, "always_on": self.always_on,
                "stages": [asdict(s) for s in self.stages], "weights": self.weights,
                "supply": self.supply, "weights_file": self.weights_file, "sources_file": self.sources_file,
                "byte_table": self.byte_table,
                "sources": {src: {"packs": ps, "supply": self.source_supply[src],
                                  "prior_epochs": self.prior_epochs[src]}
                            for src, ps in sorted(self.source_packs.items())},
                "caps": [{"cap": c[0], "supply": c[1], "cap_tokens": c[2]} for c in self.caps],
                "notes": self.notes}

    def composition(self, n: int, sha=None, batch=None) -> dict:
        """One composition-log line for global batch n (deterministic; any rank or an offline CLI can make it).
        `batch` is the global batch if the caller has it (bytes per pack come from its byte_lengths field)."""
        batch_layout = self.layout(n)
        if batch is None:
            batch = self.global_batch(n)
        per = np.bincount(batch_layout.pack, weights=batch_layout.length, minlength=len(self.packs)).astype(np.int64)
        by_pack = {p: int(per[i]) for i, p in enumerate(self.packs)}
        nbytes = batch[:, 2].numpy()
        by_bytes = dict.fromkeys(self.packs, 0)
        for j in range(len(batch_layout.length)):
            r, c, m = int(batch_layout.row[j]), int(batch_layout.col[j]), int(batch_layout.length[j])
            by_bytes[self.packs[int(batch_layout.pack[j])]] += int(nbytes[r, c:c + m].sum())
        by_lane, by_lang = {}, {}
        for p, v in by_pack.items():
            t = self.tables[p]
            by_lane[t.lane] = by_lane.get(t.lane, 0) + v
            by_lang[t.language] = by_lang.get(t.language, 0) + v
        passes = self.passes(n + 1)
        src = {s: max(passes[p] for p in ps) for s, ps in sorted(self.source_packs.items())}
        mean = {s: sum(passes[p] * self.supply[p] for p in ps) / self.source_supply[s]
                for s, ps in sorted(self.source_packs.items())}
        stage, real = batch_layout.stage, batch_layout.tokens
        return {"batch": n, "positions": stage.tokens, "tokens": real, "rows": stage.rows, "seq_len": stage.seq_len,
                "padding": stage.tokens - real, "pieces": len(batch_layout.length),
                "doc_starts": int((batch_layout.off == 0).sum()),
                "docs": len(set(zip(batch_layout.pack.tolist(), batch_layout.doc.tolist()))),
                "bytes": sum(by_bytes.values()), "by_pack": by_pack, "by_pack_bytes": by_bytes,
                "always_on": {e["name"]: {"target": round(e["share"], 6),
                                          "share": round(sum(by_pack[pk] for pk in e["packs"]) / max(real, 1), 6)}
                              for e in self.always_on},
                "by_lane": dict(sorted(by_lane.items())), "by_language": dict(sorted(by_lang.items())),
                "passes": {p: round(v, 6) for p, v in passes.items()},
                "source_passes": {k: round(v, 6) for k, v in src.items()},
                "source_passes_mean": {k: round(v, 6) for k, v in mean.items()},
                "source_epochs": {k: round(v + self.prior_epochs[k], 6) for k, v in src.items()},
                "batch_sha256": sha if sha is not None else batch_sha256(batch)}


class CompositionLog:
    """JSONL, self-describing: a header line (the run's manifest, config, weights, caps; no "batch" key), then one
    line per batch (with "batch"). One writer only: a `<log>.lock` file holds its pid and host, and a second live
    writer is refused (pass log_path on one process, the global rank 0). Reopening an existing log (a resume) needs
    the same manifest and config, cuts a half-written last line, and skips batches already in the file."""

    def __init__(self, path, header: dict):
        self.path = Path(path)
        self.lock = self.path.with_name(self.path.name + ".lock")
        self._take_lock()
        self.last = -1
        if self.path.exists() and self.path.stat().st_size:
            raw = self.path.read_bytes()
            if not raw.endswith(b"\n"):                               # a crash mid-line: drop the partial line
                raw = raw[:raw.rfind(b"\n") + 1]
                self.path.write_bytes(raw)
            lines = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
            first = lines[0] if lines else {}
            if (first.get("manifest"), first.get("config_sha256")) != (header["manifest"], header["config_sha256"]):
                raise ValueError(f"{self.path}: log was written for another manifest or config")
            self.last = max((x["batch"] for x in lines if "batch" in x), default=-1)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._append(header)

    def _take_lock(self):
        me = f"{os.getpid()}@{socket.gethostname()}"
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = self.lock.read_text().strip()
            pid, _, host = owner.partition("@")
            alive = host == socket.gethostname() and pid.isdigit() and _alive(int(pid))
            if alive or host != socket.gethostname():
                raise ValueError(f"{self.path}: another process ({owner}) writes this log; pass log_path on one "
                                 f"process only (global rank 0), or remove {self.lock.name} if that run is gone")
            self.lock.unlink()                                       # a stale lock from a process that is gone
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            f.write(me)
        atexit.register(self.close)

    def close(self) -> None:
        """Release the lock (also done at exit)."""
        try:
            if self.lock.read_text().strip() == f"{os.getpid()}@{socket.gethostname()}":
                self.lock.unlink()
        except FileNotFoundError:
            pass

    def _append(self, line: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")

    def write(self, line: dict) -> None:
        """Append one batch line; a batch already in the log (written before a resume) is skipped."""
        if line["batch"] <= self.last:
            return
        self._append(line)
        self.last = line["batch"]




def _alive(pid: int) -> bool:
    """Whether a process exists. Where a pid cannot be tested safely (Windows), every lock counts as live, and the
    error says to remove it if that run is gone."""
    if not CAN_PROBE_PIDS:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---- helpers for the trainer --------------------------------------------------------------------------------------

def fields(batch: torch.Tensor) -> dict:
    """The five fields of a [R, 5, L] batch as Team 5 reads them: doc_ids and pos_ids int32, the rest int64."""
    out = {name: batch[:, i] for i, name in enumerate(FIELDS)}
    out["doc_ids"], out["pos_ids"] = out["doc_ids"].to(torch.int32), out["pos_ids"].to(torch.int32)
    return out


# ---- contract factory --------------------------------------------------------------------------------------------

def contract_factory(rank: int, world: int) -> MixtureLoader:
    """factory(rank, world) for loader_contract.py (its rank and world are the data-parallel ones); the config path
    is in G6_MIXTURE_CONFIG."""
    path = os.environ.get("G6_MIXTURE_CONFIG")
    if not path:
        raise RuntimeError("set G6_MIXTURE_CONFIG to a mixture config YAML")
    return MixtureLoader(path, dp_rank=rank, dp_world=world)


make_loader = contract_factory                         # the name Team 6's acceptance tests use
