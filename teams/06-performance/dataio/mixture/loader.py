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
   With total_batches set, start-up only estimates (a warning, no replay); cap_check (CLI `caps`) is exact.
8. Resume: the state is one ledger, the same on every rank (position, skips, plan, the config fingerprint
   `config_sha256`, the manifest), plus the layout hashes of the next batches. A loader whose code, libraries or
   config would lay those out differently refuses the state; no version strings to bump.
9. Bounds (optional `bounds` in the config): a per-batch bound in points for every lane and always-on entry,
   checked in next() from the layout; on_violation warn (rank 0) or error (ShareOutOfBounds, position unchanged).
10. Prefetch (runtime.prefetch: 1): the next batch is built in a thread; same batches and state; an error while
   building ahead is raised by next() at that batch. Composition log with dp_group: each rank hashes its own rows,
   rank 0 combines them (rows_sha256); next_batch_id() still hashes the whole global batch (Team 7's contract).

`next()` returns int64 [rows_local, 5, seq_len]: input_ids, targets, byte_lengths, doc_ids, pos_ids (padding:
PAD, -100, 0, 0, 0). `fields` splits it as Team 5's trainer reads it (doc_ids and pos_ids int32).
"""
from __future__ import annotations

import atexit
import bisect
import functools
import hashlib
import json
import math
import os
import socket
import threading
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import NamedTuple
from pathlib import Path

import numpy as np
import torch

from dataio.loader import open_shard
from dataio.mixture.config import (ON_EXHAUSTED, refuse_sft_records, BOUND_KEYS, CAP_KEYS, CONFIG_KEYS, FIM_KEYS, CONFIG_REQUIRED, ON_VIOLATION, SHARD_KEYS, _leaves,
                                   check_keys, load_config, mix_tree, pack_sources, pack_weights, read_byte_table,
                                   read_packing, read_sources_file, read_weights, resolve_path)
from dataio.mixture import fim as fim_mod
from dataio.mixture.droplist import apply_drop_list
from dataio.mixture.shards import cache_key, catalog_sha256, doc_tables, load_cached, manifest_sha256, mapped, read_shards

STATE_KEYS = {"position", "skip", "manifest", "catalog", "config_sha256", "config", "stages", "plan", "next_layouts", "caps"}
IGNORE = -100
FIELDS = ("input_ids", "targets", "byte_lengths", "doc_ids", "pos_ids")


class CapReached(RuntimeError):
    """The next batch would read a pack or dataset past its cap."""


class ShareOutOfBounds(ValueError):
    """A batch's lane or always-on share is outside its per-batch bound (bounds.on_violation: error)."""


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
                        "byte_table_sha256": "the byte table",
                        "drop_list_sha256": "the documents the drop list removes"}.get(k, k)
                out.append(f"{where}{what} changed")
            else:
                out.append(f"{where}{k}: {a!r} -> {b!r}")
    return out


def batch_sha256(batch) -> str:
    """sha256 of a batch tensor's bytes (the same bytes loader_contract hashes)."""
    return hashlib.sha256(batch.cpu().numpy().tobytes()).hexdigest()


def row_digests(rows) -> list:
    """sha256 digest of each row's bytes (a row: [5, seq_len] int64)."""
    return [hashlib.sha256(r.cpu().numpy().tobytes()).digest() for r in rows]


def rows_sha256(digests) -> str:
    """The composition log's rows_sha256: sha256 over the row digests in global row order. Each rank can hash its own
    rows and rank 0 combine them, so no rank needs the whole batch (unlike batch_sha256, the whole batch's bytes)."""
    return hashlib.sha256(b"".join(digests)).hexdigest()


def _locked(method):
    """Run under the loader's lock: the prefetch thread and the caller share the plan, layout and shard caches."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


CAN_PROBE_PIDS = os.name == "posix"   # signal 0 tests a pid only on POSIX; on Windows os.kill(pid, 0) terminates it

class MixtureLoader:
    """See the module docstring. Config keys: seed, shards {roots, split, tokenizer_sha256, dictionary_sha256, eos_id, verify, missing},
    stages [{from_batch, seq_len, rows}], weights {lanes, always_on [...]} or {file}, sources_file,
    byte_table, packing {pool, always_on {min_windows, max_windows, span_batches, max_wait_batches}}, runtime
    {snapshot_every, max_open_shards}, caps {max_source_passes, max_dataset_epochs, prior_epochs}, total_batches,
    drop_list {file, unmatched} (optional; dataio/mixture/droplist.py)."""

    def __init__(self, config, dp_rank: int = 0, dp_world: int = 1, log_path=None, dp_group=None):
        """dp_group (optional, torch.distributed): the data-parallel group. With it and a composition log, every rank
        hashes only its own rows and rank 0 combines them (pass log_path on every rank; rank 0 writes). Without it,
        rank 0 builds the whole global batch for the log (one process, or ranks simulated in one process)."""
        self._lock = threading.RLock()
        self._pool, self._ahead, self._gen = None, None, 0
        cfg, base = load_config(config)
        refuse_sft_records(cfg, base)
        if not 0 <= dp_rank < dp_world:
            raise ValueError(f"dp_rank {dp_rank} outside dp_world {dp_world}")
        check_keys(cfg, CONFIG_REQUIRED, "config", CONFIG_KEYS - CONFIG_REQUIRED)
        self.dp_rank, self.dp_world, self.seed = dp_rank, dp_world, int(cfg["seed"])
        self.packing, self.runtime = read_packing(cfg)
        always_on_cfg = self.packing["always_on"]
        self.pool_size = self.packing["pool"]          # rest pool, windows (Team 5's run.pack_pool)
        self._capped_groups = set()                   # V2-LD-002: always-on groups whose sources are all at their caps (this batch)
        self._cap_hit = None                          # the cap a pull last skipped (LD-004), for the CapReached message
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
        self.stages, self._mtp_depths = self._stages(cfg["stages"])
        for stage in self.stages:
            if stage.rows % dp_world:                    # AssertionError: the contract skips such a world size
                raise AssertionError(f"rows={stage.rows} (from batch {stage.from_batch}) is not divisible by "
                                     f"dp_world={dp_world}")
        self._stage_starts = [stage.from_batch for stage in self.stages]

        shard_cfg = check_keys(cfg["shards"], SHARD_KEYS, "shards")
        roots = [resolve_path(r, base, "shards.roots") for r in shard_cfg["roots"]]
        tok_sha, self.eos = str(shard_cfg["tokenizer_sha256"]), int(shard_cfg["eos_id"])
        self.dictionary_sha256 = str(shard_cfg["dictionary_sha256"])
        shards = read_shards(roots, tokenizer_sha256=tok_sha, eos_id=self.eos, split=shard_cfg["split"],
                             verify=shard_cfg["verify"], cache=self.cache, dictionary_sha256=self.dictionary_sha256)
        self.encoder_sha256 = shards[0].encoder_sha256       # one for the run (read_shards checks)
        self.manifest = manifest_sha256(shards)
        self.catalog = catalog_sha256(shards)     # LD-005: payload, index, counts, ids and labels of every shard
        self.tables = doc_tables(shards, self.cache)
        self.drop_list, drop_sha, drop_notes = None, None, []
        if cfg.get("drop_list") is not None:          # per-document drop list (dedup remove list): docs left out
            self.tables, drop_sha, self.drop_list, drop_notes = apply_drop_list(
                self.tables, cfg["drop_list"], base, self.cache, resolve_path)
        self.byte_len, self.byte_table = read_byte_table(cfg["byte_table"], base, tok_sha, self.dictionary_sha256,
                                                         self.eos)
        self.bos, self.pad = int(shard_cfg["bos_id"]), int(shard_cfg["pad_id"])
        self.fim, self._fim_sel, fim_cfg_sha = None, {}, None
        self.fim_src_ids = [0]   # source ids read for FIM windows (V2-LD-007): linear in the emitted tokens
        if cfg.get("fim") is not None:
            fim_cfg_sha = self._init_fim(cfg["fim"], cfg["seed"])
        if max(self.eos, self.bos, self.pad) >= len(self.byte_len):
            raise ValueError(f"special id {max(self.eos, self.bos, self.pad)} is outside the byte table "
                             f"({len(self.byte_len)} ids)")
        self.byte_len[self.eos] = 0                   # EOS stands for no text (#890)
        weights, wbase, self.weights_file = read_weights(cfg["weights"], base)
        self.tree, self.notes = mix_tree(weights, self.tables, wbase, shard_cfg["missing"])
        if self.fim:
            self.notes.append(self._fim_note)
        self.notes += drop_notes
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
        if drop_sha:                                  # only when docs are dropped: other runs keep their fingerprint
            self.config["drop_list_sha256"] = drop_sha
        if fim_cfg_sha:                               # only with fim on: the rewritten docs change the batches
            self.config["fim_sha256"] = fim_cfg_sha
        self._on_exhausted = (cfg.get("caps") or {}).get("on_exhausted", "stop")
        if self._on_exhausted not in ON_EXHAUSTED:
            raise ValueError(f"caps.on_exhausted: {self._on_exhausted!r}, one of {list(ON_EXHAUSTED)}")
        if self._on_exhausted == "redistribute":      # V2-LD-003: the mix changes after a cap, so the run identity says so
            self.config["on_exhausted"] = "redistribute"
        self.config_sha256 = hashlib.sha256(_canon(self.config).encode()).hexdigest()   # stages: by position

        file_map, self.sources_file = read_sources_file(cfg.get("sources_file"), base)
        self.sources, notes = pack_sources(self.tables, self.packs, file_map)
        self.notes += notes
        self.source_packs: dict = {}
        for p in self.packs:
            self.source_packs.setdefault(self.sources[p], []).append(p)
        self.source_supply = {src: sum(self.supply[p] for p in ps) for src, ps in sorted(self.source_packs.items())}
        self.prior_epochs, self.caps = self._caps(cfg.get("caps") or {})
        caps_cfg = cfg.get("caps") or {}
        self._cap_change_ok = caps_cfg.get("allow_change_on_resume", False)
        if type(self._cap_change_ok) is not bool:
            raise ValueError(f"caps.allow_change_on_resume: {self._cap_change_ok!r}, true or false")
        reads, ep = caps_cfg.get("max_source_passes"), caps_cfg.get("max_dataset_epochs")
        self.cap_config = {"max_source_passes": None if reads is None else float(reads),      # saved in the state:
                           "max_dataset_epochs": None if ep is None else float(ep),           # not in config_sha256
                           "prior_epochs": dict(self.prior_epochs)}                           # (no effect on batches)
        self.lane_ix: dict = {}                       # lane -> pack indexes read (from the manifests)
        for i, p in enumerate(self.packs):
            self.lane_ix.setdefault(self.tables[p].lane, []).append(i)
        self.lane_target = {lane: sum(self._share_of[i] for i in ix) for lane, ix in sorted(self.lane_ix.items())}
        self._lane_is_always = {lane: e["name"] for lane, ix in self.lane_ix.items()   # same packs: bounded once
                                for e, g in zip(self.always_on, self._group_ix) if sorted(ix) == sorted(g)}
        self.bound_lanes = sorted(set(self.lane_target) - set(self._lane_is_always))
        self.bounds = self._bounds(cfg.get("bounds"), weights)
        self._cap_of = [(math.inf, "")] * len(self.packs)
        for name, _, cap, packs in self.caps:
            i = self.pack_ix[packs[0]]
            if cap < self._cap_of[i][0]:
                self._cap_of[i] = (cap, name)

        self.position, self.skip = 0, []
        self._mmaps, self._epochs = OrderedDict(), {}
        self._snapshots = {0: Plan(0, 0, [0] * len(self.packs), [0] * len(self.packs),
                               {g: [] for g in range(-1, len(self.always_on))})}
        self._plan_next = self._plan_last = self._snapshots[0].copy()
        self._layouts: OrderedDict = OrderedDict()
        total = cfg.get("total_batches")
        self.total_batches = None if total is None else int(total)
        if self.total_batches is not None:            # an estimate, O(packs): no replay at start (cap_check: exact)
            n, name = self.cap_estimate()
            if n is not None and n < self.total_batches:
                warnings.warn(f"total_batches={self.total_batches} may pass a cap near batch {n} ({name}); exact "
                              "check: python -m dataio.mixture ... caps (MixtureLoader.cap_check)", stacklevel=2)
        self.dp_group, self._logging, self._dp0_global = (dp_group if dp_world > 1 else None), bool(log_path), None
        if self.dp_group is not None:                 # the per-step gather needs every rank: check that once, here
            import torch.distributed as dist
            seen = [None] * dp_world
            dist.all_gather_object(seen, (dp_rank, dp_world, self._logging), group=self.dp_group)
            if sorted(s[0] for s in seen) != list(range(dp_world)) or {s[1] for s in seen} != {dp_world}:
                raise ValueError(f"dp_group: ranks report (dp_rank, dp_world) {[s[:2] for s in seen]}; each rank of "
                                 f"the group needs its own dp_rank in 0..{dp_world - 1} and dp_world={dp_world}")
            if len({s[2] for s in seen}) != 1:
                raise ValueError("with dp_group, pass log_path on every rank or on none (rank 0 writes; the others "
                                 f"send their row hashes): ranks with it {[s[0] for s in seen if s[2]]}, "
                                 f"without {[s[0] for s in seen if not s[2]]}")
            self._dp0_global = dist.get_global_rank(self.dp_group, [s[0] for s in seen].index(0))   # writes the log
        self._log = CompositionLog(log_path, self.header()) if (log_path and dp_rank == 0) else None
        if self.runtime["prefetch"]:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="mixture-prefetch")

    @staticmethod
    def _stages(raw):
        """(stages sorted by from_batch, mtp_depths per stage or None). A stage is {from_batch, seq_len, rows}, plus
        mtp_depths (the model's MTP depths D, for the Trainer batch) on every stage or on none. mtp_depths changes no
        batch: it is not in Stage, the state or config_sha256."""
        if not raw:
            raise ValueError("config needs stages: [{from_batch: 0, seq_len, rows}]")
        keys = {"from_batch", "seq_len", "rows"}
        if any(not isinstance(s, dict) or set(s) not in (keys, keys | {"mtp_depths"}) for s in raw):
            raise ValueError(f"each stage is {{from_batch, seq_len, rows}} or {{from_batch, seq_len, rows, mtp_depths}}: "
                             f"{raw}")
        with_d = [s for s in raw if "mtp_depths" in s]
        if with_d and len(with_d) != len(raw):
            raise ValueError(f"mtp_depths on every stage or on none (no default for the stages without it): {raw}")
        if any(type(s["mtp_depths"]) is not int or s["mtp_depths"] < 0 for s in with_d):
            raise ValueError(f"mtp_depths must be a whole number >= 0: {raw}")
        ordered = sorted(raw, key=lambda s: int(s["from_batch"]))
        stages = [Stage(int(s["from_batch"]), int(s["seq_len"]), int(s["rows"])) for s in ordered]
        if stages[0].from_batch != 0 or len({s.from_batch for s in stages}) != len(stages):
            raise ValueError("stages must start at from_batch 0, with distinct from_batch values")
        if any(s.seq_len < 1 or s.rows < 1 for s in stages):
            raise ValueError("seq_len and rows must be positive")
        return stages, (tuple(s["mtp_depths"] for s in ordered) if with_d else None)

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

    def _bounds(self, raw, weights: dict):
        """bounds {on_violation, lanes {lane: points}, always_on {name: points}}: every lane read and every always-on
        entry needs a bound (a lane in the weights but not read, e.g. dropped by missing: renormalise, may have one).
        A lane whose packs are exactly an always-on entry's (native Indic) is bounded once, by bounds.always_on.
        None: no per-batch check. Not in config_sha256: bounds never change the batches."""
        if raw is None:
            return None
        b = check_keys(raw, BOUND_KEYS, "bounds")
        if b["on_violation"] not in ON_VIOLATION:
            raise ValueError(f"bounds.on_violation: {b['on_violation']!r}, one of {list(ON_VIOLATION)}")
        out = {"on_violation": b["on_violation"]}
        need = set(self.bound_lanes)
        names = {"lanes": (need, need | (set(weights.get("lanes") or {}) - set(self.lane_target))),
                 "always_on": ({e["name"] for e in self.always_on},) * 2}
        for kind, (need, known) in names.items():
            got = b[kind] or {}
            if not isinstance(got, dict):
                raise ValueError(f"bounds.{kind}: a mapping name -> points, got {got!r}")
            twice = sorted(set(got) & set(self._lane_is_always)) if kind == "lanes" else []
            if twice:
                raise ValueError(f"bounds.lanes: {twice}: these lanes are exactly the always-on entries "
                                 f"{[self._lane_is_always[x] for x in twice]}; set their bound in bounds.always_on")
            missing, unknown = sorted(need - set(got)), sorted(set(got) - known)
            if missing or unknown:
                raise ValueError(f"bounds.{kind}: missing {missing}, unknown {unknown} (need one per "
                                 f"{'lane read' if kind == 'lanes' else 'always-on entry'}: {sorted(need)})")
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0 for v in got.values()):
                raise ValueError(f"bounds.{kind}: points must be numbers > 0: {got}")
            out[kind] = {k: float(v) for k, v in sorted(got.items()) if k in need}
        return out

    @_locked
    def share_check(self, n: int) -> list:
        """[{kind, name, share, target, off_pts, bound_pts}] for each lane and always-on entry of global batch n
        outside its bound (shares of the batch's real tokens, from the layout: no token reads, the same on every
        rank). Empty without bounds."""
        if self.bounds is None:
            return []
        lay = self.layout(n)
        per = np.bincount(lay.pack, weights=lay.length, minlength=len(self.packs))
        real = max(float(per.sum()), 1.0)
        rows = [("lanes", lane, self.lane_ix[lane], self.lane_target[lane]) for lane in self.bound_lanes]
        rows += [("always_on", e["name"], ix, e["share"]) for e, ix in zip(self.always_on, self._group_ix)]
        out = []
        for kind, name, ix, target in rows:
            share = float(per[ix].sum()) / real
            off, bound = abs(share - target) * 100, self.bounds[kind][name]
            if off > bound:
                out.append({"kind": kind, "name": name, "share": round(share, 6), "target": round(target, 6),
                            "off_pts": round(off, 4), "bound_pts": bound})
        return out

    def cap_estimate(self):
        """(first batch that may pass a cap, its name), or (None, "") if no cap binds: from each pack's share of the
        positions, plus what its pools can hold ahead of placement. Never replays the plan, so start-up does not grow
        with total_batches. The estimate is early, not exact: a batch above it can still be fine (cap_check)."""
        L = max(s.seq_len for s in self.stages)
        ahead = (self.pool_size + self.always_max + 2) * L       # windows pulled but not placed yet, and one more
        first, why = None, ""
        for name, _, cap, (p,) in self.caps:
            share = self.weights[p]
            if share <= 0:
                continue
            n = self._batch_reaching(max(0.0, cap - ahead) / share)
            if first is None or n < first:
                first, why = n, name
        return first, why

    def _batch_reaching(self, tokens: float) -> int:
        """The first batch n whose positions before n+1 reach `tokens` (the stages' rows x seq_len)."""
        before = 0
        for k, stage in enumerate(self.stages):
            end = self.stages[k + 1].from_batch if k + 1 < len(self.stages) else None
            span = None if end is None else (end - stage.from_batch) * stage.tokens
            if span is None or before + span >= tokens:
                return stage.from_batch + max(0, math.ceil((tokens - before) / stage.tokens) - 1)
            before += span
        raise AssertionError("unreachable: the last stage has no end")

    @_locked
    def cap_check(self, total=None) -> dict:
        """Exact (replays the plan, no token reads): {"total_batches", "ok", "stop", "cap", "passes"}. stop is the
        first batch a cap refuses (None if every batch up to total can be laid out); passes per source at the end."""
        total = self.total_batches if total is None else int(total)
        if total is None:
            raise ValueError("cap_check needs total_batches (in the config or passed in)")
        plan, stop, cap = self._snapshots[0].copy(), None, ""
        placed = list(plan.placed_tokens)
        try:
            while plan.n < total:
                self._step(plan, snapshot=False)
                placed = list(plan.placed_tokens)         # after the last batch that could be laid out
        except CapReached as e:
            stop, cap = plan.n, str(e)
        used = {p: placed[i] / self._supply_of[i] for i, p in enumerate(self.packs)}
        src = {s: round(max(used[p] for p in ps), 6) for s, ps in sorted(self.source_packs.items())}
        return {"total_batches": total, "ok": stop is None, "stop": stop, "cap": cap, "passes": src}

    @_locked
    def passes(self, n: int) -> dict:
        """pack -> passes over its docs after batches 0..n-1."""
        used = self._plan_at(n).placed_tokens
        return {p: used[i] / self._supply_of[i] for i, p in enumerate(self.packs)}

    @_locked
    def epoch_accounting(self, n: int) -> dict:
        """After batches 0..n-1 (read from the plan; nothing moves, nothing is read): per pack {supply, placed, passes, repeated (tokens
        placed beyond one full pass of the pack), pending (pulled into the window pool but not yet placed in a row: the tail that is
        dropped if the run stops here)}, epochs_completed per pack, and batch capacity against real tokens (the rest is padding)."""
        plan = self._plan_at(n)
        packs = {}
        for i, p in enumerate(self.packs):
            supply, placed, pulled = self._supply_of[i], plan.placed_tokens[i], plan.pulled_tokens[i]
            packs[p] = {"supply": supply, "placed": placed, "passes": placed / supply, "repeated": max(0, placed - supply),
                        "pending": pulled - placed}
        capacity = sum(self.stage(b).tokens for b in range(n))
        real = sum(v["placed"] for v in packs.values())
        return {"batches": n, "packs": packs, "capacity_tokens": capacity, "real_tokens": real, "padding_tokens": capacity - real,
                "pending_tokens": sum(v["pending"] for v in packs.values()),
                "epochs_completed": {p: int(v["placed"] // v["supply"]) for p, v in packs.items()}}

    def rank_step_check(self, world: int, n: int) -> dict:
        """Whether every data-parallel rank of `world` sees the same number of steps with the same shape over batches 0..n-1: each
        stage's rows must divide by the world size (a rank takes rows [r::world]). bad_stages lists the stages that do not."""
        if world < 1:
            raise ValueError(f"world {world} must be at least 1")
        used = [st for st in self.stages if st.from_batch < n] or [self.stages[0]]
        bad = [{"from_batch": st.from_batch, "rows": st.rows} for st in used if st.rows % world]
        return {"world": world, "steps": n, "ranks": world, "equal_shapes": not bad, "bad_stages": bad,
                "rows_per_rank": used[0].rows // world}

    # ---- streams, windows and the plan ------------------------------------------------------------------------

    def stage(self, n: int) -> Stage:
        return self.stages[bisect.bisect_right(self._stage_starts, n) - 1]

    def mtp_depths(self, n: int) -> int:
        """D (the model's MTP depths) of the stage of global batch n, from the config; an error if the stages have
        none (the Trainer batch needs it, and it has no default)."""
        if self._mtp_depths is None:
            raise ValueError("the Trainer batch needs mtp_depths on every stage of the config (the model's MTP depths, "
                             "D; no default)")
        return self._mtp_depths[bisect.bisect_right(self._stage_starts, n) - 1]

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
        top = self._group_nodes[g] if g >= 0 else self._nodes_rest
        capped = set()          # LD-004: a pack whose next window would pass its cap is not pulled from again (it is not an error: its buffered windows are still served)
        while True:
            nodes, i = top, None
            while i is None:
                best = None
                for share, packs, kids, leaf in nodes:
                    if all(k in waiting or k in capped for k in packs):
                        continue
                    key = sum(plan.pulled_tokens[k] for k in packs) / share
                    if best is None or key < best[0]:
                        best = (key, kids, leaf)
                if best is None:
                    if g >= 0 and capped:   # V2-LD-002: its buffered windows are still served; _choose stops the run only when a batch gets none (share silently at zero)
                        self._capped_groups.add(g)
                    return False
                nodes, i = best[1], best[2]
            x = plan.pulled_tokens[i]
            d, off, dl = self._locate(i, x)
            m = min(L, dl - off)
            cap, name = self._cap_of[i]
            if x + m > cap:
                capped.add(i)
                self._cap_hit = self._cap_hit or f"batch {plan.n}: {name}"
                if g < 0 and self._on_exhausted == "stop":
                    return False                      # V2-LD-003: no other pack takes its place; buffered windows drain while a batch can still
                                                      # take one, then CapReached (a batch with no ordinary window raises, see layout)
                continue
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
        if g in self._capped_groups and not chosen and not pool:
            raise CapReached(self._cap_hit)           # nothing buffered and no source below its cap: this batch would carry the group's share at zero
        return chosen

    def _step(self, plan: Plan, snapshot: bool = True) -> Layout:
        """Lay out batch plan.n and advance the plan to the next batch (snapshot=False for a plan not yet trusted)."""
        n = plan.n
        if snapshot and n % self.snap_every == 0 and n not in self._snapshots:
            self._snapshots[n] = plan.copy()
        stage = self.stage(n)
        self._capped_groups = set()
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
        cap_seen, ordinary = None, False             # a cap refused a pull while this batch was laid out; the batch holds an ordinary window
        for r in range(R):
            col = 0
            for i, d, off, m in rows[r]:
                out.append((i, d, off, m, r, col))
                plan.placed_tokens[i] += m
                col += m
            rest = plan.pools[-1]
            while True:
                self._cap_hit = None
                self._fill(plan, L, -1)
                cap_seen = cap_seen or self._cap_hit
                best = -1
                if col == 0 and rest and plan.rows - rest[0].pooled_at >= self._rest_wait_rows:
                    best = 0                          # the oldest window has waited long enough
                else:
                    for k, w in enumerate(rest):
                        m = min(w.length, L)
                        if m <= L - col and (best < 0 or m > min(rest[best].length, L)):
                            best = k
                if best < 0:
                    if not rest and self._cap_hit and (col == 0 or (col < L and self._on_exhausted == "stop")):
                        # LD-004: a row that cannot be filled at all because a source is at its cap stops the run. V3-LD-001: under the
                        # default "stop" the same holds for a row the always-on pieces only part-filled: no ordinary window is left, so the
                        # batch would carry a changed mixture. The raise is before the plan is committed (layout() steps a copy).
                        raise CapReached(self._cap_hit)
                    break
                i, d, off, m = self._take(rest, best, L)
                out.append((i, d, off, m, r, col))
                plan.placed_tokens[i] += m
                col += m
                ordinary = True
            free[r] = L - col
            plan.rows += 1
        if cap_seen and not ordinary and self._on_exhausted == "stop":
            # Under the default "stop", after a cap no batch may carry the always-on share alone (V3-LD-001), also while ordinary windows
            # still wait in the pool: none of them fits the space the always-on pieces left (or they filled every row), and no new window
            # can be pulled. Those waiting windows are the pending tail of the stop. Raised before the plan is committed (layout() steps a copy).
            raise CapReached(cap_seen)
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

    @_locked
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

    @_locked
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

    @_locked
    def _init_fim(self, fcfg, run_seed) -> str:
        """Fill-in-the-middle at load time (fim.py): documents of the chosen packs are chosen once by (seed, pack, doc index),
        their table length grows by 3 (the marker ids), and rows() reads such a document whole and rewrites it. The document number is its
        index in the pack's table AFTER the drop list: the same document gets the same result only under the same drop list (both are in
        config_sha256, so a resume with another list is refused). The pack's table key includes the seed and rate, so cache files of
        other FIM settings are never read. Returns the
        fingerprint of the setting (in config_sha256: a resume needs the same setting)."""
        if not isinstance(fcfg, dict) or set(fcfg) - FIM_KEYS:
            raise ValueError(f"fim: keys {sorted(FIM_KEYS)}, got {fcfg!r}")
        need = ("rate", "spm_rate", "prefix_id", "suffix_id", "middle_id")
        if any(k not in fcfg for k in need) or not (fcfg.get("packs") or fcfg.get("lanes")):
            raise ValueError(f"fim: needs {need} and packs or lanes")
        ids = [int(fcfg[k]) for k in ("prefix_id", "suffix_id", "middle_id")]
        if len(set(ids)) != 3 or max(ids) >= len(self.byte_len) or min(ids) < 0:
            raise ValueError(f"fim: the three marker ids must differ and lie in the byte table, got {ids}")
        packs, lanes = set(fcfg.get("packs") or ()), set(fcfg.get("lanes") or ())
        chosen = [p for p, t in self.tables.items() if p in packs or t.lane in lanes]
        if not chosen:
            raise ValueError(f"fim: no pack of this run matches packs {sorted(packs)} or lanes {sorted(lanes)}")
        seed = int(fcfg.get("seed", run_seed))
        self.fim = {"seed": seed, "spm_rate": float(fcfg["spm_rate"]), "ids": ids, "rate": float(fcfg["rate"])}
        import dataclasses
        for p in chosen:
            t = self.tables[p]
            sel = fim_mod.selected_mask(seed, p, t.docs, self.fim["rate"])
            self._fim_sel[p] = sel
            # the table key names its cache files (epoch orders and prefix sums): it must change with the FIM seed and rate
            key = hashlib.sha256(f"{t.key}|fim|{seed}|{self.fim['rate']}".encode()).hexdigest()
            self.tables[p] = dataclasses.replace(t, length=t.length + fim_mod.EXTRA * sel.astype(t.length.dtype), key=key)
        self._fim_note = (f"fim on {len(chosen)} pack(s), rate {self.fim['rate']}, {sum(int(s.sum()) for s in self._fim_sel.values())} documents rewritten")
        return hashlib.sha256(_canon({**self.fim, "packs": sorted(chosen)}).encode()).hexdigest()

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
            sel = self._fim_sel.get(pack)
            if sel is not None and sel[d]:   # a rewritten document: read it whole, rewrite it, cut the window
                s0, n0 = int(t.start[d]), int(t.length[d]) - fim_mod.EXTRA
                kw = dict(seed=self.fim["seed"], pack=pack, doc=d, prefix_id=self.fim["ids"][0], suffix_id=self.fim["ids"][1],
                          middle_id=self.fim["ids"][2], spm_rate=self.fim["spm_rate"], eos_id=self.eos, counter=self.fim_src_ids)
                read = lambda a, b: np.asarray(shard_map[s0 + a:s0 + b], dtype=np.int64)   # noqa: E731
                lo = max(off - 1, 0)   # one id before the window gives its first input id
                win = fim_mod.apply_window(read, n0, lo, off + m, **kw)
                targets = win[off - lo:]
                prev = self.bos if off == 0 else int(win[0])
            else:
                targets = np.asarray(shard_map[s:s + m], dtype=np.int64)
                prev = self.bos if off == 0 else int(shard_map[s - 1])
            out[i, 0, c] = prev
            out[i, 0, c + 1:c + m] = targets[:-1]
            out[i, 1, c:c + m] = targets
            if int(targets.max()) >= len(self.byte_len):
                raise ValueError(f"{pack} doc {d}: token id {int(targets.max())} is outside the byte table")
            out[i, 2, c:c + m] = self.byte_len[targets]
            out[i, 3, c:c + m] = piece[r]
            out[i, 4, c:c + m] = np.arange(m)
        return out

    @_locked
    def batch(self, n: int) -> torch.Tensor:
        """This rank's rows of global batch n, without touching the state."""
        batch_layout = self.layout(n)
        return torch.from_numpy(self.rows(batch_layout, range(self.dp_rank, batch_layout.stage.rows, self.dp_world)))

    @_locked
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

    def _build(self, n: int) -> dict:
        """This rank's rows of global batch n, plus their row digests and bytes per pack when a log is kept (runs
        in the prefetch thread, or inline)."""
        with self._lock:
            lay = self.layout(n)
            mine = range(self.dp_rank, lay.stage.rows, self.dp_world)
            b = torch.from_numpy(self.rows(lay, mine))
            part = {"n": n, "batch": b}
            if self._logging:
                part["digests"], part["bytes"] = row_digests(b), self._bytes_by_pack(lay, b, mine)
            return part

    def _claim(self, n: int) -> dict:
        """Batch n: the one built ahead if it is n (same skips and state), else built now. An error raised while it
        was built ahead is raised here, at batch n; the position has not moved, and asking again builds it again."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            if ahead[0] == n and ahead[1] == self._gen:
                try:
                    return ahead[2].result()          # re-raises the worker's exception, with its traceback
                except BaseException as e:            # same type and message; a note says where it was raised
                    if hasattr(e, "add_note"):        # Python 3.11+
                        e.add_note(f"raised while building batch {n} ahead in the prefetch thread "
                                   "(runtime.prefetch: 1)")
                    raise
            ahead[2].cancel()
        return self._build(n)

    def _drop_ahead(self) -> None:
        """Forget a batch built ahead (after add_skip or load_state_dict it may not be the next one)."""
        self._gen += 1
        if self._ahead is not None:
            self._ahead[2].cancel()
            self._ahead = None

    @_locked
    def next_batch_id(self) -> dict:
        """{"position": global batch number, "sha256": hash of the whole next global batch}, without consuming it.
        The same on every rank: the Checkpointer saves rank 0's and every rank checks its own against it at restore."""
        n = self._resolve()
        return {"position": n, "sha256": batch_sha256(self.global_batch(n))}

    @_locked
    def next_trainer_batch_id(self) -> dict:
        """next_batch_id() of the Trainer view: {"position", "sha256"}, sha256 of the whole next global batch in the
        Trainer's format (trainer_sha256 of its tokens, mask and doc_ids), without consuming it."""
        n = self._resolve()
        tokens, mask, doc_ids, _ = to_trainer_rows(self.global_batch(n), self.stage(n).seq_len, self.mtp_depths(n))
        return {"position": n, "sha256": trainer_sha256(tokens, mask, doc_ids)}

    def next_trainer(self):
        """This rank's rows of the next global batch in the Trainer's format (KE2, #1543): T is the stage's seq_len,
        D its mtp_depths. Same ledger as next(): it consumes the batch next() would have given."""
        n = self._resolve()
        T, D = self.stage(n).seq_len, self.mtp_depths(n)       # checked before the batch is consumed
        batch = self.next()
        lay = self.layout(n)                                    # the layout of the batch just consumed (cached, or replayed)
        packs = [[] for _ in range(len(batch))]                 # per local row: the pack of each piece, in piece (doc_id) order
        at = {r: i for i, r in enumerate(range(self.dp_rank, lay.stage.rows, self.dp_world))}
        for j in range(len(lay.length)):
            i = at.get(int(lay.row[j]))
            if i is not None:
                packs[i].append(self.packs[int(lay.pack[j])])
        tb = trainer_batch(batch, T, D, packs)
        tb.stats["global"] = global_cut_counts(lay, self.packs, D)    # all rows of all ranks: the same on every rank
        return tb

    def trainer(self):
        """The Trainer's loader (B, T, extra, rank, world, next, next_batch_id, state_dict, load_state_dict,
        add_skip): a view of this loader whose next() is next_trainer()."""
        self.mtp_depths(self.position)
        return TrainerView(self)

    @_locked
    def next_batch_full(self) -> torch.Tensor:
        """All rows of the next global batch, without consuming it."""
        return self.global_batch(self._resolve())

    def next(self) -> torch.Tensor:
        """This rank's rows of the next global batch. With runtime.prefetch: 1, the batch after it is then built in a
        thread while the caller trains; the state still counts only batches next() returned."""
        n = self._resolve()
        part = self._claim(n)                         # an error here (bad shard, CapReached) leaves the state at n
        bad = self.share_check(n)                     # before the position moves: an error leaves the state at n
        if bad:
            what = "; ".join(f"{x['name']} {100 * x['share']:.2f}% (target {100 * x['target']:.2f}%, "
                             f"{x['off_pts']:.2f} points off, bound {x['bound_pts']:g})" for x in bad)
            if self.bounds["on_violation"] == "error":
                raise ShareOutOfBounds(f"batch {n}: {what}")
            if self.dp_rank == 0:                     # every rank sees the same global layout: warn once
                warnings.warn(f"batch {n} share outside bounds: {what}", stacklevel=2)
        self.position = n + 1
        self.skip = [x for x in self.skip if x > n]
        if self._logging:
            self._log_batch(n, part)
        if self._pool is not None:
            ahead = self._resolve()
            self._ahead = (ahead, self._gen, self._pool.submit(self._build, ahead))
        return part["batch"]

    def _log_batch(self, n: int, part: dict) -> None:
        """One composition-log line for batch n. One process: from its rows. Ranks with dp_group: each rank sends
        its row digests and bytes per pack, rank 0 combines them (no rank builds the whole batch; the line has
        rows_sha256 but no batch_sha256). Ranks in one process without dp_group: rank 0 builds the whole batch."""
        if self.dp_world == 1:
            self._log.write(self.composition(n, batch_sha256(part["batch"]), part["batch"],
                                             rows_sha256(part["digests"]), part["bytes"]))
            return
        if self.dp_group is None:
            if self._log is not None:
                full = self.global_batch(n)
                self._log.write(self.composition(n, batch_sha256(full), full))
            return
        import torch.distributed as dist
        got = [None] * self.dp_world if self.dp_rank == 0 else None
        dist.gather_object((self.dp_rank, part["digests"], part["bytes"]), got, dst=self._dp0_global,
                           group=self.dp_group)
        if self._log is None:
            return
        by_rank = {r: (d, b) for r, d, b in got}
        rows = self.stage(n).rows
        digests = [by_rank[r % self.dp_world][0][r // self.dp_world] for r in range(rows)]
        nbytes = {p: sum(by_rank[r][1][p] for r in by_rank) for p in self.packs}
        self._log.write(self.composition(n, rows_sha=rows_sha256(digests), by_bytes=nbytes))

    def close(self) -> None:
        """Stop the prefetch thread (a batch being built is finished first); next() still works, building inline.
        Safe to call twice. The composition log stays open (its lock is released at exit)."""
        self._drop_ahead()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def add_skip(self, k: int) -> None:
        """Skip the next k global batch numbers that are not already skipped."""
        skip, n = set(self.skip), self.position
        while k > 0:
            if n not in skip:
                skip.add(n)
                k -= 1
            n += 1
        self.skip = sorted(skip)
        self._drop_ahead()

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

    @_locked
    def state_dict(self) -> dict:
        """One global ledger, the same on every rank (no rank or world in it): position, skips, the plan there, and
        the layouts of the next batches (the resume check)."""
        plan = self._plan_at(self.position)
        return {"position": self.position, "skip": list(self.skip),
                "manifest": self.manifest, "catalog": self.catalog, "config_sha256": self.config_sha256, "config": self.config,
                "stages": [asdict(s) for s in self.stages], "plan": plan.to_json(),
                "next_layouts": self._next_layouts(plan),
                "caps": dict(self.cap_config, prior_epochs=dict(self.cap_config["prior_epochs"]))}

    @_locked
    def load_state_dict(self, d: dict) -> None:
        """Raises ValueError on another shard list, another config, stages that differ before the saved position
        (stages from the saved position on may differ: that is how a later stage is added on resume), or when this
        loader lays out the next batches differently from the saved run (changed code, library or config)."""
        check_keys(d, STATE_KEYS - {"caps", "skip"}, "state", {"caps", "skip"})          # caps: absent in states saved before them
        if d.get("manifest") != self.manifest:
            raise ValueError(f"state manifest {d.get('manifest')!r} is not this loader's shard list {self.manifest}")
        if d.get("catalog") != self.catalog:
            raise ValueError(f"state catalog {d.get('catalog')!r} is not this loader's shard catalog {self.catalog} (same payloads, but another index, count, "
                             "dictionary, encoder or label: the documents would be laid out differently)")
        if d.get("config_sha256") != self.config_sha256:
            raise ValueError("the saved run's config differs from this loader's: "
                             + ("; ".join(_diff(d.get("config") or {}, self.config)) or "config_sha256 differs"))
        saved_caps = d.get("caps")
        if saved_caps is not None and saved_caps != self.cap_config:   # caps stop the run; they never change batches
            what = "; ".join(_diff(saved_caps, self.cap_config, "caps.")) or "caps differ"
            if not self._cap_change_ok:
                raise ValueError(f"the saved run's caps differ from this loader's: {what} (set "
                                 "caps.allow_change_on_resume: true to resume with the new caps on purpose)")
            warnings.warn(f"resuming with changed caps: {what}", stacklevel=2)
        pos = d["position"]
        if type(pos) is not int or pos < 0:
            raise ValueError("state position must be a nonnegative integer")
        saved_skip = d.get("skip", [])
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
        self.position, self.skip = pos, list(saved_skip)
        self._drop_ahead()

    # ---- composition log --------------------------------------------------------------------------------------

    def header(self) -> dict:
        return {"manifest": self.manifest, "catalog": self.catalog, "config_sha256": self.config_sha256,
                "seed": self.seed,
                "packing": self.packing, "runtime": self.runtime,
                "specials": {"bos_id": self.bos, "pad_id": self.pad, "eos_id": self.eos}, "always_on": self.always_on,
                "stages": [asdict(s) for s in self.stages], "weights": self.weights,
                "supply": self.supply, "weights_file": self.weights_file, "sources_file": self.sources_file,
                "byte_table": self.byte_table,
                "pins": {"dictionary_sha256": self.dictionary_sha256, "encoder_sha256": self.encoder_sha256},
                "sources": {src: {"packs": ps, "supply": self.source_supply[src],
                                  "prior_epochs": self.prior_epochs[src]}
                            for src, ps in sorted(self.source_packs.items())},
                "caps": [{"cap": c[0], "supply": c[1], "cap_tokens": c[2]} for c in self.caps],
                "bounds": self.bounds, "lane_targets": self.lane_target,
                "notes": self.notes} | ({"drop_list": self.drop_list} if self.drop_list else {})

    @_locked
    def composition(self, n: int, sha=None, batch=None, rows_sha=None, by_bytes=None) -> dict:
        """One composition-log line for global batch n (deterministic; any rank or an offline CLI can make it).
        `batch` is the global batch if the caller has it (bytes per pack come from its byte_lengths field). With
        rows_sha and by_bytes (combined from the ranks' rows) the whole batch is not built, and the line has no
        batch_sha256."""
        batch_layout = self.layout(n)
        if batch is None and (rows_sha is None or by_bytes is None):
            batch = self.global_batch(n)
        per = np.bincount(batch_layout.pack, weights=batch_layout.length, minlength=len(self.packs)).astype(np.int64)
        by_pack = {p: int(per[i]) for i, p in enumerate(self.packs)}
        if by_bytes is None:
            by_bytes = self._bytes_by_pack(batch_layout, batch, range(batch_layout.stage.rows))
        if rows_sha is None:
            rows_sha = rows_sha256(row_digests(batch))
        if sha is None and batch is not None:
            sha = batch_sha256(batch)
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
                "rows_sha256": rows_sha, **({} if sha is None else {"batch_sha256": sha})}

    def _bytes_by_pack(self, batch_layout: Layout, rows: torch.Tensor, which) -> dict:
        """pack -> bytes of its targets in global rows `which` of a layout; `rows` holds those rows in that order."""
        at = {r: i for i, r in enumerate(which)}
        nbytes = rows[:, 2].numpy()
        out = dict.fromkeys(self.packs, 0)
        for j in range(len(batch_layout.length)):
            r = int(batch_layout.row[j])
            if r in at:
                c, m = int(batch_layout.col[j]), int(batch_layout.length[j])
                out[self.packs[int(batch_layout.pack[j])]] += int(nbytes[at[r], c:c + m].sum())
        return out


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


# ---- the Trainer's batch (KE2's format, #1543 TRAINER_BATCH_FORMAT.md) ---------------------------------------------
# Each stage gives seq_len (T) and mtp_depths (D, the model's MTP depths; on every stage or none, no default).
# loader.trainer() is the Trainer's loader; its next() is next_trainer(): tokens / mask / doc_ids [rows, T + 1 + D],
# prev_slot [rows], group, hash. next() is unchanged and both share one ledger, so state, resume and config_sha256 do
# not depend on which one is called. Each piece (a window of one document) is its first input (the start token, EOS
# in production, or the token before the window) then its targets, one doc id; pieces end to end, cut at T + 1 + D;
# the rest padding (mask False, doc id 0): KE2's reference adapter (#1543, section 2), row for row. A piece adds one
# position on top of its targets, so a full row can lose targets past the cut: `stats` counts them.
# Batch identity: trainer_sha256 = sha256 of the bytes of tokens (int64), mask (bool), doc_ids (int32), in that order;
# batch.hash for this rank's rows, the view's next_batch_id() for the whole global batch (world 1: the same).


@dataclass
class TrainerBatch:
    """The Trainer's Batch fields (#1543 section 1). bag_* (TST batches only) read as None."""
    tokens: np.ndarray            # [rows, T + 1 + D] int64
    mask: np.ndarray              # [rows, T + 1 + D] bool, True = a real token
    doc_ids: np.ndarray           # [rows, T + 1 + D] int32, 0 = padding
    prev_slot: np.ndarray         # [rows] int32, -1 = a new stream (no Memory Stream carry across batches)
    group: list                   # a label per row
    hash: str                     # trainer_sha256 of this batch
    stats: dict = field(default_factory=dict, compare=False)

    def __getattr__(self, name):
        if name.startswith("bag_"):
            return None
        raise AttributeError(name)


def _whole(value, name: str, low: int) -> int:
    if type(value) is not int or value < low:
        raise ValueError(f"{name}: {value!r}, a whole number >= {low} (no default: it comes from the stage list)")
    return value


def trainer_sha256(tokens, mask, doc_ids) -> str:
    h = hashlib.sha256()
    for a, dtype in ((tokens, np.int64), (mask, np.bool_), (doc_ids, np.int32)):
        h.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return h.hexdigest()


COUNTER_KEYS = ("targets_placed", "targets_kept", "targets_cut", "pieces", "pieces_cut", "positions", "real_positions")
PACK_KEYS = COUNTER_KEYS[:5]                  # the counters that belong to a piece, so they can be split by pack


def to_trainer_rows(batch, seq_len: int, mtp_depths: int, piece_packs=None):
    """(tokens, mask, doc_ids, stats) from a mixture batch [rows, 5, L]. Pieces in doc_id order (the row order),
    each [first input, targets...], cut at seq_len + 1 + mtp_depths. piece_packs (optional): per row, the pack name of
    each piece in doc_id order; then stats["by_pack"] is {pack: {targets_placed, targets_kept, targets_cut, pieces,
    pieces_cut}} and its sums equal the totals (padding positions belong to no pack)."""
    seq_len, mtp_depths = _whole(seq_len, "seq_len", 1), _whole(mtp_depths, "mtp_depths", 0)
    b = np.asarray(batch)
    if b.ndim != 3 or b.shape[1] != len(FIELDS):
        raise ValueError(f"batch: shape {b.shape}, expected [rows, {len(FIELDS)}, seq_len]")
    inp, tgt, did = b[:, 0], b[:, 1], b[:, 3]
    if (tgt[did > 0] == IGNORE).any():
        raise ValueError("batch: a real position (doc_id > 0) has target -100")
    R, W = b.shape[0], seq_len + 1 + mtp_depths
    tokens = np.zeros((R, W), np.int64)
    mask = np.zeros((R, W), bool)
    doc_ids = np.zeros((R, W), np.int32)
    placed = kept = pieces = cut_pieces = 0
    by_pack = {}
    for r in range(R):
        ids = did[r]
        real = np.nonzero(ids > 0)[0]
        if not len(real):
            continue
        starts = real[np.r_[True, ids[real[1:]] != ids[real[:-1]]]]   # pieces: runs of one doc id, in row order
        ends = np.r_[starts[1:], real[-1] + 1]
        pos = 0
        for s, e in zip(starts, ends):
            n_t = int(e - s)
            placed += n_t
            pieces += 1
            c = None
            if piece_packs is not None:
                c = by_pack.setdefault(piece_packs[r][int(ids[s]) - 1], dict.fromkeys(PACK_KEYS, 0))
                c["targets_placed"] += n_t
                c["pieces"] += 1
            if pos >= W:
                cut_pieces += 1
                if c is not None:
                    c["pieces_cut"] += 1
                    c["targets_cut"] += n_t
                continue
            seq = np.concatenate([inp[r, s:s + 1], tgt[r, s:e]])[:W - pos]
            tokens[r, pos:pos + len(seq)] = seq
            mask[r, pos:pos + len(seq)] = True
            doc_ids[r, pos:pos + len(seq)] = ids[s]
            kept += len(seq) - 1
            if len(seq) - 1 < n_t:
                cut_pieces += 1
            if c is not None:
                c["targets_kept"] += len(seq) - 1
                c["targets_cut"] += n_t - (len(seq) - 1)
                c["pieces_cut"] += int(len(seq) - 1 < n_t)
            pos += len(seq)
    stats = {"targets_placed": placed, "targets_kept": kept, "targets_cut": placed - kept, "pieces": pieces,
             "pieces_cut": cut_pieces, "positions": R * W, "real_positions": int(mask.sum())}
    if piece_packs is not None:
        stats["by_pack"] = by_pack
    return tokens, mask, doc_ids, stats


def global_cut_counts(lay, pack_names, mtp_depths: int) -> dict:
    """{"total": COUNTER_KEYS counts, "by_pack": {pack: PACK_KEYS counts}} of the whole global batch (every row of every
    rank), from its layout alone. It repeats the cut of to_trainer_rows piece by piece, so on one rank it equals that
    rank's stats, and on a world its ranks' stats add up to it."""
    W = lay.stage.seq_len + 1 + mtp_depths
    total = dict.fromkeys(COUNTER_KEYS, 0)
    by_pack = {}
    pos = {}                                           # row -> positions used so far
    for j in range(len(lay.length)):                   # pieces are in row order, then column order
        r, n = int(lay.row[j]), int(lay.length[j])
        at = pos.get(r, 0)
        c = by_pack.setdefault(pack_names[int(lay.pack[j])], dict.fromkeys(PACK_KEYS, 0))
        kept, cut_piece = 0, 0
        if at >= W:
            cut_piece, take = 1, 0
        else:
            take = min(n + 1, W - at)
            kept = take - 1
            cut_piece = int(kept < n)
        pos[r] = at + take
        for d in (total, c):
            d["targets_placed"] += n
            d["targets_kept"] += kept
            d["targets_cut"] += n - kept
            d["pieces"] += 1
            d["pieces_cut"] += cut_piece
        total["real_positions"] += take
    total["positions"] = lay.stage.rows * W
    return {"total": total, "by_pack": by_pack}


def trainer_batch(batch, seq_len: int, mtp_depths: int, piece_packs=None) -> TrainerBatch:
    """A TrainerBatch from a mixture batch [rows, 5, seq_len] (this rank's rows). piece_packs: see to_trainer_rows."""
    tokens, mask, doc_ids, stats = to_trainer_rows(batch, seq_len, mtp_depths, piece_packs)
    return TrainerBatch(tokens=tokens, mask=mask, doc_ids=doc_ids, prev_slot=np.full(len(tokens), -1, np.int32),
                        group=["mix"] * len(tokens), hash=trainer_sha256(tokens, mask, doc_ids), stats=stats)


class TrainerView:
    """MixtureLoader.trainer(): the names the Trainer reads (#1543 section 1). B, T and extra are those of the next
    batch's stage, so they follow a stage change. Everything else is the loader's: one ledger, one state."""

    def __init__(self, loader):
        self.loader = loader
        self.rank, self.world = loader.dp_rank, loader.dp_world
        self.stats = dict.fromkeys(COUNTER_KEYS, 0)      # running totals of the global batches (all ranks, LD-006); saved in state_dict()["trainer"]["counters"]
        self.by_pack = {}                                # pack -> its PACK_KEYS totals

    def by_language(self) -> dict:
        """language -> PACK_KEYS totals, summed from by_pack with the language of each pack."""
        out = {}
        for p, c in self.by_pack.items():
            o = out.setdefault(self.loader.tables[p].language, dict.fromkeys(PACK_KEYS, 0))
            for k in PACK_KEYS:
                o[k] += c[k]
        return out

    def _n(self) -> int:
        return self.loader._resolve()

    @property
    def B(self) -> int:
        return self.loader.stage(self._n()).rows // self.world

    @property
    def T(self) -> int:
        return self.loader.stage(self._n()).seq_len

    @property
    def extra(self) -> int:
        return self.loader.mtp_depths(self._n()) + 1

    def next(self) -> TrainerBatch:
        b = self.loader.next_trainer()
        g = b.stats["global"]                            # the whole global batch, so every rank holds the same totals (LD-006)
        for k in COUNTER_KEYS:
            self.stats[k] += g["total"][k]
        for p, c in g["by_pack"].items():
            t = self.by_pack.setdefault(p, dict.fromkeys(PACK_KEYS, 0))
            for k in PACK_KEYS:
                t[k] += c[k]
        return b

    def next_batch_id(self) -> dict:
        return self.loader.next_trainer_batch_id()

    TRAINER_REPRESENTATION = "trainer-rows-v1"   # rows of T + 1 + D positions: the first input token of each piece, then its targets, cut at the row end (to_trainer_rows)

    def state_dict(self) -> dict:
        """The loader's state plus the trainer representation (LD-007): its version and the MTP depths D of every stage. The loader's own identity does not
        hold D (the five-field batches do not depend on it), so without this a changed D would resume with another trainer width and cut."""
        d = self.loader.state_dict()
        d["trainer"] = {"representation": self.TRAINER_REPRESENTATION, "mtp_depths": list(self.loader._mtp_depths or []),
                    "counters": {"total": dict(self.stats), "by_pack": {p: dict(c) for p, c in sorted(self.by_pack.items())},
                                 "by_language": self.by_language()}}   # LD-006: cut targets are a policy, their running counts are saved
        return d

    def load_state_dict(self, state: dict) -> None:
        """Refuses a state without the trainer record, another representation, or other MTP depths on any stage already started (up to and including the
        stage of the saved position); a stage after it may carry another D: that is a declared new stage."""
        state = dict(state)
        t = state.pop("trainer", None)
        if not isinstance(t, dict) or t.get("representation") != self.TRAINER_REPRESENTATION or not isinstance(t.get("mtp_depths"), list):
            raise ValueError(f"the saved state has no trainer record of representation {self.TRAINER_REPRESENTATION!r} (saved by the loader alone, "
                             "or by another trainer view): the T + 1 + D layout cannot be shown to be the same")
        now = list(self.loader._mtp_depths or [])
        started = bisect.bisect_left(self.loader._stage_starts, int(state.get("position", 0)))   # stages with from_batch < position: a stage that starts exactly at the saved position has produced no batch yet (the loader's own rule)
        if len(t["mtp_depths"]) < started or t["mtp_depths"][:started] != now[:started]:
            raise ValueError(f"the saved run's MTP depths {t['mtp_depths'][:started]} differ from this loader's {now[:started]} on a stage already started: "
                             "the trainer batch width and cut would change")
        self.loader.load_state_dict(state)
        # A trainer record saved before LD-006 has no "counters": the totals then start from zero (the cut is not lost, only its past count).
        c = t.get("counters") or {}
        self.stats = {k: int(c.get("total", {}).get(k, 0)) for k in COUNTER_KEYS}
        self.by_pack = {p: {k: int(v.get(k, 0)) for k in PACK_KEYS} for p, v in c.get("by_pack", {}).items()}

    def add_skip(self, k: int) -> None:
        self.loader.add_skip(k)

    def close(self) -> None:
        self.loader.close()


# ---- contract factory --------------------------------------------------------------------------------------------

def contract_factory(rank: int, world: int) -> MixtureLoader:
    """factory(rank, world) for loader_contract.py (its rank and world are the data-parallel ones); the config path
    is in G6_MIXTURE_CONFIG."""
    path = os.environ.get("G6_MIXTURE_CONFIG")
    if not path:
        raise RuntimeError("set G6_MIXTURE_CONFIG to a mixture config YAML")
    return MixtureLoader(path, dp_rank=rank, dp_world=world)


make_loader = contract_factory                         # the name Team 6's acceptance tests use
