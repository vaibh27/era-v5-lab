"""Team 6's mixture loader (#991, `dataio.mixture`) as the G5 trainer's batch source.

The loader gives each step a batch of packed rows in #890's format; this adapter hands them to the trainer in the
same tuple `BatchStream.next()` gives for packed rows, so the training step is unchanged:
(input_ids, targets, byte_lengths, doc_ids, pos_ids), the first three int64 and the last two int32, all [rows, L].

Its state is the loader's own `state_dict()` (about 1 KB of JSON, the same on every data-parallel rank), saved in the
G5 checkpoint through `CheckpointProgress`, so a resume continues the same data stream. `next_batch_id()` is the
loader's, as Team 7's loader contract asks (#1002: the same id on every rank).

Held-out guard (TSAI's review of #1006, 30 Nov): the trainer's exact-document overlap check reads a JSONL training
file, so it cannot see the loader's shards. With the loader, the trainer instead needs Data A's leak check
(`teams/01-data-a/shards/leak_check.py`, its `leak_summary.json`) for the shards it reads: passed, zero leaks, and
every shard the loader reads in its train set. `check_leak_summary` decides that; the trainer refuses to start
otherwise and records the result in the manifest next to `batch_source`.
"""

from pathlib import Path
import sys

TEAM6 = Path(__file__).resolve().parents[3] / "06-performance"


def load_loader(config_path, dp_rank=0, dp_world=1):
    """Build Team 6's MixtureLoader from its config YAML (teams/06-performance/dataio/mixture)."""
    if str(TEAM6) not in sys.path:
        sys.path.insert(0, str(TEAM6))
    try:
        from dataio.mixture import MixtureLoader
    except ImportError as error:
        raise RuntimeError(
            "--mixture-config needs Team 6's loader (teams/06-performance/dataio/mixture, #991)"
        ) from error
    return MixtureLoader(str(config_path), dp_rank=dp_rank, dp_world=dp_world)


def data_parallel(environ=None):
    """(rank, world) from torchrun's RANK and WORLD_SIZE (1 process when unset). Pure data parallelism: the
    data-parallel rank is the global rank (Team 6's loader wants the DP rank, loader.py note 6)."""
    import os

    env = os.environ if environ is None else environ
    try:
        rank, world = int(env.get("RANK", "0")), int(env.get("WORLD_SIZE", "1"))
    except ValueError as error:
        raise ValueError(f"RANK and WORLD_SIZE must be whole numbers: {error}") from None
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"RANK {rank} is outside WORLD_SIZE {world}")
    return rank, world


def rank_stream(config_path, batch_size, seq_len, rank=0, world=1):
    """The MixtureStream of one data-parallel rank (TSAI's review of #1006: multi-process support).

    `batch_size` is the GLOBAL row count (run.batch_size, the same on any number of processes) and must divide by
    `world`; the rank's loader gives rows [rank::world] of each global batch, batch_size / world rows. The loader's
    state is the same on every rank (#1002), so a checkpoint saved by any rank resumes on any world size: each rank
    rebuilds its loader for its own rank and world and loads that one state."""
    if batch_size % world:
        raise ValueError(f"run.batch_size {batch_size} does not divide by WORLD_SIZE {world}: each rank needs the "
                         "same number of rows")
    return MixtureStream(load_loader(config_path, dp_rank=rank, dp_world=world), batch_size // world, seq_len)


def split_fields(batch):
    """The five fields of a [rows, 5, L] batch, as Team 6's `fields()` names them (doc_ids, pos_ids as int32)."""
    import torch

    if batch.dim() != 3 or batch.shape[1] != 5:
        raise ValueError(f"mixture batch must be [rows, 5, L], got {list(batch.shape)}")
    x, y, lengths, doc_ids, pos_ids = (batch[:, i] for i in range(5))
    return x.long(), y.long(), lengths.long(), doc_ids.to(torch.int32), pos_ids.to(torch.int32)


class MixtureStream:
    """BatchStream's interface (next, state_dict, load_state_dict) over Team 6's loader."""

    def __init__(self, loader, rows, seq_len):
        self.loader = loader
        self.rows = rows
        self.seq_len = seq_len

    def next(self, device):
        batch = split_fields(self.loader.next())
        shape = tuple(batch[0].shape)
        if shape != (self.rows, self.seq_len):
            raise ValueError(
                f"mixture batch is {shape[0]} rows x {shape[1]} positions; the trainer expects "
                f"run.batch_size={self.rows} rows x model.block_size={self.seq_len} (set the loader's stage)"
            )
        return tuple(t.to(device) for t in batch)

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state):
        self.loader.load_state_dict(state)

    def next_batch_id(self):
        return self.loader.next_batch_id()

    def add_skip(self, k):
        """Skip the next k batches (Team 7's Checkpointer calls this on restore after a loss-spike rollback)."""
        self.loader.add_skip(k)

    def shard_manifest(self):
        """The loader's shard list hash (its `manifest`: sha256 of `<payload_sha256>  <shard_id>` lines, sorted)."""
        return getattr(self.loader, "manifest", None)

    def shards(self):
        """{shard_id: payload_sha256} of every shard the loader reads (from its per-pack tables)."""
        out = {}
        for table in (getattr(self.loader, "tables", None) or {}).values():
            for s in table.shards:
                out[s.shard_id] = s.payload_sha256
        return out

    def pad_id(self):
        """The id the loader pads its rows with (its shard config's pad_id), or None when the loader does not say."""
        v = getattr(self.loader, "pad", None)
        return None if v is None else int(v)

    def identity(self):
        """What fixes the batches: the loader's config hash (seed, stages, weights, packing, ids)."""
        return getattr(self.loader, "config_sha256", None)


def check_leak_summary(summary, shards, manifest, heldout_sha256=None):
    """Problems that stop a run on these shards, from a leak_summary.json; [] when it covers them.

    Covered means: the check passed with zero leaking pairs; and every shard the loader reads is in its train set with
    the same payload sha256 (the whole list at once when the train set's shard_list_sha256 equals the loader's
    manifest, else shard by shard, for a loader reading a subset).

    With `heldout_sha256` (the file the run scores; TSAI's review of #1006, 30 Nov) the check must also list that file
    among its `heldout_sets` (lab5/heldout_guard/heldout_leak_check.py writes them): Data A's validation shards are a
    different set from the one a run is scored on. Without it, the summary must have compared against at least one
    validation shard, as before.
    """
    problems = []
    if not isinstance(summary, dict):
        return ["the leak check is not a JSON object (expected Data A's leak_summary.json)"]
    leaks = summary.get("leaks") or {}
    if summary.get("passed") is not True or leaks.get("pairs") != 0:
        problems.append(f"the leak check did not pass (passed={summary.get('passed')!r}, pairs={leaks.get('pairs')!r})")
    sets = summary.get("sets") or {}
    train, validation = sets.get("train") or {}, sets.get("validation") or {}
    if heldout_sha256 is not None:
        listed_files = [h.get("sha256") for h in summary.get("heldout_sets") or [] if isinstance(h, dict)]
        if heldout_sha256 not in listed_files:
            problems.append(f"the leak check does not cover the held-out file this run scores (sha256 {heldout_sha256}; "
                            f"its heldout_sets list {listed_files or 'none'}): run "
                            "lab5/heldout_guard/heldout_leak_check.py with --heldout set to that file")
    elif not validation.get("shards"):
        problems.append("the leak check compared against no validation shards")
    if not shards and not manifest:
        problems.append("the loader reports no shards to check")
        return problems
    if manifest and train.get("shard_list_sha256") == manifest:
        return problems
    listed = summary.get("shards") or {}
    missing = sorted(sid for sid, sha in shards.items()
                     if (listed.get(sid) or {}).get("set") != "train" or (listed.get(sid) or {}).get("payload_sha256") != sha)
    if not shards:
        problems.append(f"the leak check's train set ({train.get('shard_list_sha256')}) is not the loader's shard list ({manifest})")
    elif missing:
        problems.append(f"{len(missing)} of the loader's {len(shards)} shards are not in the leak check's train set "
                        f"(first: {missing[0]})")
    return problems

