"""data.source=mixture: the production MixtureLoader (dataio.mixture) as bench's batch source.

bench times `train_step`, which reads `loader.next_batch()` inside the timed step. With this source the step reads
the real loader: its plan, committed store, FIM, drop list and its own prefetch thread (the mixture config's
runtime.prefetch), so loader wait is part of the measured step (matched benchmark, TSAI's rule of 9 Dec).

Batches are the loader's five-field rows (#890): inputs are field 0, targets field 1, and padding targets are -100,
which models.gpt leaves out of the loss (IGNORE_INDEX). The source counts the scored targets (target != -100) and
their bytes (field 2) of every batch it hands out, so a run can report work on scored tokens next to positions.

Limits, stated rather than hidden:
- One process, dp_world 1 (bench's step is one process). Every batch must have the shape bench was built with:
  the stage's rows == run.batch_size and its seq_len == model.block_size; a stage change inside the run stops it.
- models.gpt takes no doc_ids, so attention is not split per document as in Team 5's trainer.
- model.embedding=ke1 needs the tokenizer's byte strings, which the mixture byte table does not carry: refused.
"""
from __future__ import annotations

import torch

IGNORE_INDEX = -100          # models.gpt.IGNORE_INDEX; the loader's padding target (dataio.mixture.loader, FIELDS)


class MixtureSource:
    """bench's loader interface (B, T, vocab_size, next_batch, prefetch_enabled, prefetch, token_bytes) over
    MixtureLoader. `scored_tokens_per_step()` and `scored_bytes_per_step()` are the means over the batches handed
    out so far (None before the first)."""

    def __init__(self, config, batch_size: int, block_size: int, device, vocab_size: int, loader=None):
        if not config and loader is None:
            raise ValueError("data.source=mixture needs data.mixture_config: the mixture loader's config YAML")
        if loader is None:
            from dataio.mixture import MixtureLoader
            loader = MixtureLoader(str(config))
        self.loader = loader
        self.B, self.T = int(batch_size), int(block_size)
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda"
        self.vocab_size = int(vocab_size)
        rows_of_table = len(loader.byte_len)
        if rows_of_table > self.vocab_size:
            raise ValueError(f"model.vocab_size={self.vocab_size} is smaller than the mixture dictionary's "
                             f"{rows_of_table} ids: set model.vocab_size to the dictionary's size (or its padded size)")
        self._check_shape(loader.stage(loader._resolve()))   # next batch number; next_batch_id() would build and hash it
        # The loader builds the next batch in its own thread (runtime.prefetch: 1); bench's own prefetch hook stays off.
        self.prefetch_enabled = False
        self.batches = self.scored = self.scored_bytes = 0
        self._window = None        # (batches, scored, scored_bytes) when the clean window opened
        self.clean_window = None   # the totals of the clean window: exactly the batches the timed steps consumed

    def _check_shape(self, stage) -> None:
        if (stage.rows, stage.seq_len) != (self.B, self.T):
            raise ValueError(f"mixture stage from batch {stage.from_batch} is {stage.rows} rows x {stage.seq_len} positions; "
                             f"bench was built for run.batch_size={self.B} x model.block_size={self.T}. Bench one stage "
                             "at a time: set both to the stage's rows and seq_len")

    def prefetch(self):
        """No-op: the mixture loader prefetches in its own thread (runtime.prefetch)."""

    def next_batch(self):
        """(x, y) [B, T] int64 on the device; y holds -100 at padding."""
        self._check_shape(self.loader.stage(self.loader._resolve()))
        b = self.loader.next()                               # int64 [rows, 5, seq_len] on the host
        y = b[:, 1]
        scored = y != IGNORE_INDEX
        self.batches += 1
        self.scored += int(scored.sum())
        self.scored_bytes += int(b[:, 2][scored].sum())
        xy = b[:, :2].contiguous()
        if self.pin:
            xy = xy.pin_memory()
        xy = xy.to(self.device, non_blocking=True)
        return xy[:, 0], xy[:, 1]

    def begin_window(self):
        """V6-PF-002: the clean window opens now. Warmup, the first step, reconstruction checks and profile steps drew batches before this point; they stay in
        the lifetime totals (the complete-run account) and never enter the clean numerator."""
        self._window = (self.batches, self.scored, self.scored_bytes)

    def end_window(self):
        """The clean window closes: {batches, scored_tokens, scored_bytes} drawn inside it (the same batches the timed steps used)."""
        if self._window is None:
            return None
        b0, s0, y0 = self._window
        self.clean_window = {"batches": self.batches - b0, "scored_tokens": self.scored - s0, "scored_bytes": self.scored_bytes - y0}
        self._window = None
        return self.clean_window

    def scored_tokens_per_step(self):
        """Per step of the clean window when one was measured, else the lifetime mean (a loader that never opened a window)."""
        w = self.clean_window
        if w is not None:
            return w["scored_tokens"] / w["batches"] if w["batches"] else None
        return self.scored / self.batches if self.batches else None

    def scored_bytes_per_step(self):
        w = self.clean_window
        if w is not None:
            return w["scored_bytes"] / w["batches"] if w["batches"] else None
        return self.scored_bytes / self.batches if self.batches else None

    def token_bytes(self, max_pos: int):
        raise ValueError("data.source=mixture: model.embedding=ke1 needs the tokenizer's byte strings, which the mixture "
                         "byte table does not hold; use model.embedding=ke2 or table")

    def identity(self) -> dict:
        """What the batches came from, for the run metadata."""
        lo = self.loader
        return {"config_sha256": lo.config_sha256, "manifest_sha256": lo.manifest,
                "dictionary_sha256": getattr(lo, "dictionary_sha256", None),
                "byte_table_sha256": lo.byte_table["sha256"]}

    def close(self):
        self.loader.close()
