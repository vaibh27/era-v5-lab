"""Adapter so G5's week-2 trainer writes G8 metrics through MetricsWriter.

teams/05-architecture/harness/train_week2.py takes `--logger-factory module:function`. It calls
`function(out_dir)` once and then, for every row it logs, `writer.write(row)` with one dict (the step is
`row["step"]`), plus `flush()` and `close()`. MetricsWriter takes `write(step, **metrics)`, so it does not plug
in directly. `make_writer` returns an object with the trainer's interface that passes each row on:

    cd teams/05-architecture/harness
    PYTHONPATH=../../08-monitoring/metrics_logger \\
        python train_week2.py ... --out runs/r1 --logger-factory g5_adapter:make_writer

G8 rows go to `<out>/g8/metrics.jsonl`. G5's own `<out>/metrics.jsonl` is left alone (its JsonWriter opens it
with "w", so the two must not share a file). The adapter reads `run_id` from the trainer's manifest
and writes it in every G8 row, with three tags for rollbacks (#847, see `attempt_tags`): `attempt`,
`rollback_count` and `rollback_step`. When the manifest has Team 5's `attempt` block (#1479), every row also gets
`written_by` (the block's `id`), `parent_id` (left out when null: parent unknown), `reason` (left out when the
trainer gives none, as for a growth or puzzle initializer) and `start_step`, and
each row keeps the trainer's own `attempt_id`: the attempt that trained the step. A replayed row keeps its
producer's ID, so a line whose `attempt_id` differs from `written_by` is a replay. ClickHouse can use the embedded
ID directly:

    python teams/08-monitoring/clickhouse/load_jsonl.py runs/r1/g8/metrics.jsonl

What happens to G5's row:
- `loss_ntp`, `loss_mtp`, `tokens_per_second` are written as they are; `gpu_alloc_gb` becomes `gpu_alloc_gib`.
- `gradient_clipping_applied` (a bool in G5's row) is stored as 0 / 1.
- On validation steps, `val/nll_nats` / `val/scored_tokens` give `validation_loss`, and `val/nll_nats` /
  (ln(2) x `val/utf8_bytes`) gives `validation_bpb` (G5's `val/bpb`). MetricsWriter does both.
- `tokens_per_byte` is worked out as `train/scored_tokens / train/utf8_bytes` (the whole batch), unless the
  row already has it.
- G5-only names that have no G8 metric (`train/ce_loss`, `loss_total`, `train/utf8_bytes`, `val/perplexity`) are
  dropped without a warning. `perf/step_ms`, `train/input_positions` and `train/scored_tokens` are kept for the step-time
  and cost panels. Any other unknown name still gets MetricsWriter's one-time warning, so a new G5 field is noticed.
"""

import json
from pathlib import Path

from metrics_writer import FLUSH_EVERY, MetricsWriter

# Fields in G5's row that have no G8 metric. Dropped quietly (MetricsWriter would warn once for each).
G5_ONLY = frozenset({
    "train/ce_loss", "loss_total", "train/utf8_bytes", "val/perplexity",
})


def _tokens_per_byte(row):
    tokens, nbytes = row.get("train/scored_tokens"), row.get("train/utf8_bytes")
    if isinstance(tokens, bool) or isinstance(nbytes, bool):
        return None
    try:
        tokens, nbytes = float(tokens), float(nbytes)
    except (TypeError, ValueError):
        return None
    if nbytes <= 0 or tokens < 0:
        return None
    return tokens / nbytes


def attempt_tags(out_dir, manifest):
    """The tags that say which attempt wrote the file and where the run was last rolled back to (#847).

    attempt: the folder above `train` in Team 7's `<run>/<job>.<restart>/train` --out (checklist row C6), else the
    whole --out path, so two attempts never share a name. rollback_count: the entries in the manifest's
    `rollback_events`; the trainer copies them to every later attempt of the run, so a count that went up since
    the previous attempt means this attempt is the rollback. rollback_step: the newest event's step, or None.
    """
    out = Path(out_dir).resolve()
    attempt = out.parent.name if out.name == "train" and out.parent.name else str(out)
    events = manifest.get("rollback_events") or []
    step = None
    if events:
        step = events[-1].get("step") if isinstance(events[-1], dict) else None
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"manifest rollback_events: the newest event's step is {step!r}, not a step number")
    tags = {"attempt": attempt, "rollback_count": len(events), "rollback_step": step}
    if "attempt" in manifest:
        tags.update(lineage_tags(manifest["attempt"]))
    return tags


REASONS = ("fresh", "resume", "rollback")


def lineage_tags(block):
    """Tags from the `attempt` block Team 5's trainer writes in manifest.json (#1479): `id` (this attempt),
    `parent_id` (the attempt that trained the last restored row, None if unknown), `reason` and `start_step`.
    A growth or puzzle initializer has no `reason` key (#1479): the tag is left out, not guessed."""
    if not isinstance(block, dict):
        raise ValueError(f"manifest attempt: {block!r} is not a block")
    aid, parent, reason, step = (block.get(k) for k in ("id", "parent_id", "reason", "start_step"))
    if not isinstance(aid, str) or not aid.strip():
        raise ValueError(f"manifest attempt: id {aid!r} is not an ID")
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError(f"manifest attempt: parent_id {parent!r} is not an ID")
    if reason is not None and reason not in REASONS:
        raise ValueError(f"manifest attempt: reason {reason!r} is not one of {', '.join(REASONS)}")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"manifest attempt: start_step {step!r} is not a step number")
    return {"written_by": aid, "parent_id": parent, "reason": reason, "start_step": step}


class G5Writer:
    """The trainer's writer interface (write(row) / flush() / close()) over a MetricsWriter."""

    def __init__(self, path, flush_every=FLUSH_EVERY, *, run_id=None, tags=None):
        self.writer = MetricsWriter(path, flush_every=flush_every, run_id=run_id, tags=tags)
        self.path = path

    def write(self, row):
        if "step" not in row:
            raise ValueError("G5 row has no 'step'")
        producer = row.get("attempt_id")  # the attempt that trained this step (#1479); a replay keeps the old one
        if producer is not None and (not isinstance(producer, str) or not producer.strip()):
            raise ValueError(f"G5 row attempt_id {producer!r} is not an ID")
        metrics = {name: value for name, value in row.items()
                   if name not in ("step", "attempt_id") and name not in G5_ONLY}
        if "tokens_per_byte" not in metrics:
            tpb = _tokens_per_byte(row)
            if tpb is not None:
                metrics["tokens_per_byte"] = tpb
        self.writer.write(int(row["step"]), line_tags={"attempt_id": producer}, **metrics)

    def flush(self):
        self.writer.flush()

    def close(self):
        self.writer.close()


def make_writer(out_dir):
    """Factory for train_week2.py's --logger-factory: rows go to <out_dir>/g8/metrics.jsonl."""
    out = Path(out_dir)
    path = out / "manifest.json"
    if not path.is_file():
        return G5Writer(out / "g8" / "metrics.jsonl")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return G5Writer(out / "g8" / "metrics.jsonl", run_id=manifest.get("run_id"), tags=attempt_tags(out, manifest))
