"""In-harness training alarms for ERA V5 (Team 8 Monitoring).

Runs inside the training loop on each step's metrics dict (or on a metrics.jsonl file)
using the rules from Session 15:
  1. non_finite (stop):  any metric is NaN, Inf, or "-inf"/"nan"/"inf" string -> stop at once.
  2. spike_score (page): OLMo 2 rule — loss_ntp, loss_mtp, or gradient_norm exceeds the
                         trailing 1,000-step mean by >= 7 standard deviations.
  3. ema_z (warn):       ZClip EMA z-score (alpha=0.97) on gradient_norm exceeds 2.5.
  4. throughput_drop (warn): tokens_per_second drops > 10% below the trailing 100-step
                         mean for 100 consecutive steps (step 0 setup is skipped).
  5. moe_routing (warn): expert_load MaxVio > 1.0 or dead_experts > 0 for moe_patience steps. expert_load may be one
                         layer (a list), {layer: list}, or a list of per-layer lists / 2-D array (the trainer's
                         format). Snapshots count as consecutive when their steps are at most moe_gap_steps apart
                         (default 1: every step); a run that logs expert_load every N steps needs --moe-gap N.
  6. static_bound (warn): optional (lo, hi) bounds per metric, edge-triggered (off unless `bounds` is passed).
  7. val_regression (warn): optional; validation_bpb or validation_loss more than val_regression_frac above its
                         best value so far for val_patience validation runs in a row (off unless the fraction is set).
  8. indic_share (page): the mean native Indic share (`indic_share`, metrics_logger/composition.py) of the last
                         indic_window logged batches (default 50) leaves indic_target +/- indic_tolerance (default
                         8% +/- 1 point; Team 02's fixed 8% of every batch). Fires once per excursion and re-arms when
                         the mean is back in the band. Only rows that carry indic_share count; none -> never fires.
                         Defaults for Team 06's MixtureLoader, which holds the share within 0.16 points in every batch:
                         0 false pages in 200,000 clean batches (alarms/indic_share_false_alarm.py). A loader that does
                         not hold it per batch needs 100 batches, +/- 3 points (docs/composition_w5.md section 3).

Coverage (three states): besides the alarms it fires, the monitor records for each rule whether it could evaluate
the data it was given: `coverage()` reports each rule as `evaluated` (it reached the point where it could fire),
`not_evaluated` (its input was missing or never in a form it reads, or never enough consecutive steps for its patience;
with the reason) or `off` (disabled by default). A rule that did not fire is "ok" only when it was evaluated.
`--coverage FILE` writes one JSON line per rule.

Usage:
  python -I alarms.py --synthetic 3000
  python -I alarms.py --jsonl path/to/metrics.jsonl
  python -I alarms.py --jsonl path/to/metrics.jsonl --moe-patience 10 --bound gpu_alloc_gib::40
  python -I alarms.py --jsonl path/to/metrics.jsonl --coverage coverage.jsonl
  python -I alarms.py --jsonl path/to/metrics.jsonl --indic-target 0.08 --indic-tolerance 0.01 --indic-window 50

--moe-patience, --moe-gap and --bound apply only with --jsonl. Omitting them leaves
moe_patience at 1,000, moe_gap_steps at 1 and static_bound off. --bound is name:lo:hi; an empty
side is open, and the flag may be repeated once per metric.
"""
from collections import deque
import argparse, json, math, random, sys

SPIKE_METRICS = ("loss_ntp", "loss_mtp", "gradient_norm", "loss")
RULES = ("non_finite", "spike_score", "ema_z", "throughput_drop", "moe_routing", "static_bound", "val_regression",
         "indic_share")
VAL_METRICS = ("validation_bpb", "validation_loss")   # lower is better; only validation rows carry them
SCALAR_METRICS = (
    "loss_ntp", "loss_mtp", "loss", "gradient_norm", "lr",
    "tokens_per_second", "gpu_alloc_gib", "gpu_alloc_gb",
    "update_weight_ratio", "validation_loss", "model_flops_utilization", "loader_wait_time",
)


def _to_float(v):
    """Convert Python/NumPy/torch scalars or metric_writer strings to float (or None if non-numeric)."""
    if v is None or isinstance(v, bool):
        return None
    if hasattr(v, "item") and callable(v.item):
        try:
            v = v.item()
        except Exception:
            return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("nan", "+nan", "-nan"):
            return float("nan")
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if s in ("-inf", "-infinity"):
            return float("-inf")
    return None


# Row fields that are not metric values: the step, the time, and the run and attempt tags `g5_adapter.py` writes
# (#847, #1479). An attempt folder or ID named "nan" must not read as a non-finite metric.
NOT_METRICS = frozenset({"step", "time", "run_id", "attempt", "rollback_count", "rollback_step",
                         "attempt_id", "written_by", "parent_id", "reason", "start_step"})


def _iter_floats(v):
    """Yield every numeric scalar inside a scalar, list, or dict (for NaN/Inf inspection)."""
    f = _to_float(v)
    if f is not None:
        yield f
        return
    if hasattr(v, "tolist") and callable(v.tolist):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _iter_floats(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _iter_floats(x)


def max_vio_and_dead(loads):
    """Return (max_vio, dead_experts) for a list of expert load fractions."""
    if hasattr(loads, "tolist") and callable(loads.tolist):
        loads = loads.tolist()
    vals = [_to_float(x) for x in loads]
    if not vals or any(x is None or not math.isfinite(x) for x in vals):
        return 0.0, 0
    mean = sum(vals) / len(vals)
    if mean <= 0:
        return 0.0, sum(1 for x in vals if x <= 0)
    return (max(vals) - mean) / mean, sum(1 for x in vals if x == 0.0)


class _TrailingStats:
    """Trailing window mean and standard deviation over up to `maxlen` clean values."""

    def __init__(self, maxlen=1000):
        self.buf = deque(maxlen=maxlen)

    def __len__(self):
        return len(self.buf)

    def mean_std(self):
        n = len(self.buf)
        if n == 0:
            return 0.0, 0.0
        m = sum(self.buf) / n
        var = sum((x - m) * (x - m) for x in self.buf) / n
        return m, math.sqrt(max(var, 1e-12))

    def push(self, x):
        self.buf.append(x)


class AlarmMonitor:
    """Stateful per-step alarm detector for the training harness."""

    def __init__(
        self,
        window=1000,
        min_window=100,
        sigma_threshold=7.0,
        ema_alpha=0.97,
        ema_z_threshold=None,
        ema_warmup=100,
        tps_window=100,
        tps_drop_fraction=0.10,
        tps_patience=100,
        moe_max_vio_limit=1.0,
        moe_patience=1000,
        moe_gap_steps=1,
        bounds=None,
        val_regression_frac=None,
        val_patience=1,
        indic_target=0.08,
        indic_tolerance=0.01,
        indic_window=50,
    ):
        self.window = window
        self.min_window = min(min_window, window)
        self.sigma_threshold = sigma_threshold
        self.ema_alpha = ema_alpha
        self.ema_z_threshold = ema_z_threshold
        self.ema_warmup = ema_warmup
        self.tps_drop_fraction = tps_drop_fraction
        self.tps_patience = tps_patience
        self.moe_max_vio_limit = moe_max_vio_limit
        self.moe_patience = moe_patience
        if int(moe_gap_steps) < 1:
            raise ValueError("moe_gap_steps must be >= 1")
        self.moe_gap_steps = int(moe_gap_steps)
        self.bounds = dict(bounds) if bounds else {}
        self.val_regression_frac = val_regression_frac
        self.val_patience = val_patience
        if not (0 <= indic_target <= 1 and 0 < indic_tolerance and int(indic_window) >= 1):
            raise ValueError("indic_target must be in [0, 1], indic_tolerance > 0 and indic_window >= 1")
        self.indic_target = float(indic_target)
        self.indic_tolerance = float(indic_tolerance)
        self.indic_window = int(indic_window)

        self._trailing = {m: _TrailingStats(window) for m in SPIKE_METRICS}
        self._ema_mu = None
        self._ema_var = 0.0
        self._ema_seen = 0
        self._tps_stats = _TrailingStats(tps_window)
        self._tps_slow_streak = 0
        self._tps_last_step = None
        self._moe_bad_streak = {}
        self._moe_last_step = {}
        self._bound_latched = set()
        self._val_best = {}
        self._val_streak = {}
        self._indic_buf = deque(maxlen=self.indic_window)
        self._indic_latched = False
        self._cov = {rule: self._new_cov() for rule in RULES}

    @staticmethod
    def _new_cov():
        return {"seen": 0, "evaluated": 0, "best_run": 0, "runs": {}, "last_seen_step": None}

    def _saw(self, rule, step):
        """The rule's input is on this row (counted once per row)."""
        c = self._cov[rule]
        if c["last_seen_step"] != step:
            c["seen"] += 1
            c["last_seen_step"] = step

    def _evaluated(self, rule, step, key="all"):
        """The rule reached the point where it could fire on this row. Runs of consecutive steps are kept per key
        (per MoE layer for moe_routing), because a rule with a patience needs that many in a row."""
        c = self._cov[rule]
        last, run = c["runs"].get(str(key), (None, 0))
        if last == step:
            return
        gap = self.moe_gap_steps if rule == "moe_routing" else 1
        run = run + 1 if last is not None and 0 < step - last <= gap else 1
        c["runs"][str(key)] = (step, run)
        c["best_run"] = max(c["best_run"], run)
        if c.get("last_eval_step") != step:
            c["evaluated"] += 1
            c["last_eval_step"] = step

    def _rule_off(self, rule):
        return ((rule == "ema_z" and self.ema_z_threshold is None) or (rule == "static_bound" and not self.bounds)
                or (rule == "val_regression" and self.val_regression_frac is None))

    def coverage(self):
        """Per rule: status `evaluated` / `not_evaluated` / `off`, the counts behind it, and the reason if not."""
        needed = {"throughput_drop": self.tps_patience, "moe_routing": self.moe_patience}
        inputs = {"non_finite": "any metric", "spike_score": "loss_ntp / loss_mtp / gradient_norm",
                  "ema_z": "gradient_norm", "throughput_drop": "tokens_per_second", "moe_routing": "expert_load",
                  "static_bound": "the bounded metrics", "val_regression": "validation_bpb / validation_loss",
                  "indic_share": "indic_share"}
        out = {}
        for rule in RULES:
            c = self._cov[rule]
            need = int(needed.get(rule, 1))
            info = {"rows_with_input": c["seen"], "rows_evaluated": c["evaluated"],
                    "longest_consecutive": c["best_run"], "needed_consecutive": need}
            if self._rule_off(rule):
                status, reason = "off", "off by default (needs a setting this run did not pass)"
            elif c["seen"] == 0:
                status, reason = "not_evaluated", f"no row has {inputs[rule]}"
            elif c["evaluated"] == 0:
                status = "not_evaluated"
                reason = {
                    "moe_routing": "expert_load is present but never readable per layer (expected {layer: [loads]})",
                    "spike_score": f"fewer than {self.min_window} clean values, so the trailing window never filled",
                    "ema_z": f"fewer than {self.ema_warmup} warm-up values",
                    "throughput_drop": "fewer than 20 clean values for the baseline",
                    "indic_share": f"fewer than {self.indic_window} valid shares, so the window never filled",
                }.get(rule, f"{inputs[rule]} present but never a valid number")
            elif c["best_run"] < need:
                status = "not_evaluated"
                gap = f" at most {self.moe_gap_steps} steps apart" if rule == "moe_routing" and self.moe_gap_steps > 1 else ""
                reason = (f"evaluated on {c['evaluated']} rows but at most {c['best_run']} consecutive{gap}; "
                          f"it needs {need} in a row (sparse logging resets its streak"
                          + ("; set --moe-gap to the logging interval)" if rule == "moe_routing" else ")"))
            else:
                status, reason = "evaluated", ""
            out[rule] = {"status": status, **info, "reason": reason}
        return out

    def check(self, step, metric, value):
        """Check a single metric at `step` and return a list of alarm dicts."""
        return self.step(step, **{metric: value})

    def state_dict(self):
        """Return a JSON-serializable snapshot of trailing windows, EMA stats, and streak counters for checkpointing."""
        return {
            "schema": "v5-alarms/1",
            "trailing": {k: list(v.buf) for k, v in self._trailing.items()},
            "ema": {"mu": self._ema_mu, "var": self._ema_var, "seen": self._ema_seen},
            "tps": {
                "buf": list(self._tps_stats.buf),
                "slow_streak": self._tps_slow_streak,
                "last_step": self._tps_last_step,
            },
            "moe": {
                "bad_streak": dict(self._moe_bad_streak),
                "last_step": dict(self._moe_last_step),
            },
            "bound_latched": [list(x) for x in sorted(self._bound_latched)],
            "val": {"best": dict(self._val_best), "streak": dict(self._val_streak)},
            "indic": {"buf": list(self._indic_buf), "latched": self._indic_latched},
            "coverage": {r: {"seen": c["seen"], "evaluated": c["evaluated"], "best_run": c["best_run"],
                             "runs": {k: list(v) for k, v in c["runs"].items()}} for r, c in self._cov.items()},
        }

    def load_state_dict(self, state):
        """Restore alarm state from a checkpoint dictionary produced by `state_dict()`."""
        if not isinstance(state, dict):
            raise ValueError("AlarmMonitor state_dict must be a dict")
        if state.get("schema") != "v5-alarms/1":
            raise ValueError("Unsupported AlarmMonitor checkpoint schema")
        trailing = state.get("trailing") or {}
        for k, stats in self._trailing.items():
            stats.buf.clear()
            for x in trailing.get(k, ()):
                f = _to_float(x)
                if f is not None and math.isfinite(f):
                    stats.push(f)
        ema = state.get("ema") or {}
        mu = ema.get("mu")
        self._ema_mu = _to_float(mu) if mu is not None else None
        self._ema_var = float(_to_float(ema.get("var", 0.0)) or 0.0)
        self._ema_seen = int(ema.get("seen", 0) or 0)
        tps = state.get("tps") or {}
        self._tps_stats.buf.clear()
        for x in tps.get("buf", ()):
            f = _to_float(x)
            if f is not None and math.isfinite(f) and f > 0:
                self._tps_stats.push(f)
        self._tps_slow_streak = int(tps.get("slow_streak", 0) or 0)
        last_tps = tps.get("last_step")
        self._tps_last_step = int(last_tps) if last_tps is not None else None
        moe = state.get("moe") or {}
        self._moe_bad_streak = {str(k): int(v) for k, v in (moe.get("bad_streak") or {}).items()}
        self._moe_last_step = {
            str(k): int(v) for k, v in (moe.get("last_step") or {}).items() if v is not None
        }
        self._bound_latched = {
            (str(item[0]), str(item[1]))
            for item in (state.get("bound_latched") or ())
            if isinstance(item, (list, tuple)) and len(item) == 2
        }
        val = state.get("val") or {}  # absent in checkpoints written before val_regression
        self._val_best = {
            str(k): f for k, f in ((k, _to_float(v)) for k, v in (val.get("best") or {}).items())
            if f is not None and math.isfinite(f)
        }
        self._val_streak = {str(k): int(v) for k, v in (val.get("streak") or {}).items()}
        indic = state.get("indic") or {}  # absent in checkpoints written before indic_share
        self._indic_buf.clear()
        for x in indic.get("buf", ()):
            f = _to_float(x)
            if f is not None and math.isfinite(f):
                self._indic_buf.append(f)
        self._indic_latched = bool(indic.get("latched", False))
        cov = state.get("coverage") or {}  # absent in checkpoints written before coverage
        for rule in RULES:
            c, saved = self._new_cov(), cov.get(rule) or {}
            c["seen"], c["evaluated"] = int(saved.get("seen", 0)), int(saved.get("evaluated", 0))
            c["best_run"] = int(saved.get("best_run", 0))
            c["runs"] = {str(k): (int(v[0]), int(v[1])) for k, v in (saved.get("runs") or {}).items()
                         if isinstance(v, (list, tuple)) and len(v) == 2}
            self._cov[rule] = c

    def step(self, step, **metrics):
        """Inspect one step's metrics and return a list of fired alarm dicts."""
        alarms = []
        # 1. Non-finite check (NaN / Inf) on any metric -> stop at once.
        nonfinite_names = set()
        for name, raw in metrics.items():
            if name in NOT_METRICS:
                continue
            for val in _iter_floats(raw):
                self._saw("non_finite", step)
                self._evaluated("non_finite", step)
                if not math.isfinite(val):
                    nonfinite_names.add(name)
                    alarms.append({
                        "step": step,
                        "metric": name,
                        "rule": "non_finite",
                        "severity": "stop",
                        "value": str(val),
                        "detail": f"{name} is {val} at step {step}; stop at once",
                    })
                    break

        # Check loss aliases for non-finite values before deduplicating.
        if "loss_ntp" in metrics and "loss" in metrics:
            metrics = {k: v for k, v in metrics.items() if k != "loss"}

        # 2. OLMo 2 trailing-window spike score (7 sigma over last 1,000 clean steps).
        paged_grad = False
        for name in SPIKE_METRICS:
            if name not in metrics or name in nonfinite_names:
                continue
            self._saw("spike_score", step)
            x = _to_float(metrics[name])
            if x is None:
                continue
            stats = self._trailing[name]
            spiked = False
            if len(stats) >= self.min_window:
                self._evaluated("spike_score", step)
                mean, std = stats.mean_std()
                z = (x - mean) / std
                if z >= self.sigma_threshold:
                    spiked = True
                    if name == "gradient_norm":
                        paged_grad = True
                    alarms.append({
                        "step": step,
                        "metric": name,
                        "rule": "spike_score",
                        "severity": "page",
                        "value": x,
                        "z_score": round(z, 2),
                        "trailing_mean": round(mean, 6),
                        "trailing_std": round(std, 6),
                        "detail": f"{name}={x:.4g} is {z:.1f} sigma above trailing {len(stats)}-step mean {mean:.4g}",
                    })
            if not spiked:
                stats.push(x)

        # 3. Optional ZClip EMA z-score on gradient_norm (off by default: z=2.5 gives ~202 false alarms/10k steps).
        if self.ema_z_threshold is not None and "gradient_norm" in metrics and "gradient_norm" not in nonfinite_names:
            self._saw("ema_z", step)
            x = _to_float(metrics["gradient_norm"])
            if x is not None:
                if self._ema_mu is None:
                    self._ema_mu = x
                    self._ema_seen = 1
                else:
                    sd = math.sqrt(max(self._ema_var, 1e-12))
                    z_ema = (x - self._ema_mu) / sd if sd > 0 else 0.0
                    if self._ema_seen >= self.ema_warmup:
                        self._evaluated("ema_z", step)
                    if self._ema_seen >= self.ema_warmup and z_ema > self.ema_z_threshold:
                        if not paged_grad:
                            alarms.append({
                                "step": step,
                                "metric": "gradient_norm",
                                "rule": "ema_z",
                                "severity": "warn",
                                "value": x,
                                "z_score": round(z_ema, 2),
                                "detail": f"gradient_norm EMA z-score {z_ema:.2f} > {self.ema_z_threshold}",
                            })
                    else:
                        d = x - self._ema_mu
                        self._ema_mu += (1.0 - self.ema_alpha) * d
                        self._ema_var = self.ema_alpha * self._ema_var + (1.0 - self.ema_alpha) * d * d
                        self._ema_seen += 1

        # 4. Throughput drop on tokens_per_second (> 10% drop for 100 consecutive steps; skip step 0 setup).
        # Patience streaks are tracked per metric: an invalid value or a step gap in that metric restarts them.
        if "tokens_per_second" in metrics:
            self._saw("throughput_drop", step)
            if self._tps_last_step is not None and step != self._tps_last_step + 1:
                self._tps_slow_streak = 0
            self._tps_last_step = step
            tps = _to_float(metrics["tokens_per_second"])
            if step > 0 and tps is not None and math.isfinite(tps) and tps >= 0:
                if len(self._tps_stats) >= 20:
                    self._evaluated("throughput_drop", step)
                    mean_tps, _ = self._tps_stats.mean_std()
                    if tps < (1.0 - self.tps_drop_fraction) * mean_tps:
                        self._tps_slow_streak += 1
                        if self._tps_slow_streak == self.tps_patience:
                            drop_pct = (1.0 - tps / mean_tps) * 100.0
                            alarms.append({
                                "step": step,
                                "metric": "tokens_per_second",
                                "rule": "throughput_drop",
                                "severity": "warn",
                                "value": tps,
                                "baseline_mean": round(mean_tps, 2),
                                "detail": (f"tokens_per_second dropped {drop_pct:.1f}% below baseline "
                                           f"{mean_tps:.1f} for {self.tps_patience} consecutive steps"),
                            })
                    else:
                        self._tps_slow_streak = 0
                        self._tps_stats.push(tps)
                elif tps > 0:
                    self._tps_stats.push(tps)
            else:
                self._tps_slow_streak = 0

        # 5. MoE routing health on expert_load (MaxVio > 1.0 or dead_experts > 0 for moe_patience steps).
        if "expert_load" in metrics:
            self._saw("moe_routing", step)
            raw_load = metrics["expert_load"]
            if hasattr(raw_load, "tolist") and not isinstance(raw_load, dict):  # numpy array, torch tensor
                raw_load = raw_load.tolist()
            if isinstance(raw_load, dict):
                layers = raw_load
            elif (isinstance(raw_load, (list, tuple)) and raw_load
                  and all(isinstance(x, (list, tuple)) or getattr(x, "ndim", 0) >= 1 for x in raw_load)):  # not numpy scalars
                layers = dict(enumerate(raw_load))  # a list of per-layer lists: the trainer's own format
            else:
                layers = {"all": raw_load}
            if "expert_load" in nonfinite_names:
                layers = dict.fromkeys(layers)  # treat every layer in this row as invalid
            for layer, loads in layers.items():
                key = str(layer)
                last = self._moe_last_step.get(key)
                if last is not None and not (0 < step - last <= self.moe_gap_steps):
                    self._moe_bad_streak[key] = 0
                self._moe_last_step[key] = step
                if not isinstance(loads, (list, tuple)) and not hasattr(loads, "tolist"):
                    self._moe_bad_streak[key] = 0
                    continue
                if hasattr(loads, "tolist"):
                    loads = loads.tolist()
                if not isinstance(loads, (list, tuple)) or not loads:
                    self._moe_bad_streak[key] = 0
                    continue
                vals = [_to_float(x) for x in loads]
                if any(x is None or not math.isfinite(x) or x < 0 for x in vals):
                    self._moe_bad_streak[key] = 0
                    continue
                mv, dead = max_vio_and_dead(loads)
                self._evaluated("moe_routing", step, key=key)
                if mv > self.moe_max_vio_limit or dead > 0:
                    self._moe_bad_streak[key] = self._moe_bad_streak.get(key, 0) + 1
                    if self._moe_bad_streak[key] == self.moe_patience:
                        alarms.append({
                            "step": step,
                            "metric": "expert_load",
                            "layer": layer,
                            "rule": "moe_routing",
                            "severity": "warn",
                            "max_vio": round(mv, 4),
                            "dead_experts": dead,
                            "detail": (f"expert_load[{layer}] MaxVio={mv:.2f}, dead_experts={dead} "
                                       f"for {self.moe_patience} consecutive steps"),
                        })
                else:
                    self._moe_bad_streak[key] = 0

        # 6. Optional static (lo, hi) bounds with edge-triggered latching (folded in from PR #122).
        # Fires once when a metric crosses below `lo` or above `hi`, and re-arms only when it returns in-bounds.
        for name, (lo, hi) in self.bounds.items():
            if name not in metrics or name in nonfinite_names:
                continue
            self._saw("static_bound", step)
            x = _to_float(metrics[name])
            if x is None or not math.isfinite(x):
                continue
            self._evaluated("static_bound", step)
            if lo is not None and x < lo:
                key = (name, "lo")
                if key not in self._bound_latched:
                    self._bound_latched.add(key)
                    alarms.append({
                        "step": step,
                        "metric": name,
                        "rule": "static_bound",
                        "severity": "warn",
                        "value": x,
                        "bound": lo,
                        "detail": f"{name}={x:.4g} fell below lower bound {lo}",
                    })
            else:
                self._bound_latched.discard((name, "lo"))
            if hi is not None and x > hi:
                key = (name, "hi")
                if key not in self._bound_latched:
                    self._bound_latched.add(key)
                    alarms.append({
                        "step": step,
                        "metric": name,
                        "rule": "static_bound",
                        "severity": "warn",
                        "value": x,
                        "bound": hi,
                        "detail": f"{name}={x:.4g} exceeded upper bound {hi}",
                    })
            else:
                self._bound_latched.discard((name, "hi"))

        # 7. Optional validation regression: a validation metric above its best so far by more than
        # val_regression_frac, for val_patience validation runs in a row. Fires once per streak; a new best resets it.
        if self.val_regression_frac is not None:
            for name in VAL_METRICS:
                if name not in metrics or name in nonfinite_names:
                    continue
                self._saw("val_regression", step)
                x = _to_float(metrics[name])
                if x is None or not math.isfinite(x):
                    continue
                best = self._val_best.get(name)
                if best is not None:
                    self._evaluated("val_regression", step, key="validation")
                if best is None or x < best:
                    self._val_best[name] = x
                    self._val_streak[name] = 0
                    continue
                if x > best * (1.0 + self.val_regression_frac):
                    self._val_streak[name] = self._val_streak.get(name, 0) + 1
                    if self._val_streak[name] == self.val_patience:
                        rise = (x / best - 1.0) * 100.0
                        alarms.append({
                            "step": step,
                            "metric": name,
                            "rule": "val_regression",
                            "severity": "warn",
                            "value": x,
                            "best": best,
                            "detail": (f"{name}={x:.4g} is {rise:.1f}% above its best {best:.4g} "
                                       f"for {self.val_patience} validation run(s)"),
                        })
                else:
                    self._val_streak[name] = 0

        # 8. Native Indic share: the mean of the last indic_window batches leaves target +/- tolerance.
        if "indic_share" in metrics:
            self._saw("indic_share", step)
        share = _to_float(metrics.get("indic_share")) if "indic_share" in metrics else None
        if share is not None and math.isfinite(share) and 0.0 <= share <= 1.0:
            self._indic_buf.append(share)
            if len(self._indic_buf) == self.indic_window:
                self._evaluated("indic_share", step)
                mean = sum(self._indic_buf) / self.indic_window
                lo, hi = self.indic_target - self.indic_tolerance, self.indic_target + self.indic_tolerance
                outside = mean < lo or mean > hi
                if outside and not self._indic_latched:
                    self._indic_latched = True
                    alarms.append({
                        "step": step,
                        "metric": "indic_share",
                        "rule": "indic_share",
                        "severity": "page",
                        "value": mean,
                        "target": self.indic_target,
                        "tolerance": self.indic_tolerance,
                        "window": self.indic_window,
                        "detail": (f"native Indic share {mean * 100:.2f}% over the last {self.indic_window} batches "
                                   f"is outside {self.indic_target * 100:g}% +/- {self.indic_tolerance * 100:g} points"),
                    })
                elif not outside:
                    self._indic_latched = False

        return alarms


def synthetic_stream(steps=3000, seed=15):
    """Build `steps` synthetic training rows with planted spikes, a throughput drop, and NaN/Inf faults.

    Returns (rows, planted) where `planted` lists the expected (step, metric, rule) tuples.
    """
    rng = random.Random(seed)
    rows = []
    planted = []

    loss_spike_steps = {350: 1.45, 900: 1.55, 1650: 1.50, 2400: 1.60}
    grad_spike_steps = {420: 4.5, 1150: 5.0, 1900: 3.8, 2600: 4.2}
    slow_range = range(1300, 1400)  # 100 consecutive slow steps (25% drop)
    nan_step = 2850
    inf_step = 2950

    for t in range(steps):
        warm = min(1.0, (t + 1) / 200.0)
        base_loss = 1.6 + 8.0 * math.exp(-t / 12000.0) + 1.2 * math.exp(-t / 150000.0)
        loss_ntp = base_loss + rng.gauss(0.0, 0.035) * math.sqrt(base_loss)
        loss_mtp = base_loss + 0.15 + rng.gauss(0.0, 0.035) * math.sqrt(base_loss)
        base_grad = warm * (0.25 + 1.15 * math.exp(-t / 90000.0))
        grad_norm = base_grad * math.exp(rng.gauss(0.0, 0.08))
        tps = 650.0 if t == 0 else 38000.0 + rng.gauss(0.0, 400.0)

        if t in loss_spike_steps:
            loss_ntp *= loss_spike_steps[t]
            planted.append((t, "loss_ntp", "spike_score"))
        if t in grad_spike_steps:
            grad_norm *= grad_spike_steps[t]
            planted.append((t, "gradient_norm", "spike_score"))
        if t in slow_range:
            tps *= 0.75
            if t == slow_range.stop - 1:
                planted.append((t, "tokens_per_second", "throughput_drop"))
        if t == nan_step:
            loss_ntp = float("nan")
            planted.append((t, "loss_ntp", "non_finite"))
        if t == inf_step:
            grad_norm = "inf"  # string form written by metrics_writer.py
            planted.append((t, "gradient_norm", "non_finite"))

        rows.append({
            "step": t,
            "loss_ntp": loss_ntp,
            "loss_mtp": loss_mtp,
            "gradient_norm": grad_norm,
            "tokens_per_second": tps,
            "lr": 3e-4 * warm,
            "gpu_alloc_gib": 24.5,
        })
    planted.sort()
    return rows, planted


def run_synthetic(steps=3000, seed=15):
    rows, planted = synthetic_stream(steps=steps, seed=seed)
    mon = AlarmMonitor()
    fired = []
    for r in rows:
        s = r["step"]
        body = {k: v for k, v in r.items() if k != "step"}
        fired.extend(mon.step(s, **body))

    got = [(a["step"], a["metric"], a["rule"]) for a in fired]
    hit = [p for p in planted if p in got]
    missed = [p for p in planted if p not in got]
    false_alarms = [g for g in got if g not in planted]
    return {
        "steps": steps,
        "planted": len(planted),
        "caught": len(hit),
        "missed": len(missed),
        "false_alarms": len(false_alarms),
        "alarms": fired,
    }


def parse_bound(spec):
    """Parse one --bound value `name:lo:hi`. An empty side is open (None)."""
    parts = spec.split(":")
    if len(parts) != 3 or parts[0] == "":
        raise argparse.ArgumentTypeError(
            f"--bound {spec!r} must be name:lo:hi, with an empty side left open")
    name, lo_s, hi_s = parts

    def side(raw):
        if raw == "":
            return None
        try:
            value = float(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"--bound {spec!r} has a non-numeric side {raw!r}") from None
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(
                f"--bound {spec!r} has a non-finite side {raw!r}")
        return value

    lo, hi = side(lo_s), side(hi_s)
    if lo is None and hi is None:
        raise argparse.ArgumentTypeError(f"--bound {spec!r} needs at least one side")
    if lo is not None and hi is not None and lo > hi:
        raise argparse.ArgumentTypeError(f"--bound {spec!r} has lo {lo} above hi {hi}")
    return name, (lo, hi)


def _moe_patience_arg(raw):
    try:
        n = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--moe-patience must be an integer >= 1, got {raw!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"--moe-patience must be an integer >= 1, got {n}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, nargs="?", const=3000,
                    help="run on N synthetic steps (default 3,000) and verify planted faults")
    ap.add_argument("--jsonl", help="run AlarmMonitor on a metrics.jsonl file")
    ap.add_argument("--moe-patience", type=_moe_patience_arg, default=None,
                    help="consecutive bad expert_load steps before moe_routing on --jsonl (default 1,000)")
    ap.add_argument("--moe-gap", type=int, default=None, metavar="STEPS",
                    help="with --jsonl: expert_load snapshots up to STEPS apart count as consecutive (default 1)")
    ap.add_argument("--bound", action="append", type=parse_bound, default=None, metavar="NAME:LO:HI",
                    help="static bound for one metric on --jsonl; an empty side is open; repeat once per metric")
    ap.add_argument("--coverage", metavar="FILE",
                    help="with --jsonl: write one JSON line per rule (evaluated / not_evaluated / off, and why)")
    ap.add_argument("--indic-target", type=float, default=None,
                    help="native Indic share target for indic_share on --jsonl (default 0.08)")
    ap.add_argument("--indic-tolerance", type=float, default=None,
                    help="allowed distance of the rolling mean from the target (default 0.01, i.e. 1 point)")
    ap.add_argument("--indic-window", type=int, default=None,
                    help="batches in the rolling mean for indic_share (default 50)")
    a = ap.parse_args()

    indic_args = {"indic_target": a.indic_target, "indic_tolerance": a.indic_tolerance, "indic_window": a.indic_window}
    if not a.jsonl and (a.moe_patience is not None or a.moe_gap is not None or a.bound or a.coverage
                        or any(v is not None for v in indic_args.values())):
        ap.error("--bound, --moe-patience, --moe-gap, --coverage and --indic-* apply only with --jsonl")

    if a.jsonl:
        bounds = {}
        for name, pair in a.bound or []:
            if name in bounds:
                ap.error(f"--bound metric {name!r} given twice")
            bounds[name] = pair
        kwargs = {}
        if a.moe_patience is not None:
            kwargs["moe_patience"] = a.moe_patience
        if a.moe_gap is not None:
            kwargs["moe_gap_steps"] = a.moe_gap
        if bounds:
            kwargs["bounds"] = bounds
        kwargs.update({k: v for k, v in indic_args.items() if v is not None})
        try:
            mon = AlarmMonitor(**kwargs)
        except ValueError as exc:
            ap.error(str(exc))
        total, count = 0, 0
        for line in open(a.jsonl, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            step = r.pop("step", total - 1)
            for al in mon.step(step, **r):
                count += 1
                print(json.dumps(al))
        print(f"read {total} steps from {a.jsonl}: {count} alarm(s)", file=sys.stderr)
        if a.coverage:
            cov = mon.coverage()
            with open(a.coverage, "w", encoding="utf-8") as f:
                for rule, info in cov.items():
                    f.write(json.dumps({"rule": rule, **info}) + "\n")
            blind = [r for r, i in cov.items() if i["status"] == "not_evaluated"]
            print(f"coverage: {len(cov) - len(blind)} rule(s) evaluated or off; could not evaluate: "
                  f"{', '.join(blind) or 'none'} ({a.coverage})", file=sys.stderr)
        return 0

    steps = a.synthetic or 3000
    res = run_synthetic(steps=steps)
    for al in res["alarms"]:
        print(f"  step {al['step']:4d} | {al['severity']:4s} | {al['rule']:15s} | {al['metric']:17s} | {al['detail']}")
    print(f"synthetic {res['steps']:,} steps: caught {res['caught']}/{res['planted']} planted faults, "
          f"missed {res['missed']}, false alarms {res['false_alarms']}")
    return 1 if (res["missed"] or res["false_alarms"]) else 0


if __name__ == "__main__":
    sys.exit(main())
