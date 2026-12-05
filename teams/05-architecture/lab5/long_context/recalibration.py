"""Config read for the DroPE recalibration stage (Lab 5 lead addition 11, TSAI closure item "DroPE: a tested switch").

The switch has two parts. The position-free setting is `model.rotary_fraction: 0`. The recalibration stage reads four
values from a `recalibration` block of the config. This module chooses none of them: there are no defaults, and a
missing, empty or malformed value is refused with the name of the key. The values are set by TSAI (production values
come from the briefing), not here.

    recalibration:
      fraction: <share of the token budget spent in the stage, 0 < fraction <= 1>
      tokens: <recalibration tokens, positive integer>
      seq_len: <sequence length of the stage, positive integer>
      lr: <peak learning rate, positive number>

`read_recalibration(config)` returns the four values as a dict. It also requires the model to be position-free
(`model.rotary_fraction == 0`), because recalibration is the stage that follows dropping RoPE. It does not require
QK-norm: that is a separate switch (`model.qk_norm`, #893) and stays off unless a config turns it on.

Not here: the recalibration run itself, any value for the four keys, and any change to `data.seq_len`.
"""
import math

KEYS = ("fraction", "tokens", "seq_len", "lr")


class RecalibrationConfigError(ValueError):
    """The recalibration block is missing, incomplete or invalid."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def read_recalibration(config):
    block = config.get("recalibration") if isinstance(config, dict) else None
    if block is None:
        raise RecalibrationConfigError("recalibration block is missing: give fraction, tokens, seq_len and lr")
    if not isinstance(block, dict):
        raise RecalibrationConfigError("recalibration must be a mapping with fraction, tokens, seq_len and lr")
    errors = []
    for key in sorted(set(block) - set(KEYS)):
        errors.append(f"recalibration.{key} is not a known key (known: {', '.join(KEYS)})")
    for key in KEYS:
        if block.get(key) is None:
            errors.append(f"recalibration.{key} is missing")
    present = {k: block[k] for k in KEYS if block.get(k) is not None}
    if "fraction" in present and not (_number(present["fraction"]) and 0 < present["fraction"] <= 1):
        errors.append("recalibration.fraction must be a number with 0 < fraction <= 1")
    for key in ("tokens", "seq_len"):
        if key in present and not (_integer(present[key]) and present[key] > 0):
            errors.append(f"recalibration.{key} must be a positive integer")
    if "lr" in present and not (_number(present["lr"]) and present["lr"] > 0):
        errors.append("recalibration.lr must be a positive number")
    model = config.get("model")
    fraction = model.get("rotary_fraction", 1.0) if isinstance(model, dict) else 1.0
    if not (_number(fraction) and fraction == 0):
        errors.append("recalibration needs a position-free model: set model.rotary_fraction to 0")
    if errors:
        raise RecalibrationConfigError("; ".join(errors))
    return {k: block[k] for k in KEYS}
