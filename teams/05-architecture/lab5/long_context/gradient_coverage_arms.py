"""Gradient-coverage evidence for the position-free switch and QK-norm (Lab 5 item 11, DroPE switch).

One forward and backward on the tiny fixture per arm, using `scan` from the gradient-coverage check (#953,
`lab5/gradient_coverage/grad_coverage.py`; that file must be present, so run this from #953's branch or after it merges):

    python teams/05-architecture/lab5/long_context/gradient_coverage_arms.py --out results/gradient_coverage_position_free_switch.json

It lists each trainable parameter whose gradient is None or all zero. The arms add or remove parameters (`qk_norm` adds 4),
so #953's on/off `compare` (identical weights in both models) does not apply; each arm is scanned on its own. It says nothing
about loss or speed.
"""
import argparse
import json
import sys
from pathlib import Path

TEAM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TEAM / "lab5" / "gradient_coverage")]
import grad_coverage as g  # noqa: E402

ARMS = {"baseline": [], "rotary_fraction=0": ["model.rotary_fraction=0"], "qk_norm": ["model.qk_norm=true"],
        "rotary_fraction=0 + qk_norm": ["model.rotary_fraction=0", "model.qk_norm=true"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = {"command": "grad_coverage.scan (#953) on the tiny fixture, one forward and backward, seed 1234, batch 2, length 8",
           "arms": {}}
    for name, overrides in ARMS.items():
        model, ids, targets = g.build(overrides)
        res = g.scan(model, g.team5_step(model, ids, targets))
        bad = g.uncovered(res)
        out["arms"][name] = {"overrides": overrides, "trainable": len(res), "uncovered": len(bad),
                             "uncovered_names": sorted(bad)}
        print(f"{name}: {len(res)} trainable, {len(bad)} uncovered")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 1 if any(v["uncovered"] for v in out["arms"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
