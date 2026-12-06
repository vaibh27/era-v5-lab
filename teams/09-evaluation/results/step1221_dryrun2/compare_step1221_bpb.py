"""Compare Team 9's independent held-out bpb of dry run 2 step 1,221 with the trainer's logged row.

Usage:
    python3 compare_step1221_bpb.py bpb_proof.json <dryrun2-1234 metrics.jsonl>

`bpb_proof.json` is the output of `harness_lab/verify_bpb_scorer.py`. Limits are Gate A's (go_no_go_holds.md): pooled
bpb within 0.001, each group within 0.002, pooled scored tokens and UTF-8 bytes equal. The 15 slices are listed against
the same 0.002; the proof file holds no per-slice counts, so only the pooled counts are compared. Exit code 1 on a miss.
"""
import json
import sys

STEP = 1221
POOLED_TOL = 0.001
GROUP_TOL = 0.002
GROUPS = (("three-group", "val/three_group_bpb"), ("English", "val/groups/english_bpb"),
          ("code", "val/groups/code_bpb"), ("Indic mean", "val/groups/indic_mean_bpb"))


def trainer_row(path, step=STEP):
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("step") == step and "val/bpb" in row:
                return row
    raise SystemExit(f"{path}: no step-{step} row with val/bpb")


def compare(proof, trainer):
    """Return (rows, count_rows, misses). A row is (name, ours, trainer, difference, limit, ok)."""
    mine = proof["independent"]
    pairs = [("pooled", mine["bpb"], trainer["val/bpb"], POOLED_TOL)]
    pairs += [(name, mine["groups"][key], trainer[key], GROUP_TOL) for name, key in GROUPS]
    pairs += [(f"slice {s}", bpb, trainer[f"val/slices/{s}/bpb"], GROUP_TOL)
              for s, bpb in sorted(mine["slice_bpb"].items())]
    rows = [(name, a, b, a - b, tol, abs(a - b) <= tol) for name, a, b, tol in pairs]
    counts = [("scored tokens", mine["scored_tokens"], trainer["val/scored_tokens"]),
              ("UTF-8 bytes", mine["raw_utf8_bytes"], trainer["val/utf8_bytes"])]
    count_rows = [(name, a, b, a == b) for name, a, b in counts]
    logged = {k.split("/")[2] for k in trainer if k.startswith("val/slices/")}
    missing = sorted(logged - set(mine["slice_bpb"]))
    misses = sum(not r[-1] for r in rows) + sum(not r[-1] for r in count_rows) + len(missing)
    return rows, count_rows, misses


def render(rows, count_rows, misses):
    out = ["| bpb | Team 9 (CPU, fp32) | trainer (GPU, bf16) | difference | limit | |", "|---|---:|---:|---:|---:|---|"]
    out += [f"| {n} | {a:.6f} | {b:.6f} | {d:+.6f} | ±{tol} | {'ok' if ok else 'MISS'} |" for n, a, b, d, tol, ok in rows]
    worst = max(abs(r[3]) for r in rows if r[0].startswith("slice"))
    out.append(f"\nlargest slice difference: {worst:.6f}")
    out += [f"{n}: {a:,} / {b:,} {'equal' if ok else 'DIFFERENT'}" for n, a, b, ok in count_rows]
    out.append("RESULT " + ("PASS" if misses == 0 else f"FAIL ({misses} misses)"))
    return "\n".join(out)


def main(proof_path, metrics_path):
    with open(proof_path, encoding="utf-8") as f:
        proof = json.load(f)
    rows, count_rows, misses = compare(proof, trainer_row(metrics_path))
    print(render(rows, count_rows, misses))
    return 1 if misses else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
