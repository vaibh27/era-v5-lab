"""Compare the rebuilt step-0 held-out bpb with dry run 2's logged step-0 row.

Usage:
    python3 compare_step0_bpb.py <rebuild metrics.jsonl> <dryrun2-1234 metrics.jsonl>

Tolerance: pooled bpb within 0.001 and groups within 0.002 (the #951 reference check), each slice within 0.002 (added here),
scored tokens and UTF-8 bytes equal on the pooled row and on every slice. Exit code 1 on any miss.
"""
import json
import sys

POOLED_TOL = 0.001
GROUP_TOL = 0.002


def step0(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("step") == 0 and "val/bpb" in r:
                return r
    sys.exit(f"{path}: no step-0 row with val/bpb")


def main(rebuild_path, logged_path):
    new, old = step0(rebuild_path), step0(logged_path)
    rows, bad = [], 0

    def check(name, key, tol):
        nonlocal bad
        if key not in new or key not in old:
            bad += 1
            rows.append((name, float("nan"), float("nan"), float("nan"), tol, False))
            return
        d = new[key] - old[key]
        ok = abs(d) <= tol
        bad += not ok
        rows.append((name, new[key], old[key], d, tol, ok))

    check("pooled", "val/bpb", POOLED_TOL)
    check("three-group", "val/three_group_bpb", GROUP_TOL)
    for g in ("english", "code", "indic_mean"):
        check(g, f"val/groups/{g}_bpb", GROUP_TOL)
    slices = sorted({k.split("/")[2] for k in old if k.startswith("val/slices/")})
    for s in slices:
        check(f"slice {s}", f"val/slices/{s}/bpb", GROUP_TOL)

    counts = ["val/scored_tokens", "val/utf8_bytes"]
    counts += [f"val/slices/{s}/{c}" for s in slices for c in ("scored_tokens", "utf8_bytes")]
    count_miss = [k for k in counts if k not in new or new.get(k) != old.get(k)]
    bad += len(count_miss)

    print("| bpb | rebuild (CPU, fp32) | dry run 2 log (GPU, bf16) | difference | limit | |")
    print("|---|---:|---:|---:|---:|---|")
    for name, a, b, d, tol, ok in rows:
        print(f"| {name} | {a:.6f} | {b:.6f} | {d:+.6f} | ±{tol} | {'ok' if ok else 'MISS'} |")
    worst = max((abs(r[3]) for r in rows if r[0].startswith("slice")), default=float("nan"))
    print(f"\nlargest slice difference: {worst:.6f}")
    print(f"scored tokens {new['val/scored_tokens']:,} / {old['val/scored_tokens']:,}, "
          f"UTF-8 bytes {new['val/utf8_bytes']:,} / {old['val/utf8_bytes']:,}; "
          f"{len(counts) - len(count_miss)} of {len(counts)} counts equal")
    for k in count_miss:
        print(f"COUNT MISS {k}: {new.get(k)} vs {old.get(k)}")
    print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad} misses)")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
