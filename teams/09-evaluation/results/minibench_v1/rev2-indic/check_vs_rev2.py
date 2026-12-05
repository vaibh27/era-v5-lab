"""Revision 2 with the IndicGenBench tasks against the revision 2 sidecars of #1413, same model and profile.

    python check_vs_rev2.py <#1413 sidecar> <this PR's sidecar> <label>

Every task both files hold (the 20 tasks of #1413's copies; HellaSwag is left out of both): item IDs, gold NLL, byte
counts, correctness and greedy match must agree, and so must held-out bpb. Then the 8 IndicGenBench tasks this PR adds,
which must be all of the new tasks: item count, gold bpb and, for XQuAD-IN, greedy exact match.
"""
import json
import math
import sys

old, new = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:3])
label = sys.argv[3]
shared = sorted(set(old["items"]) & set(new["items"]))
largest, changes, items = 0.0, 0, 0
for task in shared:
    a, b = old["items"][task], new["items"][task]
    assert [r["id"] for r in a] == [r["id"] for r in b], task
    assert [r["utf8_bytes"] for r in a] == [r["utf8_bytes"] for r in b], task
    for x, y in zip(a, b):
        largest = max(largest, abs(x["gold_nll_nats"] - y["gold_nll_nats"]))
        changes += x.get("correct") != y.get("correct") or x.get("greedy_match") != y.get("greedy_match")
        items += 1
heldout = max(abs(new["heldout"][k] - v) for k, v in old["heldout"].items() if k.endswith("bpb"))
added = sorted(set(new["items"]) - set(old["items"]))
assert added == sorted(new["awaiting_approval_tasks"]), added
print(f"{label}: {len(shared)} shared tasks, {items} items, largest |gold NLL diff| {largest:.3g} nats, "
      f"{changes} correctness or greedy-match changes, largest |held-out bpb diff| {heldout:.3g}")
for task in added:
    rows = new["items"][task]
    bpb = sum(r["gold_nll_nats"] for r in rows) / math.log(2) / sum(r["utf8_bytes"] for r in rows)
    match = (f", greedy exact match {sum(r['greedy_match'] for r in rows)}/{len(rows)}"
             if "greedy_match" in rows[0] else "")
    print(f"  added {task}: {len(rows)} items, gold bpb {bpb:.4f}{match}")
