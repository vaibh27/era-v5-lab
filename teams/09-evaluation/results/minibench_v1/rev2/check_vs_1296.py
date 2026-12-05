"""Revision 2 against #1296's revision 1 sidecars on the same step 1,221 weights, quick, CPU.

    python check_vs_1296.py <revision 1 sidecar> <revision 2 sidecar> <label>

Every task both files hold (the 14 revision 1 tasks; HellaSwag is not in the committed copy): item IDs, gold NLL,
byte counts and correctness must agree. Prints the largest NLL difference and the held-out bpb difference.
"""
import json
import sys

old, new = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:3])
label = sys.argv[3]
shared = sorted(set(old["items"]) & set(new["items"]))
largest, flips, items = 0.0, 0, 0
for task in shared:
    a, b = old["items"][task], new["items"][task]
    assert [r["id"] for r in a] == [r["id"] for r in b], task
    assert [r["utf8_bytes"] for r in a] == [r["utf8_bytes"] for r in b], task
    for x, y in zip(a, b):
        largest = max(largest, abs(x["gold_nll_nats"] - y["gold_nll_nats"]))
        flips += x.get("correct") != y.get("correct")
        items += 1
heldout = {k: new["heldout"][k] - v for k, v in old["heldout"].items() if k.endswith("bpb")}
print(f"{label}: {len(shared)} shared tasks, {items} items, largest |gold NLL diff| {largest:.3g} nats, "
      f"{flips} correctness changes, largest |held-out bpb diff| {max(map(abs, heldout.values())):.3g}")
print("tasks only in the second file:", sorted(set(new["items"]) - set(old["items"])), "(HellaSwag: left out of the first)")
