"""The known-duplicate control's expected result, checked. Validation, not pipeline code.

    python3 -I check_control.py <global dedup out> <store>

The control store holds three parts: two of one pack that are byte copies of each other under two part names (the control
copies train/en-fineweb-edu/part-00000 as part-00001), and one part of another pack. So every kept document of the two
copies has an exact copy in the other, and nothing else does. Expected, and checked here:
  - global_dedup: complete; documents in = the sum of the three parts' rows; dropped = the rows of one copy;
  - the drop list: every row in one of the two copies, each naming as kept copy the same row_in_part and doc_id in the
    other copy, one reason and one priority rule for all; no row of the other pack;
  - every shard has a unique six-digit ID within its allocated block;
  - the reconcile (check and --stamp): ok; the part manifests name the drop list, with that many rows dropped in the one copy and 0
    in the other two.
Prints each check and exits 1 if one fails.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

out, store = Path(sys.argv[1]), Path(sys.argv[2])
fails = []


def check(name, ok, got):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}")
    if not ok:
        fails.append(name)


summary = json.loads((out / "global_dedup_summary.json").read_text(encoding="utf-8"))
with (out / "drop_list.csv").open(newline="", encoding="utf-8") as f:
    drops = list(csv.DictReader(f))
queue = [json.loads(line) for line in (store / "queue.jsonl").read_text(encoding="utf-8").splitlines()]
blocks = {p["part"]: (p["first_shard"], p["max_shards"]) for p in queue}
positions = {
    "en-fineweb-edu--train--part-00000": 0,
    "en-fineweb-edu--train--part-00001": 1,
    "ind-hi-fw2--train--part-00000": 0,
}
check("queue assigns one block per part", len(queue) == len(positions) and blocks.keys() == positions.keys(), blocks)
for part, position in positions.items():
    first, width = blocks.get(part, (0, 0))
    check("queue block starts at the part's pack position",
          width > 0 and first == position * width and first + width <= 1_000_000, (part, first, width))
shards = defaultdict(list)
for path in sorted((store / "out").rglob("*.json")):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "shard-v1":
        continue
    part = path.relative_to(store / "out").parts[0]
    shard_id = manifest["shard_id"]
    shards[part].append(shard_id)
    pack, split, _ = part.split("--")
    number = re.fullmatch(rf"{re.escape(pack)}-{re.escape(split)}-([0-9]{{6}})", shard_id)
    first, width = blocks.get(part, (0, 0))
    check("six-digit shard ID within its queue block",
          path.stem == shard_id and number is not None and first <= int(number[1]) < first + width,
          (part, shard_id, first, first + width - 1))
check("every queue part has shard manifests", set(shards) == set(blocks), dict(shards))
shard_ids = Counter(shard for ids in shards.values() for shard in ids)
check("shard IDs unique across the store", all(n == 1 for n in shard_ids.values()), dict(shard_ids))

manifests, by_pack = {}, defaultdict(list)
for p in sorted(store.glob("out/*/parts/*/*/*.parquet.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    key = f"{m['part']['split']}/{m['part']['part']}"
    manifests[key] = m
    by_pack[m["part"]["pack_id"]].append(key)
rows = {k: m["final"]["rows"] for k, m in manifests.items()}
dup = [pk for pk, ks in by_pack.items() if len(ks) == 2]
pack = dup[0] if len(dup) == 1 else None
copies = sorted(by_pack[pack]) if pack else []
check("three part manifests: two parts of one pack, one of another", len(rows) == 3 and pack is not None and len(by_pack) == 2,
      {pk: sorted(ks) for pk, ks in by_pack.items()})
check("the two copies have the same raw sha256 and rows",
      len({manifests[k]["raw_input"]["sha256"] for k in copies}) == 1 and len({rows[k] for k in copies}) == 1,
      {k: (manifests[k]["raw_input"]["sha256"][:12], rows[k]) for k in copies})
n = rows[copies[0]] if copies else -1
check("global_dedup complete", summary.get("status") == "complete", summary.get("status"))
check("documents in = the parts' rows", summary["documents_in"] == sum(rows.values()), (summary["documents_in"], sum(rows.values())))
check("100 dropped = one copy's rows", summary["documents_dropped"] == n == len(drops) == 100,
      (summary["documents_dropped"], n, len(drops)))
check("288 documents in, 188 logically retained", summary["documents_in"] == 288
      and summary["documents_in"] - summary["documents_dropped"] == 188,
      (summary["documents_in"], summary["documents_in"] - summary["documents_dropped"]))
check("every invariant true", all(summary["invariants"].values()), summary["invariants"])
dropped_parts = {f"{d['split']}/{d['part']}" for d in drops}
duplicate = "train/en-fineweb-edu/part-00001.parquet"
check("every drop in the duplicate English part", dropped_parts == {duplicate}, sorted(dropped_parts))
check("every duplicate row dropped once", {int(d["row_in_part"]) for d in drops} == set(range(n)), len(drops))
check("no row of the other pack dropped", all(d["pack_id"] == pack for d in drops), sorted({d["pack_id"] for d in drops}))
other = (set(copies) - dropped_parts).pop() if len(dropped_parts) == 1 and dropped_parts <= set(copies) else None
same = all(f"{d['kept_split']}/{d['kept_part']}" == other and d["kept_row_in_part"] == d["row_in_part"]
           and d["kept_doc_id"] == d["doc_id"] and d["kept_pack_id"] == pack for d in drops)
check("each kept copy: the same row and doc_id in the other copy", same and other is not None, other)
rules = {(d["reason"], d["priority_rule"], d["stage"]) for d in drops}
check("every drop is H1, priority rule 4, within pack", rules == {("H1", "4", "within_pack")}, sorted(rules))
check("the summary says H3 is not applied", "H3" in (summary.get("not_applied") or {}), (summary.get("not_applied") or {}).get("H3", "")[:80])
for name in ("reconcile_check.json", "reconcile.json"):
    r = json.loads((out / name).read_text(encoding="utf-8")) if (out / name).is_file() else {}
    check(f"{name}: ok", r.get("ok") is True, r.get("problems") or r.get("ok"))
    if name == "reconcile.json":
        check("reconcile --stamp wrote part manifests", r.get("stamped") is True, r.get("stamped"))
stamped = {k: (m.get("drop_list") or {}) for k, m in manifests.items()}
check("every part manifest names the drop list, applied", all(s.get("status") == "applied" for s in stamped.values()),
      {k: s.get("status") for k, s in stamped.items()})
drop_sha = hashlib.sha256((out / "drop_list.csv").read_bytes()).hexdigest()
stamped_shas = {k: s.get("sha256") for k, s in stamped.items()}
check("every stamp names the actual drop-list SHA-256", set(stamped_shas.values()) == {drop_sha}, stamped_shas)
want = {k: (100 if k == duplicate else 0) for k in manifests}
got = {k: s.get("rows_dropped_in_part") for k, s in stamped.items()}
check("rows dropped per part, as stamped", got == want, got)
print("check_control:", "all as expected" if not fails else f"{len(fails)} check(s) failed: {fails}")
sys.exit(1 if fails else 0)
