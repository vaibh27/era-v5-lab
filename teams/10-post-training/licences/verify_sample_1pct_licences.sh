#!/usr/bin/env bash
# G10-15: verify sample-1pct pack licences against licence_table.md
# Usage: ./verify_sample_1pct_licences.sh <sample-1pct-dir> <licence_table.md>
set -euo pipefail
SAMPLE_DIR="${1:?usage: $0 <sample-1pct-dir> <licence_table.md>}"
TABLE="${2:?usage: $0 <sample-1pct-dir> <licence_table.md>}"
python3 - "$SAMPLE_DIR/shards_manifest.json" > pack_licences.txt <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
seen = {}
for s in m["shards"]:
    seen.setdefault(s["pack_id"], set()).add(s["license"])
for p in sorted(seen):
    print(f"{p} -> {' | '.join(sorted(seen[p]))}")
PY
grep -E '^\| (cadj|code|en|ind|math|sci)-' "$TABLE" > table_packs.txt
awk -F'->' '{gsub(/^ +| +$/,"",$1); print $1}' pack_licences.txt | sort > m.txt
awk -F'|' '{gsub(/^ +| +$/,"",$2); print $2}' table_packs.txt | sort > t.txt
echo "in manifest not table:"; comm -23 m.txt t.txt
echo "in table not manifest:"; comm -13 m.txt t.txt
echo "licence text mismatches:"
while read -r name; do
  a=$(grep -F "$name -> " pack_licences.txt | head -1 | cut -d'>' -f2- | sed 's/^ *//')
  b=$(grep -F "| $name |" table_packs.txt | head -1 | awk -F'|' '{gsub(/^ +| +$/,"",$5); print $5}')
  [ "$a" != "$b" ] && printf 'MISMATCH: %s\n  manifest: %s\n  table:    %s\n' "$name" "$a" "$b"
done < m.txt
echo "done"
