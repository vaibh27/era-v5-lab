# G10-16: R1 tool and general prompts - availability gap

Manifest: teams/10-post-training/eval/effort_manifest.json
suite: g10-effort-dev-v1 (frozen)
manifest_sha256: d6190b2d7b013222e767cdb7c50f66231769385ce1dfb729eaa9530b9ebf9226

## Finding

All 30 R1 tool_agentic (20) and general (10) slots are `status: unavailable`,
`source: None`. No prompt was generated for any of them.

- 20 tool_agentic: no approved human-written tool-use set with a tool-call checker
  in licences/licence_table.md. Nemotron-Agentic-v1 / Nemotron-SFT-Agentic-v2
  tool-calling are model-simulated. The 21 swe-envs need a multi-turn Docker agent
  harness, a team decision, and an RL hold-out.
- 10 general: databricks/databricks-dolly-15k is allowed (CC-BY-SA) but no pinned
  local copy was fetched; it is in the SFT mix (needs SFT hold-out); free-form
  output needs the team's blinded human rubric.

## Command

python3 - <<'PY'
import json, collections
m = json.load(open('teams/10-post-training/eval/effort_manifest.json'))
t = [s for s in m['slots'] if s.get('category') in ('tool_agentic','general')]
print('total:', len(t))
print('status:', collections.Counter(s['status'] for s in t))
print('source None:', sum(1 for s in t if s.get('source') is None))
PY

## Output

total: 30
status: Counter({'unavailable': 30})
source None: 30

## Slot ids

tool_agentic-00 .. tool_agentic-19
general-00 .. general-09

## Next

No prompts to read - this is an availability gap, not a read backlog. To close it:
approve a human-written tool-use set with a checker (or swe-envs with an RL hold-out),
and pin/fetch dolly-15k plus set the blinded human rubric for general.
