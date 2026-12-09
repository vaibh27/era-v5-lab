# Rebuilt table against the published final table

Rebuild command (run in this folder):

    python3 ../../adapters/build_table.py ERA_V5_POSTTRAINING_ACCEPTANCE_CHECKLIST_2026-12-07.csv CHECK_TABLE_70_REBUILT.csv checks_mac_9dec.csv checks_box_9dec.csv checks_pilot_9dec.csv

The rebuild is deterministic (two runs are byte-identical). It is NOT byte-identical to the published final table: the published file has no evidence_level or linked_proof column and was hand-edited. These rows differ in status or evidence:

| check | published status | rebuilt status | rebuilt level | linked proof |
|---|---|---|---|---|
| RL-04 | NOT_RUN | FAIL | helper |  |
| DATA-06 | PASS | FAIL | persisted-shards |  |

2 rows differ in status or evidence text. All rows now carry evidence_level, and 5 carry a linked_proof.

Notes. RL-04 stays FAIL here because the raw rows are the old runs; the fixed pool and swap probe pass test_reward.py on the box, so the next raw run replaces that row. DATA-06 shows FAIL because a raw row in these sources fails it; the published table had PASS from a manual choice. Neither row was edited by hand.
