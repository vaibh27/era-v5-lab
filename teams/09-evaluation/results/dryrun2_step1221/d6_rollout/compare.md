Trainer step 1221 held-out vs each scorer. Tolerance: pooled +-0.001, groups +-0.002.

| Scorer | Metric | Trainer | Scorer | Difference | Limit | Result |
|---|---|---:|---:|---:|---:|---|
| val_bpb.py (#1051) | `val/bpb` | 2.056087 | 2.056005 | -8.11e-05 | 0.001 | PASS |
| val_bpb.py (#1051) | `val/three_group_bpb` | 2.377783 | 2.377746 | -3.73e-05 | 0.002 | PASS |
| val_bpb.py (#1051) | `val/groups/english_bpb` | 1.768698 | 1.768646 | -5.18e-05 | 0.002 | PASS |
| val_bpb.py (#1051) | `val/groups/code_bpb` | 3.407342 | 3.407382 | +4.08e-05 | 0.002 | PASS |
| val_bpb.py (#1051) | `val/groups/indic_mean_bpb` | 1.957311 | 1.957210 | -1.01e-04 | 0.002 | PASS |
| val_bpb.py (#1051) | `val/scored_tokens` | 549,042 | 549,042 | equal | exact | PASS |
| val_bpb.py (#1051) | `val/utf8_bytes` | 3,775,551 | 3,775,551 | equal | exact | PASS |
| val_bpb.py (#1051) | largest of 15 slice differences | | | 2.05e-04 | report | ok |
| rollout_scorer.py (#1008) | `val/bpb` | 2.056087 | 2.056088 | +1.16e-06 | 0.001 | PASS |
| rollout_scorer.py (#1008) | `val/three_group_bpb` | 2.377783 | 2.377798 | +1.50e-05 | 0.002 | PASS |
| rollout_scorer.py (#1008) | `val/groups/english_bpb` | 1.768698 | 1.768696 | -2.03e-06 | 0.002 | PASS |
| rollout_scorer.py (#1008) | `val/groups/code_bpb` | 3.407342 | 3.407389 | +4.72e-05 | 0.002 | PASS |
| rollout_scorer.py (#1008) | `val/groups/indic_mean_bpb` | 1.957311 | 1.957310 | -3.49e-07 | 0.002 | PASS |
| rollout_scorer.py (#1008) | `val/scored_tokens` | 549,042 | 549,042 | equal | exact | PASS |
| rollout_scorer.py (#1008) | `val/utf8_bytes` | 3,775,551 | 3,775,551 | equal | exact | PASS |
| rollout_scorer.py (#1008) | largest of 15 slice differences | | | 4.72e-05 | report | ok |

Overall: **PASS**
