# Release performance status (V2-PF-001), 8 Dec 2026

This file says what is measured on the final configuration and what is not. It does not claim a fastest configuration.

| Item | Measured on the final dictionary (V 1,287,967 valid / 1,288,064 padded)? | Where | Next step before paid training |
|---|---|---|---|
| Fused KAS head and MTP | No. Timings use V 131,072 and V 1,131,084 | head_v5/time_step_share.py | Run time_step_share.py at V 1,288,064 on the box that trains, one matched step |
| Muon batching, packing | Component only | 06-performance docs | Same matched step |
| Packed attention | Memory fixed (blocked mask, #AUDIT-V2 loader); throughput unmeasured | 05-architecture/harness/week2/model.py | Measure per enabled length; PACKED_MAX_T = 65536 until then |
| FIM window cost | Fixed: a window reads about its own length of source ids, not the document (V2-LD-007) | dataio/mixture/fim.py apply_window | none |
| Worker throughput | One older part (v1.3, MinHash on) on a shared 20-thread CPU | stream_v1 logs | Re-measure one part with the v1.5 cleaner, MinHash off, on the worker class we will rent |
| Multi-GPU, long profiles, sampled head inside a trainer | Not tested | n/a | Only the topology and lengths we will run |

Rule: no speedup number from a different vocabulary, hardware or workload goes into a plan. One matched benchmark on the final configuration freezes the launch settings.

Correction (V3-PF-001): the positions_per_s and bytes_per_s columns of the d4096 Muon summaries (results/r5_muon_step_speed.md and its JSON) were computed from the fixed CONFIGS shape (8 x 2048) while the job ran another shape (--seq, --batch-size), so they are about 4x the raw tokens_per_s. Read the raw tokens_per_s and step_ms columns only. run_dryrun2_muon_ns.py now takes the shape from the resolved overrides and writes a shape_check column; no capacity forecast uses the old derived columns. The 1.328x head-on-AdamW gain is a proxy; the current measurement is 1.038x whole step, 1.107x Newton-Schulz.
