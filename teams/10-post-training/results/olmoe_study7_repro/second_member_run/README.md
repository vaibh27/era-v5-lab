# Second-member run of the four OLMoE claims (3 Dec 2026)

Run by `RaviNaik` (Team 10, named on the access list by lab #1230). Same toolkit as the parent folder, one run for all four claims.

## Run

| Field | Value |
|---|---|
| Command | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --tier L --claims 1,2,3,4 --seed 1234` |
| Commit | `0b06fbfb538ea6d22982c8fa44bad48e7d049fd4`, repo clean (`source_dirty` false) |
| Script | `reproduce_study7_claims.py` has git blob `5808f4d93905baeeb003c6352965fca56afbc5c6`, the same blob as at the re-landed gate commit `34011768`; only the parent README differs (5 lines) |
| Seed, tier | 1234, L (`micro_rows` 4, `q_proj` and `v_proj` trainable, decode chunk 16) |
| Hardware class | compute capability 8.9, 47.5 GiB; torch 2.10.0+cu128, transformers 5.22.1, bf16; peak reserved 18.383 GiB |
| Model, data | OLMoE-1B-7B-0125-Instruct `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`; MBPP full `4bb6404fdc6cacfda99d4ac4205087b89d32030c`; 3 weight shards verified |
| Timing | real 428 min 57 s (user 489 min 47 s, sys 78 min 24 s) |

Last output lines:

```
Arm D lr=5e-05 update 8/8: 6 mixed groups
Completed tier L, seed 1234, claims 1,2,3,4.
Wrote claims_summary.json and claims_summary.md.
```

Output hashes (sha256):

```
98ea67fa1ee85a4630e9e864130c6f8a7db57b64550bfd58847b1a3c5b60b296  claims_summary.json
aa2b334230e6e90d1d6b4a10e61b287228d62cc907042c7863edb700b06678b9  claims_summary.md
```

## Results against the parent README

The parent README gives no tolerance, so the verdicts below are the second member's reading for the Team 10 lead and TSAI to confirm.

| Claim | Reference | This run | Verdict |
|---|---|---|---|
| 1. Hard mask vs bounded TIS | 1.0538% masked (159 of 15,088 tokens); cos(V_mask, V_all) 0.874724; cos(D_tis, D_none) 0.978866; rESS 0.997968; 10 mixed groups | 1.2230% masked (200 of 16,353); 0.900245; 0.980216; 0.997629; 11 mixed groups | Partly reproduced: about 1% masked and the mask rotates the gradient more than TIS, but cos(V_mask, V_all) differs by 0.026 |
| 2. Decode vs teacher-forced gap | reversed rows and half micro-batch give 98.2269% of the gap; top-1 flips 0.4108% (layer 0) to 2.0759% (layer 15); identical repeat 0 | 98.8654%; 0.4426% to 1.9086%; identical repeat 0 | Reproduced |
| 3. GSPO at clip_eps 4e-4, lr 5e-6 | clip binds on 75.5208% of 384 sequences; engine noise above 4e-4 on 90.1042%; g2/g1 0.251246 | binds on 73.4694% of 392; 90.5612%; g2/g1 0.202752 | Partly reproduced: both headline shares are within 2.1 points, g2/g1 is lower |
| 4. Held-out truncation at lr 5e-5 | base 468/512 (91.4063%); objective_v1 504/512 (98.4375%); dr_grpo 507/512 (99.0234%); GSPO 122/512 (23.8281%) | base 471/512 (91.9922%); objective_v1 256/512 (50.0000%); dr_grpo 512/512 (100%); GSPO 511/512 (99.8047%) | Not reproduced: GSPO did not lower truncation and objective_v1 did not reach 98.4% |

Claim 4 detail (reference in brackets): mean completion tokens base 188.6 (187.4), objective_v1 164.8 (190.8), dr_grpo 192.0 (191.6), GSPO 192.0 (119.2); strict pass@1 23.05% (24.61%), 17.97% (21.88%), 24.41% (24.41%), 19.34% (23.24%).

## Notes

- Claims 1 and 2 gave identical numbers in an earlier run of the same commit on the same card (200 of 16,353 masked tokens, cos 0.900245). The rerun below does not repeat that: see "Rerun at 34011768".
- Rollouts differ from the reference (16,353 vs 15,088 tokens in claim 1, 36,152 vs 36,274 in claim 2). The GPU-architecture effect described in the parent README may apply to claim 4. It was not tested here.
- Not tested: other GPU architectures, `--tier A`.
- The rerun at the re-landed commit `34011768` is in `rerun_34011768/` and described below.

## Rerun at 34011768 (3 Dec 2026)

Same toolkit, same seed, same card class, at the re-landed gate commit `34011768d9b10e51536785b3f64c49036eed8421` (repo clean, `source_dirty` false). The script blob is the same as in the first run; only the parent README differs. Two processes ran at the same time on one 48 GB card (peak reserved 18.383 GiB for claims 1 to 3, 18.357 GiB for claim 4):

| Part | Command | Real time | Output hashes (sha256) |
|---|---|---|---|
| Claims 1, 2, 3 | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --tier L --claims 1,2,3 --seed 1234` | 95 min 21 s (user 143 min 28 s, sys 25 min 59 s) | json `b53f78b1e2380fb8c7daec1ee9f174b34409fe607d04603a568a274490aa8583`, md `7e0f68660ca60e2e4e90961c34792ce143700be4ee197e21e8d29b866824dc42` |
| Claim 4 | same command with `--claims 4` | 338 min 6 s (user 396 min 13 s, sys 50 min 26 s) | json `fb2889d8dc2213d6fcf919cb58ece645f18b96ab645344bdd426bab5ff9c484e`, md `3691e624b14676bcf1c57920400fdcfd9657380b851fbdfa658e45e81cbad141` |

Last output lines of each part:

```
Completed tier L, seed 1234, claims 1,2,3.
Wrote claims_summary.json and claims_summary.md.
```

```
Arm D lr=5e-05 update 8/8: 3 mixed groups
Completed tier L, seed 1234, claims 4.
Wrote claims_summary.json and claims_summary.md.
```

### Against the first run

| Claim | First run | Rerun | Same? |
|---|---|---|---|
| 1 | 200 of 16,353 masked; cos(V_mask, V_all) 0.900245; cos(D_tis, D_none) 0.980216 | 200 of 16,353 masked; 0.900148; 0.980189 | Token counts equal, the two cosines differ in the fourth and fifth decimal |
| 2 | 98.8654%; flips 0.4426% to 1.9086%; identical repeat 0 | identical | Yes |
| 3 | 392 sequences; binds 73.4694%; noise above 4e-4 90.5612%; g2/g1 0.202752; 49 mixed groups | 448 sequences; binds 75.2232%; 88.8393%; g2/g1 0.230303; 56 mixed groups | No: another sample of rollouts |
| 4, base | 471/512 (91.9922%); pass@1 23.05% | identical | Yes |
| 4, objective_v1 | 256/512 (50.0000%); mean tokens 164.8; pass@1 17.97% | 314/512 (61.3281%); 169.8; 17.19% | No |
| 4, GSPO | 511/512 (99.8047%); 192.0; 19.34% | 512/512 (100%); 192.0; 18.95% | No |
| 4, dr_grpo | 512/512 (100%); 192.0; 24.41% | 400/512 (78.1250%); 179.4; 20.51% | No |

Verdicts do not change: claim 1 partly reproduced, claim 2 reproduced, claim 3 partly reproduced (g2/g1 0.230 against 0.251 in the reference, binding share 75.22% against 75.52%), claim 4 not reproduced (GSPO truncates 100% against 23.8% in the reference; objective_v1 61.3% against 98.4%).

### What this shows

- The base model's generation and measurement repeat exactly. Everything that trains or samples after a gradient step does not: the three trained arms of claim 4 move by 8 to 22 points of truncation between the two runs, and claim 3 draws a different number of sequences.
- So this card and this script are not bit-repeatable across runs. Claim 4's reference value of 23.8% for GSPO may be one draw of a noisy process; one seed cannot say. The cause was not tested.
- What differs between the two runs: two processes shared the card in the rerun (the first run had it alone), and the commit differs (script identical). The script sets only `torch.manual_seed`; it does not call `torch.use_deterministic_algorithms` or set `CUBLAS_WORKSPACE_CONFIG`, and the model loads with `experts_implementation="grouped_mm"`. These are candidate causes, not findings.
- Not tested here: a repeat on an idle card, deterministic mode, other GPU architectures, `--tier A`.

Files: `rerun_34011768/claims_1_2_3/` and `rerun_34011768/claim_4/` hold `claims_summary.json`, `claims_summary.md` and `run.log` of each part.

