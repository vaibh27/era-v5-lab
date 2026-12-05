Gates for `teams/05-architecture/results/dryrun2-1234`: **NO-GO**

| Gate | Result | Detail |
|---|---|---|
| Run health | PASS | 1221 training steps, all finite |
| Loss vs scaling-law prediction at 1B tokens | PENDING | no scaling-law fit yet (lead addition 9); the run has seen 8,365,665 real tokens |
| Resume test (Team 7) | PENDING | no Team 7 restart or restore result on the main-run config yet |
| Router evenness | FAIL | worst busiest expert 8.00x the even share (step 50, layer 5); passes only under 5x = 31.25% at 16 experts in every layer (exactly 5x fails); over the line at 24 layer-steps, steps 50 to 300; an expert with zero tokens after step 200 at 33 layer-steps (first: step 250, layer 7) |
| Evaluation pass at step 0 (Team 9) | PASS | step-0 check: mmlu 25.8 (chance band), milu_Hindi 21.0 (chance band), milu_Telugu 26.0 (chance band), milu_Tamil 23.0 (chance band), milu_Bengali 24.0 (chance band) |
| Tokens per second | PENDING | measured 2,299 real tokens/s (row fill 41.8%); measured idle share 24% (allowance 24%); rows not packed (fill under 90%), so this is not the main-run rate: measure the gate on a run with packed rows (#890); the token budget and the time budget are not set, so there is no floor yet |
| Team 9 holds: early quality, watcher lag (#931) | PENDING | no Team 9 verdict yet on early quality and watcher lag (#931) |

