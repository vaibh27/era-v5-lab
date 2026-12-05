# Run evidence

Each row comes from the saved arm JSON. Evaluation used the same ordered cohort of 64 problems and four completions per problem. Evaluation time excludes training.

| Arm | Seed | Batches | Optimizer updates | Pass@1 | Pass@4 | Pass | Parse | Runtime | Wrong | Timeout | Eval s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1234 | 0 | 0 | 1.56% | 4.69% | 4 | 184 | 39 | 28 | 1 | 54.73 | n/a |
| S15_BF16_Dyn | 1234 | 12 | 12 | 8.20% | 18.75% | 21 | 4 | 62 | 164 | 5 | 58.36 | 76.19 |
| S15_W8_All | 1234 | 12 | 6 | 6.25% | 17.19% | 16 | 10 | 80 | 142 | 8 | 62.19 | 100.35 |
| S15_W8_NoGate_NoShared_R3 | 1234 | 12 | 12 | 5.08% | 12.50% | 13 | 5 | 112 | 121 | 5 | 60.63 | 100.35 |
| S15_BF16_R3 | 1234 | 12 | 6 | 0.39% | 1.56% | 1 | 128 | 28 | 97 | 2 | 54.02 | 76.19 |
| S15_W8_NoGate_R3 | 1234 | 12 | 12 | 2.34% | 6.25% | 6 | 111 | 84 | 54 | 1 | 55.51 | 100.35 |
| Base_s4242 | 4242 | 0 | 0 | 1.95% | 6.25% | 5 | 180 | 33 | 37 | 1 | 53.24 | n/a |
| S15B_W8_NoGate_NoShared_Dyn | 1234 | 12 | 12 | 8.20% | 18.75% | 21 | 10 | 80 | 144 | 1 | 56.98 | 100.35 |
| S15B_BF16_Dyn_s4242 | 4242 | 12 | 10 | 6.64% | 15.62% | 17 | 19 | 129 | 88 | 3 | 56.65 | 100.35 |
| S15B_BF16_R3_s4242 | 4242 | 12 | 6 | 5.86% | 12.50% | 15 | 45 | 31 | 162 | 3 | 55.84 | 100.35 |

On the 12 matched training batches at seed 1234, BF16 Dynamic received mixed rewards in six batches (eight groups) and BF16 R3-idx in three (three groups). At seed 4242, five Dynamic batches and three replay batches contributed updates, with only batch 3 active in both. Each active batch supplied two optimizer steps. This comparison measures the whole training recipe, including the reward signal it generated.

Peak allocations are process-local. The runner retained frozen fake-quantized tensors across arms, including during the two subsequent BF16 arms in the follow-up. The peak columns cannot establish isolated BF16 memory requirements.
