# Quantization chain, one GPU (1 GPU, 15 GB)

Checkpoint tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; eval `standin-v0 (mmlu100+gsm8k100, seed 0)`, 200 items; context 2048.

| Format | File | Size (GB) | Score | Generation tokens/s | GGUF sha256 |
|---|---|---|---|---|---|
| bf16 | g12-dryrun2-inputs-10e2f017-bf16.gguf | 0.61 | 0.055 | 311.7 | `11f46281b5e30b9d3d8ff6c6ba5a259d938cc040321a4eb0b1caf58aa9f2e2c2` |
| Q8_0 | g12-dryrun2-inputs-10e2f017-Q8_0.gguf | 0.32 | 0.06 | 593.6 | `6bdb944c9672d14e6619b2d53b551f8c89884d5b19c680948e71ca9f7d360669` |
| Q6_K | g12-dryrun2-inputs-10e2f017-Q6_K.gguf | 0.27 | 0.07 | 621.0 | `7a504a1d17c5484081eebce58b44f511fb0eab705ca3b417070d45e933b55fae` |
| Q5_K_M | g12-dryrun2-inputs-10e2f017-Q5_K_M.gguf | 0.24 | 0.065 | 632.7 | `b929fe1ef5651e1f388e5c05798391b965fe268709261e298d6dd1c13ca83c04` |
| Q4_K_M | g12-dryrun2-inputs-10e2f017-Q4_K_M.gguf | 0.22 | 0.065 | 634.3 | `f0853634e45950ab662254b23f3009d404c562aa7679ac37b39690ead79f4383` |
| Q3_K_M | g12-dryrun2-inputs-10e2f017-Q3_K_M.gguf | 0.19 | 0.07 | 627.7 | `9c4d234b2657f79112d5ed22ade9d3d10d80d2b08d413a4ea00b39e368358c0b` |
| Q2_K | g12-dryrun2-inputs-10e2f017-Q2_K.gguf | 0.16 | 0.055 | 634.4 | `6830f08f4b42cee52768a3c711c4977aaf104be3e5bdf747a431118fcddc713e` |

Native model against each GGUF, held-out ids (53,566 tokens, 454,013 bytes); native 1.9507 bits per byte.

| Format | bits per byte | Gap to native | Gap to bf16 GGUF | Top-1 vs native | Mean KL (nats) |
|---|---|---|---|---|---|
| bf16 | 1.9505 | -0.0002 | +0.0000 | 0.9684 | 0.00786 |
| Q8_0 | 1.9505 | -0.0002 | -0.0000 | 0.9652 | 0.00793 |
| Q6_K | 1.9491 | -0.0016 | -0.0014 | 0.9633 | 0.00817 |
| Q5_K_M | 1.9487 | -0.0020 | -0.0018 | 0.9539 | 0.0096 |
| Q4_K_M | 1.9522 | +0.0014 | +0.0016 | 0.953 | 0.0124 |
| Q3_K_M | 1.9448 | -0.0060 | -0.0057 | 0.9445 | 0.01711 |
| Q2_K | 1.9395 | -0.0112 | -0.0110 | 0.9055 | 0.04442 |

minibench_v1 (Team 9, `minibench_gguf.py`), one file per format: `mini/Q4_K_M/minibench.continuous.json`, `mini/Q5_K_M/minibench.continuous.json`, `mini/Q6_K/minibench.continuous.json`, `mini/Q8_0/minibench.continuous.json`, `mini/bf16/minibench.continuous.json`

| Format | Status |
|---|---|
| W8A16 (vLLM) | needs GPU run (CUDA, separate run) |
