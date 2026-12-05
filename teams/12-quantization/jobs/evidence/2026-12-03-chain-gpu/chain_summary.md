# Quantization chain, one GPU (1 GPU, 15 GB)

Checkpoint tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`; eval `standin-v0 (mmlu100+gsm8k100, seed 0)`, 200 items; context 2048.

| Format | File | Size (GB) | Score | Generation tokens/s | GGUF sha256 |
|---|---|---|---|---|---|
| bf16 | g12-dryrun2-inputs-10e2f017-bf16.gguf | 0.61 | 0.0 | 320.3 | `5ab320920994afcdd925ae1d5eaed53accf84efdb87fbbaf145009f422f32e9a` |
| Q8_0 | g12-dryrun2-inputs-10e2f017-Q8_0.gguf | 0.32 | 0.0 | 597.5 | `4013e7e296680bfd2ec3b22c8d77ac5a3eaf0f307bd4c7d73b830f1711ac2a6f` |
| Q6_K | g12-dryrun2-inputs-10e2f017-Q6_K.gguf | 0.27 | 0.0 | 615.8 | `e8994bbddc95464dcd75d190dfe5246f71ff38dae62ced9621cf3f5e47fbb9d0` |
| Q5_K_M | g12-dryrun2-inputs-10e2f017-Q5_K_M.gguf | 0.24 | 0.0 | 630.2 | `6463a4f258058cd0e6eb19bd8b2b12d103fef31034e9c3f2d350799178305951` |
| Q4_K_M | g12-dryrun2-inputs-10e2f017-Q4_K_M.gguf | 0.22 | 0.0 | 635.4 | `3caf5ea1b4e8bf416483b930a2f33e87a8aa35fd20e7479befdde38e701b0563` |

| Format | Status |
|---|---|
| W8A16 (vLLM) | needs GPU run (CUDA, separate run) |
