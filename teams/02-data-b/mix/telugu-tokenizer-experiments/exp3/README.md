# Does refreshing the Telugu vocabulary help on later politics articles?

Replacing 32 Telugu entries saved 38 tokens on 22 later politics articles, but raised bits per byte (BPB) on both seeds. Keep Hybrid128 fixed for this adaptation budget. The original frozen p1536 versus Hybrid128 result remains inconclusive.

| Continuation setup | Value |
|---|---|
| Arms | Frozen p1536, static Hybrid128, and Hybrid128 with 32 of its 128 Telugu slots replaced once |
| Model | 131,072 vocabulary entries, 71,682,816 parameters, 12 layers, width 384, 6 attention heads, context 256, tied dense output |
| Starting point | 100M inherited targets per seed. Frozen saw 110,041 complete pretraining documents and Hybrid128 saw 110,381. Both Hybrid arms share a parent checkpoint within each seed. |
| New training | Two passes over excerpts from 100 politics articles, 302,138 UTF-8 bytes per arm. New tokens were chosen from training articles. Their embeddings start at the mean of their former pieces. |
| Training settings | AdamW reset for every arm, learning rate 0.00003, 76 updates, zero skipped. Float16 autocast on a 16 GB cloud GPU with float32 scoring. |

## Results

Lower BPB is better. Each row scores identical UTF-8 bytes with shared passage boundaries.

| Evaluation | Seed | Frozen | Static Hybrid128 | Adaptive | Scored bytes |
|---|---:|---:|---:|---:|---:|
| Politics | 1010 | 0.619290 | 0.619300 | 0.627391 | 31,960 |
| Politics | 2026 | 0.620071 | 0.619403 | 0.628730 | 31,960 |
| General Telugu | 1010 | 0.668385 | 0.668364 | 0.670452 | 111,751 |
| General Telugu | 2026 | 0.670077 | 0.668307 | 0.670097 | 111,751 |
| Original 600 documents | 1010 | 0.569060 | 0.568572 | 0.571344 | 4,211,771 |
| Original 600 documents | 2026 | 0.568236 | 0.566907 | 0.569608 | 4,211,771 |

On politics, static Hybrid128 scored 3,435 tokens and adaptive scored 3,397. Adaptive cost 0.008709 mean BPB. On the 80 general articles its 0.001939 mean regression narrowly met the preset 0.002 tolerance, but the document-bootstrap interval extended to 0.002905. The required topic gain failed on both seeds.

## Check or rerun

From this directory, run the following command to recompute every BPB from per-document bits and bytes, using only Python's standard library.

```sh
python3 - <<'PY'
import csv, json, math
from pathlib import Path

runs = json.loads(Path("continuation-results.json").read_bytes())["runs"]
with open("scores.csv", newline="") as handle:
    for row in csv.DictReader(handle):
        run = next(r for r in runs if r["arm"] == row["arm"] and r["seed"] == int(row["seed"]))
        docs = run["evaluation"][row["split"]]["documents"].values()
        bits, size, tokens = map(sum, zip(*docs))
        assert (size, tokens) == (int(row["bytes"]), int(row["tokens"]))
        assert math.isclose(bits / size, float(row["bpb"]), abs_tol=1e-10)
        print(row["split"], row["seed"], row["arm"], round(bits / size, 6))
PY
```

For a GPU rerun, open [run.ipynb](run.ipynb) on Kaggle with two 16 GB cloud GPUs and attach both notebook outputs listed in [kernel-metadata.json](kernel-metadata.json). Access to the original checkpoints and packed training streams is required. The notebook verifies their inputs and excludes secondary evaluation passages shorter than 16 base tokens or sharing 16 consecutive IDs with either parent training stream. The reference set retains its original preparation policy.

[Per-score counts, tokenizer hashes, evaluation hashes and cut hashes](scores.csv) · [Training time, throughput and peak GPU memory](training.csv) · [Paired document-bootstrap intervals](paired-comparisons.csv) · [Raw results](continuation-results.json)
