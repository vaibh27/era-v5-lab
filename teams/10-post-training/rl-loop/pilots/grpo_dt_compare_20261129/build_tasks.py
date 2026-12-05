"""Team 1's RL math pool v1 (exact-number rows) -> rl-loop math tasks {id, problem, answer} + a fixed split.

    python build_tasks.py <rl_math_pool_v1.parquet> <out_dir> [--heldout 256]

Held-out = the `heldout` rows with the smallest sha256(doc_id); train = every other exact-number row.
Prints counts and the sha256 of each output file (no problem text).
"""
import argparse, hashlib, json
from pathlib import Path
import pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument('parquet'); ap.add_argument('out'); ap.add_argument('--heldout', type=int, default=256)
a = ap.parse_args()
t = pq.read_table(a.parquet, columns=['doc_id', 'question', 'answer', 'answer_type']).to_pylist()
rows = [r for r in t if r['answer_type'] == 'number']
ids = sorted((hashlib.sha256(r['doc_id'].encode()).hexdigest(), r['doc_id']) for r in rows)
held = {d for _, d in ids[:a.heldout]}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with open(out / 'math_tasks.jsonl', 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps({'id': r['doc_id'], 'problem': r['question'], 'answer': r['answer']}, ensure_ascii=False) + '\n')
(out / 'heldout_ids.txt').write_text(''.join(d + '\n' for _, d in ids[:a.heldout]))
(out / 'train_ids.txt').write_text(''.join(d + '\n' for _, d in ids[a.heldout:]))
print(f'{len(t):,} pool rows; {len(rows):,} exact-number rows; train {len(rows) - len(held):,}, held-out {len(held):,}')
for n in ('math_tasks.jsonl', 'train_ids.txt', 'heldout_ids.txt'):
    print(n, hashlib.sha256((out / n).read_bytes()).hexdigest())
