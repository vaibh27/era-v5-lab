#!/bin/bash
# Design task 4 screen on a Kaggle notebook with two GPUs (Internet on). The whole notebook is one cell:
#
#   !git clone -q -b ke2-task4-arch49m https://github.com/dattatreyamanjunath/era-v5-lab.git /tmp/repo \
#       && bash /tmp/repo/teams/04-ke2/src/arch49m/kaggle_screen.sh
#
# Run it with "Save Version > Save & Run All" so it keeps going without the browser (Kaggle stops a session at 12 h).
# Steps: inputs (tokenizer, training text) -> 30-step timing of the fold and gather heads, one per GPU -> the head that
# is at least 1.5x faster per step (fold, else gather) -> the screen queue on both GPUs, pulling new commits before each
# launch so arms pushed later (n-gram, depth attention, MTP) join the queue. Everything lands in /kaggle/working.
# Env: EVAL_BATCH_TOKENS (required; train_week2 held-out scoring budget, no default),
# QUEUE (arm:seed,... ; default: every arm at 1234 then 1235), HEAD (skip the timing and use this head),
# OUT (default /kaggle/working; on Colab e.g. /content/out), GPUS (default 0,1; on a one-GPU Colab: 0).
# On one GPU the two timing runs go one after the other.
set -euo pipefail
REPO=/tmp/repo
OUT=${OUT:-/kaggle/working}
GPUS=${GPUS:-0,1}
mkdir -p "$OUT"
cd "$REPO"
exec > >(tee -a "$OUT/kaggle_screen.log") 2>&1
echo "== $(date -u +%FT%TZ) commit $(git rev-parse HEAD)"
python - <<'EOF'
import torch, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "gpus", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
EOF
pip install -q pyyaml tokenizers >/dev/null 2>&1 || true

echo "== tokenizer (Team 3 release README)"
TOK=teams/03-tokenizer/release/tokenizer.json
[ -f "$TOK" ] || curl -sSL -o "$TOK" 'https://drive.usercontent.google.com/download?id=1CoAWJ18ujjnDY3_wdQNO1-2fB_9jUCbI&export=download&confirm=t'
echo "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b  $TOK" | sha256sum -c -

echo "== training text: Team 3's public stand-in (the #1098 screen's text)"
TRAIN=/tmp/train_public.jsonl
[ -f "$TRAIN" ] || python teams/04-ke2/src/units/public_text.py --work /tmp/public --out "$TRAIN" --total-mb 200 \
    --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl
sha256sum "$TRAIN" | tee "$OUT/train_public.sha256"

: "${EVAL_BATCH_TOKENS:?set EVAL_BATCH_TOKENS (train_week2 held-out scoring budget; no default)}"
SCREEN="python teams/04-ke2/src/arch49m/screen_arch.py --train-data $TRAIN --tokenizer $TOK --eval-batch-tokens $EVAL_BATCH_TOKENS"
if [ -z "${HEAD:-}" ]; then
  echo "== timing: 30 steps of base with the fold head and with the gather head"
  if [ "$GPUS" = "0" ]; then
    $SCREEN --out "$OUT/timing-fold" --gpus 0 --head fold --queue base:1234 --timing-steps 30 --poll-s 10
    $SCREEN --out "$OUT/timing-gather" --gpus 0 --head gather --queue base:1234 --timing-steps 30 --poll-s 10
  else
    $SCREEN --out "$OUT/timing-fold" --gpus 0 --head fold --queue base:1234 --timing-steps 30 --poll-s 10 &
    $SCREEN --out "$OUT/timing-gather" --gpus 1 --head gather --queue base:1234 --timing-steps 30 --poll-s 10 &
    wait
  fi
  HEAD=$(python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
s = {h: json.loads((out / f"timing-{h}" / "screen.json").read_text())["runs"]["base:1234"]["summary"]["s_per_step_median"]
     for h in ("fold", "gather")}
head = "fold" if s["fold"] and s["gather"] and s["gather"] / s["fold"] >= 1.5 else "gather"
print(f"timing s/step fold {s['fold']:.2f} gather {s['gather']:.2f} -> {head}", file=sys.stderr)
print(head)
EOF
)
fi
echo "== screen, head $HEAD"
$SCREEN --out "$OUT/arch49m" --gpus "$GPUS" --head "$HEAD" --git-pull ${QUEUE:+--queue "$QUEUE"}
echo "== done $(date -u +%FT%TZ)"
cat "$OUT/arch49m/screen.md"
