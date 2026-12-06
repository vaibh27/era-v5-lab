#!/bin/bash
# Every run behind results/, in order: export, check_base, data, the untrained head A reference, heads B (2 seeds), Bh and
# A (lr 1e-3), the evals (fp32 on a local GPU as the primary acceptance, bf16 for timing), the fp32 CPU divergence check,
# the greedy repetition, the bare 2-token step timing, the load_head check, the report and the weights folder.
#
# Usage: TRAIN=<DCLM parquet> HELDOUT_DIR=<heldout_v1/data> TOKENIZER=<tokenizer.json> \
#        CHECKPOINT=<checkpoint.pt> MANIFEST=<manifest.json> [EXPECT_SHA=<G5 model hash>] [HEADS_OUT=<weights folder>] \
#        ./run_all.sh export|check_base|train|eval|package|extras [WORK_DIR]       (in this order)
#   export      checkpoint.pt -> model.safetensors -> the fp32 and bf16 Hugging Face ERNIE folders (A1 check inside)
#   check_base  the export against G5's own model (H1), writes results/export_check.json (needs the data from `train`)
#   train       data, data check, the untrained A, B (seeds 1234 and 1235), Bh, A (lr 1e-3)
#   eval        fp32 and bf16 evals, fp32 CPU divergence, the report
#   package     the weights folder (safetensors + cards + SHA256SUMS), provenance hashes, results/SHA256SUMS
#   extras      greedy repetition, bare 2-token step timing (3 runtimes), load_head check (needs the weights folder)
# python is the venv with transformers 4.57.6 (torch 2.15.0). results/base_info.json is assembled by hand from the hashes
# the export prints (checkpoint.pt, model.safetensors, both exports); package reads it. Wall times: about 32 min of training,
# 25 min of evaluation on a local GPU. RESULTS=<dir> redirects every output away from results/.
# Not run here: the bf16 divergence check behind the "rounding tie" reading of the 12 to 14 differing bf16 prompts.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../../../../.. && pwd)
W=${2:-${TMPDIR:-/tmp}/mtp_heads_dryrun2_work}
ERNIE_FP32=${ERNIE_FP32:-$W/ernie-fp32}
ERNIE_BF16=${ERNIE_BF16:-$W/ernie-bf16}
EXPECT_SHA=${EXPECT_SHA:-8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47}
HEADS_OUT=${HEADS_OUT:-$W/heads}
RESULTS=${RESULTS:-results}
PY="python -I mtp_heads_dryrun2.py"
mkdir -p "$W" "$RESULTS"
case "${1:?export|check_base|train|eval|package|extras}" in
export)
  : "${CHECKPOINT:?}" "${MANIFEST:?}" "${TOKENIZER:?}"
  python -I "$REPO/teams/12-quantization/scripts/export_dryrun2_checkpoint.py" --checkpoint "$CHECKPOINT" \
      --out "$W/model.safetensors" --expect-sha "$EXPECT_SHA" | tee "$RESULTS/step2_export_safetensors.log"
  for dt in fp32 bf16; do      # no --drop-head-bias: the head bias is part of the base's logits
    python -I "$REPO/teams/12-quantization/scripts/export_hf.py" --checkpoint "$W/model.safetensors" --out "$W/ernie-$dt" \
        --spec "$MANIFEST" --tokenizer "$TOKENIZER" --target ernie4_5_moe --dtype $dt --verify 16 | tee "$RESULTS/step2_export_hf_$dt.log"
    cp "$W/ernie-$dt/export_report.json" "$RESULTS/export_report_$dt.json"
  done
  ;;
check_base)
  : "${MANIFEST:?}"
  python -I check_base.py --state "$W/model.safetensors" --spec "$MANIFEST" --export "$ERNIE_FP32" --data "$W/data/data.npz" \
      --out "$RESULTS/export_check.json"
  ;;
train)
  : "${TRAIN:?}" "${HELDOUT_DIR:?}" "${TOKENIZER:?}"
  $PY prepare --tokenizer "$TOKENIZER" --train "$TRAIN" --heldout-jsonl "$HELDOUT_DIR/heldout_v1.jsonl" \
      --heldout-sources "$HELDOUT_DIR/heldout_v1_sources.jsonl" --out "$W/data"
  $PY data-check --train "$TRAIN" --heldout-jsonl "$HELDOUT_DIR/heldout_v1.jsonl" \
      --heldout-sources "$HELDOUT_DIR/heldout_v1_sources.jsonl" --data "$W/data" --out "$RESULTS/data_check.json"
  $PY train --model "$ERNIE_FP32" --data "$W/data" --arm A --seed 1234 --steps 0 --out "$W/A0"
  $PY train --model "$ERNIE_FP32" --data "$W/data" --arm B --seed 1234 --out "$W/B-1234"
  $PY train --model "$ERNIE_FP32" --data "$W/data" --arm Bh --seed 1234 --out "$W/Bh-1234"
  $PY train --model "$ERNIE_FP32" --data "$W/data" --arm A --seed 1234 --lr 1e-3 --out "$W/A-lr1e-3-1234"
  $PY train --model "$ERNIE_FP32" --data "$W/data" --arm B --seed 1235 --out "$W/B-1235"
  ;;
eval)
  for ck in A0 B-1234 Bh-1234 A-lr1e-3-1234 B-1235; do
    $PY eval --model "$ERNIE_FP32" --data "$W/data" --head "$W/$ck" --out "$RESULTS/$ck.eval.json"
  done
  # timing on a bf16 base (the head's own matrix stays fp32, as in #1076)
  for ck in B-1234 Bh-1234 A-lr1e-3-1234; do
    $PY eval --model "$ERNIE_BF16" --dtype bf16 --data "$W/data" --head "$W/$ck" --out "$RESULTS/$ck-bf16.eval.json"
  done
  $PY diverge --model "$ERNIE_FP32" --cpu --data "$W/data" --head "$W/B-1234" --out "$RESULTS/B-1234-fp32-cpu.diverge.json"
  $PY diverge --model "$ERNIE_FP32" --cpu --data "$W/data" --head "$W/A-lr1e-3-1234" --out "$RESULTS/A-lr1e-3-1234-fp32-cpu.diverge.json"
  $PY report "$RESULTS"/*.json
  ;;
package)
  $PY package --heads "$W/B-1234" "$W/Bh-1234" "$W/A-lr1e-3-1234" "$W/B-1235" --out "$HEADS_OUT" \
      --base-info "$RESULTS/base_info.json" --evals "$RESULTS"/*.eval.json "$RESULTS"/*.diverge.json
  python -I add_provenance.py --heads "$HEADS_OUT" --base-info "$RESULTS/base_info.json" --sums-copy "$RESULTS/weights_SHA256SUMS"
  (cd "$RESULTS" && LC_ALL=C ls | grep -v '^SHA256SUMS$' | xargs shasum -a 256 > SHA256SUMS)
  ;;
extras)
  python -I greedy_repetition.py --model "$ERNIE_FP32" --data "$W/data/data.npz" --out "$RESULTS/greedy_repetition.json"
  python -I time_check_step.py --model "$ERNIE_BF16" --data "$W/data/data.npz" --dtype bf16 --out "$RESULTS/time_check_bf16_gpu.json"
  python -I time_check_step.py --model "$ERNIE_FP32" --data "$W/data/data.npz" --dtype fp32 --cpu --out "$RESULTS/time_check_fp32_cpu.json"
  python -I time_check_step.py --model "$ERNIE_FP32" --data "$W/data/data.npz" --dtype fp32 --out "$RESULTS/time_check_fp32_gpu.json"
  { python -I load_head.py --model "$ERNIE_FP32" --head "$HEADS_OUT/dryrun2-1234-8d1600b2-headB-s1234" --data "$W/data/data.npz"
    python -I load_head.py --model "$ERNIE_FP32" --head "$HEADS_OUT/dryrun2-1234-8d1600b2-headA-s1234-lr0.001" --data "$W/data/data.npz"
  } | tee "$RESULTS/step7_load_head_check.log"
  ;;
esac
