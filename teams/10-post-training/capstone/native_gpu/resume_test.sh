#!/bin/bash
# resume_test.sh: run A uninterrupted; run B killed (SIGKILL) right after step 1's state is committed, then run again with the same command.
# State files are hard-linked into keep*/ as they appear (the job deletes its own at the end), only to compare them afterwards.
export PATH=$HOME/gpu_work/bin:$PATH
cd ~/gpu_work
PY=~/v5bench/.venv-fresh/bin/python
ARGS="--duplicate-rows $HOME/gpu_work/duplicate_rows.tsv --pos-dim 32 --max-truncated 1.0 --tricks-limit 2 --min-mixed 2"
keep() {  # keep OUTDIR KEEPDIR : hard-link states until a stop file appears
  mkdir -p $2
  while [ ! -e $2/.stop ]; do
    for f in $1/rl_state/state.step*.pt; do [ -e "$f" ] && [ ! -e "$2/$(basename $f)" ] && ln "$f" "$2/$(basename $f)" 2>/dev/null; done
    sleep 0.3
  done
}
rm -rf outA2 outB keepA2 keepB resume_done
# ---- A: uninterrupted
keep outA2 keepA2 & KA=$!
$PY run_rl.py outA2 $ARGS > outA2.log 2>&1
touch keepA2/.stop; wait $KA
# ---- B: kill after step 1 is committed
keep outB keepB & KB=$!
$PY run_rl.py outB $ARGS > outB1.log 2>&1 &
PB=$!
until [ -e keepB/state.step000001.pt ] && grep -q '"step": 1' outB/rl/metrics.jsonl 2>/dev/null; do sleep 0.2; kill -0 $PB 2>/dev/null || break; done
kill -9 $PB 2>/dev/null; wait $PB 2>/dev/null
echo "killed pid $PB after step 1 at $(date +%s)" > resume_kill.txt
sleep 3
$PY run_rl.py outB $ARGS > outB2.log 2>&1
touch keepB/.stop; wait $KB
touch resume_done
