#!/bin/bash
# this box's docker daemon refuses --memory-swap equal to --memory: pass -1 for it, every other argument unchanged
args=(); prev=""
for a in "$@"; do
  if [ "$prev" = "--memory-swap" ]; then a="-1"; fi
  args+=("$a"); prev="$a"
done
exec /usr/local/bin/docker "${args[@]}"
