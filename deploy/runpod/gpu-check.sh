#!/usr/bin/env bash
# Records the GPU's power limit, clocks and throttle reasons, and warns when a
# GPU's power limit is below its default. Some hosts cap the GPU (one L40S ran
# at 262 W instead of 350 W, about half clock speed and ~30% less throughput),
# which makes results incomparable with runs on an uncapped GPU.
#   deploy/runpod/gpu-check.sh [file]   # also appends the report to file
# GPU_CHECK_STRICT=1 exits non-zero on a capped GPU instead of just warning.
set -uo pipefail

report() {
  echo "== GPU check $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  nvidia-smi --query-gpu=index,name,driver_version,power.limit,power.default_limit,power.draw,clocks.sm,clocks.max.sm,temperature.gpu \
    --format=csv
  # The full sections include the active throttle reasons (e.g. SW Power Cap).
  nvidia-smi -q -d POWER,PERFORMANCE | grep -E "^GPU |Power Limit|Power Draw|Active|Not Active" || true
}

out=$(report 2>&1)
echo "$out"
if [ $# -ge 1 ]; then
  mkdir -p "$(dirname "$1")"
  echo "$out" >> "$1"
  echo >> "$1"
fi

capped=0
while IFS=', ' read -r idx limit default; do
  if awk -v l="$limit" -v d="$default" 'BEGIN { exit !(l + 0 < d - 1) }'; then
    echo "WARNING: GPU $idx power limit is ${limit} W, below its default ${default} W." \
      "Results won't be comparable with runs on an uncapped GPU." >&2
    [ $# -ge 1 ] && echo "WARNING: GPU $idx power-capped at ${limit} W (default ${default} W)" >> "$1"
    capped=1
  fi
done < <(nvidia-smi --query-gpu=index,power.limit,power.default_limit --format=csv,noheader,nounits)

if [ "$capped" = 1 ] && [ "${GPU_CHECK_STRICT:-0}" = 1 ]; then
  exit 1
fi
exit 0
