#!/usr/bin/env bash
# Runs the small LLM matrix (scripts/matrix.py, MATRIX_GRID=gpu4) against the
# vLLM servers, one run at a time: 1000-token prompts at 40 premium + 90 free,
# burst 1 and 3 x skew 0 and 1.5, fcfs vs eevdf vs drr, 5 minutes per policy
# (about 65 minutes). Results go to $RESULTS_DIR/matrix-gpu4; copy summary.csv
# back and run `python3 scripts/matrix.py plot <dir>` locally for the charts.
# Extra arguments go to every bench run. Rerunning skips finished settings.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_DIR"
MATRIX_GRID=gpu4 MATRIX_WORKERS=1 "$VENV/bin/python" scripts/matrix.py run "$RESULTS_DIR/matrix-gpu4" \
  -backend vllm "${VLLM_FLAGS[@]}" "$@"
