#!/usr/bin/env bash
# Runs an LLM matrix (scripts/matrix.py) against the vLLM servers, one run at
# a time, 5 minutes per policy. MATRIX_GRID picks the grid (default gpu4:
# 1000-token prompts at 40 premium + 90 free, burst 1 and 3 x skew 0 and 1.5;
# gpu12 adds 300- and 2000-token prompts). MATRIX_POLICIES and
# MATRIX_KEEP_SAMPLES pass through, e.g.
#   MATRIX_GRID=gpu12 MATRIX_POLICIES=tsplit,drr MATRIX_KEEP_SAMPLES=1 \
#     deploy/runpod/run-matrix.sh -lag-cap 2
# Results go to $RESULTS_DIR/matrix-$MATRIX_GRID; copy the folder back and run
# `python3 scripts/matrix.py plot <dir>` locally for the charts. Extra
# arguments go to every bench run. Rerunning skips finished settings.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_DIR"
export MATRIX_GRID="${MATRIX_GRID:-gpu4}"
MATRIX_WORKERS=1 "$VENV/bin/python" scripts/matrix.py run "$RESULTS_DIR/matrix-$MATRIX_GRID" \
  -backend vllm "${VLLM_FLAGS[@]}" "$@"
