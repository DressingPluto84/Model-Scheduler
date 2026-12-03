# Results

The charts and summaries from the benchmark runs are in [results/](results/). Each folder has a `summary.csv` (one row per run, policy and tier) and the charts drawn from it. The raw per-run reports aren't in git, but `scripts/matrix.py` can regenerate them.

## How the runs work

- The simulated GPUs are calibrated to one L40S running Qwen2.5-7B, bge-base and bge-reranker-v2-m3.
- Each matrix runs at about twice what the model can serve, so the scheduler actually has choices to make.
- The axes are burstiness (`-burst`), tenant skew (`-skew`) and request size, with three seeds per setting and 5 minutes per policy.
- SLOs: LLM first token within 2s, rerank within 2s, embed within 3s.

## Folders

| Folder | What it is |
|---|---|
| [`matrix-tsplit/`](results/matrix-tsplit/) | LLM, `eevdf`, `teevdf`, `split`, `tsplit` and `drr`, with the lag cap |
| [`matrix-rerank-tsplit/`](results/matrix-rerank-tsplit/) | Rerank, `split` and `tsplit` vs `drr` |
| [`matrix-embed-split/`](results/matrix-embed-split/) | Embed, `split` vs `drr` |
| [`matrix-gpu12/`](results/matrix-gpu12/) | LLM on the L40S, `tsplit` vs `drr`, 12 settings |
| [`matrix-gpu12-sim/`](results/matrix-gpu12-sim/) | The simulator's prediction for the same 12 settings |

## Reproducing

The current design against DRR:

```bash
python3 scripts/matrix.py run scratch/matrix-tsplit
```

Add `MATRIX_MODEL=rerank` or `MATRIX_MODEL=embed` for the other models, and see [deploy/runpod/README.md](deploy/runpod/README.md) for the GPU runs.
