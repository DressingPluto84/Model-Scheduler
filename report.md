# Results

The charts and summaries from the benchmark runs. The write-up of what they show is in [report.md](../report.md).

Each folder has a `summary.csv` (one row per run, policy and tier) and the charts drawn from it. The raw per-run reports aren't in git, but `scripts/matrix.py` can regenerate them.

## How the runs work

- The simulated GPUs are calibrated to one L40S running Qwen2.5-7B, bge-base and bge-reranker-v2-m3.
- Each matrix runs at about twice what the model can serve, so the scheduler actually has choices to make.
- The axes are burstiness (`-burst`), tenant skew (`-skew`) and request size, with three seeds per setting and 5 minutes per policy.
- SLOs: LLM first token within 2s, rerank within 2s, embed within 3s.

## Folders

| Folder | What it is |
|---|---|
| [`matrix/`](matrix/) | LLM, `fcfs` vs `eevdf` vs `drr`, no lag cap |
| [`matrix-timeout10/`](matrix-timeout10/) | Same, with a 10s client timeout |
| [`matrix-timeout10-w100k/`](matrix-timeout10-w100k/) | Same, at a 100000:1 weight |
| [`matrix-rerank/`](matrix-rerank/) | Rerank, `fcfs` vs `eevdf` vs `drr` |
| [`matrix-embed/`](matrix-embed/) | Embed, `fcfs` vs `eevdf` vs `drr` |
| [`matrix-rerank-cap/`](matrix-rerank-cap/) | Rerank, `fcfs` vs `eevdf` vs `drr`, with the lag cap |
| [`matrix-tsplit/`](matrix-tsplit/) | LLM, `eevdf`, `teevdf`, `split`, `tsplit` and `drr`, with the lag cap |
| [`matrix-rerank-tsplit/`](matrix-rerank-tsplit/) | Rerank, `split` and `tsplit` vs `drr` |
| [`matrix-embed-split/`](matrix-embed-split/) | Embed, `split` vs `drr` |
| [`l40s-first-runs/`](l40s-first-runs/) | The first runs on the real L40S |
| [`matrix-gpu4/`](matrix-gpu4/) | LLM on the L40S, `fcfs` vs `eevdf` vs `drr`, 4 settings |
| [`matrix-gpu4-sim/`](matrix-gpu4-sim/) | The simulator's prediction for the same 4 settings |
| [`matrix-gpu12/`](matrix-gpu12/) | LLM on the L40S, `tsplit` vs `drr`, 12 settings |
| [`matrix-gpu12-sim/`](matrix-gpu12-sim/) | The simulator's prediction for the same 12 settings |

## Reproducing

The current design against DRR:

```bash
python3 scripts/matrix.py run scratch/matrix-tsplit
```

The original matrices, with the old policies and no lag cap:

```bash
MATRIX_POLICIES=fcfs,eevdf,drr python3 scripts/matrix.py run scratch/matrix -lag-cap 0
```

Add `MATRIX_MODEL=rerank` or `MATRIX_MODEL=embed` for the other models, and see [deploy/runpod/README.md](../deploy/runpod/README.md) for the GPU runs.
