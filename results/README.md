# Results

Benchmarks comparing three scheduling policies on multi-tenant LLM and rerank
traffic:

- **fcfs**: first come, first served (baseline).
- **eevdf**: one EEVDF queue over all tenants, premium:free weights 5000:1
  unless noted.
- **drr**: deficit round robin with tiers in strict priority order.

Each folder holds the charts and a `summary.csv` (one row per run, policy and
tier). The raw per-run reports aren't in git; `scripts/matrix.py` regenerates
them from the same settings and seeds.

## How the runs work

- **Hardware model.** The simulated GPUs are calibrated to one L40S running
  Qwen2.5-7B, bge-base and bge-reranker-v2-m3 (see `deploy/runpod/profile.py`).
  At the two loads checked on the real GPU, the simulator matched its
  inter-token latency and per-tier token ratios.
- **Load.** Each matrix runs at about twice what its model can serve, so the
  scheduler's choice is actually tested. "Contested picks" in each chart title is
  the share of picks made while two or more tenants had requests waiting.
- **Axes.** Arrival burstiness (`-burst` 1 = Poisson, 2, 3) × tenant skew
  (`-skew` 0 = half heavy/half light, 1, 1.5 = Zipf) × request size. Three seeds
  per setting, 5 minutes per policy.
- **SLO.** LLM: first token within 2s (the part the scheduler controls).
  Rerank: finished within 2s. Embed: finished within 3s.
- **Reading the tables.** "eevdf better / tie / drr better" counts settings out
  of 27; a tie is within 5% (latency) or 5 points (SLO attainment).

Reproduce a matrix with, for example:

```bash
python3 scripts/matrix.py run results/matrix
```
```bash
MATRIX_MODEL=rerank python3 scripts/matrix.py run results/matrix-rerank
```
```bash
MATRIX_MODEL=embed python3 scripts/matrix.py run results/matrix-embed
```

## 1. LLM under heavy load — [`matrix/`](matrix/)

Prompt medians of 300, 1,000 and 2,000 tokens at 76 + 172, 40 + 90 and 26 + 58
premium + free tenants. About 90% of picks contested; no client timeout.

![LLM premium time to first token](matrix/llm-ttft-premium.png)

| Premium LLM | eevdf better / tie / drr better |
|---|---|
| Time to first token p50 | 17 / 10 / 0 |
| p99 | 0 / 2 / 25 |
| p99.9 | 0 / 1 / 26 |
| First token within 2s | 1 / 26 / 0 |
| **Free** first token within 2s | 15 / 12 / 0 |

EEVDF's premium p99 is a median 1.26×, 1.23× and 1.14× DRR's for the three
prompt sizes (up to 2.0×). FCFS gets 0–8% of premium requests a first token
within 2s.

**Finding:** both protect premium equally by SLO. DRR has the shorter premium
tail everywhere; EEVDF has a slightly faster median and serves free far better.

## 2. LLM with a 10s client timeout — [`matrix-timeout10/`](matrix-timeout10/), [`matrix-timeout10-w100k/`](matrix-timeout10-w100k/)

The same matrix, with clients giving up after 10s without a first token.

| Premium LLM | 5000:1 | 100000:1 |
|---|---|---|
| p50 | 13 / 14 / 0 | 14 / 13 / 0 |
| p99 | 2 / 17 / 8 | 3 / 16 / 8 |
| p99.9 | 0 / 19 / 8 | 0 / 19 / 8 |
| First token within 2s | 0 / 27 / 0 | 0 / 27 / 0 |
| **Free** first token within 2s | 20 / 7 / 0 | 18 / 9 / 0 |
| Premium requests timed out (all runs) | 2,798 vs 2,716 for drr | 2,774 vs 2,716 |

**Finding:** the timeout caps every slow request at 10s, which hides most of
DRR's tail advantage, so section 1 is the stricter test. Raising the weight
from 5000:1 to 100000:1 changes almost nothing: free reaches the GPU through
EEVDF's eligibility rule, not through its weight.

## 3. Rerank under heavy load — [`matrix-rerank/`](matrix-rerank/)

Rerank traffic only, 2–6, 4–16 and 16–32 documents per request at 350 + 788,
160 + 360 and 80 + 180 tenants. 52–100% of picks contested.

![Rerank premium latency](matrix-rerank/rerank-latency-premium.png)

| Rerank | eevdf better / tie / drr better |
|---|---|
| Premium p50 | 3 / 24 / 0 |
| Premium p99 | 0 / 5 / 22 |
| Premium p99.9 | 0 / 1 / 26 |
| Premium finished within 2s | 0 / 27 / 0 |
| Free finished within 2s | 12 / 15 / 0 |
| Free p50 | 21 / 6 / 0 |

EEVDF's premium p99 is a median 1.00×, 1.13× and 1.42× DRR's for the three
sizes (up to 2.7× at 16–32 documents).

**Finding:** DRR's tail advantage grows with job size, and is larger for rerank
than for the LLM. Large jobs push a tenant's vruntime far ahead and carry later
deadlines in EEVDF, while DRR's rotation bounds every tenant's wait.

## 4. Embed under heavy load — [`matrix-embed/`](matrix-embed/)

Embed traffic only, input medians of 200, 800 and 2,000 tokens at 1,600 +
3,600, 400 + 900 and 200 + 450 tenants. 100% of picks contested.

![Embed premium latency](matrix-embed/embed-latency-premium.png)

| Embed | eevdf better / tie / drr better |
|---|---|
| Premium p50 | 17 / 10 / 0 |
| Premium p99 | 0 / 1 / 26 |
| Premium p99.9 | 1 / 1 / 25 |
| Premium finished within 3s | 0 / 19 / 8 |
| Free finished within 3s | 6 / 21 / 0 |
| Free p50 | 26 / 1 / 0 |

EEVDF's premium p99 is a median 3.0×, 1.6× and 1.7× DRR's for the three sizes
(up to 32× at 200 tokens, burst 1, skew 1: 60s vs 1.9s).

**Finding:** the first matrix where EEVDF loses premium SLO attainment: 8
settings, all with skew, by up to 40 points (58% vs 78% within 3s at 200
tokens, burst 3, skew 1.5). The gap is largest for the smallest requests, the
opposite of rerank, so request size isn't the cause here; it points at skewed
heavy premium tenants whose vruntime runs ahead and who then wait.

## 5. Real GPU checks

- [`l40s-first-runs/`](l40s-first-runs/): the first runs on a RunPod L40S.
  `8p18f.txt` (8 premium + 18 free) never queued, so all policies matched;
  `64p144f.txt` saturated the LLM. Both were used to calibrate the simulator.
- [`matrix-gpu4/`](matrix-gpu4/) and [`matrix-gpu4-sim/`](matrix-gpu4-sim/): a
  4-setting LLM matrix (1,000-token prompts at 40 + 90, burst 1 and 3, skew 0
  and 1.5, one seed) on the L40S, next to the simulator's prediction.

  | Setting | Premium p99, eevdf / drr (L40S) | Ratio, L40S | Ratio, simulator | Premium within 2s, eevdf / drr (L40S) |
  |---|---|---|---|---|
  | Poisson, skew 0 | 25.7s / 22.5s | 1.14 | 1.20 | 22 / 10% |
  | Poisson, skew 1.5 | 102.9s / 67.2s | 1.53 | 0.99 | 14 / 8% |
  | Burst 3, skew 0 | 70.3s / 59.6s | 1.18 | 1.18 | 23 / 15% |
  | Burst 3, skew 1.5 | 94.0s / 87.2s | 1.08 | 1.16 | 9 / 6% |

  DRR has the shorter premium tail in all four settings on the real GPU, by up
  to 1.5× with skew. The real GPU was far more overloaded than predicted
  (premium p99 2–13× the simulator's): the simulator was calibrated with
  300-token prompts and underestimates long prompts.

## Takeaways

- Under heavy load, EEVDF at a high premium weight matches DRR on premium SLO
  attainment for the LLM and rerank.
- DRR consistently has the shorter premium tail (p99, p99.9), most of all for
  large rerank jobs and for small embed jobs with skew.
- Embed with tenant skew is the one case where EEVDF also loses premium SLO
  attainment.
- EEVDF consistently gives free tenants more service and premium a slightly
  faster median.
- FCFS fails premium under load in every setting.
