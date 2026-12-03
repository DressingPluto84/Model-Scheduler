# Results

Benchmarks comparing scheduling policies on multi-tenant LLM, rerank and embed
traffic:

- **fcfs**: first come, first served (baseline).
- **eevdf**: one EEVDF queue over all tenants, premium:free weights 5000:1
  unless noted, no lag cap unless noted.
- **split**: one EEVDF per tier, premium in strict priority, lag cap 2.
- **tsplit**: `split` with one tree node per tenant (FIFO per tenant). The
  chosen design and the default.
- **drr**: deficit round robin with tiers in strict priority order (the main
  baseline).

Sections 1–5 compare the original single-queue EEVDF with DRR. Section 6 is how
the design moved from there to `tsplit`, and section 7 is `tsplit` on the real
GPU.

Each folder holds the charts and a `summary.csv` (one row per run, policy and
tier). The raw per-run reports aren't in git; `scripts/matrix.py` regenerates
them from the same settings and seeds.

## How the runs work

- **Hardware model.** The simulated GPUs are calibrated to one L40S running
  Qwen2.5-7B, bge-base and bge-reranker-v2-m3 (see `deploy/runpod/profile.py`).
  At the two loads checked on the real GPU, the simulator matched its
  inter-token latency and per-tier token ratios. At heavier loads and longer
  prompts it is optimistic (sections 5 and 7).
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

The matrix now compares `tsplit,drr` with a lag cap of 2 by default. Reproduce
the original matrices (sections 1–4) with the old policies and no cap, for
example:

```bash
MATRIX_POLICIES=fcfs,eevdf,drr python3 scripts/matrix.py run scratch/matrix -lag-cap 0
```
```bash
MATRIX_MODEL=rerank MATRIX_POLICIES=fcfs,eevdf,drr python3 scripts/matrix.py run scratch/matrix-rerank -lag-cap 0
```
```bash
MATRIX_MODEL=embed MATRIX_POLICIES=fcfs,eevdf,drr python3 scripts/matrix.py run scratch/matrix-embed -lag-cap 0
```

Run the current design against DRR:

```bash
python3 scripts/matrix.py run scratch/matrix-tsplit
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

## 6. From EEVDF to tsplit (simulator) — [`matrix-tsplit/`](matrix-tsplit/), [`matrix-rerank-cap/`](matrix-rerank-cap/), [`matrix-rerank-tsplit/`](matrix-rerank-tsplit/), [`matrix-embed-split/`](matrix-embed-split/)

The same 27-setting matrices, three seeds each. Every column is that policy
against DRR in the same runs: better / tie / worse, then the median premium p99
ratio for the three sizes.

| LLM vs DRR | eevdf | eevdf + lag cap | teevdf + cap | split + cap | **tsplit + cap** |
|---|---|---|---|---|---|
| Premium p50 | 17 / 10 / 0 | 14 / 13 / 0 | 9 / 18 / 0 | 19 / 8 / 0 | **17 / 10 / 0** |
| Premium p99 | 0 / 2 / 25 | 1 / 8 / 18 | 1 / 8 / 18 | 0 / 11 / 16 | **0 / 17 / 10** |
| Premium p99.9 | 0 / 1 / 26 | 0 / 6 / 21 | 0 / 6 / 21 | 1 / 10 / 16 | **1 / 16 / 10** |
| Premium first token within 2s | 1 / 26 / 0 | 0 / 27 / 0 | 0 / 27 / 0 | 5 / 22 / 0 | **2 / 25 / 0** |
| Free first token within 2s | 15 / 12 / 0 | 20 / 7 / 0 | 19 / 8 / 0 | 9 / 18 / 0 | **8 / 19 / 0** |
| Premium p99 ratio (300 / 1,000 / 2,000) | 1.26 / 1.23 / 1.14 | 1.33 / 1.17 / 1.04 | 1.22 / 1.12 / 1.06 | 1.07 / 1.06 / 1.05 | **1.02 / 1.03 / 1.05** |

The `eevdf` column is section 1's runs; the others are one later set of runs
([`matrix-tsplit/`](matrix-tsplit/), all five policies with the lag cap).

![LLM premium time to first token, all policies](matrix-tsplit/llm-ttft-premium.png)

The rerank columns come from section 3's runs, [`matrix-rerank-cap/`](matrix-rerank-cap/)
and [`matrix-rerank-tsplit/`](matrix-rerank-tsplit/); embed from section 4's and
[`matrix-embed-split/`](matrix-embed-split/).

| Rerank vs DRR | eevdf | eevdf + cap | split + cap | **tsplit + cap** |
|---|---|---|---|---|
| Premium p50 | 3 / 24 / 0 | 0 / 19 / 8 | 4 / 23 / 0 | **3 / 24 / 0** |
| Premium p99 | 0 / 5 / 22 | 2 / 9 / 16 | 2 / 11 / 14 | **2 / 11 / 14** |
| Premium p99.9 | 0 / 1 / 26 | 0 / 9 / 18 | 0 / 13 / 14 | **0 / 14 / 13** |
| Free finished within 2s | 12 / 15 / 0 | 15 / 12 / 0 | 7 / 20 / 0 | **7 / 20 / 0** |
| Premium p99 ratio (2–6 / 4–16 / 16–32 docs) | 1.00 / 1.13 / 1.42 | 1.00 / 1.20 / 1.18 | 1.00 / 1.08 / 1.14 | **0.99 / 1.08 / 1.14** |

| Embed vs DRR | eevdf | **split + cap** |
|---|---|---|
| Premium p50 | 17 / 10 / 0 | **21 / 6 / 0** |
| Premium p99 | 0 / 1 / 26 | **2 / 6 / 19** |
| Premium p99.9 | 1 / 1 / 25 | **2 / 8 / 17** |
| Premium finished within 3s | 0 / 19 / 8 | **2 / 25 / 0** |
| Premium p99 ratio (200 / 800 / 2,000 tokens) | 3.03 / 1.62 / 1.70 | **1.14 / 1.09 / 1.06** |

Embed hasn't been run with `tsplit`; `split` and `tsplit` pick the same
requests apart from cancellations, which embed doesn't have.

**What each step fixed:**

- **The cause.** Per-request samples showed EEVDF's premium tail is tenants
  already ahead of their share, not large requests. Eligibility is absolute: a
  tenant a few hundred tokens ahead waits in places DRR's rotation would have
  come back to it.
- **Lag cap** (Linux's: vruntime kept within 2 × the arriving request of the
  eligibility line). Shortens the rerank tail and gives free much more service;
  small LLM gain.
- **Split per tier** (premium in strict priority, each tier's eligibility over
  its own tenants). The big step: free tenants no longer move premium's
  eligibility line, and LLM premium p99 drops to about 1.05× DRR's. It also
  fixes embed's SLO losses.
- **Tenant nodes** (one node per tenant, FIFO within it, augmented red-black
  tree, running sums). Slightly shorter tail again (LLM p99 1.02–1.05×), and
  O(log n): about 3–4µs per request at 1k–100k tenants, against 1–3µs for DRR
  and 56µs (1k) to 650µs (10k) for `split`'s per-request tree.

**Where the remaining tail comes from** (per-request profile of `tsplit` vs
DRR, all 27 LLM settings): 94–100% of `tsplit`'s slowest 1% (Poisson
arrivals) are tenants ahead of their share on arrival, typically by one or two
requests' worth of tokens, and large prompts are over-represented because size
is part of the deadline. Under heavy bursts the two tie. This is the cost of
size-aware deadlines with strict eligibility, and buys the faster median.

## 7. tsplit vs DRR on the L40S — [`matrix-gpu12/`](matrix-gpu12/), [`matrix-gpu12-sim/`](matrix-gpu12-sim/)

The 12-setting LLM matrix (300, 1,000 and 2,000-token prompts at the same
tenant counts as section 1; burst 1 and 3; skew 0 and 1.5; one seed; 5 minutes
per policy) on one L40S, with embed and rerank traffic running alongside.
[`matrix-gpu12-sim/`](matrix-gpu12-sim/) is the simulator's prediction for the
same settings.

![tsplit vs DRR on the L40S, premium time to first token](matrix-gpu12/llm-ttft-premium.png)

| Premium time to first token | tsplit better / tie / drr better |
|---|---|
| p50 | 10 / 2 / 0 (ratio 0.82–0.97 in all 12) |
| p99 | 2 / 7 / 3 |
| p99.9 | 3 / 4 / 5 |
| First token within 2s | 6 / 6 / 0 |
| **Free** first token within 2s | 0 / 12 / 0 |

| Setting | Premium p99, tsplit / drr | Premium within 2s, tsplit / drr |
|---|---|---|
| 300 / b1 / s0 | 16.3s / 19.9s | 81 / 75% |
| 1000 / b1 / s0 | 23.5s / 22.7s | 23 / 9% |
| 1000 / b3 / s0 | 68.3s / 61.9s | 21 / 16% |
| 2000 / b1 / s0 | 10.3s / 8.4s | 7 / 4% |
| 2000 / b3 / s1.5 | 72.6s / 70.6s | 3 / 2% |

Compared with section 5 (single-queue EEVDF, which lost premium p99 in all four
settings by 1.08–1.53×), `tsplit` keeps DRR's tail within about 5% in most
settings while winning the median everywhere.

**The simulator was optimistic.** The same 12 settings in the simulator gave
premium within 2s of 36–99%, against 3–81% on the L40S, and a premium p99 2–20×
shorter. In the vLLM logs, LLM steps took about 180ms with about 250 requests
running, against about 86ms predicted by the isolated profile and about 147ms
by the simulator. The likely cause is embed and rerank sharing the GPU, which
the simulator treats as separate GPUs. The ranking of the policies held anyway.

## Takeaways

- `tsplit` (EEVDF per tier, tenant nodes, lag cap 2) is the chosen design: a
  faster premium median than DRR everywhere, premium SLO attainment as good or
  better, more service for free, and a premium tail within about 5% of DRR's
  for the LLM (8–14% for large rerank jobs).
- The original single-queue EEVDF lost the premium tail by 1.1–1.3× (LLM) and
  up to 3× (small embed jobs with skew). The fix was isolation: per-tier
  queues, a bounded lag and per-tenant FIFO, which is what makes DRR's tail
  short.
- The tail gap that remains is inherent to size-aware deadlines with strict
  eligibility; we take it for the better median.
- `tsplit` costs O(log n), about 3–4µs per request at up to 100k tenants.
- FCFS fails premium under load in every setting.
- The simulator ranks policies the same way as the L40S but underestimates
  latency under heavy, mixed load.
