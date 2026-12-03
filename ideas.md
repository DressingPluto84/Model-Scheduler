# Ideas

## Scheduler
- EEVDF with VTC (input ×1, output ×2) — kept.
- Premium:free 3:1 — raised to 5000:1 (now the default).
- Charge input on GPU admission — kept.
- Reserve input + max_tokens up front — kept.
- Bounded dispatch queue, no skipping ahead — kept.
- 24h billing caps counted like vruntime — kept.
- Per-model vruntime, billing summed across models — kept.

## Fairness
- Weights 4:2 or 2:1 instead of 3:1 — weight is now a flag; 5000:1 by default, 100000:1 changed almost nothing.
- Reset vruntimes when the tier ratio drifts too far — favored premium, off by default.
- Premium and free queues, EEVDF inside each, picked by weight (`tiered`) — removed (came back as `split`, with strict priority).
- Two mixed 75/25 queues — removed.
- Pick premium queue 75% of the time (`lottery`) — removed.
- Plain EEVDF, since free users don't pay their share — superseded by `tsplit`.
- Random 0–50% cut to premium deadlines (`eevdfr`) — removed.
- Random ineligible premium made eligible each pick (`eevdfre`) — removed.
- Premium-tenant competition stretches EEVDF's tail vs DRR — confirmed: about 1.2× p99 under overload, up to 2×.
- EEVDF's premium tail is tenants already ahead of their share, not large requests — confirmed (per-request samples).
- Linux-style lag cap, 2 × request (`-lag-cap`) — kept, on by default: shorter rerank tail, small LLM gain, much more service for free.
- One EEVDF per tier, free only when premium is empty, with the lag cap (`split`) — kept: premium p99 within about 5–14% of DRR on LLM, rerank and embed, faster median, never worse premium SLO; small-embed p99.9 still up to 2.4×.
- EEVDF with one tree node per tenant, FIFO per tenant, Linux-style augmented tree and running sums (`teevdf`, `tsplit`) — kept: same picks without cancellations, slightly shorter tail (LLM `tsplit` p99 2–5% above DRR), O(log n) at about 3–4µs per request.
- Treap for the tenant tree — replaced by an augmented red-black tree.
- `tsplit` as the default policy — kept: better premium median in every setting, premium p99 within about 5% of DRR, more service for free.
- Remaining `tsplit` tail is tenants about one or two requests ahead of their share and large prompts (size is in the deadline) — confirmed (tail profile); accepted as the cost of the better median.

## Rerank
- Chunk pairs into groups of 3 — superseded.
- Shared deadline for all pairs — superseded.
- Whole rerank as one job — kept.
- Large rerank inputs cause head-of-line blocking — confirmed.
- Rerank pairs with tenant nodes (`tsplit`) — not supported; whole jobs only.

## Workload
- Bursty arrivals (`-burst`) — kept.
- Zipf tenant skew with quotas that grow with traffic (`-skew`) — kept.
- Production prompt and output lengths (`-llm-input-median`, `-llm-output-median`) — kept.
- Matrix of burst × skew × prompt length at heavy load (`scripts/matrix.py`) — kept.
- Client timeouts (`-client-timeout`) — kept as a flag: a 10s timeout hides most of DRR's tail advantage, so the matrices run without one.
- Short surges instead of unbounded overload — not tried.

## Metrics and baselines
- DRR with strict tier priority as a baseline — kept.
- Backlog shedding — removed.
- Jain index — removed for lag.
- Goodput against SLOs — kept.
- Signed per-tier lag — kept.
- Full latency distributions (`-samples`, `scripts/dist.py`) — kept.
- Share of picks with 2+ tenants waiting — kept.
- First token within SLO, tracked apart from goodput — kept.
- Multiple seeds before trusting tail differences — kept.

## GPUs
- vLLM on one RunPod L40S, 70/10/10 split — done.
- Simulator calibrated to the L40S — done, with 300-token prompts; optimistic under heavy load: on the 12-setting L40S matrix, premium SLO was 3–81% against the simulator's 36–99%.
- LLM steps under mixed load are about 2× the isolated profile (about 180ms vs 86ms at 250 running) — likely embed and rerank sharing the GPU; unconfirmed (an LLM-only GPU run would tell).
- Recalibrate the simulator from the long-prompt profile and the loaded step time — next.
- `tsplit` vs DRR on the L40S (12 settings) — confirmed: better p50 in 12 of 12, premium p99 worse by more than 5% in 3 of 12.

## Out of scope
- Prefix-aware scheduling (cache affinity) — dropped: a routing concern, not core scheduling.
