# Ideas

## The design to beat: DRR

- Rate limit per client and endpoint.
- Premium tier before free tier.
- Deficit round robin between the tenants of a tier, one queue per tenant.
- FIFO within a tenant's queue.

## Final design: tsplit

- One scheduler per model, vruntime in tokens (input ×1, output ×2), weights 5000:1.
- One EEVDF per tier, premium before free.
- One tree node per tenant, FIFO within it, red-black tree augmented for O(log n) picks.
- Linux style lag cap of 2 × the request.
- Better median than DRR everywhere, tail within about 5%.

## Ideas along the way

- Weights 3:1, 4:2, 2:1 — replaced by 5000:1.
- Charge input on GPU admission — kept.
- Reserve input + max_tokens up front — kept.
- Bounded dispatch queue, no skipping ahead — kept.
- 24h billing caps counted like vruntime — kept.
- Per-model vruntime, billing summed across models — kept.
- One EEVDF queue over all tenants — replaced by `tsplit`.
- Premium and free queues picked by weight (`tiered`) — removed.
- Two mixed 75/25 queues — removed.
- Pick the premium queue 75% of the time (`lottery`) — removed.
- Random cuts to premium deadlines (`eevdfr`) — removed.
- Randomly make an ineligible premium eligible (`eevdfre`) — removed.
- Reset vruntimes when the tier ratio drifts — removed, favored premium too much.
- Lag cap (`-lag-cap`) — kept.
- One EEVDF per tier (`split`) — kept.
- One node per tenant (`tsplit`) — kept.
- Treap for the tenant tree — replaced by a red-black tree.
- Rerank split into pairs (`-rerank-pairs`) — kept as a flag, off by default; one job per request instead.
- Rerank pairs chunked in groups of 3 — removed.
- Shared deadline for rerank pairs — removed.
- Client timeouts (`-client-timeout`) — kept as a flag, off in the matrices.
- Bursty arrivals, tenant skew, production prompt lengths — kept.
- Matrix of burst × skew × size, multiple seeds — kept.
- Backlog shedding — removed.
- Jain index — replaced by lag.
- Goodput against SLOs — kept.
- Full latency distributions — kept.
- Simulator calibrated to the L40S — kept, optimistic under heavy load.
- Recalibrate the simulator for long prompts — not done yet.
- Prefix aware scheduling — dropped, out of scope.
