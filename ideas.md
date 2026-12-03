# Ideas

## Starting point (Oct 26 – Nov 14)

These are from my drawings before any code. The goal from the start was to build something more fair than DRR, which is what Cohere uses. Where each idea ended up is after the dash.

### Oct 26: first ideas

- One shared scheduler feeding GPU schedulers — became one scheduler per model, each with a small dispatch queue.
- Rate limit at the edge per (user, endpoint) — kept, in the gateway.
- Embed and rerank care about end to end latency, the LLM about TTFT and fast decode — kept.
- Run embed → rerank → LLM on the server without going back to the client — not pursued.
- Chunk reranks into pairs so they schedule faster — tried, but one job per request won.
- Charge by tokens like Cohere does — became the VTC accounting.
- Serve the models with vLLM on cloud GPUs — done, on a RunPod L40S.

The design to beat was Cohere's layers:

1. Rate limit each client/endpoint pair.
2. Premium before free.
3. DRR within a tier, with a queue per client and token budgets.
4. Inside a client's queue, order by priority, deadline, then arrival.

— this became the DRR baseline. The final design ended up keeping its outer structure (tiers in strict priority, a queue per tenant) and swapped round robin for EEVDF.

GPU and CPU background:

- Batching helps since model weights get read once per decode step — the simulated LLM step is a base cost plus a small cost per sequence.
- With PagedAttention you don't want to get evicted — so we reserve `input + max_tokens` up front.
- Round robin is best for response time, SJF for turnaround. For LLMs response time is like TTFT — TTFT became the SLO the scheduler owns.

### Nov 14: EEVDF, the day before the code

- MLFQ runs higher queues first and boosts everything now and then so nothing starves — the tiers came back as `split`, and the boost became the vruntime reset (tried, turned off).
- A job has to stay on the GPU with its KV cache — prefix routing ended up out of scope.
- EEVDF's virtual deadlines map onto TTFT deadlines, and lag is a good fairness measure — this became the core of the design.
- Each scheduler runs EEVDF with vruntime in tokens (input ×1, output ×2) and premium:free at 3:1 — kept, but the weights are 5000:1 now.
- "We will store the clients in an rb tree like is done in Linux" — we built it per request first, and one node per tenant came back later as `tsplit`.

## Scheduler
- EEVDF with VTC (input ×1, output ×2) — kept.
- Premium:free 3:1 — raised to 5000:1.
- Charge input on GPU admission — kept.
- Reserve input + max_tokens up front — kept.
- Bounded dispatch queue, no skipping ahead — kept.
- 24h billing caps counted like vruntime — kept.
- Per-model vruntime, billing summed across models — kept.

## Fairness
- Other weights like 4:2 or 2:1 — the weight is a flag now. Going past 5000:1 barely changed anything.
- Reset vruntimes when the tier ratio drifts — favored premium too much, off.
- Separate premium and free queues picked by weight (`tiered`) — removed, but came back as `split`.
- Two mixed 75/25 queues — removed.
- Pick the premium queue 75% of the time (`lottery`) — removed.
- Plain EEVDF — replaced by `tsplit`.
- Random cuts to premium deadlines (`eevdfr`) — removed.
- Randomly make an ineligible premium eligible (`eevdfre`) — removed.
- EEVDF's premium tail is worse than DRR's — confirmed, about 1.2× under overload.
- The tail is tenants already ahead of their share, not large requests — confirmed.
- Linux style lag cap (`-lag-cap`) — kept. Shorter tail and a lot more service for free.
- One EEVDF per tier, free only when premium is empty (`split`) — kept. Tail within about 5–14% of DRR.
- One tree node per tenant with a FIFO queue inside (`tsplit`) — kept. Tail within about 5% of DRR, and fast.
- A treap for the tenant tree — swapped for a red-black tree.
- What's left of the tail is tenants slightly ahead and large prompts — confirmed. You can't really have both, so we take it for the better median.

## Rerank
- Chunk pairs into groups of 3 — superseded.
- Shared deadline for all pairs — superseded.
- Whole rerank as one job — kept.
- Large reranks cause head-of-line blocking — confirmed.

## Workload
- Bursty arrivals (`-burst`) — kept.
- Skewed tenants (`-skew`) — kept.
- Production prompt and output lengths — kept.
- Matrix of burst × skew × prompt length (`scripts/matrix.py`) — kept.
- Client timeouts (`-client-timeout`) — a flag. It hides most of the tail, so the matrices run without it.

## Metrics and baselines
- DRR with strict tiers as the baseline — kept.
- Backlog shedding — removed.
- Jain index — replaced by lag.
- Goodput against SLOs — kept.
- Full latency distributions (`scripts/dist.py`) — kept.
- Share of picks with 2+ tenants waiting — kept.
- Multiple seeds before trusting the tail — kept.

## GPUs
- vLLM on one RunPod L40S — done.
- Simulator calibrated to the L40S — done, but it's too optimistic under heavy load.
- LLM steps are slower under mixed load, probably from embed and rerank sharing the GPU — not confirmed yet.
- Recalibrate the simulator for long prompts — next.
- `tsplit` vs DRR on the L40S — confirmed. Better median everywhere, and a tail that's close.

## Out of scope
- Prefix aware scheduling — more of a routing problem than a scheduling one.
