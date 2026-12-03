# Multi-Tenant GPU Request Scheduler: MVP Design

## Architecture

Client → API gateway → services (embed, rerank, LLM) → schedulers (embed, rerank, LLM) → GPUs for each model.

- GPUs return output tokens to the services, which send them back to the clients.
- GPUs also return token counts to the services for VTC accounting.
- Services send those counts to the schedulers.
- Source of truth for token counts: the services are the source of truth for token counts.
- There is currently only 1 GPU per model, and for the MVP's sake we assume the GPUs will always be saturated. On the real deployment the three models share one L40S.

## Implementation (MVP)

- Written in Go.
- For the MVP, everything runs as a single process with different modules (gateway, services, schedulers, GPUs).
- All state (rate-limit windows, vruntimes, billing usage) is kept in memory for the MVP; we will distribute it later.

## Simulated GPUs

There are no real GPUs in the MVP. Each model has one simulated GPU, running as its own goroutine, that models memory capacity and timing:

- **LLM GPU (continuous batching):** has a KV-cache budget in tokens. A request is admitted only if `input + max_tokens` fits, and that reservation is held until the request completes or is cancelled. Each step prefills newly admitted requests (time proportional to their input tokens) and decodes one token for every running request (time = `base + β × batch size`). Each request's true output length is sampled from a distribution and capped at `max_tokens`. Tokens are emitted back to the LLM service as they are generated.
- **Embed / rerank GPUs:** have a token budget for in-flight work. A batch takes `base + α × total tokens`. A rerank request is one job. A job bigger than the whole token budget runs alone in a batch of its own.
- **Clock:** everything runs on a `Clock` interface. The live server uses the real clock; benchmarks use a simulated, event-driven clock so runs are fast and deterministic.
- All capacities and timing constants are configurable.

The simulated GPU sizes and speeds are calibrated to one L40S running the three models (measured with `deploy/runpod/profile.py`), so local benchmarks show where the real GPU starts to queue before we pay to test on it. The LLM's decode speed is measured with embed and rerank busy at the same time, since all three share the GPU.

## API Gateway

We will have standard rate limiting procedures in the API gateway. The granularity can be simple (tenant, endpoint) keys with a sliding window approach. This is the best place to prevent regular abuse, so that unusually high traffic doesn't hit the rest of the scheduler and we preserve time for jobs that actually have a chance to run.

## Services

These services all enforce token limits, which depend on customer status. A rerank request is scheduled and run as a single job. Its input is the sum over its doc-query pairs, since the query is read once per document. Splitting it into one request per pair is available as an option (`-rerank-pairs`, not with `tsplit`), but it is off by default.

Only the LLM service streams; it streams tokens via websocket to the clients that sent the requests. Embed and rerank return a single response.

## Schedulers

Each model has its own scheduler running `tsplit`: one EEVDF per tier, with the tiers in strict priority order (a free request is picked only when no premium request is queued). Input tokens are weighted as 1, and output tokens (if any) are weighted as 2. Weights are 5000 for premium and 1 for free; with the tiers in separate queues the weight only matters to the other policies, which mix tiers. We use VTC accounting methods for tokens.

```
vruntime             = input + 2 × output, for all tokens processed on this model all time
used                 = vruntime / weight
eligible            -> used <= Σ vruntime / Σ weight
                       (both sums over the enqueued tenants of the same tier)
deadline             = used + (queued input + num input) / weight
lag cap              -> on arrival, vruntime is clamped to within
                        2 × the request's input tokens of the eligibility line
choose smallest deadline of eligible, else smallest deadline
```

- vruntime is tracked per model: each scheduler (embed, rerank, LLM) keeps its own vruntime for each tenant, so heavy use of one model doesn't lower a tenant's priority on the others. Billing still counts the sum over all models.
- The lag cap is Linux's: a tenant can't build up more than about two requests' worth of credit or debt against its tier. Without it, one large early request could keep a premium tenant ineligible long after it stopped being heavy.
- The deadline uses only input tokens.
- Input tokens are charged when a job is admitted to the GPU. This prevents someone from being charged for a request that never actually ran.

For a given GPU decoding, we batch our writes for VTC accounting, incrementing vruntime in batches of k tokens generated (k = 32) until no more tokens are generated, flushing when done (on completion or cancellation).

Clients that return after some time come back at the max of their current vruntime and the eligibility line. A tenant leaves a model's scheduler either by not making requests to that model for a while (an idle timeout, defaulting to 30s with nothing queued or running there) or by disconnecting and coming back.

### Tenant nodes

As in Linux, which keeps one tree node per task rather than per unit of work, each tier's tree has one node per tenant with queued requests, keyed by the deadline of its oldest request. A tenant's own requests wait behind it in arrival order (FIFO), as in DRR.

- The tree is an augmented red-black tree: each node also records the lowest `used` in its subtree, so the earliest-deadline eligible tenant is found in O(log n) by skipping subtrees with nobody eligible (Linux's `pick_eevdf`).
- A charge changes a tenant's vruntime but not its key, so it only refreshes the summaries on the path to the root.
- The eligibility line comes from running per-tier sums the scheduler updates on every charge, rather than a pass over every tenant.
- Per request, this costs about 3–4µs at 1k–100k tenants, against 1–3µs for DRR (`go test ./internal/sched -bench LLMRequest`).
- Rerank pairs (`-rerank-pairs`) aren't supported with tenant nodes; they are off by default.

### How we got here

We started with one EEVDF queue over every tenant. It matched DRR on premium SLO attainment and gave a faster median and much more service to free, but its premium tail was 1.1–1.3× DRR's (up to 3× for small embed jobs with skew). The tail was tenants slightly ahead of their share: eligibility is absolute, so even a little extra vruntime makes a tenant wait in places DRR would have come back to it. The lag cap bounds that lead; splitting the tiers stops free tenants from moving premium's eligibility line; and tenant nodes give each tenant FIFO isolation like DRR's per-tenant queues. Together they bring the LLM premium p99 to within about 5% of DRR's while keeping the faster median. The full history is in [results/README.md](results/README.md) and [ideas.md](ideas.md).

The other policies stay available for comparison: `fcfs`, `eevdf` (one queue, per-request nodes), `teevdf` (one queue, tenant nodes), `split` (per tier, per-request nodes) and `drr`.

### Dispatch queue

Each scheduler has a small, bounded dispatch queue (configurable depth) between it and its GPU. The scheduler picks requests by EEVDF into this queue ahead of time, so the GPU always has the next job ready, and the GPU pulls from it in order as space frees up. If the request at the head of the queue doesn't fit in the GPU's free memory, the GPU waits until it fits rather than skipping ahead.

## Admission

Admission depends on what the GPU numbers look like, so a request is only admitted if there is enough space on the GPU to fit it. For LLM endpoints, we also need to check that, beyond having space for the input, the KV cache has enough space for future and continued generation to avoid eviction costs. To do this, we reserve `input + max_tokens` upfront.

## Per-Tenant Caps (in-flight requests, max_tokens)

For free level users, we will use the following rate limits:
- /rerank -> 10 req/min
- /embed -> 15 req/min
- /llm -> 5 req/min

Premium level users will get the following:
- /rerank -> 20 req/min
- /embed -> 30 req/min
- /llm -> 10 req/min

The maximum number of input tokens per request is 4096 for now.

LLM decode should have a max output of 4096 tokens.

## Overload / Load Shedding (429)

429s are returned on rate limit hits. There is no queue-length based load shedding yet.

## Cancellation

If a client disconnects, the rest of the job is aborted off of the GPU, and the tokens used still count towards their vruntime. For rerank split into pairs, any pairs that have not been computed yet are removed.

## Billing

- Output tokens cost 2x as much as input tokens, since we don't know how many could possibly be generated and want to penalize a client who sends small requests that decode for a long time.
- Bills are not by token usage; rather, there is a limit set by whether you are free or premium. Premium customers get a higher limit: 86k tokens for premium and 43k tokens for free.
- Tokens are counted the same way as vruntime (input + 2 × output), summed over all models, but we never augment this metric for awakened clients like we do vruntime.
- The limit is for a rolling 24 hour period.
- Once a tenant is at or over the limit, new requests return a 429 (with a message distinct from the rate-limit 429) until the rolling window moves past the limit. A request already in flight is allowed to finish, even if it pushes usage over the limit.

## Deferred (Out of Scope for MVP)

- Multiple GPUs per model; would maybe do one queue per model
- Prefix-based routing (GPU affinity)
- Queue-length based load shedding
- Distributed state

## Testing / Validation

- Mix of free/premium
- Hitting limits for token usage and num requests
- Hitting limits for request sizes
- Client comes alive after sleep
- Benchmark against deficit round robin (`drr`, the main baseline) and FCFS: higher tiers are served first, DRR between the tenants of a tier (LLM costs 1 per request with a quantum of 1; embed and rerank cost their input tokens with a quantum of about one batch, 4096 tokens), and FIFO within a tenant. Tiers are in strict priority, so under sustained overload free gets almost nothing. Open-source schedulers may be added later.

### Benchmark metrics

All metrics are reported separately for both tiers.

- LLM: TTFT (time to first token) and ITL (inter-token latency, the gap between consecutive output tokens).
- Embed / rerank: end-to-end latency.
- Fairness: compared using the lag metric (each tenant's actual service vs. its weighted fair share).
