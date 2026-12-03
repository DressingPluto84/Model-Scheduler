# Multi-Tenant GPU Request Scheduler: MVP Design

## Architecture

Client → API gateway → services (embed, rerank, LLM) → schedulers (embed, rerank, LLM) → GPUs for each model.

- GPUs return output tokens to the services, which send them back to the clients.
- GPUs also return token counts to the services for VTC accounting.
- Services send those counts to the schedulers.
- Source of truth for token counts: the services are the source of truth for token counts.
- There is currently only 1 GPU per model, and for the MVP's sake we assume the GPUs will always be saturated. When we run on a real GPU, all three models share one L40S.

## Implementation (MVP)

- Written in Go.
- Everything runs as one process for now, with the gateway, services, schedulers and GPUs as modules.
- All state is kept in memory. We would distribute it later.

## Simulated GPUs

We don't want to pay for a real GPU every time we test something, so each model gets a simulated GPU.

- The LLM GPU does continuous batching. A request is only admitted if `input + max_tokens` fits in the KV cache, and it holds that space until it finishes. Each step prefills new requests and decodes one token for everything running.
- The embed and rerank GPUs run batches that take `base + α × total tokens`.
- Benchmarks run on a simulated clock, so they are fast and deterministic.

The speeds are calibrated to one L40S running all three models (`deploy/runpod/profile.py`). That way local runs show us roughly where the real GPU will start to queue before we pay for it.

## API Gateway

We will have standard rate limiting procedures in the API gateway. The granularity can be simple (tenant, endpoint) keys with a sliding window approach. This is the best place to prevent regular abuse, so that unusually high traffic doesn't hit the rest of the scheduler and we preserve time for jobs that actually have a chance to run.

## Services

These services all enforce token limits, which depend on customer status. A rerank request runs as one job. Splitting it into doc-query pairs is still an option (`-rerank-pairs`), but it's off by default.

Only the LLM service streams. It sends tokens over a websocket, and embed and rerank just return one response.

## Schedulers

Each model has its own scheduler running `tsplit`. This is one EEVDF per tier, and premium always goes before free. Input tokens are weighted as 1 and output tokens as 2. Weights are 5000 for premium and 1 for free. We use VTC accounting methods for tokens.

```
vruntime  = input + 2 × output, for all tokens processed on this model
used      = vruntime / weight
eligible -> used <= Σ vruntime / Σ weight, over the enqueued tenants of the same tier
deadline  = used + (queued input + num input) / weight
lag cap  -> on arrival, vruntime stays within 2 × the request's input of the eligibility line
choose smallest deadline of eligible
```

- Each model keeps its own vruntime per tenant, so heavy use of one model doesn't hurt a tenant on the others.
- The lag cap is the same idea Linux uses. It stops one big early request from keeping a tenant ineligible long after.
- Input tokens are charged when a job is admitted to the GPU, so nobody pays for a request that never ran.
- vruntime writes are batched every 32 generated tokens.
- Clients that come back after a while start at the max of their old vruntime and the eligibility line.

### Tenant nodes

We store the clients in an RB tree like is done in Linux. Each tier's tree has one node per tenant, and a tenant's requests wait behind it in arrival order, like the per-tenant queues in DRR.

Each node also keeps the lowest `used` in its subtree. That lets us find the earliest deadline eligible tenant in O(log n), which is how Linux's `pick_eevdf` works. It costs a few microseconds per request even with 100k tenants.

### How we got here

The goal from the start was to build something more fair than DRR. Our first version was one EEVDF queue over every tenant. It had a faster median than DRR and gave free a lot more service, but its premium tail was worse.

The tail was tenants slightly ahead of their share. Eligibility is absolute, so even an extra token's worth of vruntime can shoot you in the foot where DRR would have come back around to you. DRR's per-tenant queues give it really strong isolation, so we borrowed that:

- The lag cap limits how far ahead a tenant can get.
- Splitting the tiers stops free tenants from moving premium's eligibility line.
- Tenant nodes give every tenant its own FIFO queue.

With all three, the premium tail is within about 5% of DRR's and the median is still faster. See [report.md](report.md) for the full write-up and [ideas.md](ideas.md) for everything we tried.

The older policies are still there to compare against: `fcfs`, `eevdf`, `teevdf`, `split` and `drr`.

### Dispatch queue

Each scheduler has a small dispatch queue in front of its GPU, so the GPU always has the next job ready. If the job at the front doesn't fit yet, the GPU waits for it instead of skipping ahead.

## Admission

Admission depends on what the GPU numbers look like, so a request is only admitted if there is enough space on the GPU to fit it. For LLM endpoints, we also need to check that, beyond having space for the input, the KV cache has enough space for future and continued generation to avoid eviction costs. To do this we reserve `input + max_tokens` upfront.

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

429s are returned on rate limit hits. We could also start rejecting requests if queues get too long, but there is no queue based load shedding yet.

## Cancellation

If a client disconnects, the rest of the job is aborted off of the GPU, and the tokens used still count towards their vruntime.

## Billing

- Output tokens cost 2x as much as input tokens, since we don't know how many could possibly be generated and want to penalize a client who sends small requests that decode for a long time.
- Bills are not by token usage, rather by a limit set by if you are free or premium. Premium customers get a higher limit, 86k tokens for premium and 43k for free.
- This metric is the same as vruntime summed over all models, but we never augment it for awakened clients like we do vruntime.
- The limit is for a rolling 24 hour period.
- Once a tenant hits the limit, new requests get a 429 until the window moves past it. Requests already running are allowed to finish.

## Deferred (Out of Scope for MVP)

- Multiple GPUs per model, would maybe do one queue per model
- Prefix-based routing (GPU affinity)
- Queue based load shedding
- Distributed state

## Testing / Validation

- Mix of free/premium
- Hitting limits for token usage and num requests
- Hitting limits for request sizes
- Client comes alive after sleep
- Benchmark against FCFS and deficit round robin (`drr`), which is the main baseline. DRR serves premium first, round robins between the tenants of a tier, and is FIFO within a tenant.

### Benchmark metrics

Everything is reported separately for both tiers.

- LLM: time to first token and the gap between output tokens.
- Embed and rerank: end to end latency.
- Fairness: lag, each tenant's actual service vs its fair share.
