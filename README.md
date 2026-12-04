# Model-Scheduler

A multi-tenant scheduler for embed, rerank and LLM requests sharing a GPU, built to see whether Linux's EEVDF scheduler can beat deficit round robin (DRR).

On a real L40S at full saturation, the final design (`tsplit`) gets a 3–18% faster median time to first token than DRR in every setting tested, meets the premium SLO at least as often, and keeps the p99 within about 5% of DRR's in most settings. For embed and rerank, DRR is probably still the better choice.

- **[report.md](report.md)**: the one-page write-up of the design and results.
- **[Design.md](Design.md)**: how the system works.
- **[ideas.md](ideas.md)**: everything tried along the way.

![Premium p99 vs DRR at each design step](results/tail-gap-by-stage.png)

`tsplit` is EEVDF with token-based accounting (from the Virtual Token Counter paper), one queue per tier with premium in strict priority, one red-black tree node per tenant, and a Linux-style lag cap. It runs over simulated GPUs or real models served by vLLM.

![Architecture](docs/architecture.png)

## Commands

Run the server:

```bash
go run ./cmd/server -tenants tenants.json
```

Run the tsplit vs DRR benchmark (`-policies` picks others, e.g. `fcfs,eevdf,split,tsplit,drr`):

```bash
go run ./cmd/bench
```

List benchmark options:

```bash
go run ./cmd/bench -h
```

Run against real models on a RunPod GPU with vLLM (full steps in [deploy/runpod/README.md](deploy/runpod/README.md)):

```bash
bash deploy/runpod/run-bench.sh -duration 2m
```

Run the matrix of workload shapes and chart it (see [report.md](report.md)):

```bash
python3 scripts/matrix.py run scratch/matrix
```

Run the tests:

```bash
go test ./...
```

Send an embed request:

```bash
curl -s localhost:8080/v1/embed -H 'X-Tenant-ID: acme' -d '{"input": "hello world"}'
```

Send a rerank request:

```bash
curl -s localhost:8080/v1/rerank -H 'X-Tenant-ID: acme' -d '{"query": "gpu", "documents": ["a gpu", "a cat"]}'
```

Check a tenant's usage:

```bash
curl -s localhost:8080/v1/usage -H 'X-Tenant-ID: acme'
```

Stream from the LLM over a websocket (needs [websocat](https://github.com/vi/websocat)):

```bash
echo '{"prompt": "hello there", "max_tokens": 32}' | websocat 'ws://localhost:8080/v1/llm?tenant=acme'
```
