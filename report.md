# Making DRR fairer: EEVDF for multi-tenant GPU scheduling

## Motivation

Deficit round robin (DRR) is a common way to share an inference GPU between tenants. Each tenant gets its own queue, tiers run in strict priority, and a tenant's deficit tracks how much it has used. That's why it beats plain round robin: a tenant that keeps sending very large requests can't block everyone else. I spent about a month seeing if I could design something around DRR that is more fair.

The idea came from OS class and reading about Linux scheduling. CPU schedulers have spent decades on fairness between processes, so I wanted to take some of that and translate it into a GPU version for ML jobs. Scheduling matters most when the GPU is saturated, with millions of requests that all have to meet their SLOs. I focused on one: time to first token (TTFT) after a request is sent.

## Accounting for tokens

My first idea was a straight multi-level feedback queue (MLFQ) that punishes jobs based on runtime, like a CPU would. But runtime is the wrong cost for LLMs. A job can run a little longer and still use less of the GPU. What actually makes a job expensive is how many tokens it spends.

So I used the accounting from the Virtual Token Counter (VTC) paper [Sheng et al.], which counts each tenant's tokens as the output is produced. This matters for LLMs because output length isn't known up front: a small prompt can produce a huge answer and a large prompt a short one. Since each output token is more expensive than an input token, I charge output tokens at 2× input tokens, the same as in VTC.

## From CPU scheduling to EEVDF

MLFQ and DRR with strict tiers both have trouble keeping a fixed ratio between premium and free (weighted DRR can, but then premium no longer always goes first). My original target was 3 premium requests for every free one. That led me to EEVDF, which replaced the Completely Fair Scheduler as Linux's scheduler starting in 6.6. EEVDF's main gain over CFS is better latency control: it bounds how far a task can get ahead of or behind its share, and it uses deadlines so short requests can go first.

EEVDF tracks each task's virtual runtime. Given each tenant's weight and the total that has run, you know how much every tenant should have used by now:

- A tenant that has used **less** than its share is owed service; one that has used **more** is ahead.
- Only tenants that are not ahead are **eligible**.
- Each request gets a **virtual deadline**: the tenant's vruntime plus the request's size over its weight. Among eligible tenants, the earliest deadline runs.

I mapped VTC onto this. Instead of CPU time, vruntime is tokens (input ×1, output ×2). The deadline only uses input tokens, since predicting output length would be too expensive for quick scheduling decisions. Requests were stored in a red-black tree ordered by deadline, one node per request. Linux uses a red-black tree too, but with one node per task, which comes back later.

## Making premium come first

At 3:1 the fairness was right on the dot: premium tenants got 3× the tokens of free ones. But premium requests were slower than under DRR. Even when a premium tenant wanted to run, a free tenant with a lower vruntime could run first. I raised the premium weight further and further, but past 5000:1 even 100,000:1 changed almost nothing. Free still got through on eligibility, and the premium p99 stayed worse than DRR's.

That changed how I thought about the problem. As a business running LLMs, it doesn't matter how fair you are to free users when the GPU is completely saturated. Premium is paying for the compute and keeping the lights on, so it has to come first. EEVDF is great for fairness when there's room; at saturation, premium needs priority.

An early attempt at separate premium and free queues didn't help, because the queues were still picked by weight, so free kept running. Three changes did:

1. **Lag cap.** A premium tenant could build up a large lead early, for example with one big request, and then be passed over for a long time. Like Linux, I cap how far ahead or behind a tenant can get, at 2× the arriving request.
2. **Split per tier.** EEVDF is absolute: if a free deadline is one token earlier than a premium one, free runs. So I gave each tier its own EEVDF, and free only runs when premium is empty. This cut the p99 gap to DRR the most.
3. **Tenant nodes.** Even split by tier, every request still competed with every other request. DRR's strength is isolation: when the pointer reaches you, it's just you. So the red-black tree now holds one node per tenant, with that tenant's requests in a FIFO queue. The tree is augmented so the next pick is still O(log n), a few microseconds even with 100k tenants.

The final version is `tsplit`.

![Premium p99 vs DRR at each step](results/tail-gap-by-stage.png)

## Testing

To get a holistic view instead of one traffic pattern, every policy runs over a matrix of conditions:

- **Burstiness:** arrivals are Poisson, or gamma-distributed bursts.
- **Tenant skew:** Zipf-distributed.
- **Request size:** three sizes, drawn from lognormal distributions.

That's 27 settings with 3 random seeds each, at about twice what the GPU can serve, so scheduling decisions actually matter. The simulator is calibrated to profiles of the real L40S, so I can try ideas in minutes instead of waiting for a 2-hour GPU run. It ranks the policies the same way as the GPU, though it's optimistic about absolute latency under heavy load.

## Results

`tsplit` vs DRR, premium TTFT. A tie means within 5% (5 points for SLOs). For the LLM, the DRR baseline charges each request a cost of 1, so it rotates between tenants per request rather than per token; embed and rerank DRR charge input tokens.

| | Simulator, 27 settings | L40S, 12 settings |
|---|---|---|
| p50 | better 17, tie 10, worse 0 | better in all 12 |
| p99 | tie 17, worse 10 | better 2, tie 7, worse 3 |
| Premium SLO (TTFT ≤ 2s) | better 2, tie 25 | better 6, tie 6 |
| Free SLO | better 8, tie 19 | tie 12 |

On the simulator the median p99 gap is 2–5%. On the L40S at full saturation, `tsplit` had a better p50 every time, by up to about 2 seconds, and met the premium SLO at least as often as DRR every time. The p99 was worse by more than 5% in 3 of 12 settings. In an earlier run on the same GPU, the original single-queue EEVDF lost the p99 in all 4 settings tested, by up to 1.5×.

Two caveats. The GPU run is one seed per setting, so its p99 comparison is noisy. And every run is deep overload: on the L40S premium met the SLO only 3–81% of the time under either policy. I haven't tested how the two compare with headroom.

Against a token-aware DRR (`tdrr`) in the simulator, `tsplit` still had the better median, but its p99 gap grew to about 5–10%.

### Rerank and embed

The results above are for the LLM. Rerank and embed were only run in the simulator, and there `tsplit` does a little worse overall: the median is the same as DRR's or slightly better, but the tail is up to about 14% longer.

I think DRR is probably the better choice for these two. The vruntime accounting fits the LLM well because its cost is nondeterministic. Output tokens arrive one at a time, and EEVDF keeps adjusting. For embed and rerank the whole cost is known when the request arrives, so DRR's simple per-request counting is exact. The extra accounting and decision making don't improve anything, so DRR is best.

## Takeaways

- Fixing the structure is what worked. Random tweaks and weight tuning did nothing.
- Blending Linux scheduling with DRR's isolation gave EEVDF's faster median with a tail close to DRR's.
- Randomized workloads over many settings and seeds made the results trustworthy.
- A simulator tuned to the real GPU makes iterating fast, but the final answer has to come from the GPU.

In the end, `tsplit` looks like the better scheduler for the LLM's median time to first token and for fairness to free users, at the cost of slightly more latency in the tail. For embed and rerank, where cost is known up front, DRR is probably still the better choice.

Charts and summaries for every run are in [results/](results/).

## References

- Sheng et al., [Fairness in Serving Large Language Models](https://www.usenix.org/conference/osdi24/presentation/sheng), OSDI 2024 (the Virtual Token Counter).
- Stoica and Abdel-Wahab, *Earliest Eligible Virtual Deadline First: A Flexible and Accurate Mechanism for Proportional Share Resource Allocation*, 1995.
- [EEVDF Scheduler](https://docs.kernel.org/scheduler/sched-eevdf.html), Linux kernel documentation.
- Shreedhar and Varghese, *Efficient Fair Queuing Using Deficit Round Robin*, SIGCOMM 1995.
