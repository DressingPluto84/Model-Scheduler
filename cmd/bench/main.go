// Command bench runs the same workload under each scheduling policy and prints a
// side-by-side comparison, on simulated GPUs (default) or real vLLM servers.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/DressingPluto84/Model-Scheduler/internal/bench"
	"github.com/DressingPluto84/Model-Scheduler/internal/loop"
	"github.com/DressingPluto84/Model-Scheduler/internal/sched"
	"github.com/DressingPluto84/Model-Scheduler/internal/system"
	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
	"github.com/DressingPluto84/Model-Scheduler/internal/vllm"
)

func main() {
	var pw, fw float64
	w := bench.DefaultWorkload()
	flag.DurationVar(&w.Duration, "duration", w.Duration, "run length per policy (wall-clock time with -backend vllm)")
	flag.IntVar(&w.Premium, "premium", w.Premium, "number of premium tenants")
	flag.IntVar(&w.Free, "free", w.Free, "number of free tenants")
	flag.Float64Var(&w.HeavyIntensity, "heavy", w.HeavyIntensity, "heavy tenants' send rate as a multiple of their rate limit")
	flag.Float64Var(&w.LightIntensity, "light", w.LightIntensity, "light tenants' send rate as a multiple of their rate limit")
	flag.BoolVar(&w.Sleeper, "sleeper", w.Sleeper, "add a premium tenant that sleeps for the middle third of the run")
	endpoints := flag.String("endpoints", "", "only send traffic to these endpoints, comma-separated (embed, rerank, llm); default all")
	flag.Float64Var(&w.Skew, "skew", w.Skew, "spread traffic across each tier's tenants as Zipf with this exponent (0 = half heavy, half light); quotas grow with traffic")
	flag.Float64Var(&w.LLMInputMedian, "llm-input-median", w.LLMInputMedian, "median LLM prompt length in tokens")
	flag.Float64Var(&w.LLMOutputMedian, "llm-output-median", w.LLMOutputMedian, "median LLM output length in tokens")
	flag.Float64Var(&w.Burstiness, "burst", w.Burstiness, "burstiness of each tenant's arrivals: 1 = Poisson, higher = bursts with quiet gaps between (same average rate)")
	flag.DurationVar(&w.ClientTimeout, "client-timeout", w.ClientTimeout, "clients give up after this long without a first token (LLM) or result (embed, rerank); 0 = wait forever")
	flag.Float64Var(&w.CancelFraction, "cancel", w.CancelFraction, "fraction of LLM requests that disconnect early")
	flag.Int64Var(&w.Seed, "seed", w.Seed, "random seed")
	flag.Float64Var(&w.EmbedInputMedian, "embed-input-median", w.EmbedInputMedian, "median embed input length in tokens")
	flag.IntVar(&w.RerankDocsMin, "rerank-docs-min", w.RerankDocsMin, "fewest documents per rerank request")
	flag.IntVar(&w.RerankDocsMax, "rerank-docs-max", w.RerankDocsMax, "most documents per rerank request")
	flag.DurationVar(&w.SLO.TTFT, "slo-ttft", w.SLO.TTFT, "goodput SLO: LLM time to first token")
	flag.DurationVar(&w.SLO.TPOT, "slo-tpot", w.SLO.TPOT, "goodput SLO: LLM average time per output token")
	flag.DurationVar(&w.SLO.Embed, "slo-embed", w.SLO.Embed, "goodput SLO: embed end-to-end latency")
	flag.DurationVar(&w.SLO.Rerank, "slo-rerank", w.SLO.Rerank, "goodput SLO: rerank end-to-end latency")
	// Billing is off by default: at rate-limit intensity the 24h caps run out
	// within minutes and most traffic becomes 429s, which hides the scheduler.
	billing := flag.Bool("billing", false, "enforce the 24h billing caps")
	rerankPairs := flag.Bool("rerank-pairs", false, "split each rerank request into one scheduler request per doc-query pair (default: one job; not with teevdf or tsplit)")
	rerankPerToken := flag.Duration("rerank-per-token", system.DefaultConfig().Rerank.PerToken, "simulated rerank GPU time per input token")
	depth := flag.Int("dispatch-depth", system.DefaultConfig().DispatchDepth, "dispatch queue depth")
	flag.Float64Var(&pw, "premium-weight", tenant.TierWeights[tenant.Premium], "EEVDF weight for premium tenants")
	flag.Float64Var(&fw, "free-weight", tenant.TierWeights[tenant.Free], "EEVDF weight for free tenants")
	policies := flag.String("policies", "tsplit,drr", "comma-separated policies to compare: "+strings.Join(sched.Policies, ", "))
	defaults := system.DefaultConfig().PolicyOptions
	lagCap := flag.Float64("lag-cap", defaults.EEVDFLagCap, "eevdf, teevdf, split and tsplit: keep each tenant's vruntime within this many times the arriving request's input tokens of its fair share (Linux uses 2); 0 = no cap")
	drrQuantum := flag.Int("drr-quantum", defaults.DRRTokenQuantum, "drr quantum in tokens for embed and rerank (LLM uses 1 request)")
	drrLLMQuantum := flag.Int("drr-llm-quantum", defaults.DRRLLMQuantum, "tdrr quantum in tokens for the LLM")
	resetFactor := flag.Float64("reset-factor", 0,
		"reset a model's vruntimes when premium:free service per tenant exceeds this × the weight ratio (0 = off)")
	resetMin := flag.Int64("reset-min-tokens", 20000, "tokens served on a model after a reset before the ratio is checked again")
	samples := flag.String("samples", "", "also write every latency sample to this CSV file (plot with scripts/dist.py)")
	backend := flag.String("backend", "sim", "GPU backend: sim or vllm")
	drain := flag.Duration("drain", 15*time.Second, "pause between runs on vllm so the GPUs go idle")
	vcfg := vllm.DefaultConfig()
	vcfg.AddFlags(flag.CommandLine)
	flag.Parse()
	if pw <= 0 || fw <= 0 {
		log.Fatal("weights must be positive")
	}
	for _, e := range strings.Split(*endpoints, ",") {
		if e = strings.TrimSpace(e); e != "" {
			ep := tenant.Endpoint(e)
			if ep != tenant.Embed && ep != tenant.Rerank && ep != tenant.LLM {
				log.Fatalf("unknown endpoint %q (want embed, rerank or llm)", e)
			}
			w.Endpoints = append(w.Endpoints, ep)
		}
	}
	if w.RerankDocsMin < 1 || w.RerankDocsMax < w.RerankDocsMin {
		log.Fatal("need 1 <= -rerank-docs-min <= -rerank-docs-max")
	}
	tenant.TierWeights[tenant.Premium], tenant.TierWeights[tenant.Free] = pw, fw

	var b bench.Backend
	switch *backend {
	case "sim":
	case "vllm":
		b.Drain = *drain
		b.NewGPUs = func(lp *loop.Real) (system.GPUs, error) {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
			defer cancel()
			return vllm.NewGPUs(ctx, lp, vcfg)
		}
		log.Printf("running %s for %s each against vLLM", *policies, w.Duration)
	default:
		log.Fatalf("unknown backend %q", *backend)
	}

	w.Ahead = *samples != ""
	var reports []*bench.Report
	for _, policy := range strings.Split(*policies, ",") {
		policy = strings.TrimSpace(policy)
		cfg := system.DefaultConfig()
		cfg.Policy = policy
		cfg.BillingEnabled = *billing
		cfg.DispatchDepth = *depth
		cfg.RerankPairs = *rerankPairs
		cfg.Rerank.PerToken = *rerankPerToken
		cfg.RatioReset = sched.RatioReset{Factor: *resetFactor, MinTokens: *resetMin}
		cfg.PolicyOptions = sched.PolicyOptions{DRRTokenQuantum: *drrQuantum, DRRLLMQuantum: *drrLLMQuantum, EEVDFLagCap: *lagCap}
		if b.NewGPUs != nil {
			log.Printf("starting %s run", policy)
		}
		rep, err := bench.Run(cfg, w, b)
		if err != nil {
			log.Fatal(err)
		}
		reports = append(reports, rep)
	}
	bench.Print(os.Stdout, reports...)
	if *samples != "" {
		f, err := os.Create(*samples)
		if err != nil {
			log.Fatal(err)
		}
		if err := bench.WriteSamples(f, reports...); err != nil {
			log.Fatal(err)
		}
		if err := f.Close(); err != nil {
			log.Fatal(err)
		}
		fmt.Fprintf(os.Stderr, "wrote latency samples to %s\n", *samples)
	}
}
