// Command server runs the scheduler as a single process, on simulated GPUs
// (default) or real models served by vLLM.
package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/DressingPluto84/Model-Scheduler/internal/httpapi"
	"github.com/DressingPluto84/Model-Scheduler/internal/loop"
	"github.com/DressingPluto84/Model-Scheduler/internal/sched"
	"github.com/DressingPluto84/Model-Scheduler/internal/system"
	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
	"github.com/DressingPluto84/Model-Scheduler/internal/vllm"
)

func main() {
	addr := flag.String("addr", ":8080", "listen address")
	tenantsPath := flag.String("tenants", "tenants.json", "JSON file listing tenants and their tiers")
	cfg := system.DefaultConfig()
	flag.StringVar(&cfg.Policy, "policy", cfg.Policy, "scheduling policy: "+strings.Join(sched.Policies, ", "))
	flag.Float64Var(&cfg.PolicyOptions.EEVDFLagCap, "lag-cap", cfg.PolicyOptions.EEVDFLagCap,
		"eevdf, teevdf, split and tsplit: keep each tenant's vruntime within this many times the arriving request's input tokens of its fair share; 0 = no cap")
	pw := flag.Float64("premium-weight", tenant.TierWeights[tenant.Premium], "EEVDF weight for premium tenants")
	fw := flag.Float64("free-weight", tenant.TierWeights[tenant.Free], "EEVDF weight for free tenants")
	rerankPairs := flag.Bool("rerank-pairs", false, "split each rerank request into one scheduler request per doc-query pair (default: one job; not with teevdf or tsplit)")
	backend := flag.String("backend", "sim", "GPU backend: sim or vllm")
	vcfg := vllm.DefaultConfig()
	vcfg.AddFlags(flag.CommandLine)
	flag.Parse()
	if *pw <= 0 || *fw <= 0 {
		log.Fatal("weights must be positive")
	}
	tenant.TierWeights[tenant.Premium], tenant.TierWeights[tenant.Free] = *pw, *fw

	reg, err := tenant.LoadRegistry(*tenantsPath)
	if err != nil {
		log.Fatalf("load tenants: %v", err)
	}
	cfg.RerankPairs = *rerankPairs

	lp := loop.NewReal()
	lp.Start()
	defer lp.Stop()

	var gpus system.GPUs
	var tok vllm.Tokenizer = vllm.WordTokenizer{}
	switch *backend {
	case "sim":
	case "vllm":
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
		log.Printf("waiting for vLLM servers at %s, %s, %s", vcfg.LLMURL, vcfg.EmbedURL, vcfg.RerankURL)
		gpus, err = vllm.NewGPUs(ctx, lp, vcfg)
		cancel()
		if err != nil {
			log.Fatalf("connect to vLLM: %v", err)
		}
		tok = vllm.NewServerTokenizer(vcfg)
	default:
		log.Fatalf("unknown backend %q", *backend)
	}

	var sys *system.System
	lp.Do(func() { sys, err = system.New(lp, reg, cfg, gpus) })
	if err != nil {
		log.Fatalf("build system: %v", err)
	}
	if *backend == "vllm" {
		var st struct{ kv int }
		lp.Do(func() { st.kv = sys.GPUStats(tenant.LLM).CapacityTokens })
		log.Printf("LLM KV budget: %d tokens", st.kv)
	}

	log.Printf("listening on %s (policy=%s, backend=%s, %d tenants)", *addr, cfg.Policy, *backend, len(reg.All()))
	log.Fatal(http.ListenAndServe(*addr, httpapi.New(sys, lp, tok).Handler()))
}
