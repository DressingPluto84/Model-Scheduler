package sched

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/DressingPluto84/Model-Scheduler/internal/ledger"
	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// BenchmarkLLMRequest measures the scheduler's CPU cost for one LLM request
// with many tenants enqueued: the pick, the dispatch and admission updates,
// the charges as output streams (every 32 tokens of a 130-token answer), the
// finish, and a new request arriving to keep the queue the same size. Every
// tenant has two requests queued, about 30% are premium, and EEVDF policies
// use the lag cap, as in the matrix runs.
//
// Besides the mean (ns/op), it times every request on its own and reports
// the p50, p99, p99.9 and max of those times (each timing adds about 40ns of
// clock overhead).
//
//	go test ./internal/sched -run '^$' -bench LLMRequest
func BenchmarkLLMRequest(b *testing.B) {
	policies := []struct {
		name string
		new  func() Policy
	}{
		{"split", func() Policy { return NewSplit(2) }},
		{"tsplit", func() Policy { return NewTSplit(2) }},
		{"drr", func() Policy { return NewDRR(tenant.LLM, 4096) }},
	}
	for _, n := range []int{1_000, 10_000, 100_000} {
		for _, p := range policies {
			b.Run(fmt.Sprintf("tenants=%d/%s", n, p.name), func(b *testing.B) {
				benchLLMRequest(b, p.new(), n)
			})
		}
	}
}

func benchLLMRequest(b *testing.B, p Policy, n int) {
	l := ledger.New(30*time.Second, 24*time.Hour)
	env := &Env{Ledger: l, Model: tenant.LLM,
		Active: map[*tenant.Tenant]int{}, Pending: map[*tenant.Tenant]int64{}}
	if w, ok := p.(toucher); ok {
		env.sums.onTouch = w.touched
	}
	rng := rand.New(rand.NewSource(1))
	ts := make([]*tenant.Tenant, n)
	for i := range ts {
		tier := tenant.Free
		if i%10 < 3 {
			tier = tenant.Premium
		}
		ts[i] = &tenant.Tenant{ID: fmt.Sprint(i), Tier: tier}
		l.SetVRuntime(ts[i], tenant.LLM, float64(rng.Intn(100_000)))
	}
	var seq uint64
	add := func(t *tenant.Tenant) {
		seq++
		p.Add(&Request{ID: seq, Tenant: t, Model: tenant.LLM, InputTokens: 100 + rng.Intn(900), seq: seq}, env, false)
		env.Active[t]++
		env.Touch(t)
	}
	charge := func(t *tenant.Tenant, amount int) {
		l.SetVRuntime(t, tenant.LLM, l.VRuntime(t, tenant.LLM)+float64(amount))
		env.Touch(t)
	}
	for _, t := range ts {
		add(t)
		add(t)
	}

	took := make([]time.Duration, 0, b.N)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		start := time.Now()
		r := p.Pick(env)
		t, in := r.Tenant, r.InputTokens
		env.Pending[t] += int64(in) // dispatched
		env.Touch(t)
		env.Pending[t] -= int64(in) // admitted: input charged
		charge(t, in)
		for k := 0; k < 4; k++ { // output, charged every 32 tokens at 2x
			charge(t, 2*32)
		}
		env.Active[t]-- // finished
		env.Touch(t)
		add(ts[rng.Intn(n)]) // a new request arrives
		took = append(took, time.Since(start))
	}
	b.StopTimer()
	slices.Sort(took)
	at := func(q float64) float64 { return float64(took[int(q*float64(len(took)-1))]) }
	b.ReportMetric(at(0.5), "p50-ns")
	b.ReportMetric(at(0.99), "p99-ns")
	b.ReportMetric(at(0.999), "p99.9-ns")
	b.ReportMetric(at(1), "max-ns")
}
