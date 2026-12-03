package bench

import (
	"bufio"
	"fmt"
	"io"
	"time"

	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// reqInfo describes the request a latency sample came from.
type reqInfo struct {
	tenant string
	input  int     // input tokens (rerank: query + document, summed over documents)
	ahead  float64 // tokens its tenant was ahead of its fair share on arrival (Workload.Ahead)
	// arrival is when the request arrived, from the start of the run. With
	// tenant it identifies the same request across policies.
	arrival time.Duration
}

// Sample is one latency sample and the request it came from.
type Sample struct {
	Model  tenant.Endpoint
	Tier   tenant.Tier
	Metric string // ttft or e2e
	reqInfo
	D time.Duration
}

// WriteSamples writes every latency sample of the runs as CSV, one row per
// sample: policy, model, tier, metric, ms, then the request's tenant, input
// tokens, how far its tenant was ahead of its fair share on arrival, and when
// it arrived (ms from the start of the run)
// (empty for itl, and 0 unless Workload.Ahead was set). Metrics are ttft and
// itl for the LLM and e2e for embed and rerank. scripts/dist.py plots them.
func WriteSamples(out io.Writer, reports ...*Report) error {
	w := bufio.NewWriter(out)
	fmt.Fprintln(w, "policy,model,tier,metric,ms,tenant,input,ahead,arrival_ms")
	ms := func(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
	for _, r := range reports {
		for _, s := range r.Samples {
			fmt.Fprintf(w, "%s,%s,%s,%s,%.3f,%s,%d,%.0f,%.3f\n", r.Policy, s.Model, s.Tier, s.Metric, ms(s.D), s.tenant, s.input, s.ahead, ms(s.arrival))
		}
		for _, m := range tenant.Endpoints {
			for _, tier := range []tenant.Tier{tenant.Premium, tenant.Free} {
				for _, d := range r.Stats[statKey{m, tier}].ITL {
					fmt.Fprintf(w, "%s,%s,%s,itl,%.3f,,,,\n", r.Policy, m, tier, ms(d))
				}
			}
		}
	}
	return w.Flush()
}
