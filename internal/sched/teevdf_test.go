package sched

import (
	"math/rand"
	"testing"
	"time"

	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// sumChecker wraps a policy and checks, before every pick, that the running
// sums match a full pass over the enqueued tenants.
type sumChecker struct {
	Policy
	t *testing.T
}

func (c sumChecker) touched(t *tenant.Tenant, env *Env) {
	if w, ok := c.Policy.(toucher); ok {
		w.touched(t, env)
	}
}

func (c sumChecker) Pick(env *Env) *Request {
	prem, free := tenant.Premium, tenant.Free
	for _, tier := range []*tenant.Tier{nil, &prem, &free} {
		gs, gw := env.Sums(tier, nil)
		ws, ww := activeSums(env, nil, tier)
		if gs != ws || gw != ww {
			c.t.Fatalf("running sums %v/%v, full pass %v/%v", gs, gw, ws, ww)
		}
	}
	return c.Policy.Pick(env)
}

// admissionOrder runs the same random workload (staggered arrivals, mixed
// sizes, tenants going idle and coming back, and with cancels some
// cancellations) through p and returns the order requests were admitted to
// the GPU. Cancellations can let EEVDF serve a tenant's requests out of
// arrival order, which TEEVDF never does, so the equivalence tests leave
// them out.
func admissionOrder(t *testing.T, p Policy, cancels bool) []uint64 {
	h := newHarness(sumChecker{p, t}, 400, 2)
	rng := rand.New(rand.NewSource(7))
	var ts []*tenant.Tenant
	for i := 0; i < 8; i++ {
		tier := tenant.Premium
		if i%3 == 0 {
			tier = tenant.Free
		}
		ts = append(ts, &tenant.Tenant{ID: string(rune('a' + i)), Tier: tier})
	}
	for i := 0; i < 1500; i++ {
		at := time.Duration(rng.Intn(120_000)) * time.Millisecond
		tn, size, cancel := ts[rng.Intn(len(ts))], 10+rng.Intn(290), cancels && rng.Intn(10) == 0
		h.lp.After(at, func() {
			r := h.submit(tn, size)
			if cancel {
				h.lp.After(50*time.Millisecond, func() { h.s.Cancel(r) })
			}
		})
	}
	h.lp.Run(h.lp.Now().Add(10 * time.Minute))
	if st := h.s.Stats(); st.Contested < st.Picks/2 {
		t.Fatalf("only %d of %d picks contested; the workload doesn't test the choice", st.Contested, st.Picks)
	}
	var ids []uint64
	for _, r := range h.gpu.admitted {
		ids = append(ids, r.ID)
	}
	return ids
}

func sameOrder(t *testing.T, name string, a, b []uint64) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: %d vs %d requests admitted", name, len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("%s: admission %d differs: request %d vs %d", name, i, a[i], b[i])
		}
	}
}

func TestTEEVDFPicksLikeEEVDF(t *testing.T) {
	want := admissionOrder(t, NewEEVDF(), false)
	sameOrder(t, "teevdf vs eevdf", admissionOrder(t, NewTEEVDF(), false), want)
}

func TestTSplitPicksLikeSplit(t *testing.T) {
	want := admissionOrder(t, NewSplit(0), false)
	sameOrder(t, "tsplit vs split", admissionOrder(t, NewTSplit(0), false), want)
}

func TestTEEVDFSumsStayRightWithLagCap(t *testing.T) {
	// With the cap the two can differ (teevdf keeps each tenant in arrival
	// order), but the running sums must still match at every pick.
	admissionOrder(t, NewTSplit(2), true)
	e := NewTEEVDF()
	e.LagCap = 2
	admissionOrder(t, e, true)
}
