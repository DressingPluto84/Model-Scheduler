package sched

import (
	"sort"

	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// Split runs one EEVDF per tier and puts the tiers in strict priority order:
// free is picked only when no premium request is queued, as in DRR. Within a
// tier, eligibility (and the lag cap) count only that tier's enqueued
// tenants, so free tenants never affect which premium tenant goes next.
//
// split uses EEVDF in each tier; tsplit uses the tenant-node TEEVDF.
type Split struct {
	name  string
	tiers map[tenant.Tier]Policy
}

// NewSplit returns a Split whose per-tier EEVDFs use lagCap (see
// EEVDF.LagCap).
func NewSplit(lagCap float64) *Split {
	s := &Split{name: "split", tiers: map[tenant.Tier]Policy{}}
	for _, tier := range tierOrder {
		e := NewEEVDF()
		e.LagCap = lagCap
		e.tier = &tier
		s.tiers[tier] = e
	}
	return s
}

// NewTSplit is NewSplit with a TEEVDF per tier.
func NewTSplit(lagCap float64) *Split {
	s := &Split{name: "tsplit", tiers: map[tenant.Tier]Policy{}}
	for _, tier := range tierOrder {
		e := NewTEEVDF()
		e.LagCap = lagCap
		e.tier = &tier
		s.tiers[tier] = e
	}
	return s
}

func (s *Split) Name() string { return s.name }

func (s *Split) Len() int {
	n := 0
	for _, e := range s.tiers {
		n += e.Len()
	}
	return n
}

func (s *Split) Add(r *Request, env *Env, waking bool) { s.tiers[r.Tenant.Tier].Add(r, env, waking) }

func (s *Split) Remove(r *Request, env *Env) { s.tiers[r.Tenant.Tier].Remove(r, env) }

func (s *Split) Pick(env *Env) *Request {
	for _, tier := range tierOrder {
		if e := s.tiers[tier]; e.Len() > 0 {
			return e.Pick(env)
		}
	}
	return nil
}

// Reset recomputes both tiers' deadlines after a vruntime reset.
func (s *Split) Reset(env *Env) {
	for _, e := range s.tiers {
		if r, ok := e.(Resetter); ok {
			r.Reset(env)
		}
	}
}

func (s *Split) touched(t *tenant.Tenant, env *Env) {
	if w, ok := s.tiers[t.Tier].(toucher); ok {
		w.touched(t, env)
	}
}

// sortBySeq sorts requests into arrival order.
func sortBySeq(rs []*Request) {
	sort.Slice(rs, func(i, j int) bool { return rs[i].seq < rs[j].seq })
}
