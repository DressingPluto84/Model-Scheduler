package sched

import "github.com/DressingPluto84/Model-Scheduler/internal/tenant"

// Running sums for the eligibility check. EEVDF's eligibility line is
// Σ effective vruntime / Σ weight over the enqueued tenants (those with a
// positive Active count). The original EEVDF recomputes that with a pass
// over every enqueued tenant on each pick; the tenant-node EEVDF reads these
// sums instead, which the scheduler keeps up to date by calling Touch after
// anything that changes a tenant's effective vruntime or whether it is
// enqueued: a charge, a change to Pending or Active, or a policy moving its
// vruntime (waking lift, lag cap).

type sums struct {
	s, w    map[tenant.Tier]float64
	contrib map[*tenant.Tenant]float64 // effective vruntime last added to s
	// onTouch is told about every Touch, so a policy can re-sort the tenant.
	onTouch func(t *tenant.Tenant, env *Env)
}

// Touch brings t's share of the running sums up to date.
func (e *Env) Touch(t *tenant.Tenant) {
	if e.sums.s == nil {
		e.sums.s = map[tenant.Tier]float64{}
		e.sums.w = map[tenant.Tier]float64{}
		e.sums.contrib = map[*tenant.Tenant]float64{}
	}
	if old, ok := e.sums.contrib[t]; ok {
		e.sums.s[t.Tier] -= old
		e.sums.w[t.Tier] -= t.Weight()
		delete(e.sums.contrib, t)
	}
	if e.Active[t] > 0 {
		v := e.EffectiveVRuntime(t)
		e.sums.contrib[t] = v
		e.sums.s[t.Tier] += v
		e.sums.w[t.Tier] += t.Weight()
	}
	if e.sums.onTouch != nil {
		e.sums.onTouch(t, e)
	}
}

// TouchAll rebuilds the sums from scratch (after a vruntime reset).
func (e *Env) TouchAll() {
	e.sums.s, e.sums.w, e.sums.contrib = nil, nil, nil
	for t := range e.Active {
		e.Touch(t)
	}
}

// Sums returns Σ effective vruntime and Σ weight over the enqueued tenants
// (of tier only, when set), leaving out exclude. Same result as activeSums,
// in O(1).
func (e *Env) Sums(tier *tenant.Tier, exclude *tenant.Tenant) (sumS, sumW float64) {
	for tr, s := range e.sums.s {
		if tier == nil || tr == *tier {
			sumS += s
			sumW += e.sums.w[tr]
		}
	}
	if exclude != nil && (tier == nil || exclude.Tier == *tier) {
		if v, ok := e.sums.contrib[exclude]; ok {
			sumS -= v
			sumW -= exclude.Weight()
		}
	}
	return sumS, sumW
}
