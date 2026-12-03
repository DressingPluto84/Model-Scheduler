package sched

import (
	"math"

	"github.com/DressingPluto84/Model-Scheduler/internal/rbtree"
	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// TEEVDF is EEVDF with one tree node per tenant instead of one per request,
// the way Linux keeps one node per task:
//
//   - Each tenant with queued requests has a node keyed by the deadline of its
//     oldest queued request. Its other requests wait behind it in arrival
//     order, as in DRR.
//   - The tree is an augmented red-black tree, as in Linux: each node also
//     records the tenant with the lowest used vruntime (vruntime / weight) in
//     its subtree, so the earliest-deadline eligible tenant is found in
//     O(log n) by skipping subtrees with nobody eligible (Linux's
//     pick_eevdf). A charge changes only the tenant's vruntime, not its key,
//     so it refreshes the summaries on the path to the root without moving
//     the node.
//   - The eligibility line comes from running sums the scheduler keeps
//     (Env.Touch) rather than a pass over every enqueued tenant.
//
// Deadlines, eligibility, the waking lift and the lag cap follow EEVDF, so it
// picks the same requests apart from two cases. A tenant's requests always go
// in arrival order, while EEVDF can serve a newer one first when the
// tenant's vruntime or queue shrank after the older one arrived (the lag cap
// lowered it, or a queued or dispatched request was cancelled). And rerank
// pairs aren't supported (they are off by default).
type TEEVDF struct {
	// LagCap is as in EEVDF.
	LagCap float64

	tier     *tenant.Tier // when set, only this tier's tenants count for eligibility
	tree     *rbtree.Tree[*tenantQ]
	byTenant map[*tenant.Tenant]*tenantQ
	n        int
}

// tenantQ is one tenant's queued requests, oldest first, and its tree node.
type tenantQ struct {
	t      *tenant.Tenant
	reqs   []*Request
	queued int64                  // input tokens queued
	used   float64                // effective vruntime / weight, as of the last Touch
	node   *rbtree.Node[*tenantQ] // in the tree while reqs is non-empty

	// The node's key: deadline and seq of the oldest request when inserted.
	deadline float64
	seq      uint64
	// min is the tenant with the lowest used in this node's subtree.
	min *tenantQ
}

func NewTEEVDF() *TEEVDF {
	return &TEEVDF{tree: newTenantTree(), byTenant: map[*tenant.Tenant]*tenantQ{}}
}

func newTenantTree() *rbtree.Tree[*tenantQ] {
	less := func(a, b *tenantQ) bool {
		if a.deadline != b.deadline {
			return a.deadline < b.deadline
		}
		return a.seq < b.seq
	}
	return rbtree.NewAugmented(less, func(n *rbtree.Node[*tenantQ]) {
		q := n.Value
		q.min = q
		for _, c := range [2]*rbtree.Node[*tenantQ]{n.Left(), n.Right()} {
			if c != nil && c.Value.min.used < q.min.used {
				q.min = c.Value.min
			}
		}
	})
}

func (e *TEEVDF) Name() string { return "teevdf" }
func (e *TEEVDF) Len() int     { return e.n }

func (e *TEEVDF) sums(env *Env, exclude *tenant.Tenant) (float64, float64) {
	return env.Sums(e.tier, exclude)
}

func (e *TEEVDF) Add(r *Request, env *Env, waking bool) {
	if r.Group != nil {
		panic("teevdf does not support rerank pairs")
	}
	t := r.Tenant
	w := t.Weight()
	if waking {
		if sumS, sumW := e.sums(env, t); sumW > 0 {
			env.Ledger.LiftVRuntime(t, env.Model, math.Ceil(sumS*w/sumW))
			env.Touch(t)
		}
	}
	if e.LagCap > 0 {
		if sumS, sumW := e.sums(env, t); sumW > 0 {
			v, limit := math.Ceil(sumS*w/sumW), math.Ceil(e.LagCap*float64(r.InputTokens))
			eff := env.EffectiveVRuntime(t)
			target := math.Min(math.Max(eff, v-limit), v+limit)
			if target != eff {
				env.Ledger.SetVRuntime(t, env.Model, math.Max(0, target-float64(env.Pending[t])))
				env.Touch(t)
			}
		}
	}
	q := e.byTenant[t]
	if q == nil {
		q = &tenantQ{t: t}
		e.byTenant[t] = q
	}
	r.deadline = (env.EffectiveVRuntime(t)+float64(q.queued))/w + float64(r.InputTokens)/w
	q.reqs = append(q.reqs, r)
	q.queued += int64(r.InputTokens)
	e.n++
	if len(q.reqs) == 1 {
		q.used = env.EffectiveVRuntime(t) / w
		e.insert(q)
	}
}

func (e *TEEVDF) Remove(r *Request, _ *Env) {
	q := e.byTenant[r.Tenant]
	if q == nil {
		return
	}
	for i, x := range q.reqs {
		if x != r {
			continue
		}
		if i == 0 {
			e.delete(q)
		}
		q.reqs = append(q.reqs[:i], q.reqs[i+1:]...)
		q.queued -= int64(r.InputTokens)
		e.n--
		e.settle(q, i == 0)
		return
	}
}

func (e *TEEVDF) Pick(env *Env) *Request {
	if e.tree.Len() == 0 {
		return nil
	}
	sumS, sumW := e.sums(env, nil)
	eligible := func(q *tenantQ) bool {
		return isEligible(env.EffectiveVRuntime(q.t), q.t.Weight(), sumS, sumW)
	}
	var pick *rbtree.Node[*tenantQ]
	for n := e.tree.Root(); n != nil; {
		if l := n.Left(); l != nil && eligible(l.Value.min) {
			n = l
			continue
		}
		if eligible(n.Value) {
			pick = n
			break
		}
		n = n.Right()
	}
	if pick == nil {
		// Nobody eligible: stay work-conserving, as EEVDF does.
		pick = e.tree.Min()
	}
	q := pick.Value
	e.delete(q)
	r := q.reqs[0]
	q.reqs[0] = nil
	q.reqs = q.reqs[1:]
	q.queued -= int64(r.InputTokens)
	e.n--
	e.settle(q, true)
	return r
}

// settle puts q back in the tree under its new oldest request, or forgets
// it when it has nothing queued. removed says q's node was taken out.
func (e *TEEVDF) settle(q *tenantQ, removed bool) {
	switch {
	case len(q.reqs) == 0:
		delete(e.byTenant, q.t)
	case removed:
		e.insert(q)
	}
}

// touched refreshes the subtree minimums when t's effective vruntime
// changes. Its key doesn't change, so its node stays where it is.
func (e *TEEVDF) touched(t *tenant.Tenant, env *Env) {
	q := e.byTenant[t]
	if q == nil || q.node == nil {
		return
	}
	used := env.EffectiveVRuntime(t) / t.Weight()
	if used == q.used {
		return
	}
	q.used = used
	e.tree.Fix(q.node)
}

// Reset recomputes every queued request's deadline after a vruntime reset,
// keeping arrival order.
func (e *TEEVDF) Reset(env *Env) {
	var rs []*Request
	for _, q := range e.byTenant {
		rs = append(rs, q.reqs...)
	}
	sortBySeq(rs)
	e.tree, e.byTenant, e.n = newTenantTree(), map[*tenant.Tenant]*tenantQ{}, 0
	for _, r := range rs {
		e.Add(r, env, false)
	}
}

func (e *TEEVDF) insert(q *tenantQ) {
	head := q.reqs[0]
	q.deadline, q.seq = head.deadline, head.seq
	q.node = e.tree.Insert(q)
}

func (e *TEEVDF) delete(q *tenantQ) {
	e.tree.Delete(q.node)
	q.node = nil
}
