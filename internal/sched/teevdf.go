package sched

import (
	"math"

	"github.com/DressingPluto84/Model-Scheduler/internal/tenant"
)

// TEEVDF is EEVDF with one tree node per tenant instead of one per request,
// the way Linux keeps one node per task:
//
//   - Each tenant with queued requests has a node keyed by the deadline of its
//     oldest queued request. Its other requests wait behind it in arrival
//     order, as in DRR.
//   - Each node also records the tenant with the lowest used vruntime
//     (vruntime / weight) in its subtree, so the earliest-deadline eligible
//     tenant is found in O(log n) by skipping subtrees with nobody eligible
//     (Linux's pick_eevdf).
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
	root     *tnode
	byTenant map[*tenant.Tenant]*tenantQ
	n        int
}

// tenantQ is one tenant's queued requests, oldest first.
type tenantQ struct {
	t      *tenant.Tenant
	reqs   []*Request
	queued int64   // input tokens queued
	used   float64 // effective vruntime / weight, as of the last Touch
	node   *tnode  // in the tree while reqs is non-empty
}

func NewTEEVDF() *TEEVDF { return &TEEVDF{byTenant: map[*tenant.Tenant]*tenantQ{}} }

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
	if e.root == nil {
		return nil
	}
	sumS, sumW := e.sums(env, nil)
	eligible := func(q *tenantQ) bool {
		return isEligible(env.EffectiveVRuntime(q.t), q.t.Weight(), sumS, sumW)
	}
	var pick *tnode
	for n := e.root; n != nil; {
		if l := n.left; l != nil && eligible(l.min) {
			n = l
			continue
		}
		if eligible(n.q) {
			pick = n
			break
		}
		n = n.right
	}
	if pick == nil {
		// Nobody eligible: stay work-conserving, as EEVDF does.
		pick = e.root
		for pick.left != nil {
			pick = pick.left
		}
	}
	q := pick.q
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

// touched re-sorts t when its effective vruntime changes, so the subtree
// minimums stay right.
func (e *TEEVDF) touched(t *tenant.Tenant, env *Env) {
	q := e.byTenant[t]
	if q == nil || q.node == nil {
		return
	}
	used := env.EffectiveVRuntime(t) / t.Weight()
	if used == q.used {
		return
	}
	e.delete(q)
	q.used = used
	e.insert(q)
}

// Reset recomputes every queued request's deadline after a vruntime reset,
// keeping arrival order.
func (e *TEEVDF) Reset(env *Env) {
	var rs []*Request
	for _, q := range e.byTenant {
		rs = append(rs, q.reqs...)
	}
	sortBySeq(rs)
	e.root, e.byTenant, e.n = nil, map[*tenant.Tenant]*tenantQ{}, 0
	for _, r := range rs {
		e.Add(r, env, false)
	}
}

// --- treap ------------------------------------------------------------------

// tnode is a treap node for one tenant, ordered by (deadline, seq) of the
// tenant's oldest request, with heap order on prio. min is the tenant with
// the lowest used vruntime in the subtree.
type tnode struct {
	q           *tenantQ
	deadline    float64
	seq         uint64
	prio        uint64
	left, right *tnode
	min         *tenantQ
}

func (a *tnode) less(b *tnode) bool {
	if a.deadline != b.deadline {
		return a.deadline < b.deadline
	}
	return a.seq < b.seq
}

func (n *tnode) pull() {
	n.min = n.q
	for _, c := range [2]*tnode{n.left, n.right} {
		if c != nil && c.min.used < n.min.used {
			n.min = c.min
		}
	}
}

// splitmix gives each node a fixed pseudo-random priority from its seq, so
// runs are deterministic.
func splitmix(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func (e *TEEVDF) insert(q *tenantQ) {
	head := q.reqs[0]
	q.node = &tnode{q: q, deadline: head.deadline, seq: head.seq, prio: splitmix(head.seq), min: q}
	e.root = treapInsert(e.root, q.node)
}

func (e *TEEVDF) delete(q *tenantQ) {
	e.root = treapDelete(e.root, q.node)
	q.node = nil
}

func treapInsert(root, n *tnode) *tnode {
	if root == nil {
		return n
	}
	if n.less(root) {
		root.left = treapInsert(root.left, n)
		if root.left.prio > root.prio {
			root = rotateRight(root)
		}
	} else {
		root.right = treapInsert(root.right, n)
		if root.right.prio > root.prio {
			root = rotateLeft(root)
		}
	}
	root.pull()
	return root
}

func treapDelete(root, n *tnode) *tnode {
	if root == nil {
		return nil
	}
	switch {
	case root == n:
		return treapMerge(root.left, root.right)
	case n.less(root):
		root.left = treapDelete(root.left, n)
	default:
		root.right = treapDelete(root.right, n)
	}
	root.pull()
	return root
}

// treapMerge joins two treaps where every key in a is below every key in b.
func treapMerge(a, b *tnode) *tnode {
	switch {
	case a == nil:
		return b
	case b == nil:
		return a
	case a.prio > b.prio:
		a.right = treapMerge(a.right, b)
		a.pull()
		return a
	default:
		b.left = treapMerge(a, b.left)
		b.pull()
		return b
	}
}

func rotateRight(n *tnode) *tnode {
	l := n.left
	n.left, l.right = l.right, n
	n.pull()
	l.pull()
	return l
}

func rotateLeft(n *tnode) *tnode {
	r := n.right
	n.right, r.left = r.left, n
	n.pull()
	r.pull()
	return r
}
