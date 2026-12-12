"""Network, link-level FIFO loading, and choice costs.

Conventions (as in the paper):
  * steps t = 0..T-1; a link with n cells (or a point queue of n steps) can only be left
    n steps after entry; each origin has a queue (n = 0) that feeds its outgoing link;
  * a cohort is the inflow of a link during one step; its exit kernel z[tau, t] does not
    depend on destination (link-level FIFO): the front segment of each link is served first;
  * choices: departure proportions r[(o, s)] over 0..Tm-1 and turning proportions
    p[v][t, s, :] over the outgoing links of each diverge v;
  * costs of unused choices are those of a probe of `probe` vehicles per step sent behind
    the existing traffic; the probe moves no flow.
"""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Link:
    tail: object
    head: object
    n: int            # cells (0 for an origin queue)
    Q: float = 72.0
    N: float = 240.0
    w: float = 0.8
    pq: bool = False  # point queue: free flow for n steps, exit capacity Q, no storage limit


@dataclass
class Network:
    links: list
    origins: dict          # origin node -> index of its queue link
    dests: list            # destination nodes
    demand: dict           # (origin, dest) -> total demand
    T: int = 132
    Tm: int = 80
    tstar: float = 60.0
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 2.0
    M: float = None
    routing: str = 'all'   # 'all': any link that can reach the destination; 'efficient': only
                           # links that bring traffic strictly closer in free-flow time (Dial)
    out: dict = field(default_factory=dict)
    inn: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.M is None:
            self.M = float(self.T)
        for k, l in enumerate(self.links):
            self.out.setdefault(l.tail, []).append(k)
            self.inn.setdefault(l.head, []).append(k)
        self.nodes = sorted(set(self.out) | set(self.inn), key=str)
        self.S = len(self.dests)
        # reach[k, s]: destination-s traffic may use link k
        self.reach = np.zeros((len(self.links), self.S), bool)
        for si, s in enumerate(self.dests):
            if self.routing == 'efficient':
                d = dist_to(self, s)
                for k, l in enumerate(self.links):
                    self.reach[k, si] = d.get(l.head, np.inf) < d.get(l.tail, np.inf)
                continue
            ok = {s}
            changed = True
            while changed:
                changed = False
                for k, l in enumerate(self.links):
                    if l.head in ok and not self.reach[k, si]:
                        self.reach[k, si] = True
                        if l.tail not in ok:
                            ok.add(l.tail); changed = True
        self.order = [dest_order(self, si) for si in range(self.S)]
        self.diverges = [v for v in self.nodes if len(self.out.get(v, [])) > 1]
        self.odpairs = [(o, s) for (o, s) in self.demand]

    def psi(self, t):
        return (self.alpha * t + self.beta * np.maximum(0, self.tstar - t)
                + self.gamma * np.maximum(0, t - self.tstar))

    @property
    def Psi_bar(self):
        return float(self.psi(self.T + self.M))


def dist_to(net, s):
    """Free-flow distance (cells, with a tiny length for origin queues) from every node to s."""
    import heapq
    d = {s: 0.0}
    h = [(0.0, s)]
    while h:
        dv, v = heapq.heappop(h)
        if dv > d.get(v, np.inf):
            continue
        for k in net.inn.get(v, []):
            l = net.links[k]
            nd = dv + max(l.n, 1e-6)
            if nd < d.get(l.tail, np.inf):
                d[l.tail] = nd
                heapq.heappush(h, (nd, l.tail))
    return d


def dest_order(net, si):
    """Links that destination-si traffic may use, in topological order."""
    ks = [k for k in range(len(net.links)) if net.reach[k, si]]
    succ = {k: [j for j in net.out.get(net.links[k].head, []) if net.reach[j, si]] for k in ks}
    indeg = {k: 0 for k in ks}
    for k in ks:
        for j in succ[k]:
            indeg[j] += 1
    stack = [k for k in ks if indeg[k] == 0]
    order = []
    while stack:
        k = stack.pop()
        order.append(k)
        for j in succ[k]:
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(j)
    assert len(order) == len(ks), 'the links usable for a destination must not form a cycle'
    return order


# ----------------------------------------------------------------- choices
def initial_choices(net, mode='late'):
    """Initial choices. mode='late': all departures at the last allowed step and every turn on
    the link with the fewest cells to the destination; mode='uniform': uniform proportions."""
    r = {}
    for od in net.odpairs:
        x = np.zeros(net.Tm)
        if mode == 'late':
            x[-1] = 1.0
        else:
            x[:] = 1.0 / net.Tm
        r[od] = x
    if mode == 'uniform':
        p = {}
        for v in net.diverges:
            mask = allowed_mask(net, v)
            p[v] = np.broadcast_to(mask / mask.sum(1, keepdims=True), (net.T,) + mask.shape).copy()
        return r, p
    p = {}
    for v in net.diverges:
        outs = net.out[v]
        a = np.zeros((net.T, net.S, len(outs)))
        for si in range(net.S):
            okk = np.array([net.reach[k, si] for k in outs], float)
            if okk.sum() == 0:
                okk[:] = 1
            # least free-flow cost: fewest cells to destination
            ff = np.array([ff_dist(net, k, si) for k in outs], float)
            ff[okk == 0] = np.inf
            j = int(np.argmin(ff))
            a[:, si, j] = 1.0
        p[v] = a
    return r, p


def ff_dist(net, k, si):
    import heapq
    s = net.dests[si]
    best = {}
    h = [(net.links[k].n, net.links[k].head)]
    while h:
        d, v = heapq.heappop(h)
        if v in best:
            continue
        best[v] = d
        if v == s:
            return d
        for kk in net.out.get(v, []):
            heapq.heappush(h, (d + net.links[kk].n, net.links[kk].head))
    return np.inf


def allowed_mask(net, v):
    return np.array([[net.reach[k, si] for k in net.out[v]] for si in range(net.S)])


# ----------------------------------------------------------------- loading
def load(net, r, p):
    """Load the network: entry[k, t, s], exit[k, tau, t] and departures dep[od, t]."""
    T, S = net.T, net.S
    L = len(net.links)
    occ = [np.zeros(max(l.n, 1)) for l in net.links]     # cell occupancies (queue: occ[0])
    entry = np.zeros((L, T, S))                           # destination inflow per step
    exitm = np.zeros((L, T, T))                           # exit[tau, t] aggregate
    rem = np.zeros((L, T))                                # remaining of cohort tau
    head = np.zeros(L, int)                               # first cohort with rem>0
    dep = np.zeros((len(net.odpairs), T))
    send = np.zeros((L, T))                               # sending flow S[k, t]
    etot = np.zeros((L, T))                               # total size of cohort tau
    for i, od in enumerate(net.odpairs):
        dep[i, :net.Tm] = net.demand[od] * r[od]
    sidx = {s: i for i, s in enumerate(net.dests)}
    big = 1e12
    ok_ = np.array([net.origins[o] for o, _ in net.odpairs], int)
    sk_ = np.array([sidx[s] for _, s in net.odpairs], int)
    queues = [k for k, l in enumerate(net.links) if l.n == 0]
    movers = np.array([l.n > 0 for l in net.links])
    for t in range(T):
        # departures enter origin queues
        np.add.at(entry[:, t, :], (ok_, sk_), dep[:, t])
        eq = entry[queues, t].sum(1)
        rem[queues, t] += eq
        etot[queues, t] += eq
        for k, e in zip(queues, eq):
            occ[k][0] += e
        # sending / receiving
        Ssend = np.zeros(L); Rrec = np.zeros(L)
        for k, l in enumerate(net.links):
            if l.n == 0:
                Ssend[k] = occ[k][0]; Rrec[k] = big
            elif l.pq:
                Ssend[k] = min(occ[k][-1], l.Q); Rrec[k] = big
            else:
                Ssend[k] = min(occ[k][-1], l.Q)
                Rrec[k] = min(l.Q, l.w * (l.N - occ[k][0]))
        send[:, t] = np.minimum(Ssend, big)
        # front-S composition of each link
        fronts = {}
        comp = {}
        for k in range(L):
            if Ssend[k] > 0:
                tk = np.zeros(T)                       # front segment, cohort by cohort
                need = Ssend[k]
                tau = head[k]
                while need > 1e-15 and tau < T:
                    a = min(rem[k, tau], need)
                    tk[tau] = a
                    need -= a
                    tau += 1
                lo, hi = head[k], tau
                tot = etot[k, lo:hi]
                w = np.where(tot > 0, tk[lo:hi] / np.where(tot > 0, tot, 1), 0.0)
                fronts[k] = tk
                comp[k] = w @ entry[k, lo:hi]          # destination amounts in front S
        outflow = np.zeros(L)                          # theta*S of each link
        inflow = np.zeros((L, S))                      # destination inflow to each link
        for v in net.nodes:
            ins = net.inn.get(v, []); outs = net.out.get(v, [])
            if not outs:                               # sink: absorb everything
                for k in ins:
                    outflow[k] = Ssend[k]
                continue
            if len(outs) == 1:
                j = outs[0]
                Sv = np.array([Ssend[k] for k in ins])
                R = Rrec[j]
                if Sv.sum() <= R:
                    y = Sv
                else:
                    pr = np.array([net.links[k].Q if net.links[k].n > 0 else 1.0 for k in ins])
                    y = waterfill(Sv, pr / pr.sum(), R)
                for k, yk in zip(ins, y):
                    outflow[k] = yk
                    if Ssend[k] > 0:
                        inflow[j] += comp[k] * (yk / Ssend[k])
            else:
                assert len(ins) == 1, 'general nodes not needed here'
                k = ins[0]
                if Ssend[k] <= 0:
                    continue
                pv = p[v][t]                          # (S, nout)
                fj = comp[k] @ pv                     # demand to each outlink
                with np.errstate(divide='ignore'):
                    ratios = np.where(fj > 0, np.array([Rrec[j] for j in outs]) / np.where(fj > 0, fj, 1), np.inf)
                theta = min(1.0, ratios.min())
                outflow[k] = theta * Ssend[k]
                for jj, j in enumerate(outs):
                    inflow[j] += theta * comp[k] * pv[:, jj]
        # cohort accounting for exits
        for k in range(L):
            if outflow[k] > 0:
                th = outflow[k] / Ssend[k]
                ex = th * fronts[k]
                exitm[k, :, t] += ex
                rem[k] -= ex
                lim = t if net.links[k].n == 0 else t - 1
                while head[k] <= lim and rem[k, head[k]] <= 1e-12:
                    head[k] += 1
        # cell updates
        for k, l in enumerate(net.links):
            if l.n == 0:
                occ[k][0] -= outflow[k]
                continue
            x = occ[k]
            y = np.zeros(l.n + 1)
            y[0] = inflow[k].sum()
            if l.n > 1:
                if l.pq:
                    y[1:l.n] = x[:-1]
                else:
                    y[1:l.n] = np.minimum(np.minimum(x[:-1], l.Q), np.minimum(l.Q, l.w * (l.N - x[1:])))
            y[l.n] = outflow[k]
            occ[k] = x + y[:-1] - y[1:]
        for k, l in enumerate(net.links):
            if l.n > 0:
                entry[k, t] += inflow[k]
        ins = inflow.sum(1)
        rem[movers, t] += ins[movers]
        etot[movers, t] += ins[movers]
    return dict(entry=entry, exit=exitm, dep=dep, send=send)


def waterfill(Sv, pr, R):
    lo, hi = 0.0, R / pr.min() + 1
    for _ in range(100):
        lam = 0.5 * (lo + hi)
        if np.minimum(Sv, lam * pr).sum() > R:
            hi = lam
        else:
            lo = lam
    return np.minimum(Sv, lo * pr)


# ----------------------------------------------------------------- costs
def kernels(net, ld, probe):
    """Regularised exit kernels z_eps[k] (T x T)."""
    T = net.T
    Z = []
    tt = np.arange(T)
    for k, l in enumerate(net.links):
        E = ld['entry'][k].sum(axis=1)
        ent = E
        X = ld['exit'][k].sum(axis=0)
        eg = probe if probe > 0 else 1e-9          # probe mass (only shapes empty cohorts when probe = 0)
        Et = np.cumsum(E) + eg * (tt + 1)
        Xt = np.cumsum(X) + eg * np.maximum(0, tt + 1 - l.n)
        Elo = np.concatenate([[0], Et[:-1]]); Xlo = np.concatenate([[0], Xt[:-1]])
        ov = np.maximum(0, np.minimum(Et[:, None], Xt[None, :]) - np.maximum(Elo[:, None], Xlo[None, :]))
        ghost = ov / (Et - Elo)[:, None]
        if probe > 0:
            z = (ld['exit'][k] + probe * ghost) / (ent + probe)[:, None]
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                z = np.where(ent[:, None] > 0, ld['exit'][k] / np.where(ent > 0, ent, 1)[:, None], ghost)
        Z.append(z)
    return Z


def costs(net, ld, p, probe=1e-3):
    """Departure costs Cdep[(o, s)] (Tm,), turning costs Cturn[v] (T, S, nout) and cohort
    values V (L, T, S), from the backward recursion of the paper."""
    T, S, L = net.T, net.S, len(net.links)
    Z = kernels(net, ld, probe)
    tt = np.arange(T)
    psi = net.psi(tt.astype(float))
    Pb = net.Psi_bar
    V = np.full((L, T, S), Pb)      # links that cannot carry destination-s traffic: Psi_bar
    for si, s in enumerate(net.dests):
        for k in reversed(net.order[si]):
            v = net.links[k].head
            if v == s:
                Uv = psi
            else:
                outs = [j for j in net.out[v] if net.reach[j, si]]
                if len(net.out[v]) == 1:
                    Uv = V[outs[0], :, si]
                else:
                    jj = [net.out[v].index(j) for j in outs]
                    Uv = sum(p[v][:, si, i] * V[j, :, si] for i, j in zip(jj, outs))
            z = Z[k]
            V[k, :, si] = z @ Uv + (1 - z.sum(1)) * Pb
    Cdep = {}
    for (o, s) in net.odpairs:
        k = net.origins[o]
        si = net.dests.index(s)
        Cdep[(o, s)] = V[k, :net.Tm, si] - net.alpha * np.arange(net.Tm)
    Cturn = {v: np.stack([V[j] for j in net.out[v]], 2) for v in net.diverges}
    return Cdep, Cturn, V


def lower_bounds(net, ld, p, tol=1e-9):
    """LB[k][si, t]: a lower bound on every limit of the cost V of destination-si traffic in
    cohort (k, t) as the choices approach the loaded point (the exact V for a nonempty cohort).

    A nonempty cohort keeps its exit kernel in the limit. A vanishing parcel in an empty cohort
    (k, t) can leave k in step t' only if t' >= t + n_k and the front segment reaches it,
    X[t'-1] + S[t'] >= E[t-1], and it then leaves at most the share g/S (at most all of it if
    S = 0). Letting it leave that early and that fast gives a cost that is no larger once the
    downstream values are replaced by their largest nondecreasing minorant, which is at most
    Psi_bar."""
    T = net.T
    tt = np.arange(T)
    psi = net.psi(tt.astype(float))
    Pb = net.Psi_bar
    Z = []
    for k, l in enumerate(net.links):
        E = np.concatenate([[0.0], np.cumsum(ld['entry'][k].sum(1))])      # E[t] = entries before t
        X = np.concatenate([[0.0], np.cumsum(ld['exit'][k].sum(0))])       # X[t] = exits before t
        S = ld['send'][k]
        share = np.where(S > 0, ld['exit'][k].sum(0) / np.where(S > 0, S, 1), 1.0)
        front = (X[:T] + S)[None, :] >= (E[:T] - tol * np.maximum(1.0, E[:T]))[:, None]
        front &= tt[None, :] >= (tt + l.n)[:, None]
        keep = np.where(front, 1 - share[None, :], 1.0)                  # survival factor per step
        alive = np.cumprod(np.concatenate([np.ones((T, 1)), keep[:, :-1]], 1), 1)
        zopt = np.where(front, share[None, :], 0.0) * alive
        ent = ld['entry'][k].sum(1)
        zex = ld['exit'][k] / np.where(ent > 0, ent, 1)[:, None]
        Z.append((ent > 0, zex, zopt))
    LB = [np.full((net.S, T), Pb) for _ in net.links]
    for si, s in enumerate(net.dests):
        for k in reversed(net.order[si]):
            v = net.links[k].head
            outs = net.out.get(v, [])
            if v == s:
                W = psi
            elif len(outs) == 1:
                W = LB[outs[0]][si]
            else:
                W = sum(p[v][:, si, jj] * LB[j][si] for jj, j in enumerate(outs) if net.reach[j, si])
            nonempty, zex, zopt = Z[k]
            Wup = np.minimum.accumulate(W[::-1])[::-1]    # largest nondecreasing minorant of W
            LB[k][si] = np.where(nonempty, zex @ W + (1 - zex.sum(1)) * Pb,
                                 zopt @ Wup + (1 - zopt.sum(1)) * Pb)
    return LB


def evaluate(net, r, p, probe=1e-3, unused='probe'):
    """Load the network and compute all choice costs. unused='probe' costs unused choices with
    a probe of `probe` vehicles per step; unused='bound' uses the lower bounds of lower_bounds,
    which equal the exact costs on used choices."""
    ld = load(net, r, p)
    if unused == 'bound':
        Cd, Ct = bound_costs(net, ld, p)
    else:
        Cd, Ct, _ = costs(net, ld, p, probe)
    return ld, Cd, Ct


def bound_costs(net, ld, p):
    """Choice costs from lower_bounds, in the layout of costs()."""
    LB = lower_bounds(net, ld, p)
    Cd = {}
    for (o, s) in net.odpairs:
        si = net.dests.index(s)
        Cd[(o, s)] = LB[net.origins[o]][si, :net.Tm] - net.alpha * np.arange(net.Tm)
    Ct = {v: np.stack([LB[j].T for j in net.out[v]], 2) for v in net.diverges}
    return Cd, Ct
