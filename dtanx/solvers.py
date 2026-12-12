"""Equilibrium algorithms: projection, extragradient and logit iterations, gaps and bounds."""
import numpy as np
from .model import allowed_mask, costs, evaluate, initial_choices, load, lower_bounds


def gaps(net, r, p, ld, Cdep, Cturn):
    """Relative gaps G_dep and G_turn of the paper (traffic-weighted average saving available
    in each block, divided by the traffic-weighted least cost)."""
    num = den = 0.0
    for od in net.odpairs:
        x = net.demand[od] * r[od]
        c = Cdep[od]
        num += (x * (c - c.min())).sum(); den += (x * c.min()).sum()
    gd = num / den
    num = den = 0.0
    for v in net.diverges:
        k = net.inn[v][0]
        fl = ld['exit'][k].sum(0)                # outflow of inlink per t
        # destination composition of the outflow at t
        ent = ld['entry'][k]; tot = ent.sum(1)
        sh = np.where(tot[:, None] > 0, ent / np.where(tot[:, None] > 0, tot[:, None], 1), 0)
        dflow = ld['exit'][k].T @ sh             # (T, S)
        mask = allowed_mask(net, v)
        C = np.where(mask[None], Cturn[v], np.inf)
        cmin = C.min(2)
        for si in range(net.S):
            w = dflow[:, si][:, None] * p[v][:, si, :]
            num += np.nansum(np.where(w > 0, w * (Cturn[v][:, si, :] - cmin[:, si][:, None]), 0))
            den += np.nansum(dflow[:, si] * cmin[:, si])
    gt = num / den if den > 0 else 0.0
    return gd, gt


def tsc(net, ld, Cdep, r):
    """Total system cost: sum of departures times departure costs."""
    return sum((net.demand[od] * r[od] * Cdep[od]).sum() for od in net.odpairs)


# ----------------------------------------------------------------- solvers
def proj_simplex(y, mask=None):
    """Euclidean projection of rows of y onto the simplex (restricted to mask)."""
    y = np.atleast_2d(y).astype(float)
    if mask is None:
        mask = np.ones_like(y, bool)
    out = np.zeros_like(y)
    for i in range(y.shape[0]):
        m = mask[i]
        v = y[i, m]
        u = np.sort(v)[::-1]
        css = np.cumsum(u) - 1
        ind = np.arange(1, len(u) + 1)
        rho = np.nonzero(u - css / ind > 0)[0][-1]
        th = css[rho] / (rho + 1)
        out[i, m] = np.maximum(v - th, 0)
    return out


def step(net, r, p, Cdep, Cturn, lam):
    """One projection step u <- Pi_K(u - lam * F(u)), simplex by simplex."""
    r2 = {od: proj_simplex(r[od] - lam * Cdep[od])[0] for od in net.odpairs}
    p2 = {}
    for v in net.diverges:
        mask = allowed_mask(net, v)
        a = p[v] - lam * np.nan_to_num(Cturn[v], nan=0.0)
        new = np.zeros_like(a)
        for si in range(net.S):
            new[:, si, :] = proj_simplex(a[:, si, :], np.repeat(mask[si][None], net.T, 0))
        p2[v] = new
    return r2, p2


def solve(net, lam, iters, probe=1e-3, method='projection', r=None, p=None, log=None):
    """Projection, extragradient (method='extragradient') or successive averages
    (method='msa', which ignores lam) method. Returns the final choices and the
    history (iteration, G_dep, G_turn, total cost) of the iterates."""
    if r is None:
        r, p = initial_choices(net)
    hist = []
    for it in range(iters):
        ld, Cd, Ct = evaluate(net, r, p, probe)
        g = gaps(net, r, p, ld, Cd, Ct)
        hist.append((it, *g, tsc(net, ld, Cd, r)))
        if log:
            log(hist[-1])
        if method == 'projection':
            r, p = step(net, r, p, Cd, Ct, lam)
        elif method == 'msa':   # method of successive averages on best responses
            rb, pb = best_response(net, Cd, Ct)
            w = 1.0 / (it + 2)
            r = {od: (1 - w) * r[od] + w * rb[od] for od in net.odpairs}
            p = {v: (1 - w) * p[v] + w * pb[v] for v in net.diverges}
        else:   # extragradient
            rh, ph = step(net, r, p, Cd, Ct, lam)
            _, Cdh, Cth = evaluate(net, rh, ph, probe)
            r, p = step(net, r, p, Cdh, Cth, lam)
    return r, p, np.array(hist)


def best_response(net, Cd, Ct):
    """All weight on the cheapest choice of every block."""
    r = {}
    for od in net.odpairs:
        x = np.zeros(net.Tm); x[np.argmin(Cd[od])] = 1.0
        r[od] = x
    p = {}
    for v in net.diverges:
        C = np.where(allowed_mask(net, v)[None], np.nan_to_num(Ct[v], nan=np.inf), np.inf)
        p[v] = (C == C.min(-1, keepdims=True)).astype(float)
        p[v] /= p[v].sum(-1, keepdims=True)
    return r, p


def certificate(net, r, p, min_flow=1e-6):
    """Largest average saving per traveller, in cost units, that switching would bring in any
    block that carries traffic: (eps_dep, eps_turn).

    Used choices are costed exactly, and unused ones by the lower bounds of lower_bounds, so
    the values bound the left side of the epsilon-DUE inequality for every admissible choice of
    limit costs. Turning blocks that carry less than min_flow vehicles are left out: under logit
    choice, traces of traffic of order 1e-12 near the end of the horizon would otherwise
    dominate. Pass min_flow=0 to include every block with positive traffic."""
    ld = load(net, r, p)
    Cd, Ct, _ = costs(net, ld, p, probe=0.0)
    LB = lower_bounds(net, ld, p)
    eps = [0.0, 0.0]
    for od in net.odpairs:
        si = net.dests.index(od[1])
        used = r[od] > 0
        lb = LB[net.origins[od[0]]][si, :net.Tm] - net.alpha * np.arange(net.Tm)
        best = min(Cd[od][used].min(), lb[~used].min(initial=np.inf))
        eps[0] = max(eps[0], (r[od] * Cd[od]).sum() - best)
    for v in net.diverges:
        k = net.inn[v][0]
        outs = net.out[v]
        ent = ld['entry'][k]; tot = ent.sum(1)
        sh = np.where(tot[:, None] > 0, ent / np.where(tot[:, None] > 0, tot[:, None], 1), 0)
        dflow = ld['exit'][k].T @ sh
        carries = (dflow >= min_flow) & (dflow > 0)
        mask = allowed_mask(net, v)
        for si in range(net.S):
            m = mask[si]
            js = [j for j, ok in zip(outs, m) if ok]
            for t in np.nonzero(carries[:, si])[0]:
                c = Ct[v][t, si, m]
                used = np.array([ld['entry'][j, t, si] > 0 for j in js])
                lb = np.array([LB[j][si, t] for j in js])
                best = min(c[used].min(initial=np.inf), lb[~used].min(initial=np.inf))
                eps[1] = max(eps[1], (p[v][t, si, m] * c).sum() - best)
    return tuple(eps)


# ----------------------------------------------------------------- logit choice
def softmax(x, mask=None):
    """softmax(-x) over the last axis, restricted to mask."""
    x = np.where(mask, x, np.inf) if mask is not None else x
    z = np.exp(-(x - x.min(-1, keepdims=True)))
    z = np.where(np.isfinite(x), z, 0.0)
    return z / z.sum(-1, keepdims=True)


def logit_map(net, Cd, Ct, theta):
    """Lambda(u): logit proportions softmax(-theta * c) in every block."""
    r = {od: softmax(theta * Cd[od]) for od in net.odpairs}
    p = {}
    for v in net.diverges:
        mask = allowed_mask(net, v)
        p[v] = softmax(theta * np.nan_to_num(Ct[v], nan=1e9), np.broadcast_to(mask, Ct[v].shape))
    return r, p


def flat(net, r, p):
    """Choice vector u as one array."""
    return np.concatenate([r[od] for od in net.odpairs] + [p[v].ravel() for v in net.diverges])


def entropy(x):
    x = x[x > 0]
    return -(x * np.log(x)).sum()


def gibbs_bounds(net, r, p, ld, Cd, Ct, theta):
    """Bounds of the logit theorem on G_dep and G_turn: sum_B x_B H(u_B) / theta divided by
    sum_B x_B min_B c. Valid at a logit equilibrium."""
    num = sum(net.demand[od] * entropy(r[od]) for od in net.odpairs) / theta
    den = sum(net.demand[od] * Cd[od].min() for od in net.odpairs)
    bd = num / den
    num = den = 0.0
    for v in net.diverges:
        k = net.inn[v][0]
        ent = ld['entry'][k]; tot = ent.sum(1)
        sh = np.where(tot[:, None] > 0, ent / np.where(tot[:, None] > 0, tot[:, None], 1), 0)
        dflow = ld['exit'][k].T @ sh
        C = np.where(allowed_mask(net, v)[None], Ct[v], np.inf)
        for t in range(net.T):
            for si in range(net.S):
                if dflow[t, si] > 0:
                    num += dflow[t, si] * entropy(p[v][t, si]) / theta
                    den += dflow[t, si] * C[t, si].min()
    return bd, (num / den if den > 0 else 0.0)


def solve_logit(net, theta, iters, damping=1.0, probe=1e-3, r=None, p=None, log=None):
    """Damped logit iteration u <- (1 - damping) u + damping * Lambda(u) from uniform choices.
    Returns the final choices and the history (iteration, residual ||u - Lambda(u)||, G_dep,
    G_turn, bound on G_dep, bound on G_turn)."""
    if r is None:
        r, p = initial_choices(net, mode='uniform')
    hist = []
    w = damping
    for it in range(iters):
        ld, Cd, Ct = evaluate(net, r, p, probe)
        rL, pL = logit_map(net, Cd, Ct, theta)
        res = np.linalg.norm(flat(net, r, p) - flat(net, rL, pL))
        hist.append((it, res, *gaps(net, r, p, ld, Cd, Ct), *gibbs_bounds(net, r, p, ld, Cd, Ct, theta)))
        if log:
            log(hist[-1])
        r = {od: (1 - w) * r[od] + w * rL[od] for od in net.odpairs}
        p = {v: (1 - w) * p[v] + w * pL[v] for v in net.diverges}
    return r, p, np.array(hist)
