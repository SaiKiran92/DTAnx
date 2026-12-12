"""Equilibrium algorithms: projection, extragradient and successive averages, gaps and error bounds."""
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
    """Euclidean projection of rows of y onto the simplex (restricted to mask, a boolean array
    of the shape of y or one row shared by all rows)."""
    y = np.atleast_2d(y).astype(float)
    out = np.zeros_like(y)
    if mask is None:
        cols = np.ones(y.shape[1], bool)
    else:
        mask = np.asarray(mask, bool)
        if mask.ndim == 2 and not (mask == mask[:1]).all():
            for i in range(y.shape[0]):
                out[i:i + 1] = proj_simplex(y[i:i + 1], mask[i])
            return out
        cols = mask if mask.ndim == 1 else mask[0]
    v = y[:, cols]
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1
    ind = np.arange(1, u.shape[1] + 1)
    ok = u - css / ind > 0
    rho = u.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
    th = css[np.arange(len(u)), rho] / (rho + 1)
    out[:, cols] = np.maximum(v - th[:, None], 0)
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
            new[:, si, :] = proj_simplex(a[:, si, :], mask[si])
        p2[v] = new
    return r2, p2


def solve(net, lam, iters, probe=1e-3, method='projection', r=None, p=None, log=None, unused='probe'):
    """Projection, extragradient (method='extragradient') or successive averages
    (method='msa', which ignores lam) method. Unused choices are costed with a probe
    (unused='probe') or by the lower bounds on their limit costs (unused='bound'). Returns the
    final choices and the history (iteration, G_dep, G_turn, total cost) of the iterates."""
    if r is None:
        r, p = initial_choices(net)
    hist = []
    for it in range(iters):
        ld, Cd, Ct = evaluate(net, r, p, probe, unused)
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
            _, Cdh, Cth = evaluate(net, rh, ph, probe, unused)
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


def error_bound(net, r, p, min_flow=1e-6):
    """Largest average saving per traveller, in cost units, that switching would bring in any
    block that carries traffic: (eps_dep, eps_turn).

    Used choices are costed exactly, and unused ones by the lower bounds of lower_bounds, so
    the values bound the left side of the epsilon-DUE inequality for every admissible choice of
    limit costs. Turning blocks that carry less than min_flow vehicles are left out: traces of
    traffic of order 1e-12, which averaging leaves near the end of the horizon, would otherwise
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


def flat(net, r, p):
    """Choice vector u as one array."""
    return np.concatenate([r[od] for od in net.odpairs] + [p[v].ravel() for v in net.diverges])
