"""Checks used in the paper: the total-cost identity and sampled (pseudo)monotonicity."""
import numpy as np
from .model import allowed_mask, costs, evaluate, initial_choices, load
from .solvers import flat


def cost_vector(net, r, p, probe=1e-3):
    """The cost map F(u) as one array, in the order of flat(net, r, p)."""
    _, Cd, Ct = evaluate(net, r, p, probe)
    return np.concatenate([Cd[od] for od in net.odpairs] + [np.nan_to_num(Ct[v]).ravel() for v in net.diverges])


def random_choices(net, rng, base=None, scale=1.0):
    """Random choices (Dirichlet in every block), or (1 - scale) * base + scale * random."""
    _, p0 = initial_choices(net)
    r = {}
    for od in net.odpairs:
        x = rng.dirichlet(np.ones(net.Tm) * 0.3)
        r[od] = x if base is None else (1 - scale) * base[0][od] + scale * x
    p = {}
    for v in net.diverges:
        mask = allowed_mask(net, v)
        a = np.zeros_like(p0[v])
        for si in range(net.S):
            a[:, si, mask[si]] = rng.dirichlet(np.ones(mask[si].sum()), size=net.T)
        p[v] = a if base is None else (1 - scale) * base[1][v] + scale * a
    return r, p


def sample_pairs(net, npairs, rng, base=None, scale=1.0):
    """For random pairs (u, v): kappa = (F(u)-F(v)).(u-v)/|u-v|^2, the ratio |F(u)-F(v)|/|u-v|,
    and whether the pair violates pseudomonotonicity (F(v).(u-v) > 0 > F(u).(u-v) or the reverse)."""
    out = []
    for _ in range(npairs):
        u = random_choices(net, rng, base, scale)
        v = random_choices(net, rng, base, scale)
        d = flat(net, *u) - flat(net, *v)
        Fu, Fv = cost_vector(net, *u), cost_vector(net, *v)
        a, b = Fv @ d, Fu @ d
        out.append(((Fu - Fv) @ d / (d @ d), np.linalg.norm(Fu - Fv) / np.linalg.norm(d), a * b < 0))
    return np.array(out)


def total_cost_identity(net, r, p):
    """Both sides of the total-cost identity: sum of departures times departure costs, and
    sum_t psi(t) A_t - alpha * sum tau d_tau + Psi_bar * (travellers not arrived)."""
    ld = load(net, r, p)
    Cd, _, _ = costs(net, ld, p, probe=0.0)
    lhs = sum((net.demand[od] * r[od] * Cd[od]).sum() for od in net.odpairs)
    tt = np.arange(net.T)
    arr = sum(ld['exit'][k].sum(0) for k, l in enumerate(net.links) if l.head in net.dests)
    dep = sum(net.demand[od] * r[od] for od in net.odpairs)
    rhs = ((net.psi(tt.astype(float)) * arr).sum() - net.alpha * (np.arange(net.Tm) * dep).sum()
           + net.Psi_bar * (sum(net.demand.values()) - arr.sum()))
    return lhs, rhs
