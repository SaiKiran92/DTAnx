"""Numerical helpers: choice updates, node classification, float comparisons
and convergence measures."""
from collections import namedtuple

import numpy as np
from scipy.optimize import minimize

EPS = 1e-08
MIN_PROP_VALUE = 1e-08


# ---------------------------------------------------------------------------
# Projection of a gradient step onto the probability simplex
# ---------------------------------------------------------------------------

def _qp_objective(x, choices, costs, lr):
    return 0.5 * np.sum(np.power(x - (choices - lr * costs), 2))


def _qp_jacobian(x, choices, costs, lr):
    return x - (choices - lr * costs)


def solveqp(choices, costs, lr):
    """Projected-gradient step solved as a QP with SLSQP (the original solver).

    Solves ``min_x 0.5 * ||x - (choices - lr * costs)||^2`` subject to
    ``0 <= x <= 1`` and ``sum(x) == 1`` and returns scipy's ``OptimizeResult``.
    """
    choices = np.asarray(choices, dtype=float)
    constraint = {
        'type': 'eq',
        'fun': lambda x: np.sum(x) - 1,
        'jac': np.ones_like,
    }
    return minimize(_qp_objective, choices.copy(), args=(choices, costs, lr), jac=_qp_jacobian,
                    method='SLSQP', bounds=[(0, 1)] * len(choices), constraints=[constraint],
                    options={'ftol': 1e-09})


def project_to_simplex(v):
    """Exact Euclidean projection of each row of ``v`` onto the probability simplex.

    This is the closed-form solution of the same QP that :func:`solveqp` solves
    numerically (sort-based algorithm; Held et al. 1974, Duchi et al. 2008,
    Condat 2016). Works on a vector or along the last axis of an array.
    """
    v = np.asarray(v, dtype=float)
    n = v.shape[-1]
    u = -np.sort(-v, axis=-1)                      # sorted in decreasing order
    css = np.cumsum(u, axis=-1) - 1.0
    k = np.arange(1, n + 1)
    cond = u - css / k > 0
    rho = n - 1 - np.argmax(cond[..., ::-1], axis=-1)   # last index where cond holds
    theta = np.take_along_axis(css, rho[..., np.newaxis], axis=-1) / (rho[..., np.newaxis] + 1)
    return np.maximum(v - theta, 0.0)


def projected_step(choices, costs, lr, solver='slsqp'):
    """One projected-gradient update of choice proportions along the last axis.

    ``choices`` and ``costs`` have the same shape; each slice along the last
    axis is a probability vector. Tiny proportions (below ``MIN_PROP_VALUE``)
    are zeroed and the result is renormalised.

    ``solver='slsqp'`` reproduces the original implementation; ``'projection'``
    uses the exact closed-form projection, which is vectorised and much faster.
    """
    choices = np.asarray(choices, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if solver == 'projection':
        new = project_to_simplex(choices - lr * costs)
    elif solver == 'slsqp':
        flat_choices = choices.reshape(-1, choices.shape[-1])
        flat_costs = costs.reshape(-1, costs.shape[-1])
        new = np.stack([solveqp(c, k, lr=lr)['x'] for c, k in zip(flat_choices, flat_costs)])
        new = new.reshape(choices.shape)
    else:
        raise ValueError("solver must be 'slsqp' or 'projection', got {!r}".format(solver))
    new[new < MIN_PROP_VALUE] = 0
    new = new / np.sum(new, axis=-1, keepdims=True)
    assert np.allclose(np.sum(new, axis=-1), 1.)
    return new


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def get_node_types(netgraph):
    """Classify the nodes of a directed graph as sources, sinks, diverges or merges.

    Every node must be exactly one of: source (in 0, out 1), sink (in 1, out 0),
    diverge (in 1, out > 1) or merge (in > 1, out 1).
    """
    sources, sinks, diverges, merges = [], [], [], []
    for nodeid in netgraph.nodes:
        in_degree, out_degree = netgraph.in_degree(nodeid), netgraph.out_degree(nodeid)
        if in_degree == 0 and out_degree == 1:
            sources.append(nodeid)
        elif in_degree == 1 and out_degree == 0:
            sinks.append(nodeid)
        elif in_degree == 1 and out_degree > 1:
            diverges.append(nodeid)
        elif in_degree > 1 and out_degree == 1:
            merges.append(nodeid)
        else:
            raise ValueError(
                'Invalid node type for node {!r}: in-degree {}, out-degree {}. Each node must be a '
                'source (0 in, 1 out), sink (1 in, 0 out), diverge (1 in, >1 out) or merge (>1 in, '
                '1 out).'.format(nodeid, in_degree, out_degree))
    return sources, sinks, diverges, merges


# ---------------------------------------------------------------------------
# Tolerant float comparisons
# ---------------------------------------------------------------------------

def isclose(a, b, rtol=1e-05, atol=1e-08):
    """``np.isclose`` for finite inputs, without its overhead (hot loop in the loading).

    Uses the same test, ``|a - b| <= atol + rtol * |b|``; works on scalars and arrays.
    """
    return np.abs(a - b) <= atol + rtol * np.abs(b)


def float_le(a, b):
    return (a < b) | isclose(a, b, atol=EPS)


def float_ge(a, b):
    return (a > b) | isclose(a, b, atol=EPS)


def float_lne(a, b):
    return (a < b) & ~isclose(a, b, atol=EPS)


def float_gne(a, b):
    return (a > b) & ~isclose(a, b, atol=EPS)


# ---------------------------------------------------------------------------
# Convergence measures
# ---------------------------------------------------------------------------

Measures = namedtuple('Measures', [
    'dtc_change',       # m1: RMS change in departure-time choices
    'srate_change',     # m2: RMS change in splitting rates
    'dtc_rel_gap',      # m3: mean relative gap of departure-time choices
    'srate_rel_gap',    # m4: mean relative gap of splitting rates
    'dtc_gap',          # m5: mean absolute gap of departure-time choices
    'srate_gap',        # m6: mean absolute gap of splitting rates
])
Measures.__doc__ = """Convergence measures of one DUE iteration (in the original m1..m6 order).

A gap is the expected cost under the current choices minus the minimum cost;
a relative gap divides it by the minimum cost. All are zero at equilibrium."""


def get_measures(new_dtchoices, new_srates, old_dtchoices, old_srates, dtccosts, srcosts):
    """Compute the six convergence measures; returns a :class:`Measures` tuple."""
    m1_list, m3_list, m5_list = [], [], []
    for k in old_dtchoices.keys():
        expected = np.sum(old_dtchoices[k] * dtccosts[k], axis=0)
        best = np.min(dtccosts[k], axis=0)
        m1_list.append(np.sqrt(np.mean(np.square(new_dtchoices[k] - old_dtchoices[k]))))
        m3_list.append(np.mean((expected - best) / best))
        m5_list.append(np.mean(expected - best))

    m2_list, m4_list, m6_list = [], [], []
    for k in old_srates:
        expected = np.sum(old_srates[k] * srcosts[k], axis=1)
        best = np.min(srcosts[k], axis=1)
        m2_list.append(np.sqrt(np.mean(np.square(new_srates[k] - old_srates[k]))))
        m4_list.append(np.mean((expected - best) / best))
        m6_list.append(np.mean(expected - best))

    return Measures(np.mean(m1_list), np.mean(m2_list), np.mean(m3_list),
                    np.mean(m4_list), np.mean(m5_list), np.mean(m6_list))
