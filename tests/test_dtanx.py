import numpy as np
import pytest
import dtanx
from dtanx.diagnostics import random_choices, total_cost_identity, cost_vector
from dtanx.solvers import proj_simplex


def unflat(net, u):
    r, k = {}, 0
    for od in net.odpairs:
        r[od] = u[k:k + net.Tm]; k += net.Tm
    p = {}
    _, p0 = dtanx.initial_choices(net)
    for v in net.diverges:
        n = p0[v].size
        p[v] = u[k:k + n].reshape(p0[v].shape); k += n
    return r, p


@pytest.mark.parametrize('name', ['ziliaskopoulos', 'nguyen_dupuis'])
def test_costs_match_reference(name):
    """Costs at a fixed random choice match those recorded for the paper."""
    ref = np.load('tests/data/reference_costs.npz')
    net = getattr(dtanx, name)()
    F = cost_vector(net, *unflat(net, ref[f'{name}_u']))
    assert np.allclose(F, ref[f'{name}_F'], rtol=0, atol=1e-10)


@pytest.mark.parametrize('name', ['ziliaskopoulos', 'nguyen_dupuis'])
def test_total_cost_identity(name):
    net = getattr(dtanx, name)()
    r, p = random_choices(net, np.random.default_rng(2))
    lhs, rhs = total_cost_identity(net, r, p)
    assert abs(lhs - rhs) <= 1e-12 * abs(rhs)


@pytest.mark.parametrize('x', [0.4, 0.5, 0.6])
def test_single_queue_closed_form(x):
    """Departure costs of the point-queue example match the formula of the paper."""
    net = dtanx.single_queue()
    _, Cd, _ = dtanx.evaluate(net, {('o', 'D'): np.array([x, 1 - x])}, {}, 1e-9)
    psi = lambda t: net.psi(float(t))
    c0 = psi(2) + (psi(1) - psi(2)) / (3 * x)
    c1 = psi(2) + (psi(3) - psi(2)) / (3 * (1 - x)) - net.alpha
    assert np.allclose(Cd[('o', 'D')], [c0, c1])


def test_projection_onto_simplex():
    y = np.random.default_rng(0).normal(size=(50, 7))
    x = proj_simplex(y)
    assert np.allclose(x.sum(1), 1) and (x >= 0).all()
    # optimality: y - x is constant on the support
    for yi, xi in zip(y, x):
        d = (yi - xi)[xi > 0]
        assert np.allclose(d, d[0])


def test_projection_reduces_gap():
    net = dtanx.ziliaskopoulos()
    _, _, h = dtanx.solve(net, 1e-2, 40)
    assert h[-1, 1] < 0.1 * h[0, 1]


def test_logit_converges_below_bound():
    net = dtanx.ziliaskopoulos()
    _, _, h = dtanx.solve_logit(net, 0.1, 60)
    it, res, gd, gt, bd, bt = h[-1]
    assert res < 1e-6 and gd <= bd and gt <= bt
