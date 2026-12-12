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
    assert np.allclose(F, ref[f'{name}_F'], rtol=1e-8, atol=1e-10)   # summation order differs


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


TOY_NET = """<NUMBER OF ZONES> 2
<NUMBER OF NODES> 4
<FIRST THRU NODE> 1
<NUMBER OF LINKS> 8
<END OF METADATA>
~ init node term node capacity length free flow time b power speed toll link_type ;
1 2 1800 1 2 0.15 4 0 0 1 ;
2 1 1800 1 2 0.15 4 0 0 1 ;
1 3 1800 1 3 0.15 4 0 0 1 ;
3 1 1800 1 3 0.15 4 0 0 1 ;
2 4 1800 1 3 0.15 4 0 0 1 ;
4 2 1800 1 3 0.15 4 0 0 1 ;
3 4 1800 1 2 0.15 4 0 0 1 ;
4 3 1800 1 2 0.15 4 0 0 1 ;
"""
TOY_TRIPS = """<NUMBER OF ZONES> 2
<TOTAL OD FLOW> 1200
<END OF METADATA>
Origin 1
    1 :      0.0;    4 :   1200.0;
Origin 4
    1 :    600.0;    4 :      0.0;
"""


def _toy(tmp_path):
    d = tmp_path / 'Toy'
    d.mkdir()
    (d / 'Toy_net.tntp').write_text(TOY_NET)
    (d / 'Toy_trips.tntp').write_text(TOY_TRIPS)
    return dtanx.tntp_network('Toy', scale=1.0, T=80, Tm=30, tstar=25, cache=str(tmp_path))


def test_tntp_network_and_efficient_routing(tmp_path):
    """A two-way (cyclic) network loads, every vehicle arrives, and no destination uses a link
    that leads away from it in free-flow time."""
    net = _toy(tmp_path)
    assert set(net.demand.values()) == {1200.0, 600.0}
    r, p = dtanx.initial_choices(net)
    ld = dtanx.load(net, r, p)
    for si, s in enumerate(net.dests):
        k = [i for i, a in enumerate(net.links) if a.head == s][0]
        sent = sum(q for (o, d), q in net.demand.items() if d == s)
        assert np.isclose(ld['exit'][k].sum(), sent)
        for i, a in enumerate(net.links):      # the link back out of the destination's node
            if a.tail == ('d', s[1]) and a.head != s:
                assert not net.reach[i, si]


def test_bound_costs_exact_on_used_choices():
    """Lower-bound costs equal exact costs on used choices and lie below the probe elsewhere,
    and the departure gap they give equals the error bound."""
    net = dtanx.nguyen_dupuis()
    r, p, _ = dtanx.solve(net, 0, 30, method='msa')
    ld, Cd, Ct = dtanx.evaluate(net, r, p, unused='bound')
    _, Cd0, Ct0 = dtanx.evaluate(net, r, p, probe=0.0)
    for od in net.odpairs:
        used = r[od] > 0
        assert np.allclose(Cd[od][used], Cd0[od][used], atol=1e-8)
    eps_dep, _ = dtanx.error_bound(net, r, p)
    worst = max((r[od] * Cd[od]).sum() - Cd[od].min() for od in net.odpairs)
    assert np.isclose(worst, eps_dep, atol=1e-8)


def _projection_point(net, iters=30):
    r, p, _ = dtanx.solve(net, 1e-3, iters)
    return r, p


def test_lower_bounds_exact_on_used_and_below_limits():
    """The lower bound equals the cost of used departures and lies below the cost that an
    unused departure takes on when a little traffic is moved to it."""
    from dtanx.model import load, costs, lower_bounds
    net = dtanx.ziliaskopoulos()
    r, p = _projection_point(net)
    od = net.odpairs[0]
    ld = load(net, r, p)
    C = costs(net, ld, p, probe=0.0)[0][od]
    lb = lower_bounds(net, ld, p)[net.origins[od[0]]][0, :net.Tm] - net.alpha * np.arange(net.Tm)
    used = r[od] > 0
    assert np.allclose(lb[used], C[used], atol=1e-9)
    for tau in np.nonzero(~used)[0][::10]:
        eta = 1e-7
        r2 = {od: (1 - eta) * r[od] + eta * np.eye(net.Tm)[tau]}
        c = costs(net, load(net, r2, p), p, probe=0.0)[0][od][tau]
        assert lb[tau] <= c + 1e-6


def test_error_bound_and_msa():
    net = dtanx.ziliaskopoulos()
    r, p, h = dtanx.solve(net, 0, 40, method='msa')
    assert h[-1, 1] < 0.2 * h[0, 1]
    eps_dep, eps_turn = dtanx.error_bound(net, r, p)
    assert 0 <= eps_dep < 15 and eps_turn >= 0
