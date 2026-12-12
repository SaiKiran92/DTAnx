import numpy as np
import pytest

from dtanx import FIFO_MODELS, Clock, Controller
from dtanx.networks import nguyen


def make_controller(seed=0, d_level=1800, **kwargs):
    np.random.seed(seed)
    link_info, T, Tm, demands, cost_params = nguyen(d_level)
    return Controller(link_info, T, Tm, FIFO_MODELS, demands, cost_params, **kwargs)


def test_clock_forward_backward_reset():
    clock = Clock(max_time=4)
    for _ in range(3):
        clock.tick()
    assert clock.get_time() == 3
    clock.switch_mode()
    assert clock.get_time() == 4
    clock.tick()
    assert clock.get_time() == 3
    clock.reset()
    clock.tick()
    assert clock.get_time() == 1


def test_initial_choices_are_distributions():
    c = make_controller()
    for dt in c.dtchoices.values():
        assert np.allclose(dt[:c.Tm].sum(axis=0), 1)
        assert np.all(dt[c.Tm:] == 0)
    for sr in c.srates.values():
        assert np.allclose(sr.sum(axis=1), 1)


class RepeatingRNG:
    """Draws the same departure time four times (the case the old code got wrong)."""

    def choice(self, n, size):
        return np.zeros(size, dtype=int)


def test_initial_departures_sum_to_one_even_with_repeated_draws():
    c = make_controller(rng=RepeatingRNG())
    for dt in c.dtchoices.values():
        assert np.allclose(dt.sum(axis=0), 1)
        assert np.allclose(dt[0], 1)


def test_loading_conserves_vehicles():
    c = make_controller()
    c.network.runsim()
    total_demand = sum(np.sum(c.demands[k] * c.dtchoices[k]) for k in c.sources)
    entered = sum(l.flows_agg[:, 0].sum() for l in c.network.links if l.upnode.nodetype == 'source')
    on_network = sum(l.occs_agg[-1].sum() for l in c.network.links)
    assert np.isclose(entered, total_demand)
    assert np.isclose(on_network, total_demand)
    for l in c.network.links:
        assert np.all(l.occs_agg >= -1e-6)
        # The first cell of an origin link is the origin queue and the last cell of
        # a destination link stores arrivals; every other cell respects jam density.
        first = 1 if l.upnode.nodetype == 'source' else 0
        last = l.length - 1 if l.downnode.nodetype == 'sink' else l.length
        assert np.all(l.occs_agg[:, first:last] <= l.N + 1e-6)


def test_matches_original_implementation(golden):
    """Same seed and settings as the pre-refactor code -> identical results."""
    c = make_controller()
    for k in c.sources:
        assert np.array_equal(c.dtchoices[k], golden['init_dt_{}'.format(k)])
    for k in c.diverges:
        assert np.array_equal(c.srates[k], golden['init_sr_{}'.format(k)])

    c.network.runsim()
    c.network.compute_costs()
    for l in c.network.links:
        key = '{}_{}'.format(l.upnode.nodeid, l.downnode.nodeid)
        np.testing.assert_allclose(l.occs_agg, golden['occs_agg_' + key], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(l.inflow_costs, golden['inflow_costs_' + key], rtol=1e-12, atol=1e-9)

    c.reset(c.dtchoices, c.srates)
    dt, sr = c.calc_DUE(3, 1e-4, out_file=None)
    np.testing.assert_allclose(np.array(c.history), golden['measures'], rtol=1e-10)
    for k in dt:
        np.testing.assert_allclose(dt[k], golden['final_dt_{}'.format(k)], atol=1e-12)
    for k in sr:
        np.testing.assert_allclose(sr[k], golden['final_sr_{}'.format(k)], atol=1e-12)


def test_projection_solver_agrees_with_original(golden):
    c = make_controller()
    dt, sr = c.calc_DUE(3, 1e-4, out_file=None, solver='projection')
    np.testing.assert_allclose(np.array(c.history), golden['measures'], rtol=1e-5)
    for k in dt:
        np.testing.assert_allclose(dt[k], golden['final_dt_{}'.format(k)], atol=1e-5)
    for k in sr:
        np.testing.assert_allclose(sr[k], golden['final_sr_{}'.format(k)], atol=1e-4)


def test_controllers_do_not_share_state():
    a = make_controller(seed=0)
    a.calc_DUE(1, 1e-4, out_file=None, solver='projection')
    # A second controller with a different horizon used to overwrite global state.
    np.random.seed(5)
    link_info, _, Tm, demands, cost_params = nguyen()
    Controller(link_info, 100, Tm, FIFO_MODELS, demands, cost_params)
    a.calc_DUE(1, 1e-4, out_file=None, solver='projection')

    b = make_controller(seed=0)
    b.calc_DUE(2, 1e-4, out_file=None, solver='projection')
    np.testing.assert_allclose(np.array(a.history), np.array(b.history), rtol=1e-12)


def test_calc_due_options(tmp_path):
    c = make_controller()
    out = tmp_path / 'measures.csv'
    schedule = []
    c.calc_DUE(3, lambda n: schedule.append(n) or 1e-3, out_file=str(out), solver='projection')
    assert schedule == [0, 1, 2]
    rows = out.read_text().strip().splitlines()
    assert len(rows) == 3 and rows[0].startswith('0, ')
    assert c.history[-1]._fields[0] == 'dtc_change'

    c2 = make_controller()
    c2.calc_DUE(10, 1e-4, out_file=None, solver='projection', tol=np.inf)
    assert len(c2.history) == 1


def test_bad_learning_rate_solver_raises():
    c = make_controller()
    with pytest.raises(ValueError):
        c.calc_DUE(1, 1e-4, out_file=None, solver='bogus')
