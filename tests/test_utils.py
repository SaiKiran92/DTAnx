import networkx as nx
import numpy as np
import pytest

from dtanx.utils import (MIN_PROP_VALUE, float_le, float_lne, get_node_types, isclose,
                         project_to_simplex, projected_step, solveqp)


def qp_objective(x, y):
    return 0.5 * np.sum((x - y) ** 2)


@pytest.mark.parametrize('n', [1, 2, 3, 10, 80])
def test_projection_is_on_simplex_and_optimal(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        y = rng.normal(scale=rng.choice([1e-3, 1, 100]), size=n)
        x = project_to_simplex(y)
        assert np.all(x >= 0)
        assert np.isclose(x.sum(), 1)
        # KKT: x = max(y - theta, 0) with one threshold theta for the active entries
        theta = y[x > 0] - x[x > 0]
        assert np.allclose(theta, theta[0])
        assert np.all(y[x == 0] <= theta[0] + 1e-12)


def test_projection_matches_slsqp_and_is_at_least_as_good():
    rng = np.random.default_rng(0)
    for n in [2, 3, 5, 20]:
        for _ in range(10):
            choices = project_to_simplex(rng.random(n))
            costs = rng.random(n) * 100
            y = choices - 1e-3 * costs
            exact = project_to_simplex(y)
            numeric = solveqp(choices, costs, lr=1e-3)['x']
            assert np.allclose(exact, numeric, atol=1e-4)
            assert qp_objective(exact, y) <= qp_objective(numeric, y) + 1e-12


def test_projection_is_vectorised_over_rows():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(4, 7, 3))
    rows = np.stack([project_to_simplex(r) for r in y.reshape(-1, 3)]).reshape(y.shape)
    assert np.allclose(project_to_simplex(y), rows)


@pytest.mark.parametrize('solver', ['slsqp', 'projection'])
def test_projected_step_returns_distributions(solver):
    rng = np.random.default_rng(2)
    choices = project_to_simplex(rng.random((5, 4)))
    costs = rng.random((5, 4)) * 50
    new = projected_step(choices, costs, 1e-2, solver)
    assert new.shape == choices.shape
    assert np.allclose(new.sum(axis=-1), 1)
    assert np.all((new == 0) | (new >= MIN_PROP_VALUE))


def test_projected_step_solvers_agree():
    rng = np.random.default_rng(3)
    choices = project_to_simplex(rng.random((6, 3)))
    costs = rng.random((6, 3)) * 50
    assert np.allclose(projected_step(choices, costs, 1e-3, 'slsqp'),
                       projected_step(choices, costs, 1e-3, 'projection'), atol=1e-4)


def test_projected_step_rejects_unknown_solver():
    with pytest.raises(ValueError):
        projected_step(np.ones(2) / 2, np.ones(2), 1e-3, 'newton')


def test_isclose_matches_numpy():
    rng = np.random.default_rng(4)
    a = rng.normal(size=1000)
    b = a + rng.normal(scale=1e-7, size=1000) * rng.integers(0, 2, size=1000)
    for atol in [1e-8, 1e-6]:
        assert np.array_equal(isclose(a, b, atol=atol), np.isclose(a, b, atol=atol))
        for x, y in zip(a[:50], b[:50]):
            assert bool(isclose(x, y, atol=atol)) == bool(np.isclose(x, y, atol=atol))


def test_float_comparisons():
    assert float_le(1.0, 1.0 + 1e-10)
    assert float_le(1.0 + 1e-10, 1.0)
    assert not float_lne(1.0, 1.0 + 1e-10)
    assert float_lne(1.0, 2.0)
    assert np.array_equal(float_lne(np.array([1.0, 3.0]), np.array([2.0, 2.0])), [True, False])


def test_node_types():
    g = nx.DiGraph([(1, 3), (2, 3), (3, 4), (4, 5), (4, 6)])
    sources, sinks, diverges, merges = get_node_types(g)
    assert sources == [1, 2]
    assert sinks == [5, 6]
    assert diverges == [4]
    assert merges == [3]


def test_invalid_node_type_raises_value_error():
    g = nx.DiGraph([(1, 3), (2, 3), (3, 4), (3, 5)])  # node 3: 2 in, 2 out
    with pytest.raises(ValueError, match='node 3'):
        get_node_types(g)
