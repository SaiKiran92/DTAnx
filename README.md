# DTAnx

Computes a dynamic user equilibrium (DUE) for a multi-OD road network, in terms of both
departure time choices and splitting rates at diverges. Network loading uses a cell
transmission model that keeps first-in-first-out (FIFO) order across vehicle types; the
equilibrium is found with a projected-gradient method on the experienced costs (travel
time plus early/late arrival penalties).

## Install

```bash
pip install -e .            # numpy, scipy, networkx
pip install -e ".[test]"    # plus pytest
```

## Quick start

```python
import numpy as np
from dtanx import Controller, FIFO_MODELS
from dtanx.networks import nguyen

np.random.seed(0)                                   # reproducible initial choices
link_info, T, Tm, demands, cost_params = nguyen()   # Nguyen network, 2 origins x 2 destinations
controller = Controller(link_info, T, Tm, FIFO_MODELS, demands, cost_params)
dtchoices, srates = controller.calc_DUE(niter=30, learning_rate=1e-3, solver='projection',
                                        print_iter_measures=True)
print(controller.history[-1])    # Measures(dtc_change=..., ..., dtc_rel_gap=..., srate_rel_gap=...)
```

See `examples/nguyen.py` and `examples/nguyen_example.ipynb`.

### Inputs

* `link_info`: list of `[upnode, downnode, {'length', 'Q', 'w', 'N'}]` (cells, capacity per
  step, backward-wave ratio, jam occupancy per cell). Every node must be a source (0 in,
  1 out), sink (1 in, 0 out), diverge (1 in, >1 out) or merge (>1 in, 1 out).
* `T`, `Tm`: simulation horizon and last allowed departure step.
* `demands`: `{source: array of demand to each sink}`.
* `cost_params`: `alpha` (value of time), `beta` / `gamma` (early / late arrival cost),
  `tstar` (desired arrival time), all per sink, and `M` (penalty for not arriving).

### `calc_DUE` options

| option | meaning |
| --- | --- |
| `solver='slsqp'` | original numerical QP solver for each projection (default, reproduces earlier results exactly) |
| `solver='projection'` | exact closed-form projection onto the simplex; same updates to solver precision, about 2x faster per iteration overall |
| `learning_rate` | a number, or a function of the iteration number for a step-size schedule |
| `tol` | stop once both relative gaps fall below `tol` |
| `out_file` | CSV of per-iteration measures (`None` for no file) |

The six measures, in order, are the RMS change in departure-time choices and in splitting
rates, the mean relative gap of each, and the mean absolute gap of each. The gaps are zero
at equilibrium.

On the Nguyen network, a step size of `1e-3` brings the departure-time relative gap 5 to 9
times lower after 40 iterations than `1e-4` (tested at three demand levels); `3e-3` and above
start to oscillate.

## Package layout

* `dtanx/simulation.py`: `Controller` (DUE iterations), `Network`, `Clock`, base `Link` and `Node`
* `dtanx/fifo.py`: FIFO cell transmission models (`F3Link`, `F3Source`, `F3Sink`, `F3Merge`, `F3Diverge`)
* `dtanx/utils.py`: projections, convergence measures and helpers
* `dtanx/networks.py`: the Nguyen test network

## Tests

```bash
pytest
```

The tests include a regression check against results recorded with the original scripts
(`tests/data/nguyen_original_seed0.npz`).

## References

1. Ukkusuri, S. V., Han, L., & Doan, K. (2012). Dynamic user equilibrium with a path based cell transmission model for general traffic networks. *Transportation Research Part B: Methodological*, 46(10), 1657-1684.
2. Carey, M., Bar-Gera, H., Watling, D., & Balijepalli, C. (2014). Implementing first-in–first-out in the cell transmission model for networks. *Transportation Research Part B: Methodological*, 65, 105-118.
3. Condat, L. (2016). Fast projection onto the simplex and the l1 ball. *Mathematical Programming*, 158, 575-585.
