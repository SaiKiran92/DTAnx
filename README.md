# DTAnx

Dynamic user equilibrium (DUE) with departure-time and route choice, in discrete time, with
first-in-first-out (FIFO) loading at the level of links. This is the code for the paper
*Convergent algorithms for dynamic user equilibrium* (Mayakuntla, 2026). The notebooks
reproduce every number, table and figure in it.

Travellers choose a departure time and, at each diverge, an outgoing link for their destination.
Loading uses the cell transmission model (or a point queue on any link). The package computes the
costs of all choices by one backward recursion, and finds equilibria with three algorithms:
projection, extragradient and the (damped) logit fixed-point iteration.

## Install

```bash
pip install -e .                 # numpy only
pip install -e ".[notebooks]"    # plus matplotlib and jupyter
pip install -e ".[test]"         # plus pytest
```

## Quick start

```python
import dtanx

net = dtanx.nguyen_dupuis()                                   # 26 links, 4 OD pairs
r, p, hist = dtanx.solve(net, lam=1e-3, iters=200)           # projection method
print(hist[-1])                                               # iteration, G_dep, G_turn, total cost

r, p, hist = dtanx.solve_logit(net, theta=0.3, iters=300, damping=0.1)
print(hist[-1])           # iteration, residual, G_dep, G_turn, bound on G_dep, bound on G_turn
```

* `r[(o, s)]`: departure-time proportions of OD pair `(o, s)`, one per allowed departure step.
* `p[v]`: turning proportions at diverge `v`, indexed by step, destination and outgoing link.
* `G_dep`, `G_turn`: relative gaps, the average saving per traveller that switching to the
  cheapest choice would bring, as a share of cost. They are zero at a DUE, and any run's gap
  certifies its result.
* `dtanx.evaluate(net, r, p)` returns the loading and the costs of all choices.
* `method='extragradient'` in `solve` gives the extragradient method.

## Building a network

```python
from dtanx import Link, Network

links = [Link('o', 'a', 0),                 # origin queue: tail, head, cells (0 for the queue)
         Link('a', 'b', 2), Link('a', 'c', 3),
         Link('b', 'D', 1), Link('c', 'D', 1)]
net = Network(links, origins={'o': 0}, dests=['D'], demand={('o', 'D'): 900.0},
              T=60, Tm=40, tstar=30)
```

`Link` also takes the capacity `Q`, jam occupancy `N`, backward wave ratio `w`, and `pq=True`
for a point queue. `Network` takes the schedule cost parameters `alpha`, `beta`, `gamma` and the
desired arrival step `tstar`.

## Notebooks

| Notebook | Reproduces |
| --- | --- |
| `01_point_queue.ipynb` | the single point queue whose cost map is not monotone |
| `02_projection_extragradient.ipynb` | the projection and extragradient runs (table and figure) |
| `03_monotonicity.ipynb` | sampled violations of (pseudo)monotonicity, estimates of `L` and `kappa` |
| `04_logit.ipynb` | the logit equilibria (table and figure) |

Notebooks 2 to 4 take several minutes each.

## Version 1.0

Version 1.0 is a rewrite. The old `Controller` interface and its `solver` options are gone;
`solve` and `solve_logit` replace `Controller.calc_DUE`. Loading now follows the paper's model
exactly, so numbers differ from versions before 1.0.
