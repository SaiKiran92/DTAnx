# DTAnx

Dynamic user equilibrium (DUE) with departure-time and route choice, in discrete time, with
first-in-first-out (FIFO) loading at the level of links. This is the code for the paper
*Error bounds for dynamic user equilibrium with link-level FIFO* (Mayakuntla, 2026). The notebooks
reproduce every number, table and figure in it.

Travellers choose a departure time and, at each diverge, an outgoing link for their destination.
Loading uses the cell transmission model (or a point queue on any link). The package computes the
costs of all choices by one backward recursion, and finds equilibria with three algorithms:
projection, extragradient and the method of successive averages. `error_bound` bounds how far any
point is from an equilibrium. Networks with cycles are supported, and the Sioux Falls and Anaheim
networks can be loaded from the Transportation Networks for Research repository.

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

r, p, hist = dtanx.solve(net, lam=0, iters=200, method='msa', unused='bound')

eps_dep, eps_turn = dtanx.error_bound(net, r, p)              # minutes, worst block
```

* `r[(o, s)]`: departure-time proportions of OD pair `(o, s)`, one per allowed departure step.
* `p[v]`: turning proportions at diverge `v`, indexed by step, destination and outgoing link.
* `G_dep`, `G_turn`: relative gaps, the average saving per traveller that switching to the
  cheapest choice would bring, as a share of cost, averaged over blocks. They use the costs that
  the method uses and are meant to show progress.
* `unused='probe'` (default) costs unused choices by a small probe of traffic sent behind the
  existing traffic. `unused='bound'` costs them by the lower bounds instead, which equal the exact
  costs on used choices; every fixed point of the projection map is then an equilibrium, and the
  departure gap equals the error bound. `solve` and `evaluate` take this argument.
* `dtanx.error_bound(net, r, p)` returns `(eps_dep, eps_turn)`: the most that travellers of any
  departure or turning block that carries traffic could save on average by switching, in cost
  units. Used choices are costed exactly and unused ones by a proved lower bound
  (`dtanx.lower_bounds`), so the point is an eps-DUE for every admissible cost of unused choices.
* `dtanx.evaluate(net, r, p)` returns the loading and the costs of all choices.
* `method='extragradient'` and `method='msa'` in `solve` give the extragradient method and the
  method of successive averages.
* `load` now also returns the sending flows (`'send'`), which the lower bounds use.

## Larger networks

```python
net = dtanx.sioux_falls(scale=0.2)          # 148 links after expansion, 528 OD pairs
net = dtanx.tntp_network('Anaheim')         # 1330 links, 1406 OD pairs
```

`tntp_network(folder)` reads a network from the
[Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks)
repository. It downloads the two files it needs on first use and caches them in
`~/.cache/dtanx`; no data are stored here. The repository's data are for academic research, and
it asks any publication that uses them to cite it: Transportation Networks for Research Core Team,
*Transportation Networks for Research*, https://github.com/bstabler/TransportationNetworks.
Each link becomes one-minute cells, each node a merge, an internal point queue and a diverge, and
destination traffic uses only links that bring it strictly closer to its destination in free-flow
time (`Network(..., routing='efficient')`).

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
| `02_projection_extragradient.ipynb` | the projection, extragradient and successive-averages runs, their error bounds, and probe against lower-bound costs at three demand levels (tables and figure) |
| `03_monotonicity.ipynb` | sampled violations of (pseudo)monotonicity |
| `04_large_networks.ipynb` | Sioux Falls and Anaheim (table and figure) |

Notebooks 2 and 3 take several minutes each, and notebook 4 about an hour.

## Versions

Version 1.1 removes the logit iteration (`solve_logit`, `logit_map`, `gibbs_bounds`), renames
`certificate` to `error_bound`, adds `unused='bound'`, networks with cycles, the TNTP loader, and
makes loading about twice as fast.


Version 1.0 is a rewrite. The old `Controller` interface and its `solver` options are gone;
`solve` replaces `Controller.calc_DUE`. Loading now follows the paper's model
exactly, so numbers differ from versions before 1.0.
