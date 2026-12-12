"""Simulation framework: clock, network, abstract link/node models and the DUE controller.

Array conventions used throughout:

* ``T``      number of simulation time steps;
* ``ntypes`` number of vehicle types, one per sink (destination);
* departure-time choices of a source have shape ``(T, ntypes)``; for each sink
  they are a probability distribution over the first ``Tm`` time steps;
* splitting rates of a diverge have shape ``(T, out_degree, ntypes)``; for each
  time step and sink they are a distribution over the outgoing links.
"""
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from networkx.algorithms.shortest_paths.weighted import dijkstra_path

from .utils import get_measures, get_node_types, projected_step


class Clock:
    """Discrete simulation clock that runs forward (loading) and backward (costs)."""

    def __init__(self, max_time, start_time=0, interval=1, mode='forward'):
        self._max_time = max_time
        self._start_time = self._time = start_time
        self._interval = interval
        self._mode = mode

    def get_time(self):
        return self._time

    def tick(self):
        self._time += self._interval

    def switch_mode(self):
        if self._mode == 'forward':
            self._time = self._max_time
            self._mode = 'backward'
        else:
            self._time = self._start_time
            self._mode = 'forward'
        self._interval *= -1

    def reset(self):
        self._time = self._start_time
        self._interval = abs(self._interval)
        self._mode = 'forward'


@dataclass
class SimContext:
    """State shared by every element of one simulation.

    Replaces the module-level ``_sim_info`` dictionary of earlier versions, so
    several controllers can now coexist without overwriting each other.
    """
    T: int
    ntypes: int
    params: dict = field(default_factory=dict)
    clock: Clock = None

    def __post_init__(self):
        if self.clock is None:
            self.clock = Clock(max_time=self.T - 1)


class Controller:
    """Computes a dynamic user equilibrium (DUE) in departure times and splitting rates.

    Parameters
    ----------
    link_info : list of ``[upnode, downnode, attrs]``
        Network links; ``attrs`` are passed to the link model (for
        :class:`~dtanx.fifo.F3Link`: ``length``, ``Q``, ``w``, ``N``).
    T : int
        Number of simulation time steps.
    Tm : int
        Departures are allowed only in the first ``Tm`` time steps.
    models : dict
        Model classes keyed by ``'link'``, ``'source'``, ``'sink'``,
        ``'diverge'`` and ``'merge'`` (see :data:`dtanx.fifo.FIFO_MODELS`).
    demands : dict
        Source node -> array of total demand to each sink (length ``ntypes``).
    cost_params : dict
        Cost parameters made available to the models (``alpha``, ``beta``,
        ``gamma``, ``tstar``, ``M`` for the FIFO models).
    dtchoices, srates : dict, optional
        Initial departure-time choices per source and splitting rates per
        diverge. Generated randomly when omitted.
    rng : numpy Generator or RandomState, optional
        Random source for the initial choices. Defaults to numpy's global
        random state, as in earlier versions (so ``np.random.seed`` works).
    """

    def __init__(self, link_info, T, Tm, models, demands, cost_params, dtchoices=None, srates=None,
                 rng=None):
        self.link_info = link_info
        self.T = T
        self.Tm = Tm
        self.models = models
        self.demands = demands
        self.cost_params = cost_params
        self.dtchoices = dtchoices
        self.srates = srates
        self.rng = np.random if rng is None else rng
        self.history = []

        graph = nx.DiGraph(link_info)
        self.sources, self.sinks, self.diverges, self.merges = get_node_types(graph)
        self.ntypes = len(self.sinks)
        self.init_choices(graph)

        for nodeid in self.sources:
            graph.nodes[nodeid].update(nodeid=nodeid, nodetype='source', demands=demands[nodeid],
                                       dtchoices=self.dtchoices[nodeid])
        for sinkno, nodeid in enumerate(self.sinks):
            graph.nodes[nodeid].update(nodeid=nodeid, nodetype='sink', sinkno=sinkno)
        for nodeid in self.diverges:
            graph.nodes[nodeid].update(nodeid=nodeid, nodetype='diverge', srates=self.srates[nodeid])
        for nodeid in self.merges:
            graph.nodes[nodeid].update(nodeid=nodeid, nodetype='merge')

        self.context = SimContext(T=T, ntypes=self.ntypes, params=dict(cost_params))
        self.network = Network(graph, models, self.context)

    def init_choices(self, init_graph):
        """Fill in initial departure-time choices and splitting rates that were not given."""
        paths = {snknode: [dijkstra_path(init_graph, srcnode, snknode, weight='length')
                           for srcnode in self.sources]
                 for snknode in self.sinks}

        def dtchoice_init():
            # Spread departures evenly over 4 random time steps before Tm.
            # np.add.at keeps each column summing to 1 even if a step is drawn twice.
            choices = np.zeros((self.T, self.ntypes))
            np.add.at(choices, self.rng.choice(self.Tm, 4), 0.25)
            return choices

        def srate_init(nodeid):
            # For each sink, follow the shortest path of the first source whose path
            # passes through this node; otherwise pick a random outgoing link.
            out_degree = init_graph.out_degree(nodeid)
            out_edges = list(init_graph.out_edges(nodeid))
            choices = np.zeros((self.T, out_degree, self.ntypes))
            for i, sink in enumerate(self.sinks):
                for path in paths[sink]:
                    if nodeid in path:
                        nxtnodeid = path[path.index(nodeid) + 1]
                        if (nodeid, nxtnodeid) in out_edges:
                            choices[:, out_edges.index((nodeid, nxtnodeid)), i] = 1
                        break
                if np.any(~np.isclose(1, np.sum(choices[:, :, i], axis=1))):
                    choices[:, self.rng.choice(out_degree, 1), i] = 1
            return choices

        if self.dtchoices is None:
            self.dtchoices = {nodeid: dtchoice_init() for nodeid in self.sources}
        if self.srates is None:
            self.srates = {nodeid: srate_init(nodeid) for nodeid in self.diverges}

    def evaluate_costs(self):
        """Load the network with its current choices and return the experienced costs.

        Returns ``(dtccosts, srcosts)``: per source, costs of departing at each
        time, shape ``(T, ntypes)``; per diverge, costs of each outlink, shape
        ``(T, out_degree, ntypes)``.
        """
        self.network.runsim()
        self.network.compute_costs()

        dtccosts, srcosts = {}, {}
        for node in self.network.nodes:
            if node.nodetype == 'source':
                dtccosts[node.nodeid] = node.get_outlink_costs().squeeze(axis=1)  # one outlink
            elif node.nodetype == 'diverge':
                srcosts[node.nodeid] = node.get_outlink_costs()
        return dtccosts, srcosts

    def projected_update(self, dtchoices, srates, dtccosts, srcosts, learning_rate, solver='slsqp'):
        """Projected-gradient step ``P(x - learning_rate * costs)`` for all choices."""
        # Departure times: for each sink, a distribution over the first Tm steps.
        dtchoices_new = {}
        for nodeid in self.sources:
            new = np.zeros_like(dtchoices[nodeid])
            new[:self.Tm, :] = projected_step(dtchoices[nodeid][:self.Tm, :].T,
                                              dtccosts[nodeid][:self.Tm, :].T,
                                              learning_rate, solver).T
            dtchoices_new[nodeid] = new

        # Splitting rates: for each time step and sink, a distribution over outlinks.
        srates_new = {}
        for nodeid in self.diverges:
            srates_new[nodeid] = projected_step(srates[nodeid].transpose(0, 2, 1),
                                                srcosts[nodeid].transpose(0, 2, 1),
                                                learning_rate, solver).transpose(0, 2, 1)
        return dtchoices_new, srates_new

    def iterate(self, learning_rate, solver='slsqp'):
        """Run one loading + cost pass and one projected-gradient update.

        Returns ``(dtchoices_new, srates_new, measures)``; does not apply the update.
        """
        dtccosts, srcosts = self.evaluate_costs()
        dtchoices_new, srates_new = self.projected_update(self.dtchoices, self.srates, dtccosts,
                                                          srcosts, learning_rate, solver)
        measures = get_measures(dtchoices_new, srates_new, self.dtchoices, self.srates,
                                dtccosts, srcosts)
        return dtchoices_new, srates_new, measures

    def calc_DUE(self, niter, learning_rate, out_file='out.csv', print_iter_measures=False,
                 solver='slsqp', tol=None):
        """Iterate towards a dynamic user equilibrium.

        Parameters
        ----------
        niter : int
            Maximum number of iterations.
        learning_rate : float or callable
            Step size of the projected-gradient update, or a function
            ``f(iterno) -> float`` giving a step-size schedule.
        out_file : str or None
            CSV file for the per-iteration measures (no header; columns are the
            iteration number followed by the fields of :class:`~dtanx.utils.Measures`).
            ``None`` writes no file.
        print_iter_measures : bool
            Print the measures of every iteration.
        solver : {'slsqp', 'projection'}
            How each projection onto the simplex is computed. ``'slsqp'``
            (default) reproduces the original numerical QP solver; ``'projection'``
            uses the exact closed-form projection, which gives the same update to
            solver precision and is several times faster.
        tol : float, optional
            Stop early once both relative gaps (``dtc_rel_gap`` and
            ``srate_rel_gap``) fall below ``tol``.

        Returns
        -------
        dtchoices, srates : dict
            The final departure-time choices and splitting rates. The measures of
            every iteration are also kept in ``self.history``.
        """
        step = learning_rate if callable(learning_rate) else (lambda _: learning_rate)
        f = open(out_file, 'w') if out_file is not None else None
        try:
            for iterno in range(niter):
                dtchoices_new, srates_new, measures = self.iterate(step(iterno), solver)
                self.history.append(measures)
                if f is not None:
                    f.write('{0}, {1}, {2}, {3}, {4}, {5}, {6}\n'.format(iterno, *measures))
                self.reset(dtchoices_new, srates_new)
                if print_iter_measures:
                    print('{0:<5} {1:<14.10} {2:<14.10} {3:<14.10}\t {4:<14.10} {5:<14.10} {6:<14.10}'
                          .format(iterno, *measures))
                if tol is not None and measures.dtc_rel_gap < tol and measures.srate_rel_gap < tol:
                    break
        finally:
            if f is not None:
                f.close()
        return self.dtchoices, self.srates

    def reset(self, dtchoices_new, srates_new):
        self.dtchoices = dtchoices_new
        self.srates = srates_new
        self.network.reset(dtchoices_new, srates_new)


class Network(nx.DiGraph):
    """Directed graph whose nodes are node-model objects and whose edges carry link models."""

    def __init__(self, init_graph, models, context):
        self.context = context
        self.T = context.T
        self.ntypes = context.ntypes
        self.clock = context.clock

        self.links = []
        for _, _, edgedata in init_graph.edges(data=True):
            edgedata['link'] = models['link'](context=context, **edgedata)
            self.links.append(edgedata['link'])

        nodes = {}
        for nodeid, nodedata in init_graph.nodes(data=True):
            inlinks = [edgedata['link'] for _, _, edgedata in init_graph.in_edges(nodeid, data=True)]
            outlinks = [edgedata['link'] for _, _, edgedata in init_graph.out_edges(nodeid, data=True)]
            nodes[nodeid] = models[nodedata['nodetype']](inlinks, outlinks, context=context, **nodedata)

        graph_data = []
        for upnodeid, downnodeid, edgedata in init_graph.edges(data=True):
            graph_data.append([nodes[upnodeid], nodes[downnodeid], {'link': edgedata['link']}])
            edgedata['link'].connect_nodes(nodes[upnodeid], nodes[downnodeid])

        super().__init__(graph_data)

    def runsim(self):
        """Forward pass: network loading over all time steps."""
        while self.clock.get_time() < self.T:
            for node in self.nodes:
                node.determine_flows()
            for link in self.links:
                link.update()
            self.clock.tick()
        self.clock.switch_mode()

    def compute_costs(self):
        """Backward pass: experienced costs of every inflow."""
        for link in self.links:
            link.init_cost_computation()
        for node in self.nodes:
            node.init_cost_computation()

        while self.clock.get_time() >= 0:
            for link in self.links:
                link.compute_costs()
            for node in self.nodes:
                node.compute_costs()
            self.clock.tick()
        self.clock.switch_mode()

    def reset(self, dtchoices_new, srates_new):
        self.clock.reset()
        for link in self.links:
            link.reset()
        for node in self.nodes:
            if node.nodetype == 'source':
                node.reset(dtchoices_new[node.nodeid])
            elif node.nodetype == 'diverge':
                node.reset(srates_new[node.nodeid])
            else:
                node.reset()


class Link:
    """Abstract link model made of ``length`` cells.

    Subclasses implement :meth:`update` (forward step), :meth:`init_cost_computation`
    and :meth:`compute_costs` (backward step).
    """

    def __init__(self, length, context, **kwargs):
        self.length = length
        self.context = context
        self.T = context.T
        self.ntypes = context.ntypes
        if type(self) is Link:
            self.reset()

    def get_time(self):
        return self.context.clock.get_time()

    def connect_nodes(self, upnode, downnode):
        self.upnode = upnode
        self.downnode = downnode

    def init_cost_computation(self):
        raise NotImplementedError

    def update(self):
        raise NotImplementedError

    def compute_costs(self):
        raise NotImplementedError

    def reset(self):
        self.occs = np.zeros((self.T + 1, self.length, self.ntypes))      # per-type cell occupancy
        self.flows = np.zeros((self.T, self.length + 1, self.ntypes))     # per-type boundary flows
        self.occs_agg = np.zeros((self.T + 1, self.length))
        self.flows_agg = np.zeros((self.T, self.length + 1))
        self.inflow_costs = np.zeros((self.T, self.ntypes))


class Node:
    """Abstract node model connecting ``inlinks`` to ``outlinks``.

    Subclasses implement :meth:`determine_flows` (forward step),
    :meth:`init_cost_computation` and :meth:`compute_costs` (backward step).
    """

    def __init__(self, inlinks, outlinks, nodeid, nodetype, context):
        self.nodeid = nodeid
        self.inlinks = inlinks
        self.outlinks = outlinks
        self.nodetype = nodetype
        self.in_degree = len(self.inlinks)
        self.out_degree = len(self.outlinks)

        self.context = context
        self.T = context.T
        self.ntypes = context.ntypes

        if type(self) is Node:
            self.reset()

    def get_time(self):
        return self.context.clock.get_time()

    def get_outflows(self, outlink):
        return self.outflows[outlink][self.get_time(), :]

    def get_inflows(self, inlink):
        return self.inflows[inlink][self.get_time(), :]

    def get_inflow_costs(self, inlink, timesteps):
        return self.inflow_costs[inlink][timesteps, :]

    def get_outflow_costs(self, outlink, timesteps):
        return self.outflow_costs[outlink][timesteps, :]

    def init_cost_computation(self):
        raise NotImplementedError

    def determine_flows(self):
        raise NotImplementedError

    def compute_costs(self):
        raise NotImplementedError

    def get_outlink_costs(self):
        """Costs of every outlink, shape ``(T, out_degree, ntypes)``."""
        return np.stack([self.outflow_costs[outlink] for outlink in self.outlinks], axis=1)

    def reset(self):
        self.inflows = {inlink: np.zeros((self.T, self.ntypes)) for inlink in self.inlinks}
        self.inflow_costs = {inlink: np.zeros((self.T, self.ntypes)) for inlink in self.inlinks}
        self.outflows = {outlink: np.zeros((self.T, self.ntypes)) for outlink in self.outlinks}
        self.outflow_costs = {outlink: np.zeros((self.T, self.ntypes)) for outlink in self.outlinks}
        self.cost_calc_info = {}
