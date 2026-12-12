"""DTAnx: dynamic user equilibrium with link-level FIFO loading.

Code for the paper "Error bounds for dynamic user equilibrium with link-level FIFO"
(Mayakuntla, 2026).
"""
from .model import Link, Network, initial_choices, load, costs, lower_bounds, bound_costs, evaluate
from .solvers import gaps, solve, flat, error_bound
from .networks import nguyen_dupuis, ziliaskopoulos, single_queue, tntp_network, sioux_falls

__all__ = ['Link', 'Network', 'initial_choices', 'load', 'costs', 'lower_bounds', 'bound_costs',
           'evaluate', 'gaps', 'solve', 'flat', 'error_bound', 'nguyen_dupuis', 'ziliaskopoulos',
           'single_queue', 'tntp_network', 'sioux_falls']
__version__ = '1.1.0'
