"""DTAnx: dynamic user equilibrium with link-level FIFO loading.

Code for the paper "Convergent algorithms for dynamic user equilibrium" (Mayakuntla, 2026).
"""
from .model import Link, Network, initial_choices, load, costs, evaluate
from .solvers import gaps, solve, solve_logit, logit_map, gibbs_bounds, flat, certificate
from .networks import nguyen_dupuis, ziliaskopoulos, single_queue

__all__ = ['Link', 'Network', 'initial_choices', 'load', 'costs', 'evaluate', 'gaps', 'solve',
           'solve_logit', 'logit_map', 'gibbs_bounds', 'flat', 'certificate', 'nguyen_dupuis', 'ziliaskopoulos',
           'single_queue']
__version__ = '1.0.0'
