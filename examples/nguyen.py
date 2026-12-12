"""Dynamic user equilibrium on the Nguyen network.

Run from the repository root with ``python examples/nguyen.py``.
"""
import numpy as np

from dtanx import FIFO_MODELS, Controller
from dtanx.networks import nguyen

np.random.seed(0)  # reproducible initial choices
link_info, T, Tm, demands, cost_params = nguyen(d_level=1800)
controller = Controller(link_info, T, Tm, FIFO_MODELS, demands, cost_params)

# solver='projection' is the exact closed-form projection (several times faster than
# the original SLSQP solver). A step size of 1e-3 converges much faster on this
# network than the 1e-4 used originally.
dtchoices, srates = controller.calc_DUE(niter=30, learning_rate=1e-3, solver='projection',
                                        out_file='nguyen_measures.csv', print_iter_measures=True)

last = controller.history[-1]
print('\nFinal relative gaps: departure time {:.4f}, splitting rates {:.4f}'.format(
    last.dtc_rel_gap, last.srate_rel_gap))
