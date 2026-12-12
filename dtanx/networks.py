"""Ready-made test networks."""
import numpy as np


def nguyen(d_level=1800, T=132, Tm=80):
    """The Nguyen network with 2 origins and 2 destinations, as in the example notebook.

    Returns ``(link_info, T, Tm, demands, cost_params)``, ready for
    ``Controller(link_info, T, Tm, FIFO_MODELS, demands, cost_params)``.
    """
    nsinks = 2
    link_nodes = [
        [1, 3], [2, 4], [3, 5], [3, 8], [4, 5], [4, 7], [5, 6], [6, 7], [6, 9], [7, 10], [8, 9], [8, 15],
        [9, 11], [10, 12], [10, 17], [11, 12], [11, 13], [12, 14], [13, 14], [13, 15], [14, 16], [15, 18],
        [16, 17], [16, 18], [17, 20], [18, 19],
    ]
    lengths = [2, 2, 2, 3, 1, 2, 2, 2, 1, 2, 2, 4, 2, 1, 5, 2, 3, 3, 2, 2, 2, 3, 2, 1, 2, 2]
    link_info = [[*nodes, {'length': length, 'Q': 72, 'w': 0.8, 'N': 240}]
                 for nodes, length in zip(link_nodes, lengths)]

    demands = {1: np.array([1] * nsinks) * d_level,
               2: np.array([1] * nsinks) * d_level}
    cost_params = {
        'alpha': np.array([1] * nsinks),     # value of travel time
        'beta': np.array([0.5] * nsinks),    # cost of arriving early
        'gamma': np.array([2] * nsinks),     # cost of arriving late
        'tstar': np.array([60] * nsinks),    # desired arrival time
        'M': 10 * T,                         # penalty for not arriving
    }
    return link_info, T, Tm, demands, cost_params
