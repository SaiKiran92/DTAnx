import os

import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(__file__), 'data')


@pytest.fixture(scope='session')
def golden():
    """Outputs of the original (pre-refactor) code on Nguyen, seed 0, 3 iterations."""
    with np.load(os.path.join(DATA, 'nguyen_original_seed0.npz')) as data:
        return dict(data)
