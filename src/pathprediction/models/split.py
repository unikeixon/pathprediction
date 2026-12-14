"""Train/test split by aircraft, shared by all the scripts."""

import numpy as np


def split_aircraft(icaos, test_fraction=0.2, seed=42):
    """Return (train_icaos, test_icaos); the test aircraft are never used for training."""
    icaos = np.sort(np.asarray(list(icaos)))
    np.random.default_rng(seed).shuffle(icaos)
    n_test = int(test_fraction * len(icaos))
    return icaos[n_test:], set(icaos[:n_test])
