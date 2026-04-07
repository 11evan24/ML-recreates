import numpy as np


def normalize(X):
    """Zero-mean, unit-variance normalisation (z-score) applied column-wise."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # avoid division by zero for constant features
    return (X - mean) / std, mean, std


def train_test_split(X, y, test_size=0.2, random_state=None):
    """Split arrays into train and test subsets."""
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)

    indices = rng.permutation(n_samples)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
