import numpy as np


def mean_squared_error(y_true, y_pred):
    """Mean squared error."""
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    """Coefficient of determination (R²)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def accuracy(y_true, y_pred):
    """Classification accuracy."""
    return np.mean(y_true == y_pred)
