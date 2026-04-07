"""Example: linear regression on a synthetic dataset."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from models import LinearRegression
from utils import normalize, train_test_split, mean_squared_error, r2_score


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3))
    true_weights = np.array([2.0, -1.5, 0.8])
    y = X.dot(true_weights) + 0.5 + rng.standard_normal(200) * 0.3

    X_norm, _, _ = normalize(X)
    X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=42)

    model = LinearRegression(learning_rate=0.05, n_iterations=500)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"MSE:  {mse:.4f}")
    print(f"R²:   {r2:.4f}")


if __name__ == "__main__":
    main()
