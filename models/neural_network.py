import numpy as np


class NeuralNetwork:
    """Feedforward neural network with one hidden layer."""

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate
        rng = np.random.default_rng(42)

        # He initialisation for ReLU hidden layer
        self.W1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((1, hidden_size))

        # Xavier initialisation for output layer
        self.W2 = rng.standard_normal((hidden_size, output_size)) * np.sqrt(1 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def fit(self, X, y, n_iterations=1000):
        y = y.reshape(-1, 1) if y.ndim == 1 else y
        for _ in range(n_iterations):
            output, cache = self._forward(X)
            self._backward(X, y, output, cache)

    def predict(self, X):
        output, _ = self._forward(X)
        return output

    def _forward(self, X):
        z1 = X.dot(self.W1) + self.b1
        a1 = self._relu(z1)
        z2 = a1.dot(self.W2) + self.b2
        output = self._sigmoid(z2)
        return output, (z1, a1)

    def _backward(self, X, y, output, cache):
        n_samples = X.shape[0]
        _, a1 = cache

        d_output = output - y
        dW2 = (1 / n_samples) * a1.T.dot(d_output)
        db2 = (1 / n_samples) * np.sum(d_output, axis=0, keepdims=True)

        d_a1 = d_output.dot(self.W2.T) * self._relu_derivative(a1)
        dW1 = (1 / n_samples) * X.T.dot(d_a1)
        db1 = (1 / n_samples) * np.sum(d_a1, axis=0, keepdims=True)

        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_derivative(a):
        return (a > 0).astype(float)

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
