"""Binary logistic regression written with NumPy, not sklearn or SciPy."""
import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.05, epochs=600, l2=0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2

    @staticmethod
    def sigmoid(z):
        # Clipping prevents overflow in the exponential.
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        # Learn preprocessing from training data only.
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
        X = (X - self.mean) / self.std
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        n = weight.sum()
        self.loss_history = []
        for epoch in range(self.epochs):
            z = X @ self.weights + self.bias
            p = self.sigmoid(z)
            error = (p - y) * weight
            # Gradient of mean binary cross-entropy + L2 penalty.
            dw = X.T @ error / n + self.l2 * self.weights
            db = error.sum() / n
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            if epoch % 50 == 0:
                loss = np.sum(weight * (np.logaddexp(0, z) - y * z)) / n + 0.5 * self.l2 * np.sum(self.weights ** 2)
                self.loss_history.append(float(loss))
        return self

    def predict_proba(self, X):
        X = (np.asarray(X, dtype=float) - self.mean) / self.std
        p = self.sigmoid(X @ self.weights + self.bias)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
