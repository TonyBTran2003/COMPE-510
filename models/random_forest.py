"""Random forest from scratch: bootstrap sampling, CART and averaging.

NumPy performs arithmetic/sorting only; no library tree or forest is used.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Node:
    probability: float
    feature: int | None = None
    threshold: float | None = None
    left: 'Node | None' = None
    right: 'Node | None' = None


class DecisionTree:
    def __init__(self, max_depth, min_leaf, rng):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.rng = rng

    @staticmethod
    def gini(p):
        # Binary Gini impurity = 1 - p^2 - (1-p)^2.
        return 2 * p * (1 - p)

    def best_split(self, X, y):
        n, d = X.shape
        best_gain = 0.0
        best = None
        parent = self.gini(y.mean())
        # Randomly choose sqrt(d) features independently at every node.
        features = self.rng.choice(d, size=max(1, int(np.sqrt(d))), replace=False)
        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            values, labels = X[order, feature], y[order]
            # Candidate split after each sorted row, except the last.
            left_n = np.arange(1, n)
            right_n = n - left_n
            left_positive = np.cumsum(labels)[:-1]
            right_positive = labels.sum() - left_positive
            left_gini = self.gini(left_positive / left_n)
            right_gini = self.gini(right_positive / right_n)
            gain = parent - (left_n * left_gini + right_n * right_gini) / n
            # Skip duplicate values and leaves with too few samples.
            valid = ((values[:-1] < values[1:]) & (left_n >= self.min_leaf)
                     & (right_n >= self.min_leaf))
            gain[~valid] = -np.inf
            i = int(np.argmax(gain))
            if gain[i] > best_gain + 1e-12:
                best_gain = gain[i]
                threshold = float(values[i] + (values[i + 1] - values[i]) / 2)
                best = int(feature), threshold
        return best

    def grow(self, X, y, depth=0):
        node = Node(float(y.mean()))
        # A leaf stores the fraction of training samples labeled attack.
        if (depth >= self.max_depth or len(y) < 2 * self.min_leaf
                or y.min() == y.max()):
            return node
        split = self.best_split(X, y)
        if split is None:
            return node
        node.feature, node.threshold = split
        left = X[:, node.feature] <= node.threshold
        node.left = self.grow(X[left], y[left], depth + 1)
        node.right = self.grow(X[~left], y[~left], depth + 1)
        return node

    def fit(self, X, y):
        self.root = self.grow(X, y)
        return self

    def predict_one(self, row):
        node = self.root
        while node.feature is not None:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.probability

    def scores(self, X):
        return np.array([self.predict_one(row) for row in X])


class RandomForest:
    def __init__(self, n_trees=30, max_depth=8, min_leaf=10, seed=510):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        self.trees = []
        probabilities = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if probabilities is not None:
            probabilities = probabilities / probabilities.sum()
        for _ in range(self.n_trees):
            # Sample n training rows with replacement (bootstrap).
            indices = (rng.integers(0, len(y), size=len(y)) if probabilities is None
                       else rng.choice(len(y), size=len(y), replace=True, p=probabilities))
            tree_rng = np.random.default_rng(rng.integers(0, 2**32))
            tree = DecisionTree(self.max_depth, self.min_leaf, tree_rng)
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        # Average the attack probabilities predicted by the trees.
        p = np.mean([tree.scores(X) for tree in self.trees], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
