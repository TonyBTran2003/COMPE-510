import numpy as np
from Models.Common.functions import *
from sklearn.tree import DecisionTreeClassifier


def predictScores(trees, alpha, X):
    votes = np.column_stack([np.where(tree.predict(X) == 1, 1, -1) for tree in trees])
    return votes @ alpha


def trainAdaBoost(X_train, y_train, X_val, y_val, max_rounds=100,
                  learning_rate=0.5, patience=20, min_leaf=5, seed=42):

    # sum(w[y == c]) = 1/2.
    n0 = np.sum(y_train == 0)
    n1 = np.sum(y_train == 1)
    weights = np.where(y_train == 1, 1 / (2 * n1), 1 / (2 * n0))
    trees, coefficients = [], []
    votes = []
    rng = np.random.RandomState(seed)
    best_ap, best_round = -1.0, 0
    stop_reason = "maximum rounds"

    for step in range(max_rounds):
        tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=min_leaf,
                                      random_state=rng.randint(2147483647))
        tree.fit(X_train, y_train, sample_weight=weights)
        predicted = tree.predict(X_train)
        weights, alpha, error = updateWeights(weights, y_train, predicted, learning_rate)
        if alpha == 0:
            stop_reason = "weak learner error reached one half"
            break

        trees.append(tree)
        coefficients.append(alpha)
        h = np.where(tree.predict(X_val) == 1, 1, -1)
        votes.append(h)
        B = np.column_stack(votes)
        a = np.array(coefficients)
        scores = B @ a
        ap = averagePrecision(y_val, scores)
        if ap > best_ap:
            best_ap, best_round = ap, step + 1
        print(f"Round {step + 1}: error={error:.5f}, Thursday AP={ap:.5f}")

        if error == 0:
            stop_reason = "perfect training weak learner"
            break
        if step + 1 - best_round >= patience:
            stop_reason = "validation AP patience"
            break

    report = {"evaluated_rounds": len(trees), "selected_rounds": best_round,
              "best_validation_ap": float(best_ap), "stop_reason": stop_reason,
              "max_rounds": max_rounds, "learning_rate": learning_rate, "patience": patience,
              "min_samples_leaf": min_leaf, "seed": seed}
    return trees[:best_round], np.array(coefficients[:best_round]), report


def updateWeights(weights, y, predicted, learning_rate):
    wrong = predicted != y
    error = weights @ wrong / weights.sum()
    if error >= 0.5 - 1e-12:
        return weights.copy(), 0.0, error

    # Bound zero error in log((1-e)/e).
    e = max(error, 1e-15)
    alpha = learning_rate * 0.5 * np.log((1 - e) / e)
    agreement = np.where(wrong, -1, 1)
    weights = weights * np.exp(-alpha * agreement)
    weights = weights / weights.sum()
    return weights, alpha, error
