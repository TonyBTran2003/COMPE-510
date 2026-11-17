import numpy as np
from Models.Common.functions import *


def predictScores(beta, X):
    return sigmoid(X @ beta)


def sigmoid(z):
    # sigma(z) = exp(-log(1 + exp(-z))).
    return np.exp(-np.logaddexp(0, -z))


def likelihoodFunction(beta, X, y, weights, C):
    # r = [0, beta_1, ..., beta_p].
    z = X @ beta
    p = sigmoid(z)
    slopes = beta.copy()
    slopes[0] = 0
    W = weights.sum()

    row_likelihood = y * z - np.logaddexp(0, z)
    fit = weights @ row_likelihood
    penalty = (slopes @ slopes) / (2 * C)
    likelihood = (fit - penalty) / W

    error = y - p
    grad = (X.T @ (weights * error) - slopes / C) / W

    return likelihood, grad


def trainLogisticRegression(X, y, C=0.1, max_iters=2000, tolerance=1e-4):

    n, m = X.shape
    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)
    weights = np.where(y == 1, n / (2 * n1), n / (2 * n0))

    # L-BFGS minimizes -likelihood.
    def objective(beta):
        likelihood, grad = likelihoodFunction(beta, X, y, weights, C)
        return -likelihood, -grad

    beta = np.zeros(m)
    beta, report = fitObjective(objective, beta, max_iters, tolerance)
    report.update(C=C, max_iters=max_iters, tolerance=tolerance)
    report["negative_weight"] = float(n / (2 * n0))
    report["positive_weight"] = float(n / (2 * n1))
    return beta, report
