import numpy as np
from Models.Common.functions import *


def squaredHingeLoss(beta, X, y, weights, C):
    # The L2 penalty includes the intercept.
    target = np.where(y == 1, 1, -1)
    z = X @ beta
    margin = target * z
    slack = np.maximum(0, 1 - margin)
    W = weights.sum()

    fit = weights @ (slack ** 2)
    penalty = (beta @ beta) / (2 * C)
    loss = (fit + penalty) / W

    error = weights * target * slack
    grad = (-2 * (X.T @ error) + beta / C) / W

    return loss, grad


def predictScores(beta, X):
    return X @ beta


def trainLinearSVM(X, y, C=0.1, max_iters=10000, tolerance=1e-7):

    n, m = X.shape
    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)
    weights = np.where(y == 1, n / (2 * n1), n / (2 * n0))

    def objective(beta):
        return squaredHingeLoss(beta, X, y, weights, C)

    beta = np.zeros(m)
    beta, report = fitObjective(objective, beta, max_iters, tolerance)
    report.update(C=C, max_iters=max_iters, tolerance=tolerance)

    target = np.where(y == 1, 1, -1)
    report["negative_weight"] = float(n / (2 * n0))
    report["positive_weight"] = float(n / (2 * n1))
    report["active_margin_rows"] = int(np.sum(target * (X @ beta) < 1))
    return beta, report
