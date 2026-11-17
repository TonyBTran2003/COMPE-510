import numpy as np
from Models.Common.functions import *


def selectSmoothing(X_train, y_train, X_val, y_val, candidates):
    candidates = np.unique(candidates)
    table = []
    for smoothing in candidates:
        mu, variance, priors = trainGaussianNB(X_train, y_train, smoothing)
        scores = predictScores(mu, variance, priors, X_val)
        ap = averagePrecision(y_val, scores)
        table.append([smoothing, ap])
        print(f"Smoothing={smoothing:g}: Thursday AP={ap:.5f}")
    table = np.array(table)
    best = np.argmax(table[:, 1])  # Exact AP ties retain the smaller smoothing value.
    return table[best, 0], table


def predictScores(mu, variance, priors, X):
    distance_0 = (X - mu[0]) ** 2 / variance[0]
    distance_1 = (X - mu[1]) ** 2 / variance[1]
    log_ratio = np.log(variance[0]) - np.log(variance[1])
    evidence = log_ratio + (distance_0 - distance_1)
    return np.log(priors[1] / priors[0]) + 0.5 * evidence.sum(axis=1)


def trainGaussianNB(X, y, smoothing=1e-9):

    n = len(X)
    mu, variance, priors = [], [], []
    for c in [0, 1]:
        X_c = X[y == c]
        mu.append(X_c.mean(axis=0))
        variance.append(X_c.var(axis=0))
        priors.append(len(X_c) / n)
    mu = np.array(mu)
    variance = np.array(variance)
    priors = np.array(priors)
    epsilon = smoothing * max(X.var(axis=0).max(), 1e-15)
    return mu, variance + epsilon, priors
