import numpy as np


def featureNormalize(X):

    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1  # Use scale one for a constant training column.
    Z = (X - mu) / sigma

    return Z, mu, sigma


def projectPCA(Z, V):
    return Z @ V


def fitPCA(Z, variance=0.95):

    # Z = U @ diag(s) @ Vt, with s in descending order.
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)

    ratio = s ** 2 / np.sum(s ** 2)
    cumulative = np.cumsum(ratio)
    k = 1
    while k < len(s) and cumulative[k - 1] < variance:
        k += 1
    V = Vt[:k].T

    return V, ratio
