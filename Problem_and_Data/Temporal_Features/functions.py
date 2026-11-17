import numpy as np


def buildHistory(Z, t, lags, windows, differences):
    # H = [Z, H_1, ..., H_k].

    day = np.floor(t / 86400)

    n, k = Z.shape
    m = len(lags) + 4 * len(windows) + len(differences)
    H = np.full((n, k + k * m), np.nan)
    H[:, :k] = Z

    # Initialize history at each UTC day boundary.
    _, starts = np.unique(day, return_index=True)
    ends = np.concatenate((starts[1:], [n]))
    for a, b in zip(starts, ends):
        for j in range(k):
            z = Z[a:b, j]
            history = np.column_stack((lagFeatures(z, lags), rollingFeatures(z, windows),
                                       differenceFeatures(z, differences)))
            H[a:b, k + j * m:k + (j + 1) * m] = history

    return H


def historyFeatureNames(num_components, lags, windows, differences):
    # Column order: current PCs, then each component history.
    components = ["PC" + str(j + 1) for j in range(num_components)]
    names = components.copy()
    for pc in components:
        names += [pc + "_lag_" + str(lag) for lag in lags]
        names += [pc + "_past_" + str(w) + "_" + stat
                  for w in windows for stat in ["mean", "std", "min", "max"]]
        names += [pc + "_delta_" + str(lag) for lag in differences]
    return names


def differenceFeatures(z, lags):
    # D[r,j] = z[r] - z[r - lags[j]].
    return z[:, None] - lagFeatures(z, lags)


def lagFeatures(z, lags):
    # L[r,j] = z[r - lags[j]]. Unavailable history is NaN.

    L = np.full((len(z), len(lags)), np.nan)
    for j, lag in enumerate(lags):
        L[lag:, j] = z[:-lag]

    return L


def rollingFeatures(z, windows):
    if len(windows) == 0:
        return np.empty((len(z), 0))

    # P[r,s-1] = z[r-s].
    past = lagFeatures(z, np.arange(1, max(windows) + 1))
    columns = []
    for w in windows:
        P = past[:, :w]
        columns.extend([P.mean(axis=1), P.std(axis=1), P.min(axis=1), P.max(axis=1)])

    # A rolling statistic requires its full past window.
    return np.column_stack(columns)
