import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import csv
import json


def evaluateSplits(y_val, y_test, val_scores, test_scores, threshold, default_threshold=0.0):
    rows = []
    for split, y, scores in [("validation", y_val, val_scores), ("test", y_test, test_scores)]:
        for selection, cutoff in [("default", default_threshold), ("validation_selected", threshold)]:
            metrics = evaluatePerformance(y, scores, cutoff)
            rows.append({"split": split, "selection": selection, "threshold": float(cutoff), **metrics})
            if selection == "validation_selected":
                print(split, metrics)
    return rows


def fitObjective(objective, beta, max_iters, tolerance):
    with threadpool_limits(limits=4):
        result = minimize(objective, beta, jac=True, method="L-BFGS-B",
                          options={"maxiter": max_iters, "gtol": tolerance,
                                   "ftol": 1e-14, "maxls": 50})
    report = {"iterations": int(result.nit), "objective": float(result.fun),
              "gradient_max": float(np.max(np.abs(result.jac))),
              "converged": bool(result.success), "message": str(result.message)}
    return result.x, report


def loadHistory(filename):
    with np.load(filename) as data:
        return (data["H_train"], data["H_val"], data["H_test"],
                data["y_train"], data["y_val"], data["y_test"])


# Metric order: AP, precision, recall, F1, accuracy, FPR, TP, FP, FN, TN.


def evaluatePerformance(y, scores, threshold):
    names = ["average_precision", "attack_precision", "attack_recall", "attack_f1",
             "accuracy", "false_positive_rate", "true_positives", "false_positives",
             "false_negatives", "true_negatives"]
    values = scoreMetrics(y, scores, threshold)
    return dict(zip(names, values))


def scoreMetrics(y, scores, threshold):
    predicted = scores >= threshold
    tp = int(np.sum((y == 1) & predicted))
    fp = int(np.sum((y == 0) & predicted))
    fn = int(np.sum((y == 1) & ~predicted))
    tn = int(np.sum((y == 0) & ~predicted))


    AP = averagePrecision(y, scores)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    accuracy = (tp + tn) / len(y)
    false_positive_rate = fp / max(fp + tn, 1)
    return AP, precision, recall, f1, accuracy, false_positive_rate, tp, fp, fn, tn


def averagePrecision(y, scores):
    # AP = sum_g (R_g - R_(g-1)) P_g.
    precision, recall, thresholds = precisionRecallCurve(y, scores)
    return float(np.sum(np.diff(recall) * precision[1:]))


def precisionRecallCurve(y, scores):
    order = np.argsort(-scores, kind="stable")
    positive = y[order] == 1
    scores = scores[order]
    changes = np.flatnonzero(np.diff(scores) != 0)
    ends = np.concatenate((changes, [len(y) - 1]))
    tp = np.cumsum(positive)[ends]
    precision = tp / (ends + 1)
    recall = tp / max(positive.sum(), 1)
    precision = np.concatenate(([1], precision))
    recall = np.concatenate(([0], recall))
    thresholds = np.concatenate(([np.inf], scores[ends]))
    return precision, recall, thresholds


def imputeMissing(H):
    # m_j is the median of observed training entries.
    observed = np.any(~np.isnan(H), axis=0)
    medians = np.zeros(H.shape[1])
    medians[observed] = np.nanmedian(H[:, observed], axis=0)
    return np.where(np.isnan(H), medians, H), medians


def featureNormalize(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1
    return (X - mu) / sigma, mu, sigma


def saveTable(filename, rows):
    with filename.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def saveResults(folder, input_file, val_scores, test_scores, report):
    with np.load(input_file) as data:
        y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
        t = data["window_start"]
        names = data["feature_names"]
        window_seconds = data["window_seconds"].item()
    folder.mkdir(parents=True, exist_ok=True)
    a, b = len(y_train), len(y_train) + len(y_val)
    threshold = report["threshold"]
    np.savez_compressed(folder / "predictions.npz",
                        val_scores=val_scores, test_scores=test_scores, y_val=y_val, y_test=y_test,
                        val_times=t[a:b], test_times=t[b:],
                        val_predictions=(val_scores >= threshold), test_predictions=(test_scores >= threshold),
                        threshold=threshold, feature_names=names)
    report.update(predictors=report.get("predictors", len(names)), window_seconds=window_seconds,
                  split_rows=[len(y_train), len(y_val), len(y_test)])
    saveTable(folder / "comparison.csv", report["metrics"])
    (folder / "metrics.json").write_text(json.dumps(report) + "\n")
    print("Output:", folder)
    return names, window_seconds


def selectThreshold(y, scores, probability=False):
    if probability:
        grid = np.linspace(0, 1, 1001)
        thresholds = np.unique(np.concatenate((grid, scores)))
    else:
        above_max = np.nextafter(scores.max(), np.inf)
        thresholds = np.unique(np.concatenate((scores, [0, above_max])))
    predicted = scores[:, None] >= thresholds
    tp = (predicted & (y[:, None] == 1)).sum(axis=0)
    fp = predicted.sum(axis=0) - tp
    fn = y.sum() - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(y.sum(), 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    k = np.flatnonzero(f1 == f1.max())
    k = k[precision[k] == precision[k].max()]
    best = k[np.argmax(thresholds[k])]
    table = np.column_stack((thresholds, precision, recall, f1, tp, fp, fn))

    return thresholds[best], table
