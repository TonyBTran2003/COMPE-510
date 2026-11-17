from pathlib import Path
import time
import numpy as np

from Models.Common.functions import *
from Models.Naive_Bayes.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_root = folder.parent / "Results" / folder.name / "naive_bayes_5s_expanded"
    candidates = np.logspace(-9, 6, 16)
    variants = ["history", "current_pca"]

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    with np.load(input_file) as data:
        names = data["feature_names"]

    for variant in variants:
        columns = np.arange(len(names))
        if variant == "current_pca":
            columns = np.flatnonzero(np.char.find(names, "_") == -1)
        X_train, medians = imputeMissing(H_train[:, columns])
        X_train, center, scale = featureNormalize(X_train)
        X_val = np.where(np.isnan(H_val[:, columns]), medians, H_val[:, columns])
        X_val = (X_val - center) / scale

        print(f"Gaussian Naive Bayes: {variant}, {len(columns)} predictors")
        started = time.monotonic()
        smoothing, _ = selectSmoothing(X_train, y_train, X_val, y_val, candidates)
        mu, variance, priors = trainGaussianNB(X_train, y_train, smoothing)
        fit_seconds = time.monotonic() - started

        val_scores = predictScores(mu, variance, priors, X_val)
        threshold, _ = selectThreshold(y_val, val_scores)
        print(f"Selected smoothing={smoothing:g}, log-odds cutoff={threshold:.8f}")

        X_test = np.where(np.isnan(H_test[:, columns]), medians, H_test[:, columns])
        X_test = (X_test - center) / scale
        test_scores = predictScores(mu, variance, priors, X_test)
        rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold)

        output_folder = output_root / variant
        report = {"model": "gaussian_naive_bayes", "variant": variant, "predictors": len(columns),
                  "smoothing": float(smoothing), "fit_and_selection_seconds": fit_seconds,
                  "threshold": float(threshold), "metrics": rows}
        names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
        np.savez_compressed(output_folder / "model.npz", mu=mu, variance=variance, priors=priors,
                            medians=medians, center=center, scale=scale, columns=columns,
                            feature_names=names[columns], threshold=threshold, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
