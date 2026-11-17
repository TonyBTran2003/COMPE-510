from pathlib import Path
import time
import numpy as np
import joblib

from Models.Common.functions import *
from Models.AdaBoost.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_folder = folder.parent / "Results" / folder.name / "adaboost_5s"

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    X_train, medians = imputeMissing(H_train)
    X_val = np.where(np.isnan(H_val), medians, H_val)

    print("AdaBoost training")
    started = time.monotonic()
    trees, alpha, training = trainAdaBoost(X_train, y_train, X_val, y_val)
    fit_seconds = time.monotonic() - started
    print(f"Kept {len(trees)} of {training['evaluated_rounds']} stumps")

    val_scores = predictScores(trees, alpha, X_val)
    threshold, _ = selectThreshold(y_val, val_scores)
    print(f"Validation score threshold: {threshold:.8f}")

    X_test = np.where(np.isnan(H_test), medians, H_test)
    test_scores = predictScores(trees, alpha, X_test)
    rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold)

    report = {"model": "binary_adaboost", "training": training, "fit_seconds": fit_seconds,
              "learning_rate": training["learning_rate"], "threshold": float(threshold), "metrics": rows}
    names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
    joblib.dump(trees, output_folder / "trees.joblib")
    np.savez_compressed(output_folder / "settings.npz", alpha=alpha, medians=medians,
                        threshold=threshold, feature_names=names, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
