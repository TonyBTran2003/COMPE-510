from pathlib import Path
import numpy as np

from Models.Common.functions import *
from Models.Logistic_Regression.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_folder = folder.parent / "Results" / folder.name / "logistic_5s"

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    H_train, medians = imputeMissing(H_train)
    X_train, mu, sigma = featureNormalize(H_train)
    X_train = np.column_stack((np.ones(len(X_train)), X_train))

    print("Logistic regression training")
    beta, convergence = trainLogisticRegression(X_train, y_train)
    print(f"Optimizer iterations: {convergence['iterations']}")

    X_val = np.where(np.isnan(H_val), medians, H_val)
    X_val = (X_val - mu) / sigma
    X_val = np.column_stack((np.ones(len(X_val)), X_val))
    val_scores = predictScores(beta, X_val)
    threshold, _ = selectThreshold(y_val, val_scores, probability=True)
    print(f"Validation threshold: {threshold:.8f}")

    X_test = np.where(np.isnan(H_test), medians, H_test)
    X_test = (X_test - mu) / sigma
    X_test = np.column_stack((np.ones(len(X_test)), X_test))
    test_scores = predictScores(beta, X_test)
    rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold,
                          default_threshold=0.5)

    report = {"model": "logistic_regression", **convergence,
              "threshold": float(threshold), "metrics": rows}
    names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
    np.savez_compressed(output_folder / "model.npz", beta=beta, medians=medians, mu=mu,
                        sigma=sigma, threshold=threshold, feature_names=names, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
