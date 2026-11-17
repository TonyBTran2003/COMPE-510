import json
from pathlib import Path
import time
import numpy as np

from Models.Common.functions import *
from Models.Comparison.simplerFunctions import *


def main():
    folder = Path(__file__).resolve().parent
    results = folder.parent / "Results"
    input_file = folder.parents[1] / "Problem_and_Data/Temporal_Features/data/history_5s.npz"
    output = results / "Comparison/simpler_fixed"
    names = ["random_forest", "xgboost", "catboost", "adaboost"]
    settings = {
        "random_forest": "300 trees, max depth 6, minimum leaf 5",
        "xgboost": "170 trees, max depth 3, L2 2",
        "catboost": "31 trees, depth 4, L2 100",
        "adaboost": "8 depth-1 stumps, learning rate 0.5",
    }
    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    baseline = results / "Logistic_Regression/logistic_5s"
    baseline_report = json.loads((baseline / "metrics.json").read_text())
    rows = []
    for r in baseline_report["metrics"]:
        if r["selection"] == "validation_selected":
            rows.append({"model": "logistic_regression", "configuration": f"saved baseline, C={baseline_report['C']}",
                         "split": r["split"], **{k: v for k, v in r.items() if k not in ["split", "selection"]}})

    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        print("Fitting", name, settings[name])
        start = time.monotonic()
        model, medians = fitSimplerModels(H_train, y_train, name)
        fit_seconds = time.monotonic() - start
        val_scores = scoresForModel(name, model, medians, H_val)
        threshold, _ = selectThreshold(y_val, val_scores, probability=name in ["random_forest", "xgboost"])
        test_scores = scoresForModel(name, model, medians, H_test)
        train_scores = scoresForModel(name, model, medians, H_train)
        model_rows = []
        for split, y, scores in [("validation", y_val, val_scores), ("test", y_test, test_scores)]:
            metrics = evaluatePerformance(y, scores, threshold)
            row = {"model": name, "configuration": settings[name], "split": split,
                   "threshold": float(threshold), **metrics}
            rows.append(row)
            model_rows.append(row)
            print(split, metrics)

        model_folder = output / name
        report = {"model": name, "configuration": settings[name], "threshold": float(threshold),
                  "fit_seconds": fit_seconds, "training_average_precision": averagePrecision(y_train, train_scores),
                  "metrics": model_rows}
        saveResults(model_folder, input_file, val_scores, test_scores, report)
        saveSimplerModel(model_folder, name, model, medians)
        saveTable(output / "comparison.csv", rows)
        print("Saved", model_folder)

    print("Output:", output)


if __name__ == "__main__":
    main()
