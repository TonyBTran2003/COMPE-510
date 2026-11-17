from pathlib import Path
import time
import numpy as np

from Models.Common.functions import *
from Models.XGBoost.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_folder = folder.parent / "Results" / folder.name / "xgboost_5s"

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    print("XGBoost training")
    started = time.monotonic()
    model = trainXGBoost(H_train, y_train, H_val, y_val)
    fit_seconds = time.monotonic() - started
    best_round = model.best_iteration + 1
    history = np.array(model.evals_result()["validation_0"]["averagePrecision"])
    print(f"Selected trees: {best_round}/{len(history)}, fit time: {fit_seconds:.1f} s")

    val_scores = predictScores(model, H_val)
    threshold, _ = selectThreshold(y_val, val_scores, probability=True)
    print(f"Validation threshold: {threshold:.8f}")

    test_scores = predictScores(model, H_test)
    rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold,
                          default_threshold=0.5)

    report = {"model": "xgboost", "parameters": model.get_xgb_params(), "fit_seconds": fit_seconds,
              "saved_rounds": model.get_booster().num_boosted_rounds(),
              "threshold": float(threshold), "metrics": rows}
    names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
    model.save_model(output_folder / "model.json")
    np.savez_compressed(output_folder / "settings.npz", threshold=threshold,
                        feature_names=names, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
