from pathlib import Path
import time
import joblib

from Models.Common.functions import *
from Models.Random_Forest.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_folder = folder.parent / "Results" / folder.name / "forest_5s"

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    print("Random forest training")
    started = time.monotonic()
    forest = trainRandomForest(H_train, y_train)
    fit_seconds = time.monotonic() - started
    print(f"Fitted {len(forest.estimators_)} trees in {fit_seconds:.1f} seconds")

    val_scores = predictScores(forest, H_val)
    threshold, _ = selectThreshold(y_val, val_scores, probability=True)
    print(f"Validation threshold: {threshold:.8f}")

    test_scores = predictScores(forest, H_test)
    rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold,
                          default_threshold=0.5)

    report = {"model": "random_forest", "parameters": forest.get_params(), "fit_seconds": fit_seconds,
              "threshold": float(threshold), "metrics": rows}
    names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
    joblib.dump(forest, output_folder / "forest.joblib")
    np.savez_compressed(output_folder / "settings.npz", threshold=threshold,
                        feature_names=names, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
