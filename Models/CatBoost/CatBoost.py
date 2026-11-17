from pathlib import Path
import time

from Models.Common.functions import *
from Models.CatBoost.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parents[1] / "Problem_and_Data" / "Temporal_Features" / "data" / "history_5s.npz"
    output_folder = folder.parent / "Results" / folder.name / "catboost_5s"
    depths, penalties = [4, 6], [1, 10, 100]

    H_train, H_val, H_test, y_train, y_val, y_test = loadHistory(input_file)

    started = time.monotonic()
    model, selected = selectCatBoost(
        H_train, y_train, H_val, y_val, depths, penalties)
    fit_seconds = time.monotonic() - started
    print(f"Selected depth {selected['depth']}, L2 {selected['l2_leaf_reg']}, "
          f"and {selected['best_round']} trees")

    val_scores = predictScores(model, H_val)
    threshold, _ = selectThreshold(y_val, val_scores)
    print(f"Validation margin threshold: {threshold:.8f}")

    test_scores = predictScores(model, H_test)
    rows = evaluateSplits(y_val, y_test, val_scores, test_scores, threshold)

    report = {"model": "catboost", "parameters": model.get_all_params(), "selected": selected,
              "search_seconds": fit_seconds, "threshold": float(threshold), "metrics": rows}
    names, window_seconds = saveResults(output_folder, input_file, val_scores, test_scores, report)
    model.save_model(str(output_folder / "model.cbm"))
    np.savez_compressed(output_folder / "settings.npz", threshold=threshold,
                        feature_names=names, window_seconds=window_seconds)


if __name__ == "__main__":
    main()
