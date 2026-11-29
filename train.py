"""Step 4: train four classifiers and tune exclusively on Thursday."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits
from config import DATA, RESULTS, FEATURES, MODEL_NAMES, SEED
from data_utils import load_intervals, get_split, dataset_id
from models.logistic_regression import LogisticRegression
from models.random_forest import RandomForest
from models.adaboost import make_model as make_ada
from models.xgboost_model import make_model as make_xgb


# Small, understandable search grids. No test labels enter this selection.
GRIDS = {
    "logistic": (LogisticRegression, [{"l2": 0.001}, {"l2": 0.01}]),
    "forest": (RandomForest, [{"max_depth": 5}, {"max_depth": 9}]),
    "ada": (make_ada, [{"n_estimators": 50}, {"n_estimators": 100}]),
    "xgb": (make_xgb, [{"max_depth": 3}, {"max_depth": 5}]),
}


FIXED_PARAMETERS = {
    "logistic": {"learning_rate": 0.05, "epochs": 600, "standardize": True},
    "forest": {"n_trees": 30, "min_leaf": 10, "seed": SEED, "features_per_split": "sqrt(d)"},
    "ada": {"learning_rate": 0.5, "base_tree_depth": 1, "seed": SEED},
    "xgb": {"learning_rate": 0.05, "n_estimators": 150, "objective": "binary:logistic", "tree_method": "hist", "seed": SEED},
}


def choose_threshold(y, scores):
    # Choose the decision threshold that maximizes validation F1.
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    # In a tie prefer the higher threshold (fewer alerts).
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]
    return float(thresholds[best]), float(f1[best])


def train_model(name, data_dir=DATA, results_dir=RESULTS):
    table = load_intervals(data_dir)
    X_train, y_train, _ = get_split(table, "train")
    X_val, y_val, _ = get_split(table, "validation")
    factory, candidates = GRIDS[name]
    best, trials = None, []
    print(f"Training {MODEL_NAMES[name]}", flush=True)
    for params in candidates:
        started = time.perf_counter()
        with threadpool_limits(limits=2):
            model = factory(**params).fit(X_train, y_train)
            scores = model.predict_proba(X_val)[:, 1]
        seconds = time.perf_counter() - started
        ap = float(average_precision_score(y_val, scores))
        threshold, f1 = choose_threshold(y_val, scores)
        trial = {"parameters": params, "validation_ap": ap,
                 "validation_f1": f1, "threshold": threshold,
                 "fit_and_validation_seconds": seconds}
        trials.append(trial)
        print(f"  {params}: AP={ap:.4f}, F1={f1:.4f}, threshold={threshold:.3f}", flush=True)
        if best is None or ap > best["validation_ap"] + 1e-12:
            best = {**trial, "model": model}
    metadata = {key: val for key, val in best.items() if key != "model"}
    metadata.update(name=name, display_name=MODEL_NAMES[name], features=FEATURES,
                    dataset_id=dataset_id(data_dir), candidates=trials,
                    fixed_parameters=FIXED_PARAMETERS[name],
                    training_rows=len(X_train), validation_rows=len(X_val),
                    synthetic=(data_dir / "SYNTHETIC_DEMO.txt").exists())
    # A single bundle stores the trained model, feature order and threshold.
    folder = results_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({**metadata, "model": best["model"]}, folder / f"{name}.joblib")
    (folder / f"{name}.json").write_text(json.dumps(metadata, indent=2))
    pd.DataFrame(trials).to_csv(folder / f"{name}_trials.csv", index=False)
    # Existing evaluation is stale whenever a classifier is retrained.
    (results_dir / "comparison" / "summary.json").unlink(missing_ok=True)
    print(f"  Selected {best['parameters']}; saved {folder / (name + '.joblib')}")
    return metadata


def main(model="all", data_dir=DATA, results_dir=RESULTS):
    for name in GRIDS if model == "all" else [model]:
        train_model(name, data_dir, results_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *GRIDS], default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    main(args.model, args.data_dir, args.results_dir)
