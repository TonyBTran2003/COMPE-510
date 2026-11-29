"""Prediction logic shared by the application and tests."""
import json
import joblib
import numpy as np
from config import FEATURES
from data_utils import feature_matrix, dataset_id


def load_selected_model(data_dir, results_dir):
    summary_path = results_dir / "comparison" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Run train.py and evaluate.py before starting the app.")
    summary = json.loads(summary_path.read_text())
    # Load only trusted local artifacts, never a user-uploaded model.
    bundle = joblib.load(results_dir / "models" / f"{summary['app_model']}.joblib")
    if (bundle["dataset_id"] != dataset_id(data_dir) or bundle["features"] != FEATURES
            or summary["dataset_id"] != bundle["dataset_id"]
            or not np.isclose(bundle["validation_ap"], summary.get("validation_ap", bundle["validation_ap"]))):
        raise ValueError("Model and dataset do not match. Retrain and evaluate.")
    return bundle


def predict_table(table, bundle):
    X = feature_matrix(table)
    scores = bundle["model"].predict_proba(X)[:, 1]
    output = table.reset_index(drop=True).copy()
    output["attack_score"] = scores
    output["prediction"] = (scores >= bundle["threshold"]).astype(int)
    output["prediction_label"] = np.where(output["prediction"] == 1, "Attack", "Normal")
    return output
