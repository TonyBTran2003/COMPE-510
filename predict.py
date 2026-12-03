"""Prediction logic shared by the application and tests."""
import json
import joblib
import numpy as np
from config import FEATURES
from data_utils import dataset_id
from feature_engineering import build_features, has_history_input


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


def select_input_model(table, bundle):
    """No timestamps? Use the separately trained static model, never fake history."""
    if 'temporal' in bundle.get('feature_mode', 'raw') and not has_history_input(table):
        if 'static_fallback' not in bundle:
            raise ValueError('This model requires chronological window_start values.')
        return {**bundle, **bundle['static_fallback'], 'using_static_fallback': True}
    return {**bundle, 'using_static_fallback': False}


def predict_table(table, bundle):
    bundle = select_input_model(table, bundle)
    X = build_features(table, bundle.get('feature_mode', 'raw'))
    scores = bundle["model"].predict_proba(X)[:, 1]
    output = table.reset_index(drop=True).copy()
    output["attack_score"] = scores
    output["prediction"] = (scores >= bundle["threshold"]).astype(int)
    output["feature_mode"] = bundle.get("feature_mode", "raw")
    output["decision_threshold"] = bundle["threshold"]
    output["prediction_label"] = np.where(output["prediction"] == 1, "Attack", "Normal")
    return output
