"""Shared loading and schema checks for training, evaluation and the app."""
import hashlib
import numpy as np
import pandas as pd
from config import FEATURES


def load_intervals(data_dir):
    path = data_dir / "intervals.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run preprocessing.py first.")
    table = pd.read_csv(path)
    expected = {"window_start", "date", "split", "label", *FEATURES}
    if not expected.issubset(table.columns):
        raise ValueError("Invalid intervals.csv schema. Run preprocessing.py again.")
    if table["window_start"].duplicated().any():
        raise ValueError("Duplicate window timestamps")
    feature_matrix(table)
    for split in ("train", "validation", "test"):
        part = table[table["split"] == split]
        if set(part["label"]) != {0, 1}:
            raise ValueError(f"{split} needs both binary labels")
    return table


def feature_matrix(table):
    missing = [column for column in FEATURES if column not in table.columns]
    if missing:
        raise ValueError("Missing feature columns: " + ", ".join(missing))
    if table.empty:
        raise ValueError("No data rows supplied")
    X = table[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError("Features must be finite, nonnegative numbers; no missing values")
    return X


def get_split(table, name):
    part = table.loc[table["split"] == name].copy()
    return feature_matrix(part), part["label"].to_numpy(dtype=int), part


def dataset_id(data_dir):
    return hashlib.sha256((data_dir / "intervals.csv").read_bytes()).hexdigest()
