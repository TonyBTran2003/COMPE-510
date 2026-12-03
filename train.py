"""Train four classifiers; select features, weights and settings on Thursday only."""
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
from feature_engineering import build_features, feature_names
from models.logistic_regression import LogisticRegression
from models.random_forest import RandomForest
from models.adaboost import make_model as make_ada
from models.xgboost_model import make_model as make_xgb

# Compact, explicit candidates rather than an expensive Cartesian grid.
# Include the original two configurations as controls for every model.
GRIDS = {
    'logistic': (LogisticRegression, [
        {'l2': .001}, {'l2': .01}, {'l2': .0001, 'epochs': 1500},
        {'l2': .001, 'epochs': 1500}, {'l2': .01, 'epochs': 1500},
        {'l2': .1, 'epochs': 1500}]),
    'forest': (RandomForest, [
        {'max_depth': 5}, {'max_depth': 9}, {'max_depth': 3, 'n_trees': 60},
        {'max_depth': 5, 'n_trees': 100}, {'max_depth': 7, 'n_trees': 60, 'min_leaf': 25},
        {'max_depth': 5, 'n_trees': 60, 'min_leaf': 50}]),
    'ada': (make_ada, [
        {'n_estimators': 50}, {'n_estimators': 100},
        {'n_estimators': 200, 'learning_rate': .1}, {'n_estimators': 300, 'learning_rate': .05},
        {'n_estimators': 100, 'learning_rate': 1.0}, {'n_estimators': 100, 'base_tree_depth': 2, 'learning_rate': .1}]),
    'xgb': (make_xgb, [
        {'max_depth': 3}, {'max_depth': 5}, {'max_depth': 1, 'n_estimators': 300},
        {'max_depth': 2, 'n_estimators': 300}, {'max_depth': 4, 'n_estimators': 100},
        {'max_depth': 3, 'n_estimators': 300, 'learning_rate': .03, 'min_child_weight': 10,
         'subsample': .8, 'colsample_bytree': .8, 'reg_lambda': 5.0}]),
}
DEFAULTS = {
    'logistic': {'learning_rate': .05, 'epochs': 600, 'l2': .001},
    'forest': {'n_trees': 30, 'max_depth': 8, 'min_leaf': 10, 'seed': SEED},
    'ada': {'n_estimators': 100, 'learning_rate': .5, 'base_tree_depth': 1},
    'xgb': {'max_depth': 3, 'n_estimators': 150, 'learning_rate': .05, 'min_child_weight': 1,
            'subsample': 1.0, 'colsample_bytree': 1.0, 'reg_lambda': 1.0},
}
POLICIES = ('f1', 'f0.5', 'accuracy')


def threshold_details(y, scores, policy='f1', min_recall=0.0):
    """Optimize a threshold on validation scores only; ties prefer fewer alerts."""
    if policy not in POLICIES or not 0 <= min_recall <= 1:
        raise ValueError('Invalid threshold policy or minimum recall')
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    f05 = 1.25 * p * r / np.maximum(.25 * p + r, 1e-12)
    # Compute accuracy exactly using sorted scores and cumulative positives.
    order = np.argsort(scores)
    sorted_scores, sorted_y = np.asarray(scores)[order], np.asarray(y)[order]
    before = np.searchsorted(sorted_scores, thresholds, side='left')
    cumulative = np.r_[0, np.cumsum(sorted_y)]
    tp = cumulative[-1] - cumulative[before]
    tn = before - cumulative[before]
    acc = (tp + tn) / len(y)
    objective = {'f1': f1, 'f0.5': f05, 'accuracy': acc}[policy]
    eligible = np.where(r >= min_recall - 1e-12, objective, -np.inf)
    i = np.flatnonzero(np.isclose(eligible, eligible.max(), atol=1e-12, rtol=0))[-1]
    return {'threshold': float(thresholds[i]), 'validation_f1': float(f1[i]),
            'validation_f0_5': float(f05[i]), 'validation_accuracy': float(acc[i]),
            'validation_precision': float(p[i]), 'validation_recall': float(r[i]),
            'threshold_policy': policy, 'minimum_validation_recall': min_recall}


def choose_threshold(y, scores):
    # Original helper retained for existing tests and F1 comparisons.
    d = threshold_details(y, scores)
    return d['threshold'], d['validation_f1']


def training_weights(y, weighting):
    if weighting == 'none':
        return None
    ratio = (y == 0).sum() / (y == 1).sum()
    multiplier = np.sqrt(ratio) if weighting == 'sqrt_balanced' else ratio
    return np.where(y == 1, multiplier, 1.0)


def train_model(name, data_dir=DATA, results_dir=RESULTS, policy='f0.5', min_recall=.5,
                search='expanded'):
    table = load_intervals(data_dir)
    _, y_train, train = get_split(table, 'train')
    _, y_val, val = get_split(table, 'validation')
    factory, grid = GRIDS[name]
    cache, trials = {}, []
    best = best_static = None
    print(f'Training {MODEL_NAMES[name]}', flush=True)

    def trial(params, mode='raw', weighting='none'):
        nonlocal best, best_static
        settings = {**DEFAULTS[name], **params}
        if mode not in cache:
            cache[mode] = (build_features(train, mode), build_features(val, mode))
        X_train, X_val = cache[mode]
        weights = training_weights(y_train, weighting)
        started = time.perf_counter()
        with threadpool_limits(limits=2):
            model = factory(**settings)
            model.fit(X_train, y_train, **({} if weights is None else {'sample_weight': weights}))
            scores = model.predict_proba(X_val)[:, 1]
        ap = float(average_precision_score(y_val, scores))
        record = {'parameters': settings, 'feature_mode': mode, 'weighting': weighting,
                  'model_features': feature_names(mode), 'validation_ap': ap,
                  **threshold_details(y_val, scores, policy, min_recall),
                  'fit_and_validation_seconds': time.perf_counter() - started}
        trials.append(record)
        candidate = {**record, 'model': model}
        print(f'  {mode}, {weighting}, {params}: AP={ap:.4f}, '
              f'accuracy={record["validation_accuracy"]:.4f}, recall={record["validation_recall"]:.4f}', flush=True)
        if best is None or ap > best['validation_ap'] + 1e-12:
            best = candidate
        if 'temporal' not in mode and (best_static is None or ap > best_static['validation_ap'] + 1e-12):
            best_static = candidate

    # Stage 1: original controls + more model configurations on raw features.
    for params in grid[:2] if search == 'original' else grid:
        trial(params)
    if search != 'original':
        # Stage 2: feature ablation at the best raw settings, then class weighting.
        params = best['parameters'].copy()
        modes = ['ratios', 'temporal']
        if name == 'logistic':
            modes += ['log_ratios', 'log_temporal']
        for mode in modes:
            trial(params, mode)
        params, mode = best['parameters'].copy(), best['feature_mode']
        for weighting in ('sqrt_balanced', 'balanced'):
            trial(params, mode, weighting)
        # If history wins, retain a separately tuned static model for single inputs.
        if 'temporal' in best['feature_mode']:
            params, mode = best_static['parameters'].copy(), best_static['feature_mode']
            for weighting in ('sqrt_balanced', 'balanced'):
                trial(params, mode, weighting)

    metadata = {k: v for k, v in best.items() if k != 'model'}
    metadata.update(name=name, display_name=MODEL_NAMES[name], features=FEATURES,
                    dataset_id=dataset_id(data_dir), candidates=trials,
                    training_rows=len(train), validation_rows=len(val), search=search,
                    synthetic=(data_dir / 'SYNTHETIC_DEMO.txt').exists())
    bundle = {**metadata, 'model': best['model']}
    if 'temporal' in best['feature_mode']:
        metadata['static_fallback'] = {k: v for k, v in best_static.items() if k != 'model'}
        bundle['static_fallback'] = best_static
    folder = results_dir / 'models'
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder / f'{name}.joblib')
    (folder / f'{name}.json').write_text(json.dumps(metadata, indent=2))
    pd.DataFrame(trials).to_csv(folder / f'{name}_trials.csv', index=False)
    (results_dir / 'comparison' / 'summary.json').unlink(missing_ok=True)
    print(f'  Selected {best["feature_mode"]}, {best["weighting"]}, {best["parameters"]}; '
          f'AP={best["validation_ap"]:.4f}, threshold={best["threshold"]:.4f}', flush=True)
    return metadata


def main(model='all', data_dir=DATA, results_dir=RESULTS, policy='f0.5', min_recall=.5, search='expanded'):
    for name in GRIDS if model == 'all' else [model]:
        train_model(name, data_dir, results_dir, policy, min_recall, search)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['all', *GRIDS], default='all')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    parser.add_argument('--threshold-policy', choices=POLICIES, default='f0.5')
    parser.add_argument('--min-recall', type=float, default=.5, help='Minimum validation recall, not a test guarantee')
    parser.add_argument('--search', choices=['original', 'expanded'], default='expanded')
    args = parser.parse_args()
    main(args.model, args.data_dir, args.results_dir, args.threshold_policy, args.min_recall, args.search)
