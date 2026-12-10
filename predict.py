"""Prediction logic shared by the application and tests."""
import json
import joblib
import numpy as np
from config import FEATURES, MODEL_NAMES
from data_utils import dataset_id
from feature_engineering import build_features, feature_names, has_history_input


def load_summary(data_dir, results_dir):
    path = results_dir / 'comparison' / 'summary.json'
    if not path.exists():
        raise FileNotFoundError('Run train.py and evaluate.py before starting the app.')
    summary = json.loads(path.read_text())
    if summary.get('dataset_id') != dataset_id(data_dir):
        raise ValueError('Evaluation and dataset do not match. Retrain and evaluate.')
    if summary.get('app_model') not in MODEL_NAMES:
        raise ValueError('Unknown recommended model in evaluation summary.')
    return summary


def load_model(data_dir, results_dir, name):
    """Load one of the four locally trained classifiers, never uploaded models."""
    if name not in MODEL_NAMES:
        raise ValueError('Unknown model name.')
    summary = load_summary(data_dir, results_dir)
    bundle = joblib.load(results_dir / 'models' / f'{name}.joblib')
    if (bundle.get('name') != name or bundle.get('dataset_id') != summary['dataset_id']
            or bundle.get('features') != FEATURES):
        raise ValueError('Model and dataset do not match. Retrain and evaluate.')
    if name == summary['app_model'] and not np.isclose(bundle['validation_ap'], summary.get('validation_ap', bundle['validation_ap'])):
        raise ValueError('Recommended model is stale. Run evaluate.py again.')
    if bundle.get('synthetic'):
        raise ValueError('Use a model trained on the real dataset.')
    feature_names(bundle.get('feature_mode', 'raw'))
    if 'static_fallback' in bundle:
        feature_names(bundle['static_fallback']['feature_mode'])
    return bundle


def load_selected_model(data_dir, results_dir):
    return load_model(data_dir, results_dir, load_summary(data_dir, results_dir)['app_model'])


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
    scores = bundle['model'].predict_proba(X)[:, 1]
    output = table.reset_index(drop=True).copy()
    output['attack_score'] = scores
    output['prediction'] = (scores >= bundle['threshold']).astype(int)
    output['feature_mode'] = bundle.get('feature_mode', 'raw')
    output['decision_threshold'] = bundle['threshold']
    output['prediction_label'] = np.where(output['prediction'] == 1, 'Attack', 'Normal')
    return output


def captured_predictions(test, index, count, bundle):
    """Preserve the actual preceding traffic for captured examples."""
    chosen = test.iloc[index:index + count]
    cols = ['window_start', *FEATURES]
    if 'temporal' in bundle.get('feature_mode', 'raw'):
        # At most 60 preceding contiguous intervals are needed (five minutes).
        start = max(0, index - 60)
        context = test.iloc[start:index + count][cols]
        output = predict_table(context, bundle).iloc[index - start:].reset_index(drop=True)
    else:
        output = predict_table(chosen[cols], bundle)
    output['scheduled_label'] = chosen['label'].to_numpy()
    return output

