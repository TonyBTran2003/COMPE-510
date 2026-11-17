# Verify shared calculations and model outputs.
from contextlib import ExitStack, redirect_stdout
import csv
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score

from Models.Common.functions import averagePrecision
from Models.Common.functions import evaluatePerformance
from Models.Common.functions import evaluateSplits
from Models.Common.functions import featureNormalize
from Models.Common.functions import imputeMissing
from Models.Common.functions import loadHistory
from Models.Common.functions import saveResults
from Models.Common.functions import selectThreshold

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    'AdaBoost': 'AdaBoost', 'CatBoost': 'CatBoost',
    'Linear_SVM': 'LinearSVM', 'Logistic_Regression': 'LogisticRegression',
    'Naive_Bayes': 'NaiveBayes', 'Random_Forest': 'RandomForest',
    'XGBoost': 'XGBoost',
}
PROBABILITY_MODELS = {'Logistic_Regression', 'Random_Forest', 'XGBoost'}


class CommonTests(unittest.TestCase):
    def test_training_statistics_and_missing_values(self):
        X = np.array([[1., np.nan, 7.], [3., np.nan, 7.], [np.nan, np.nan, 7.]])
        filled, medians = imputeMissing(X)
        np.testing.assert_array_equal(medians, [2., 0., 7.])
        Z, mu, sigma = featureNormalize(filled)
        np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-14)
        np.testing.assert_array_equal(sigma[1:], [1., 1.])
        holdout = np.array([[101., np.nan, 7.]])
        transformed = (np.where(np.isnan(holdout), medians, holdout) - mu) / sigma
        self.assertGreater(transformed[0, 0], 100)
        np.testing.assert_array_equal(medians, [2., 0., 7.])

    def test_threshold_modes_match_original_candidate_sets(self):
        y = np.array([0, 1, 0, 1, 1])
        for scores, probability in [(np.array([.1, .3, .3, .8, .9]), True),
                                    (np.array([-8., -2., -2., 3., 4.]), False)]:
            cutoff, table = selectThreshold(y, scores, probability=probability)
            candidates = (np.unique(np.r_[np.linspace(0, 1, 1001), scores]) if probability
                          else np.unique(np.r_[scores, 0, np.nextafter(scores.max(), np.inf)]))
            expected = []
            for threshold in candidates:
                metrics = evaluatePerformance(y, scores, threshold)
                expected.append([threshold, metrics['attack_precision'], metrics['attack_recall'],
                                 metrics['attack_f1'], metrics['true_positives'],
                                 metrics['false_positives'], metrics['false_negatives']])
            np.testing.assert_allclose(table, expected, atol=1e-14)
            best = max(expected, key=lambda row: (row[3], row[1], row[0]))
            self.assertEqual(cutoff, best[0])
            self.assertAlmostEqual(averagePrecision(y, scores), average_precision_score(y, scores))

    def test_load_interval_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture = make_fixture(folder)
            arrays = loadHistory(fixture)
            self.assertEqual(len(arrays), 6)
            yv, yt = arrays[4], arrays[5]
            with np.load(fixture) as data:
                times = data['window_start']
            sv, st = np.linspace(-2, 2, len(yv)), np.linspace(-1, 3, len(yt))
            threshold, sweep = selectThreshold(yv, sv)
            with redirect_stdout(io.StringIO()):
                rows = evaluateSplits(yv, yt, sv, st, threshold)
            a, b = len(arrays[3]), len(arrays[3]) + len(yv)
            report = {'model': 'test', 'threshold': float(threshold), 'metrics': rows}
            with redirect_stdout(io.StringIO()):
                names, seconds = saveResults(folder, fixture, sv, st, report)
            with np.load(folder/'predictions.npz') as result:
                np.testing.assert_array_equal(result['val_predictions'], sv >= threshold)
                np.testing.assert_array_equal(result['test_times'], times[b:])
                np.testing.assert_array_equal(result['feature_names'], names)
                self.assertEqual(result['threshold'], threshold)
            self.assertEqual(seconds, 5)
            saved_report = json.loads((folder/'metrics.json').read_text())
            self.assertEqual(saved_report['split_rows'], [60, 24, 24])
            self.assertEqual(saved_report['metrics'], rows)
            with (folder/'comparison.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)


def make_fixture(root):
    rng = np.random.default_rng(42)
    H = rng.normal(size=(108, 4))
    y = (H[:, 0] + .3 * H[:, 1] > 0) * 1
    H[::9, 2:] = np.nan
    names = np.array(['PC1', 'PC2', 'PC1_lag_1', 'PC2_lag_1'])
    folder = root/'Problem_and_Data/Temporal_Features/data'
    folder.mkdir(parents=True)
    filename = folder/'history_5s.npz'
    np.savez_compressed(filename, H_train=H[:60], H_val=H[60:84], H_test=H[84:],
                        y_train=y[:60], y_val=y[60:84], y_test=y[84:],
                        feature_names=names, window_seconds=5, window_start=np.arange(108)*5)
    return filename


def scores_from_saved_model(name, folder, H):
    predict = importlib.import_module('Models.'+name+'.functions').predictScores
    if name in ['Logistic_Regression', 'Linear_SVM', 'Naive_Bayes']:
        with np.load(folder/'model.npz') as model:
            if name == 'Naive_Bayes':
                X = H[:, model['columns']]
                X = (np.where(np.isnan(X), model['medians'], X)-model['center'])/model['scale']
                return predict(model['mu'], model['variance'], model['priors'], X)
            X = (np.where(np.isnan(H), model['medians'], H)-model['mu'])/model['sigma']
            X = np.column_stack((np.ones(len(X)), X))
            return predict(model['beta'], X)
    if name == 'Random_Forest':
        import joblib
        return predict(joblib.load(folder/'forest.joblib'), H)
    if name == 'AdaBoost':
        import joblib
        with np.load(folder/'settings.npz') as settings:
            X = np.where(np.isnan(H), settings['medians'], H)
            return predict(joblib.load(folder/'trees.joblib'), settings['alpha'], X)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        model = CatBoostClassifier().load_model(str(folder/'model.cbm'))
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(folder/'model.json')
    return predict(model, H)


class ModelTests(unittest.TestCase):
    def test_all_models_fit_evaluate_and_save(self):
        # Fit the models on temporary data.
        for name, entry in MODELS.items():
            with self.subTest(model=name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                fixture = make_fixture(folder)
                model_folder = folder/'Models'/name
                model_folder.mkdir(parents=True)
                module = importlib.import_module('Models.'+name+'.'+entry)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(module, '__file__', str(model_folder/(entry+'.py'))))
                    if name == 'Random_Forest':
                        train = module.trainRandomForest
                        stack.enter_context(patch.object(module, 'trainRandomForest',
                            side_effect=lambda H,y,*args: train(H,y,num_trees=12,min_leaf=2)))
                    elif name == 'XGBoost':
                        train = module.trainXGBoost
                        stack.enter_context(patch.object(module, 'trainXGBoost',
                            side_effect=lambda H,y,V,yv,*args: train(H,y,V,yv,max_rounds=20,patience=5)))
                    elif name == 'AdaBoost':
                        train = module.trainAdaBoost
                        stack.enter_context(patch.object(module, 'trainAdaBoost',
                            side_effect=lambda H,y,V,yv,*args: train(H,y,V,yv,max_rounds=8,patience=4,min_leaf=2)))
                    elif name == 'CatBoost':
                        train = module.selectCatBoost
                        stack.enter_context(patch.object(module, 'selectCatBoost',
                            side_effect=lambda H,y,V,yv,*args: train(H,y,V,yv,[2],[3],initial_rounds=8,max_rounds=16)))
                    with redirect_stdout(io.StringIO()):
                        module.main()
                    metrics = list((model_folder.parent/'Results'/name).glob('**/metrics.json'))
                    self.assertEqual(len(metrics), 2 if name == 'Naive_Bayes' else 1)
                    for report_path in metrics:
                        report = json.loads(report_path.read_text())
                        self.assertEqual(report['split_rows'], [60, 24, 24])
                        predictions = np.load(report_path.parent/'predictions.npz')
                        self.assertTrue(np.isfinite(predictions['val_scores']).all())
                        self.assertEqual(len(report['metrics']), 4)
                        expected_default = .5 if name in PROBABILITY_MODELS else 0.
                        self.assertEqual(report['metrics'][0]['threshold'], expected_default)
                        Ht, Hv, Hs, yt, yv, ys = loadHistory(fixture)
                        for split, H in [('val', Hv), ('test', Hs)]:
                            scores = scores_from_saved_model(name, report_path.parent, H)
                            np.testing.assert_allclose(scores, predictions[split+'_scores'], rtol=1e-12, atol=1e-12)
                            np.testing.assert_array_equal(scores >= report['threshold'], predictions[split+'_predictions'])
                        if name == 'Naive_Bayes':
                            with np.load(report_path.parent/'model.npz') as saved_model:
                                self.assertEqual(len(saved_model['feature_names']), report['predictors'])
                        if name == 'Random_Forest':
                            self.assertEqual(report['parameters']['n_estimators'], 12)
                        if name == 'AdaBoost':
                            self.assertEqual(report['training']['max_rounds'], 8)
                            self.assertEqual(report['training']['min_samples_leaf'], 2)
                        if name == 'CatBoost':
                            self.assertEqual(report['selected']['depth'], 2)
                        self.assertFalse((report_path.parent/'validation_sweep.csv').exists())
                        self.assertFalse((report_path.parent/'feature_importance.csv').exists())
                    previous = {}
                    for report_path in metrics:
                        with np.load(report_path.parent/'predictions.npz') as data:
                            previous[report_path] = data['val_scores'].copy()
                    with redirect_stdout(io.StringIO()):
                        module.main()
                    for report_path in metrics:
                        with np.load(report_path.parent/'predictions.npz') as data:
                            np.testing.assert_allclose(data['val_scores'], previous[report_path], rtol=1e-12, atol=1e-12)


class SavedModelTests(unittest.TestCase):
    def test_saved_predictions_thresholds_and_metrics_are_unchanged(self):
        modules = {'AdaBoost': 'functions', 'CatBoost': 'functions',
                   'Linear_SVM': 'functions', 'Logistic_Regression': 'functions',
                   'Naive_Bayes': 'functions', 'Random_Forest': 'functions',
                   'XGBoost': 'functions'}
        predictors = {name: importlib.import_module('Models.'+name+'.'+modules[name]).predictScores
                      for name in MODELS}
        Ht, Hv, Hs, yt, yv, ys = loadHistory(
            ROOT/'Problem_and_Data/Temporal_Features/data/history_5s.npz')
        with np.load(ROOT/'Problem_and_Data/Temporal_Features/data/history_5s.npz') as data:
            times = data['window_start']
        paths = {'Logistic_Regression': 'logistic_5s', 'Linear_SVM': 'svm_5s',
                 'Random_Forest': 'forest_5s', 'XGBoost': 'xgboost_5s',
                 'AdaBoost': 'adaboost_5s', 'CatBoost': 'catboost_5s',
                 'Naive_Bayes': 'naive_bayes_5s_expanded/history'}
        cases = list(paths.items()) + [('Naive_Bayes', 'naive_bayes_5s_expanded/current_pca')]
        for name, relative in cases:
            with self.subTest(model=name, output=relative):
                folder = ROOT/'Models/Results'/name/relative
                saved = np.load(folder/'predictions.npz')
                report = json.loads((folder/'metrics.json').read_text())
                if name in {'Logistic_Regression', 'Linear_SVM', 'Naive_Bayes'}:
                    model = np.load(folder/'model.npz')
                elif name == 'Random_Forest':
                    import joblib
                    model = joblib.load(folder/'forest.joblib')
                elif name == 'AdaBoost':
                    import joblib
                    model = joblib.load(folder/'trees.joblib')
                    settings = np.load(folder/'settings.npz')
                elif name == 'CatBoost':
                    from catboost import CatBoostClassifier
                    model = CatBoostClassifier().load_model(str(folder/'model.cbm'))
                else:
                    from xgboost import XGBClassifier
                    model = XGBClassifier()
                    model.load_model(folder/'model.json')
                for split, H, labels in [('val', Hv, yv), ('test', Hs, ys)]:
                    if name in {'Logistic_Regression', 'Linear_SVM'}:
                        X = (np.where(np.isnan(H), model['medians'], H)-model['mu'])/model['sigma']
                        X = np.column_stack((np.ones(len(X)), X))
                        scores = predictors[name](model['beta'], X)
                    elif name == 'Naive_Bayes':
                        X = H[:,model['columns']]
                        X = (np.where(np.isnan(X),model['medians'],X)-model['center'])/model['scale']
                        scores = predictors[name](model['mu'], model['variance'], model['priors'], X)
                    elif name == 'AdaBoost':
                        X = np.where(np.isnan(H),settings['medians'],H)
                        scores = predictors[name](model,settings['alpha'],X)
                    else:
                        scores = predictors[name](model,H)
                    np.testing.assert_allclose(scores,saved[split+'_scores'],atol=1e-11,rtol=1e-12)
                    np.testing.assert_array_equal(labels,saved['y_'+split])
                cutoff, sweep = selectThreshold(yv,saved['val_scores'],probability=name in PROBABILITY_MODELS)
                self.assertEqual(cutoff,report['threshold'])
                np.testing.assert_allclose(sweep,np.loadtxt(folder/'validation_sweep.csv',delimiter=',',skiprows=1),atol=1e-14)
                with redirect_stdout(io.StringIO()):
                    rows = evaluateSplits(yv,ys,saved['val_scores'],saved['test_scores'],cutoff,
                                          default_threshold=.5 if name in PROBABILITY_MODELS else 0.)
                self.assertEqual(rows,report['metrics'])
                np.testing.assert_array_equal(saved['val_times'],times[len(yt):len(yt)+len(yv)])
                np.testing.assert_array_equal(saved['test_times'],times[len(yt)+len(yv):])


if __name__ == '__main__':
    unittest.main()
