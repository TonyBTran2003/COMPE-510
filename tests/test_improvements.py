"""Small fixtures verify the new features and threshold behavior, not research performance."""
import unittest
import numpy as np
import pandas as pd
from config import FEATURES
from feature_engineering import build_features, feature_names
from models.logistic_regression import LogisticRegression
from models.random_forest import RandomForest
from predict import predict_table
from train import threshold_details, training_weights
from evaluate import metrics


class ImprovementsTests(unittest.TestCase):
    def setUp(self):
        self.table = pd.DataFrame(np.zeros((5, 16)), columns=FEATURES)
        self.table['packet_count'] = [10, 20, 30, 40, 50]
        self.table['tcp_count'] = [5, 10, 10, 20, 25]
        self.table['syn_count'] = [1, 5, 0, 1, 2]
        self.table['window_start'] = [0, 5, 10, 86400, 86405]
        self.table['label'] = [0, 1, 0, 1, 0]

    def test_ratios_and_logs(self):
        ratios = build_features(self.table, 'ratios')
        self.assertEqual(ratios.shape, (5, 24))
        np.testing.assert_allclose(ratios[:, 16], [.5, .5, 1/3, .5, .5])
        np.testing.assert_allclose(ratios[:, 18], [.2, .5, 0, .05, .08])
        self.assertTrue(np.isfinite(ratios).all())
        np.testing.assert_allclose(build_features(self.table, 'log_ratios'), np.log1p(ratios))

    def test_history_no_lookahead_and_day_reset(self):
        X = build_features(self.table, 'temporal')
        self.assertEqual(X.shape, (5, 72))
        self.assertEqual(len(feature_names('temporal')), 72)
        np.testing.assert_allclose(X[:, 24], [0, 10, 15, 0, 40])
        changed = self.table.copy()
        changed.loc[2:, 'packet_count'] = 9999
        changed['label'] = 1 - changed['label']
        np.testing.assert_allclose(build_features(changed, 'temporal')[:2], X[:2])
        gap = self.table.copy(); gap.loc[2, 'window_start'] = 20
        self.assertEqual(build_features(gap, 'temporal')[2, 24], 0)
        with self.assertRaises(ValueError):
            build_features(self.table.iloc[::-1], 'temporal')
        with self.assertRaises(ValueError):
            build_features(self.table.drop(columns='window_start'), 'temporal')

    def test_threshold_policies(self):
        y = np.array([0, 1, 0, 0, 1, 1, 0])
        scores = np.array([.2, .2, .3, .4, .5, .8, .1])
        for policy in ('accuracy', 'f0.5', 'f1'):
            record = threshold_details(y, scores, policy, .5)
            actual = metrics(y, scores, record['threshold'])
            self.assertAlmostEqual(record['validation_accuracy'], actual['accuracy'])
            self.assertAlmostEqual(record['validation_f1'], actual['f1'])
            self.assertGreaterEqual(actual['recall'], .5)
            if policy == 'accuracy':
                best = max(metrics(y, scores, t)['accuracy'] for t in np.unique(scores)
                           if metrics(y, scores, t)['recall'] >= .5)
                self.assertAlmostEqual(actual['accuracy'], best)

    def test_class_weights(self):
        y = np.array([0, 0, 0, 0, 1])
        np.testing.assert_array_equal(training_weights(y, 'balanced'), [1, 1, 1, 1, 4])
        X = np.zeros((5, 1))
        lr = LogisticRegression(epochs=500).fit(X, y, sample_weight=training_weights(y, 'balanced'))
        self.assertAlmostEqual(lr.predict_proba(X)[0, 1], .5)
        rf = RandomForest(n_trees=20, min_leaf=1).fit(X, y, sample_weight=training_weights(y, 'balanced'))
        self.assertTrue(np.isfinite(rf.predict_proba(X)).all())

    def test_static_fallback(self):
        y = self.table.label.to_numpy()
        temporal = LogisticRegression(epochs=20).fit(build_features(self.table, 'temporal'), y)
        static = LogisticRegression(epochs=20).fit(build_features(self.table, 'ratios'), y)
        bundle = {'model': temporal, 'feature_mode': 'temporal', 'threshold': .25,
                  'static_fallback': {'model': static, 'feature_mode': 'ratios', 'threshold': .75}}
        full = predict_table(self.table, bundle)
        self.assertTrue(full.feature_mode.eq('temporal').all())
        cold = predict_table(self.table[FEATURES], bundle)
        self.assertTrue(cold.feature_mode.eq('ratios').all())
        self.assertTrue(cold.decision_threshold.eq(.75).all())
        np.testing.assert_allclose(cold.attack_score, static.predict_proba(build_features(self.table, 'ratios'))[:, 1])
