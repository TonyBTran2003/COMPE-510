# Verify precision, recall, and saved model comparisons.
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from Models.Common.functions import averagePrecision
from Models.Common.functions import evaluatePerformance
from Models.Common.functions import precisionRecallCurve
from Models.Comparison.Comparison import main
from Models.Comparison.evaluation import compareModels
from Models.Comparison.evaluation import describeConfiguration

ROOT = Path(__file__).resolve().parents[2]


class CurveTests(unittest.TestCase):
    def test_tied_signed_scores_and_AP_match_independent_library(self):
        y = np.array([0, 1, 0, 1, 1, 0, 0])
        scores = np.array([-8., -3., -3., 4., 6., 6., 9.])
        precision, recall, thresholds = precisionRecallCurve(y, scores)
        p, r, t = precision_recall_curve(y, scores, drop_intermediate=False)
        np.testing.assert_array_equal(precision, p[::-1])
        np.testing.assert_array_equal(recall, r[::-1])
        np.testing.assert_array_equal(thresholds, np.r_[np.inf, t[::-1]])
        self.assertAlmostEqual(averagePrecision(y, scores), average_precision_score(y, scores))
        self.assertEqual(averagePrecision(y, scores), np.sum(np.diff(recall)*precision[1:]))
        for labels in [y > 0, y.astype(np.float32), y.astype(np.uint8)]:
            self.assertEqual(averagePrecision(labels, scores), averagePrecision(y, scores))
        self.assertEqual(averagePrecision(np.zeros(7), scores), 0.)


class ComparisonTests(unittest.TestCase):
    def test_configuration_descriptions_follow_saved_reports(self):
        cases = [
            ('Logistic_Regression/logistic_5s', 'C', 0.25, 'C=0.25'),
            ('Random_Forest/forest_5s', 'parameters.n_estimators', 42, '42 trees'),
            ('XGBoost/xgboost_5s', 'saved_rounds', 12, '12 retained rounds'),
            ('Linear_SVM/svm_5s', 'tolerance', 0.001, 'tolerance=0.001'),
            ('AdaBoost/adaboost_5s', 'training.selected_rounds', 9, '9 retained stumps'),
            ('Naive_Bayes/naive_bayes_5s_expanded/history', 'smoothing', 23, 'smoothing 23'),
            ('CatBoost/catboost_5s', 'selected.best_round', 19, '19 retained trees'),
        ]
        for path, key, value, expected in cases:
            report = json.loads((ROOT/'Models/Results'/path/'metrics.json').read_text())
            fields = key.split('.')
            target = report
            for field in fields[:-1]:
                target = target[field]
            target[fields[-1]] = value
            self.assertIn(expected, describeConfiguration(report))

    def test_metric_matrix_has_one_row_per_model(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([[.1, -2.], [.8, 1.], [.3, 2.], [.9, 3.]])
        thresholds = np.array([.5, 0.])
        M = compareModels(y, scores, thresholds)
        self.assertEqual(M.shape, (2, 10))
        for j in range(2):
            expected = evaluatePerformance(y, scores[:, j], thresholds[j])
            np.testing.assert_array_equal(M[j], list(expected.values()))

    def test_main_builds_complete_comparison_without_training(self):
        import Models.Comparison.Comparison as comparison
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'Models'
            (folder/'Comparison').mkdir(parents=True)
            # Write comparison outputs to temporary storage.
            (folder/'Results').mkdir()
            for source in (ROOT/'Models/Results').iterdir():
                if source.is_dir() and source.name != 'Comparison':
                    (folder/'Results'/source.name).symlink_to(source, target_is_directory=True)
            with patch.object(comparison, '__file__', str(folder/'Comparison/Comparison.py')):
                with redirect_stdout(io.StringIO()):
                    main()
                output = folder/'Results/Comparison'
                report = json.loads((output/'comparison.json').read_text())
                self.assertEqual(report['validation_rows'], 5830)
                self.assertEqual(report['test_rows'], 5798)
                self.assertFalse(report['retrained'])
                self.assertFalse(report['thresholds_reselected'])
                self.assertFalse(report['includes_validation_only_audit_models'])
                with (output/'summary.csv').open() as f:
                    summary = list(csv.DictReader(f))
                with (output/'metrics.csv').open() as f:
                    metrics = list(csv.DictReader(f))
                self.assertEqual(len(summary), 8)
                self.assertEqual(len(metrics), 32)
                self.assertEqual(sum(int(r['predictors']) == 15 for r in summary), 1)
                for name in ['metrics.csv', 'summary.csv']:
                    with (output/name).open() as f:
                        actual = list(csv.DictReader(f))
                    with (ROOT/'Models/Results/Comparison'/name).open() as f:
                        previous = list(csv.DictReader(f))
                    self.assertEqual(len(actual), len(previous))
                    for new, old in zip(actual, previous):
                        for key in old:
                            if key != 'configuration':
                                self.assertEqual(new[key], old[key])
                with (output/'configurations.csv').open() as f:
                    configurations = list(csv.DictReader(f))
                self.assertIn('C=0.1', configurations[0]['configuration'])
                self.assertIn('170 retained rounds', configurations[2]['configuration'])
                for split in ['validation', 'test']:
                    for extension in ['png', 'pdf']:
                        self.assertGreater((output/f'precision_recall_{split}.{extension}').stat().st_size, 1000)
                with redirect_stdout(io.StringIO()):
                    main()
                self.assertTrue((output/'summary.csv').is_file())


if __name__ == '__main__':
    unittest.main()
