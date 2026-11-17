# Verify calculation order and repeated runs.

from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_project
import Problem_and_Data.Packet_Processing.PacketProcessing as packets
import Problem_and_Data.Preprocessing.Preprocessing as features
import Problem_and_Data.Normalization_PCA.PCA as pca
import Problem_and_Data.Temporal_Features.TemporalFeatures as history
import Models.Logistic_Regression.LogisticRegression as logistic
import Models.Random_Forest.RandomForest as forest
import Models.XGBoost.XGBoost as xgboost
import Models.Linear_SVM.LinearSVM as svm
import Models.AdaBoost.AdaBoost as ada
import Models.Naive_Bayes.NaiveBayes as naive
import Models.CatBoost.CatBoost as catboost
import Models.Comparison.Comparison as comparison
import Models.Comparison.SimplerModels as simpler
from Models.Common.functions import evaluatePerformance

ROOT = Path(__file__).resolve().parents[2]


class DriverTests(unittest.TestCase):
    def test_simpler_experiment_can_overwrite_its_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'Models/Comparison'
            folder.mkdir(parents=True)
            data_folder = root/'Problem_and_Data/Temporal_Features/data'
            data_folder.mkdir(parents=True)
            rng = np.random.default_rng(42)
            H = rng.normal(size=(108, 4))
            y = (H[:, 0] + .3 * H[:, 1] > 0) * 1
            np.savez_compressed(data_folder/'history_5s.npz', H_train=H[:60], H_val=H[60:84],
                                H_test=H[84:], y_train=y[:60], y_val=y[60:84], y_test=y[84:],
                                feature_names=np.array(['PC1', 'PC2', 'PC1_lag', 'PC2_lag']),
                                window_seconds=5, window_start=np.arange(108)*5)
            baseline = root/'Models/Results/Logistic_Regression/logistic_5s'
            baseline.mkdir(parents=True)
            rows = []
            for split, labels in [('validation', y[60:84]), ('test', y[84:])]:
                scores = .3 + .4 * labels
                rows.append({'split': split, 'selection': 'validation_selected', 'threshold': .5,
                             **evaluatePerformance(labels, scores, .5)})
            (baseline/'metrics.json').write_text(json.dumps({'C': .1, 'metrics': rows}))
            with patch.object(simpler, '__file__', str(folder/'SimplerModels.py')), redirect_stdout(io.StringIO()):
                simpler.main()
                simpler.main()
            output = root/'Models/Results/Comparison/simpler_fixed'
            self.assertTrue((output/'comparison.csv').is_file())
            for name in ['random_forest', 'xgboost', 'catboost', 'adaboost']:
                self.assertTrue((output/name/'predictions.npz').is_file())

    def test_order_with_and_without_data_processing(self):
        stages = ['processPackets', 'buildFeatures', 'runPCA', 'buildHistory']
        models = ['logisticRegression', 'randomForest', 'xgboost', 'linearSVM',
                  'adaBoost', 'naiveBayes', 'catBoost', 'compareModels']
        for process_data, expected in [(True, stages + models), (False, models)]:
            calls = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(run_project, 'process_data', process_data))
                for name in stages + models:
                    stack.enter_context(patch.object(run_project, name, side_effect=lambda name=name: calls.append(name)))
                run_project.main()
            self.assertEqual(calls, expected)

    def test_failure_stops_later_stages(self):
        calls = []
        with patch.object(run_project, 'process_data', True), \
             patch.object(run_project, 'processPackets', side_effect=RuntimeError('read failed')), \
             patch.object(run_project, 'buildFeatures', side_effect=lambda: calls.append('features')):
            with self.assertRaises(RuntimeError):
                run_project.main()
        self.assertEqual(calls, [])

    def test_packet_table_replaces_old_output_without_duplicate_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'Problem_and_Data/Packet_Processing'
            (folder/'data').mkdir(parents=True)
            output = folder/'data/packets.csv'
            output.write_text('old table\n')
            partial = folder/'data/packets.csv.partial'
            partial.write_text('stale partial\n')
            calls = []

            def read(filename, batch_size=10000, max_packets=None, start_index=0):
                self.assertEqual(filename.parent, Path(tmp)/'pcap')
                calls.append((filename.name, max_packets, start_index))
                yield pd.DataFrame({'packet_index': [start_index], 'timestamp': [start_index]})
                yield pd.DataFrame({'packet_index': [start_index + 1], 'timestamp': [start_index + 1]})

            with patch.object(packets, '__file__', str(folder/'PacketProcessing.py')), \
                 patch.object(packets, 'readPackets', side_effect=read), redirect_stdout(io.StringIO()):
                packets.main()
                packets.main()
            table = pd.read_csv(output)
            self.assertEqual(len(table), 10)
            np.testing.assert_array_equal(table['packet_index'], np.arange(10))
            self.assertFalse(partial.exists())
            self.assertEqual(len(calls), 10)
            self.assertTrue(all(call[1] is None for call in calls))
            self.assertEqual([call[2] for call in calls[:5]], [0, 2, 4, 6, 8])

            def fail(filename, batch_size=10000, max_packets=None, start_index=0):
                if start_index >= 2:
                    raise RuntimeError('capture failed')
                yield pd.DataFrame({'packet_index': [0, 1], 'timestamp': [0, 1]})

            original = output.read_bytes()
            with patch.object(packets, '__file__', str(folder/'PacketProcessing.py')), \
                 patch.object(packets, 'readPackets', side_effect=fail), redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    packets.main()
            self.assertEqual(output.read_bytes(), original)

    def test_small_complete_driver_can_be_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root/'Problem_and_Data'
            stages = ['Packet_Processing', 'Preprocessing', 'Normalization_PCA', 'Temporal_Features']
            for stage in stages:
                (data_root/stage/'data').mkdir(parents=True)
            shutil.copy(ROOT/'Problem_and_Data/Preprocessing/attack_schedule.csv',
                        data_root/'Preprocessing/attack_schedule.csv')
            starts = ['2017-07-03T12:00:00', '2017-07-04T12:20:00', '2017-07-05T12:47:00',
                      '2017-07-06T12:20:00', '2017-07-07T13:02:00']
            rows = []
            for day, start in enumerate(starts):
                epoch = datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()
                offsets = [0, 5, 10, 15] if day == 0 else [-5, 0, 5, 10]
                for j, offset in enumerate(offsets):
                    rows.append({'timestamp': epoch+offset, 'wire_len': 60+day*40+j*15,
                                 'protocol': 6 if j % 2 == 0 else 17, 'ip_version': 4,
                                 'src_ip': '10.0.0.'+str(j+1), 'dst_ip': '10.0.1.'+str(day+1),
                                 'src_port': 1000+j, 'dst_port': 80+day, 'tcp_flags': 2 if j % 2 == 0 else None})
            pd.DataFrame(rows).to_csv(data_root/'Packet_Processing/data/packets.csv', index=False)
            for name in ['Logistic_Regression', 'Random_Forest', 'XGBoost', 'Linear_SVM',
                         'AdaBoost', 'Naive_Bayes', 'CatBoost', 'Comparison']:
                (root/'Models'/name).mkdir(parents=True)
            patches = [(features, data_root/'Preprocessing/Preprocessing.py'),
                       (pca, data_root/'Normalization_PCA/PCA.py'),
                       (history, data_root/'Temporal_Features/TemporalFeatures.py'),
                       (logistic, root/'Models/Logistic_Regression/LogisticRegression.py'),
                       (forest, root/'Models/Random_Forest/RandomForest.py'),
                       (xgboost, root/'Models/XGBoost/XGBoost.py'),
                       (svm, root/'Models/Linear_SVM/LinearSVM.py'),
                       (ada, root/'Models/AdaBoost/AdaBoost.py'),
                       (naive, root/'Models/Naive_Bayes/NaiveBayes.py'),
                       (catboost, root/'Models/CatBoost/CatBoost.py'),
                       (comparison, root/'Models/Comparison/Comparison.py')]
            with ExitStack() as stack:
                for module, filename in patches:
                    stack.enter_context(patch.object(module, '__file__', str(filename)))
                train_forest = forest.trainRandomForest
                train_xgboost = xgboost.trainXGBoost
                train_ada = ada.trainAdaBoost
                train_catboost = catboost.selectCatBoost
                stack.enter_context(patch.object(forest, 'trainRandomForest',
                    side_effect=lambda H, y, *args: train_forest(H, y, num_trees=12, min_leaf=2)))
                stack.enter_context(patch.object(xgboost, 'trainXGBoost',
                    side_effect=lambda H, y, V, yv, *args: train_xgboost(H, y, V, yv, max_rounds=20, patience=5)))
                stack.enter_context(patch.object(ada, 'trainAdaBoost',
                    side_effect=lambda H, y, V, yv, *args: train_ada(H, y, V, yv, max_rounds=8, patience=4, min_leaf=2)))
                stack.enter_context(patch.object(catboost, 'selectCatBoost',
                    side_effect=lambda H, y, V, yv, *args: train_catboost(H, y, V, yv, [2], [3], initial_rounds=8, max_rounds=16)))
                stack.enter_context(patch.object(run_project, 'process_data', True))
                stack.enter_context(patch.object(run_project, 'processPackets'))
                with redirect_stdout(io.StringIO()):
                    run_project.main()
                    run_project.main()
            with np.load(data_root/'Temporal_Features/data/history_5s.npz') as data:
                self.assertEqual(data['window_seconds'].item(), 5)
                self.assertEqual(len(data['y_train']), 12)
                self.assertEqual(len(data['y_val']), 4)
                self.assertEqual(len(data['y_test']), 4)
            result = root/'Models/Results/Logistic_Regression/logistic_5s'
            self.assertTrue((result/'model.npz').is_file())
            self.assertTrue((result/'metrics.json').is_file())
            comparison_folder = root/'Models/Results/Comparison'
            self.assertTrue((comparison_folder/'summary.csv').is_file())
            self.assertTrue((comparison_folder/'precision_recall_test.png').is_file())


if __name__ == '__main__':
    unittest.main()
