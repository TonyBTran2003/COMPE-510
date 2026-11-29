"""Run: python -m unittest discover -s tests -v"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from config import FEATURES, PACKET_COLUMNS
from preprocessing import summarize_window, read_windows, label_attacks, build_intervals
from models.logistic_regression import LogisticRegression
from models.random_forest import RandomForest, DecisionTree
from train import choose_threshold
from evaluate import metrics
from predict import predict_table


class PipelineTests(unittest.TestCase):
    def test_feature_calculation(self):
        rows = pd.DataFrame([[0, 100, "a", "b", 6, 10, 80, 2],
                             [1, 200, "a", "c", 17, 20, 53, None]], columns=PACKET_COLUMNS)
        f = summarize_window(rows)
        self.assertEqual(list(f), FEATURES)
        self.assertEqual(f["packet_count"], 2)
        self.assertEqual(f["total_bytes"], 300)
        self.assertEqual(f["mean_packet_size"], 150)
        self.assertEqual(f["unique_dst_ips"], 2)
        self.assertEqual(f["syn_count"], 1)
        self.assertEqual(f["udp_count"], 1)
        self.assertEqual(sum(summarize_window(rows.iloc[:0]).values()), 0)

    def test_window_across_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "packets.csv"
            pd.DataFrame([[t, 100, "a", "b", 6, 1, 2, 2] for t in [0, 1, 2, 5, 6, 15]],
                         columns=PACKET_COLUMNS).to_csv(path, index=False)
            result = [(start, len(packets)) for start, packets in read_windows(path, chunksize=2)]
            self.assertEqual(result, [(0, 3), (5, 2), (15, 1)])
            pd.DataFrame([[t, 100, "a", "b", 6, 1, 2, 2] for t in [5, 0]],
                         columns=PACKET_COLUMNS).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                list(read_windows(path))

    def test_half_open_labels(self):
        schedule = pd.DataFrame({"start": [5], "end": [10]})
        np.testing.assert_array_equal(label_attacks(np.array([0, 5, 10]), schedule), [0, 1, 0])

    def test_chronological_splits(self):
        # Small temporary fixture; no generated research data is needed.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            packets, schedule = [], []
            for day_index, day in enumerate(pd.date_range("2017-07-03", periods=5, tz="UTC")):
                start = int(day.timestamp())
                for offset in (0, 10):
                    packets.append([start + offset, 100, "a", "b", 6, 1, 2, 2])
                if day_index > 0:
                    schedule.append({"start": start + 10, "end": start + 15})
            pd.DataFrame(packets, columns=PACKET_COLUMNS).to_csv(path / "packets.csv", index=False)
            pd.DataFrame(schedule).to_csv(path / "attack_schedule.csv", index=False)
            table = build_intervals(path / "packets.csv", path / "attack_schedule.csv", chunksize=3)
            self.assertEqual(len(table), 15)
            self.assertEqual(table.groupby("split").size().to_dict(), {"train": 9, "validation": 3, "test": 3})
            self.assertEqual(int(table.label.sum()), 4)
            self.assertEqual(int(table.packet_count.sum()), 10)
            self.assertEqual(int((table.packet_count == 0).sum()), 5)
            self.assertEqual(int(table.loc[table.date == "2017-07-03", "label"].sum()), 0)

    def test_logistic_from_scratch(self):
        X = np.arange(100).reshape(-1, 1).astype(float)
        y = (X[:, 0] >= 50).astype(int)
        with threadpool_limits(limits=1):
            model = LogisticRegression().fit(X, y)
        self.assertGreater((model.predict(X) == y).mean(), 0.95)
        self.assertLess(model.loss_history[-1], model.loss_history[0])
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)

    def test_forest_from_scratch(self):
        X = np.arange(100).reshape(-1, 1).astype(float)
        y = (X[:, 0] >= 50).astype(int)
        self.assertEqual(DecisionTree.gini(0.5), 0.5)
        model = RandomForest(n_trees=10, min_leaf=2, seed=10).fit(X, y)
        self.assertGreater((model.predict(X) == y).mean(), 0.95)
        second = RandomForest(n_trees=10, min_leaf=2, seed=10).fit(X, y)
        np.testing.assert_allclose(model.predict_proba(X), second.predict_proba(X))

    def test_threshold_metrics(self):
        y, scores = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])
        threshold, f1 = choose_threshold(y, scores)
        self.assertAlmostEqual(threshold, 0.3)
        self.assertEqual(f1, 1.0)
        self.assertEqual(metrics(y, scores, threshold)["accuracy"], 1.0)

    def test_application_schema(self):
        X = np.array([[0]*len(FEATURES), [1]*len(FEATURES)])
        model = LogisticRegression(epochs=50).fit(X, [0, 1])
        bundle = {"model": model, "threshold": 0.5}
        table = pd.DataFrame(X, columns=FEATURES)
        output = predict_table(table, bundle)
        self.assertEqual(list(output.prediction_label), ["Normal", "Attack"])
        with self.assertRaises(ValueError):
            predict_table(table.drop(columns=FEATURES[0]), bundle)
        table.iloc[0, 0] = -1
        with self.assertRaises(ValueError):
            predict_table(table, bundle)


if __name__ == "__main__":
    unittest.main()
