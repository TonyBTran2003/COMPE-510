import unittest
import numpy as np
from models.knn import make_model


class KNNTests(unittest.TestCase):

    def test_classification(self):
        X = np.array([[0], [1], [2], [10], [11], [12]])
        y = np.array([0, 0, 0, 1, 1, 1])

        model = make_model(n_neighbors=3)
        model.fit(X, y)

        predictions = model.predict([[1], [11]])

        np.testing.assert_array_equal(predictions, [0, 1])

    def test_prediction_probabilities(self):
        X = np.array([[0], [1], [2], [10], [11], [12]])
        y = np.array([0, 0, 0, 1, 1, 1])

        model = make_model(n_neighbors=3)
        model.fit(X, y)

        scores = model.predict_proba([[1], [11]])

        self.assertEqual(scores.shape, (2, 2))
        np.testing.assert_allclose(scores.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()