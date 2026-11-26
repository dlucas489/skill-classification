import unittest

import numpy as np
import pandas as pd

from experiments.validate_baseline import score_predictions


class ValidationMetricsTest(unittest.TestCase):
    def test_pool_all_skills_including_unseen_training_labels(self):
        truth = pd.DataFrame({"A": [1, 1, 0], "B": [0, 0, 1], "C": [1, 1, 0]})
        # The forest was trained on B and A, in that order. Both C positives are misses.
        predicted = np.array([[1, 1], [0, 1], [1, 0]])
        result = score_predictions(truth, predicted, ["B", "A"])
        self.assertEqual(result["true_positives"], 3)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 2)
        self.assertAlmostEqual(result["micro_precision"], 3 / 4)
        self.assertAlmostEqual(result["micro_recall"], 3 / 5)
        self.assertAlmostEqual(result["micro_f1"], 2 / 3)
