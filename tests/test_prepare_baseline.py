import random
import unittest

import numpy as np
import pandas as pd

from competition_baseline import main as organizer
from experiments.prepare_baseline import augment_training


class AugmentationTest(unittest.TestCase):
    def test_matches_organizer_with_tied_neighbors(self):
        features = np.array([[0, 1], [1, 0], [1, 0], [1, 2], [0, 2], [2, 1]], dtype=float)
        labels = np.array([[1, 0], [1, 1], [1, 1], [1, 0], [1, 0], [0, 0]], dtype=np.uint8)
        original_state = random.getstate()
        self.addCleanup(random.setstate, original_state)
        random.seed(42)
        expected_x, expected_y = organizer.perform_mlsmote(
            pd.DataFrame(features), pd.DataFrame(labels), n_sample=500
        )
        actual_x, actual_y = augment_training(features, labels, seed=42)
        np.testing.assert_array_equal(actual_x.toarray(), expected_x.to_numpy())
        np.testing.assert_array_equal(actual_y, expected_y.to_numpy())
