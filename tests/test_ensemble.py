import unittest

import numpy as np
import pandas as pd

from experiments.ensemble_model import calibrated_scores, repository_prevalence
from experiments.ensemble_policy import (
    additions, anchor_multiplier, apply_anchor, choose_cutoffs, counts_at_cutoffs, CUTOFFS, ensemble,
)


class EnsembleTests(unittest.TestCase):
    def test_counts_match_inclusive_float_thresholds(self):
        values = np.array([0., .50, .85, .99, 1.], dtype=np.float32)
        actual = np.array([False, True, False, True, True])
        counts, hits = counts_at_cutoffs(values, actual)
        brute = values.astype(float)[:, None] >= CUTOFFS
        np.testing.assert_array_equal(counts, brute.sum(axis=0))
        np.testing.assert_array_equal(hits, (brute & actual[:, None]).sum(axis=0))

    def test_precision_floor_applies_to_additions(self):
        forest = np.zeros((50, 3), dtype=bool)
        forest[:, 0] = True
        truth = forest.copy()
        truth[:10, 0] = False
        truth[:45, 1] = True
        truth[:10, 2] = True
        scores = np.tile([0., .8, .4], (50, 1))
        common = np.array([True, True, False])
        pair = choose_cutoffs(scores, truth, forest, common, .85)
        flags = ensemble(scores, forest, common, pair)
        self.assertTrue(np.all(flags[forest]))
        self.assertEqual(additions(truth, forest, flags), dict(predictions=50, correct=45, precision=.9))
        stricter = choose_cutoffs(scores, truth, forest, common, .95)
        np.testing.assert_array_equal(ensemble(scores, forest, common, stricter), forest)

    def test_unknown_repository_and_unused_anchors(self):
        truth = np.array([[1, 1], [1, 0], [0, 1]], dtype=bool)
        rates = repository_prevalence(truth, np.array(["a", "a", "b"]), np.array(["a","new"]))
        np.testing.assert_allclose(rates[1], truth.mean(axis=0))
        np.testing.assert_allclose(rates[0], (truth[:2].sum(axis=0) + 30*truth.mean(axis=0))/32)
        factors = anchor_multiplier(truth, np.array([[True, False], [False, False]]))
        np.testing.assert_array_equal(factors, np.ones((2, 2)))
        np.testing.assert_allclose(apply_anchor(rates, factors), rates)

    def test_scoring_does_not_require_evaluation_labels(self):
        ids = pd.DataFrame({"Repo Name": ["r"] * 48, "PR #": np.arange(48)})
        train = pd.DataFrame({"issue text": ["logging fix" if i % 2 else "parser change" for i in range(48)],
                              "issue description": [f"example issue term{i}" for i in range(48)],
                              "Logging": np.arange(48) % 2, "Unseen": 0})
        held = pd.DataFrame({"issue text": ["logging fix", "parser change"],
                             "issue description": ["new example", "different example"]})
        held_ids = pd.DataFrame({"Repo Name": ["r", "unknown"], "PR #": [50, 51]})
        scores = calibrated_scores(train, ids, held, held_ids, ["Logging", "Unseen"],
                                   (.5,), 1, ("repository_local",))[(.5, "repository_local")]
        self.assertGreater(scores[0, 0], scores[1, 0])
        np.testing.assert_array_equal(scores[:, 1], 0.)


if __name__ == "__main__":
    unittest.main()
