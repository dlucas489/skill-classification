import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.nested_cv import tune_groups, tune_skills
from experiments import compare_class_weights, nested_predictions
from experiments.nested_predictions import make_folds


class NestedCVTest(unittest.TestCase):
    def test_strict_floors_reject_infeasible_cutoffs_before_outer_refit(self):
        issues = pd.DataFrame({"skill": [1, 0, 1, 0, 1, 0]})

        def score(train, held_out, skills, *, class_weight):
            return pd.DataFrame(0.6, index=held_out.index, columns=skills), len(skills)

        with patch.object(compare_class_weights, "fit_and_score_text", side_effect=score) as fits:
            with self.assertRaisesRegex(ValueError, "No cutoff pair"):
                compare_class_weights.unweighted_fold(
                    issues.iloc[:4], issues.iloc[4:], ["skill"], np.array([1, 1, 2, 2]),
                    {"micro_precision": 0.51, "micro_recall": 0.5}, require_floors=True,
                )
        self.assertEqual(fits.call_count, 2)

    def test_unweighted_fold_fits_only_inner_training_rows_before_refit(self):
        issues = pd.DataFrame({"skill": [1, 0, 0, 1, 1, 0]})
        calls = []

        def score(train, held_out, skills, *, class_weight):
            calls.append((train.index.tolist(), held_out.index.tolist(), class_weight))
            return pd.DataFrame(0.6, index=held_out.index, columns=skills), len(skills)

        with patch.object(compare_class_weights, "fit_and_score_text", side_effect=score):
            compare_class_weights.unweighted_fold(
                issues.iloc[:4], issues.iloc[4:], ["skill"], np.array([1, 2, 1, 2]),
                {"micro_precision": 0.5, "micro_recall": 0.5},
            )
        self.assertEqual(calls, [
            ([1, 3], [0, 2], None), ([0, 2], [1, 3], None), ([0, 1, 2, 3], [4, 5], None)
        ])

    def test_each_cached_score_excludes_both_holdouts_used_to_select_it(self):
        issues = pd.DataFrame({
            "Repo Name": ["repo"] * 12, "PR #": range(12),
            "issue text": [str(i) for i in range(12)], "issue description": [""] * 12,
            "skill": [0, 1] * 6,
        })
        partitions = {"train": issues.iloc[:9], "validation": issues.iloc[9:]}

        def training_signature(train, held_out, skills, jobs):
            signature = sum(1 << i for i in train.index)
            return np.full((len(held_out), 1), signature), np.ones((len(held_out), 1), dtype=bool)

        with TemporaryDirectory() as tmp:
            split = Path(tmp) / "split.csv"
            split.write_text("Repo Name,PR #,split\n")
            with (
                patch.object(nested_predictions, "load_partition_issues",
                             side_effect=lambda db, splits, part: partitions[part]),
                patch.object(nested_predictions.organizer, "prepare_dataset",
                             return_value=(issues, ["skill"])),
                patch.object(nested_predictions, "fit_models", side_effect=training_signature),
            ):
                predictions = nested_predictions.generate(None, split, 1)

        fold = predictions["fold"]
        for outer in range(3):
            expected = sum(1 << int(i) for i in np.flatnonzero(fold != outer))
            self.assertTrue(np.all(predictions["outer_scores"][fold == outer] == expected))
            for inner in set(range(3)) - {outer}:
                train = (fold != inner) & (fold != outer)
                expected = sum(1 << int(i) for i in np.flatnonzero(train))
                self.assertTrue(np.all(predictions["inner_scores"][outer, fold == inner] == expected))

    def test_equal_text_stays_together_across_repositories(self):
        issues = pd.DataFrame({"Repo Name": ["a"] * 6 + ["b"] * 6})
        text = pd.DataFrame({"issue text": ["same", *map(str, range(10)), "same"],
                             "issue description": ["body"] * 12})
        folds = make_folds(issues, text)
        self.assertEqual(folds[0], folds[-1])
        self.assertEqual(set(folds), {0, 1, 2})
        np.testing.assert_array_equal(folds, make_folds(issues, text))

    def test_two_groups_can_satisfy_precision_and_recall_together(self):
        truth = np.array([[1, 1], [0, 0]], dtype=bool)
        scores = np.array([[0.40, 0.90], [0.20, 0.70]])
        common = np.array([[True, False], [True, False]])
        pair = tune_groups(scores, truth, common, {"micro_precision": 1.0, "micro_recall": 1.0})
        np.testing.assert_array_equal(scores >= np.where(common, *pair), truth)

    def test_infeasible_pair_uses_smallest_worst_shortfall(self):
        scores = np.array([[0.90], [0.80], [0.70], [0.10]])
        truth = np.array([[1], [0], [1], [0]], dtype=bool)
        common = np.ones_like(truth)
        pair = tune_groups(scores, truth, common, {"micro_precision": 1.0, "micro_recall": 1.0})
        np.testing.assert_array_equal((scores >= np.where(common, *pair)).ravel(), [1, 1, 1, 0])

    def test_rare_skill_retains_group_cutoff(self):
        truth = np.zeros((60, 2), dtype=bool)
        truth[:25, 0] = True
        truth[:4, 1] = True
        scores = np.where(truth, 0.4, 0.2)
        flags = scores >= 0.85
        overrides, eligible = tune_skills(scores, truth, flags, ["A", "B"],
                                         {"micro_precision": 0.8, "micro_recall": 0.5})
        self.assertEqual(eligible, 1)
        self.assertEqual(set(overrides), {0})
        np.testing.assert_array_equal(scores[:, 0] >= overrides[0], truth[:, 0])
