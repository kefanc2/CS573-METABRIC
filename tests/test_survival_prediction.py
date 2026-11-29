"""Regression checks for the AFT time scale and fixed-horizon scoring."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from common import structured_y
from survive_prediction import HORIZONS, fold_metrics
from survival_aft import CatBoostAFT, XGBoostAFT
from survival_mlp import MLPAFT


class SurvivalPredictionTest(unittest.TestCase):
    def test_aft_time_scale_and_censoring(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(12)
        n = 120
        group = np.tile([0, 1], n // 2)
        X = pd.DataFrame({
            "age": rng.normal(60, 4, n), "grade": 1 + group,
            "log_tumor_size": rng.normal(2, 0.1, n), "log_positive_nodes": group,
            "mutation_count": rng.integers(0, 5, n), "tumor_stage": 1 + group,
            "stage_missing": 0, "er_positive": group, "pr_positive": group,
            "her2_positive": 1 - group,
        })
        time = np.where(group, 120.0, 20.0) * np.exp(rng.normal(0, 0.1, n))
        censored = rng.random(n) < 0.25
        time[censored] *= 0.5
        y = structured_y(~censored, time)
        for estimator in (XGBoostAFT, CatBoostAFT, MLPAFT):
            with self.subTest(estimator=estimator.__name__):
                model = estimator(scale=0.8).fit(X, y)
                median = np.exp(model.predict_log_time(X))
                self.assertLess(np.median(median[group == 0]), 40)
                self.assertGreater(np.median(median[group == 1]), 80)
                probability = model.survival_probability(X, HORIZONS)
                self.assertTrue(((0 <= probability) & (probability <= 1)).all())
                self.assertTrue((probability[:, 1] <= probability[:, 0]).all())
                np.testing.assert_allclose(model.predict(X), median * np.exp(0.8**2 / 2))

    def test_brier_with_early_censoring_and_test_tail_beyond_training(self):
        # The training censor at 50 months gives G(36)=1 and G(60)=0.75.
        train = structured_y(np.array([1, 0, 1, 1, 1]), np.array([20, 50, 70, 80, 90]))
        test = structured_y(np.array([0, 1, 1, 1]), np.array([10, 36, 60, 1000]))
        predictions = pd.DataFrame({
            "risk_score": [4, 3, 2, 1],
            "survival_prob_36m": [0.8, 0.5, 0.6, 0.7],
            "survival_prob_60m": [0.4, 0.2, 0.3, 0.5],
        })
        metrics = fold_metrics(predictions, train, test)
        self.assertAlmostEqual(metrics["brier_36m"], (0.5**2 + 0.4**2 + 0.3**2) / 4)
        self.assertAlmostEqual(metrics["brier_60m"], (0.2**2 + (0.3**2 + 0.5**2) / 0.75) / 4)
