"""Regression checks for the AFT time scale and fixed-horizon scoring."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from common import structured_y
from survive_cox_clinical import BINARY, NUMERIC
from survive_prediction import HORIZONS, fold_metrics, model_and_grid, predictions
from survival_aft import CatBoostAFT, XGBoostAFT
from survival_mlp import MLPAFT


class SurvivalPredictionTest(unittest.TestCase):
    def test_non_mlp_rna_models_use_fold_fitted_pcs_at_prediction(self):
        rng = np.random.default_rng(19)
        genes = [f"gene_{i}" for i in range(20)]
        expression = rng.normal(size=(100, len(genes)))
        X = pd.DataFrame(expression, columns=genes).assign(**{col: 1 for col in NUMERIC + BINARY})
        time = np.exp(4.0 + 0.6 * expression[:80, 0])
        y = structured_y(np.ones(80, dtype=bool), time)
        for name in ("ridge_rna", "xgboost_rna", "catboost_rna", "cox_rna", "forest_rna"):
            with self.subTest(name=name):
                estimator, _ = model_and_grid(name, genes)
                estimator.fit(X.iloc[:80], y)
                pre = estimator.rna_ if hasattr(estimator, "rna_") else estimator.steps[0][1]
                pca = pre.named_transformers_["rna"]
                self.assertEqual(pca.n_components_, 15)
                self.assertTrue(pca.whiten)
                np.testing.assert_allclose(pca.mean_, expression[:80].mean(axis=0))
                held = X.iloc[80:]
                result = predictions(name, estimator, held)
                self.assertTrue(np.isfinite(result).all().all())
                self.assertGreater(np.ptp(result.risk_score), 1e-6)
                np.testing.assert_allclose(predictions(name, estimator, held.iloc[:1, ::-1]),
                                           result.iloc[:1], rtol=1e-5)

    def test_dropout_is_reproducible_and_disabled_for_prediction(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(22)
        X = pd.DataFrame({name: rng.normal(size=40) for name in NUMERIC})
        X = X.assign(**{name: 0 for name in BINARY}, grade=1, tumor_stage=1)
        y = structured_y(np.ones(len(X), dtype=bool), np.exp(4 + X.age.to_numpy()))
        state = torch.random.get_rng_state()
        model = MLPAFT(dropout=0.4, weight_decay=0.5).fit(X, y)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertFalse(model.network_.training)
        predicted = model.predict(X)
        np.testing.assert_array_equal(predicted, model.predict(X))
        np.testing.assert_array_equal(predicted, model.fit(X, y).predict(X))
        self.assertFalse(np.allclose(predicted, MLPAFT(weight_decay=0.5).fit(X, y).predict(X)))

    def test_mlp_uses_training_rna_components_for_new_patients(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(21)
        genes = [f"gene_{i}" for i in range(20)]
        expression = rng.normal(size=(64, len(genes)))
        features = pd.DataFrame(expression, columns=genes).assign(**{c: 1 for c in NUMERIC + BINARY})
        y = structured_y(np.ones(48, dtype=bool), np.exp(4.0 + 0.6 * expression[:48, 0]))
        model = MLPAFT(rna_columns=tuple(genes)).fit(features.iloc[:48], y)
        pca = model.numeric_.named_transformers_["rna"]
        self.assertEqual(pca.n_components_, 15)
        np.testing.assert_allclose(pca.mean_, expression[:48].mean(axis=0))
        new = features.iloc[48:]
        numeric, _ = model._inputs(new)
        np.testing.assert_allclose(numeric[:, -15:].numpy(), pca.transform(new[genes]), atol=1e-6)
        predicted = model.predict(new)
        self.assertGreater(np.ptp(predicted), 1.0)
        np.testing.assert_allclose(model.predict(new.iloc[:1, ::-1]), predicted[:1], rtol=1e-5)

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
