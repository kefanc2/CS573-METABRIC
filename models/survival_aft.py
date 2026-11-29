"""Log-normal accelerated failure time models for overall survival in months."""

import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.special import ndtr
from sklearn.base import BaseEstimator, RegressorMixin
from sksurv.metrics import concordance_index_censored

from survive_cox_clinical import BINARY, NUMERIC


# All estimators use the same information as clinical ridge. CatBoost and the
# MLP treat grade, stage, receptor indicators, and the missing-stage flag as categories.
CATEGORICAL = ["grade", "tumor_stage", *BINARY]
CONTINUOUS = [name for name in NUMERIC if name not in CATEGORICAL]


class LogNormalAFT(RegressorMixin, BaseEstimator):
    """Subclasses estimate the location of log(T); scale is the log-time SD."""

    def predict(self, X):
        """Conditional mean time in months for a log-normal distribution."""
        return np.exp(self.predict_log_time(X) + self.scale**2 / 2)

    def survival_probability(self, X, horizons):
        location = self.predict_log_time(X)
        return ndtr((location[:, None] - np.log(horizons)) / self.scale)

    def score(self, X, y):
        return concordance_index_censored(y["event"], y["time"], -self.predict(X))[0]


class XGBoostAFT(LogNormalAFT):
    def __init__(self, depth=2, scale=1.0):
        self.depth = depth
        self.scale = scale

    def fit(self, X, y):
        self.reference_months_ = np.median(y["time"])
        time = y["time"] / self.reference_months_
        train = xgb.DMatrix(X, nthread=1)
        train.set_float_info("label_lower_bound", time)
        train.set_float_info("label_upper_bound", np.where(y["event"], time, np.inf))
        self.model_ = xgb.train({
            "objective": "survival:aft", "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": self.scale, "base_score": 1.0,
            "tree_method": "hist", "max_depth": self.depth, "eta": 0.04,
            "min_child_weight": 8, "seed": 0, "nthread": 1,
        }, train, num_boost_round=120)
        return self

    def predict_log_time(self, X):
        margin = self.model_.predict(xgb.DMatrix(X, nthread=1), output_margin=True)
        return np.log(self.reference_months_) + margin.astype(float)


class CatBoostAFT(LogNormalAFT):
    def __init__(self, depth=2, scale=1.0):
        self.depth = depth
        self.scale = scale

    @staticmethod
    def _features(X):
        # A string sentinel makes missing categories explicit to CatBoost.
        categories = X[CATEGORICAL].astype(float).fillna(-1).astype(str)
        return X[CONTINUOUS].join(categories)

    def fit(self, X, y):
        self.reference_months_ = np.median(y["time"])
        time = y["time"] / self.reference_months_
        intervals = np.column_stack((time, np.where(y["event"], time, -1)))
        self.model_ = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist=Normal;scale={self.scale}",
            depth=self.depth, iterations=120, learning_rate=0.04,
            cat_features=CATEGORICAL, one_hot_max_size=10, random_seed=0,
            thread_count=1, verbose=False, allow_writing_files=False,
        )
        self.model_.fit(self._features(X), intervals)
        return self

    def predict_log_time(self, X):
        margin = self.model_.predict(self._features(X), prediction_type="RawFormulaVal")
        return np.log(self.reference_months_) + margin
