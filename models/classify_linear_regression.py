#!/usr/bin/env python3
"""Least-squares classification on one indicator per class.

    python models/classify_linear_regression.py
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from common import (
    CLASSIFICATION_FEATURE_SETS,
    cross_validate_classifier,
    load_classification,
    prepare_classification_features,
    save_classification_result,
)

SEED = 0
N_FOLDS = 5
# TARGET = "pam50"  # Also supports "pam50", "3-gene", and "intclust".
TARGET = "cancer_type_detailed"
# FEATURE_SETS = CLASSIFICATION_FEATURE_SETS
FEATURE_SETS = ("clinical_rna_mutations_mutation_class",) # "Choose a feature set from {CLASSIFICATION_FEATURE_SETS}"



class LeastSquaresClassifier(ClassifierMixin, BaseEstimator):
    """Fit a least-squares score for each class and predict the highest score."""

    def fit(self, X, y):
        self.classes_, indices = np.unique(y, return_inverse=True)
        indicators = np.eye(len(self.classes_))[indices]
        self.regression_ = LinearRegression().fit(X, indicators)
        return self

    def predict(self, X):
        return self.classes_[self.regression_.predict(X).argmax(axis=1)]


def build_model(preprocess):
    return make_pipeline(preprocess, LeastSquaresClassifier())


def main():
    data = load_classification(TARGET)
    for feature_set in FEATURE_SETS:
        features, preprocess = prepare_classification_features(data, feature_set)
        model_name = f"linear_regression_{feature_set}"
        print(f"{data.task}  {model_name}  n={len(data.y)}")
        scores, oof = cross_validate_classifier(
            build_model(preprocess), features, data.y, data.classes,
            N_FOLDS, SEED, model_name=model_name,
        )
        save_classification_result(f"classify_{model_name}_{TARGET}", data, scores, oof)


if __name__ == "__main__":
    main()
