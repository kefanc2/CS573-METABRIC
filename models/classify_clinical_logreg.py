#!/usr/bin/env python3
"""Subtype classification from clinical pathology, with L2 logistic regression.

The feature lists below are the whole model input. Treatment, cohort, survival,
and the other subtype labels are not in those lists: treatment is chosen after
the subtype is known.

    python models/classify_clinical_logreg.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import cross_validate_classifier, load_classification, save_classification_result

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
TARGET = "pam50"  # "pam50", "3-gene", or "intclust"

C = 1.0
MAX_ITER = 2000
CLASS_WEIGHT = "balanced"

# 0/1 receptor columns are listed with the numeric columns so they are scaled.
NUMERIC = [
    "age",
    "grade",
    "log_tumor_size",
    "log_positive_nodes",
    "mutation_count",
    "er_positive",
    "pr_positive",
    "her2_positive",
]
CATEGORICAL = [
    "cellularity",
    "histology",
]
# ----------------------------------------------------------------------------


def build_model():
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    classifier = LogisticRegression(
        C=C,
        max_iter=MAX_ITER,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )
    return Pipeline([("pre", preprocess), ("clf", classifier)])


def main():
    data = load_classification(TARGET)
    features = data.clinical[NUMERIC + CATEGORICAL]
    print(f"{data.task}  clinical logistic regression  n={len(data.y)}")
    print(f"features: {list(features.columns)}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="clinical_logreg",
    )
    save_classification_result("classify_clinical_logreg", data, scores, oof)


if __name__ == "__main__":
    main()
