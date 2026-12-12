#!/usr/bin/env python3
"""Majority-class baseline for subtype classification.

Predicts the most common training label for every patient. The features are
ignored. Use this number as the floor the other classifiers have to beat.

    python models/classify_majority.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.dummy import DummyClassifier

from common import cross_validate_classifier, load_classification, save_classification_result

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
# TARGET = "pam50"  # "pam50", "3-gene", or "intclust"
TARGET = "cancer_type_detailed"  # "pam50", "3-gene", or "intclust"
STRATEGY = "most_frequent"
# ----------------------------------------------------------------------------


def build_model():
    return DummyClassifier(strategy=STRATEGY, random_state=SEED)


def main():
    data = load_classification(TARGET)
    model_name = f"majority_{TARGET}"

    print(
        f"{data.task}  majority class  "
        f"n={len(data.y)}  classes={data.classes}"
    )

    scores, oof = cross_validate_classifier(
        build_model(),
        data.clinical,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name=model_name,
    )

    save_classification_result(
        f"classify_{model_name}", data, scores, oof
    )


if __name__ == "__main__":
    main()
