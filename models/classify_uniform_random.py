#!/usr/bin/env python3
"""Uniform random baseline for subtype classification.

    python models/classify_uniform_random.py
"""

from sklearn.dummy import DummyClassifier

from common import cross_validate_classifier, load_classification, save_classification_result

SEED = 0
N_FOLDS = 5
# TARGET = "pam50"  # Also supports "pam50", "3-gene", and "intclust".
TARGET = "cancer_type_detailed"


def build_model():
    return DummyClassifier(strategy="uniform", random_state=SEED)


def main():
    data = load_classification(TARGET)
    model_name = f"uniform_random_{TARGET}"
    print(f"{data.task}  uniform random  n={len(data.y)}  classes={data.classes}")
    scores, oof = cross_validate_classifier(
        build_model(),
        data.clinical,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name=model_name,
    )
    save_classification_result(f"classify_{model_name}", data, scores, oof)


if __name__ == "__main__":
    main()
