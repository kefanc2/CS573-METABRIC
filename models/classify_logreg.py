#!/usr/bin/env python3
"""Run logistic regression with selectable METABRIC feature sets."""

from sklearn.linear_model import LogisticRegression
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
# TARGET = "pam50"
TARGET = "cancer_type_detailed"

FEATURE_SETS = ("clinical_rna_mutations_mutation_class",)
# Run a subset: FEATURE_SETS = ("mutations", "mutation_class")
# Run one set: FEATURE_SETS = ("clinical_rna_mutation_class",)

C = 1.0
MAX_ITER = 2000
CLASS_WEIGHT = "balanced"


def build_model(preprocess):
    classifier = LogisticRegression(
        C=C,
        max_iter=MAX_ITER,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )
    return make_pipeline(preprocess, classifier)


def main():
    selected = (FEATURE_SETS,) if isinstance(FEATURE_SETS, str) else FEATURE_SETS
    data = load_classification(TARGET)

    for feature_set in selected:
        features, preprocess = prepare_classification_features(data, feature_set)
        model_name = f"logreg_{feature_set}"
        print(f"{data.task}  {model_name}  n={len(data.y)}  features={features.shape[1]}")

        scores, oof = cross_validate_classifier(
            build_model(preprocess),
            features,
            data.y,
            data.classes,
            N_FOLDS,
            SEED,
            model_name=model_name,
        )
        save_classification_result(
            f"classify_{model_name}_{TARGET}", data, scores, oof
        )


if __name__ == "__main__":
    main()