#!/usr/bin/env python3
"""Run random forest classification with selectable METABRIC feature sets."""

from sklearn.ensemble import RandomForestClassifier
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
# FEATURE_SETS = ("clinical", "rna", "mutations_mutation_class", "clinical_rna", "clinical_mutations_mutation_class", "rna_mutations_mutation_class", "clinical_rna_mutations_mutation_class")
# Run selected groups: FEATURE_SETS = ("clinical", "rna", "mutations")
# Run one group: FEATURE_SETS = ("clinical_rna_mutations",)

N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 5
CLASS_WEIGHT = "balanced_subsample"
N_JOBS = -1


def build_model(preprocess):
    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight=CLASS_WEIGHT,
        n_jobs=N_JOBS,
        random_state=SEED,
    )
    return make_pipeline(preprocess, classifier)


def main():
    selected = (FEATURE_SETS,) if isinstance(FEATURE_SETS, str) else FEATURE_SETS
    data = load_classification(TARGET)

    for feature_set in selected:
        features, preprocess = prepare_classification_features(
            data, feature_set, scale=False
        )
        model_name = f"random_forest_{feature_set}"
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