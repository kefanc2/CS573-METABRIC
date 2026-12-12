#!/usr/bin/env python3
"""Multiclass support vector classification with an RBF kernel.

    python models/classify_svm.py
"""

from sklearn.svm import SVC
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
FEATURE_SETS = ("clinical_rna_mutations_mutation_class",) # "Choose a feature set from {CLASSIFICATION_FEATURE_SETS}"
C = 1.0


def build_model(preprocess):
    return make_pipeline(preprocess, SVC(kernel="rbf", C=C, class_weight="balanced", random_state=SEED))


def main():
    data = load_classification(TARGET)
    for feature_set in FEATURE_SETS:
        features, preprocess = prepare_classification_features(data, feature_set)
        model_name = f"svm_{feature_set}"
        print(f"{data.task}  {model_name}  n={len(data.y)}")
        scores, oof = cross_validate_classifier(
            build_model(preprocess), features, data.y, data.classes,
            N_FOLDS, SEED, model_name=model_name,
        )
        save_classification_result(f"classify_{model_name}_{TARGET}", data, scores, oof)


if __name__ == "__main__":
    main()
