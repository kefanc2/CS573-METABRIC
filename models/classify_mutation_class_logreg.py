#!/usr/bin/env python3
"""Subtype classification from mutation class, with L2 logistic regression.

Each protein-change token is labeled as one of:

    missense     point substitution, H1047R
    nonsense     stop gain, R213*
    frameshift   L1346Cfs*60
    splice       X308_splice
    deletion     in-frame deletion, D1728del
    insertion    insertion, delins, or duplication
    silent       synonymous, P937=

``count_<class>`` is how many tokens of that class the patient has in the
173-gene panel. ``<gene>_<class>`` is 1 when that gene carries that class.
A gene-class seen in fewer than MIN_GENE_CARRIERS patients is dropped.

This model does not use mRNA. Compare it with classify_rna_mutation_class_logreg.py.

    python models/classify_mutation_class_logreg.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    aligned_mutation_classes,
    cross_validate_classifier,
    filter_rare_gene_classes,
    load_classification,
    save_classification_result,
)

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
TARGET = "pam50"  # "pam50", "3-gene", or "intclust"

C = 1.0
MAX_ITER = 2000
CLASS_WEIGHT = "balanced"

USE_PANEL_COUNTS = True
# Gene-class columns below this many carriers are left out.
MIN_GENE_CARRIERS = 10

DRIVER_GENES = [
    "tp53",
    "pik3ca",
    "gata3",
    "map3k1",
    "cdh1",
]
MUTATION_CLASSES = [
    "missense",
    "nonsense",
    "frameshift",
    "splice",
    "deletion",
    "insertion",
    "silent",
]
# ----------------------------------------------------------------------------


def build_model():
    classifier = LogisticRegression(
        C=C,
        max_iter=MAX_ITER,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )
    return Pipeline([("scale", StandardScaler()), ("clf", classifier)])


def mutation_features(patient_id):
    features = aligned_mutation_classes(patient_id, DRIVER_GENES, MUTATION_CLASSES)
    features, dropped = filter_rare_gene_classes(features, MIN_GENE_CARRIERS)
    if not USE_PANEL_COUNTS:
        features = features.drop(columns=[c for c in features.columns if c.startswith("count_")])
    return features, dropped


def main():
    data = load_classification(TARGET)
    features, dropped = mutation_features(data.patient_id)
    print(f"{data.task}  mutation-class logistic regression  n={len(data.y)}")
    print(f"features ({features.shape[1]}): {list(features.columns)}")
    if dropped:
        print(f"dropped gene classes with < {MIN_GENE_CARRIERS} carriers: {dropped}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="mutation_class_logreg",
    )
    save_classification_result("classify_mutation_class_logreg", data, scores, oof)


if __name__ == "__main__":
    main()
