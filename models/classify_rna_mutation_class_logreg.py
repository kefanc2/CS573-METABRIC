#!/usr/bin/env python3
"""Subtype classification with L2 logistic regression on mRNA plus mutation class.

The mutation block is the same coding as classify_mutation_class_logreg.py:
panel-wide counts of missense, nonsense, frameshift, splice, deletion,
insertion, and silent tokens, plus per-gene class indicators. Those columns
are added to the mRNA z-scores. This is the fine-grained counterpart of
classify_rna_mutation_logreg.py, which only uses mutated / not mutated.

    python models/classify_rna_mutation_class_logreg.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

import pandas as pd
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

# None means every mRNA column. Or set a list, for example ["erbb2", "gata3", "aurka"].
GENES = None

USE_PANEL_COUNTS = True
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
    rna = data.rna if GENES is None else data.rna[list(GENES)]
    mutations, dropped = mutation_features(data.patient_id)
    features = pd.concat([rna.reset_index(drop=True), mutations], axis=1)
    print(
        f"{data.task}  mRNA + mutation-class logistic regression  "
        f"n={len(data.y)}  genes={rna.shape[1]}  mutation features={mutations.shape[1]}"
    )
    if dropped:
        print(f"dropped gene classes with < {MIN_GENE_CARRIERS} carriers: {dropped}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="rna_mutation_class_logreg",
    )
    save_classification_result("classify_rna_mutation_class_logreg", data, scores, oof)


if __name__ == "__main__":
    main()
