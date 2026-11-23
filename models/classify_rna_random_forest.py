#!/usr/bin/env python3
"""Subtype classification with a random forest on mRNA z-scores.

This is a second nonlinear check on the same 489 genes. Trees do not need the
genes to be scaled. To try a subset, set GENES.

    python models/classify_rna_random_forest.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.ensemble import RandomForestClassifier

from common import cross_validate_classifier, load_classification, save_classification_result

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
TARGET = "pam50"  # "pam50", "3-gene", or "intclust"

N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 5
CLASS_WEIGHT = "balanced_subsample"
N_JOBS = -1

# None means every mRNA column. Or set a list, for example ["erbb2", "gata3", "aurka"].
GENES = None
# ----------------------------------------------------------------------------


def build_model():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight=CLASS_WEIGHT,
        n_jobs=N_JOBS,
        random_state=SEED,
    )


def main():
    data = load_classification(TARGET)
    features = data.rna if GENES is None else data.rna[GENES]
    print(f"{data.task}  mRNA random forest  n={len(data.y)}  genes={features.shape[1]}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="rna_random_forest",
    )
    save_classification_result("classify_rna_random_forest", data, scores, oof)


if __name__ == "__main__":
    main()
