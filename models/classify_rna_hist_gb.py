#!/usr/bin/env python3
"""Subtype classification with histogram gradient boosting on mRNA z-scores.

This is the nonlinear check on the same 489 genes used by the logistic model.
Trees do not need the genes to be scaled. To try a subset, set GENES.

    python models/classify_rna_hist_gb.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.ensemble import HistGradientBoostingClassifier

from common import cross_validate_classifier, load_classification, save_classification_result

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
TARGET = "pam50"  # "pam50", "3-gene", or "intclust"

MAX_DEPTH = 3
LEARNING_RATE = 0.08
MAX_ITER = 200
CLASS_WEIGHT = "balanced"

# None means every mRNA column. Or set a list, for example ["erbb2", "gata3", "aurka"].
GENES = None
# ----------------------------------------------------------------------------


def build_model():
    return HistGradientBoostingClassifier(
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        max_iter=MAX_ITER,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )


def main():
    data = load_classification(TARGET)
    features = data.rna if GENES is None else data.rna[GENES]
    print(f"{data.task}  mRNA histogram gradient boosting  n={len(data.y)}  genes={features.shape[1]}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="rna_hist_gb",
    )
    save_classification_result("classify_rna_hist_gb", data, scores, oof)


if __name__ == "__main__":
    main()
