#!/usr/bin/env python3
"""Subtype classification with L2 logistic regression on mRNA z-scores.

PAM50 was defined as a nearest-centroid expression classifier, so a linear
model on the same genes is the interpretable expression model. All 489 genes
are used. To try a subset, replace GENES below with a list of gene symbols.

    python models/classify_rna_logreg.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import cross_validate_classifier, load_classification, save_classification_result

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
TARGET = "pam50"  # "pam50", "3-gene", or "intclust"

C = 1.0
MAX_ITER = 2000
CLASS_WEIGHT = "balanced"

# None means every mRNA column. Or set a list, for example ["erbb2", "gata3", "aurka"].
GENES = None
# ----------------------------------------------------------------------------


def build_model():
    classifier = LogisticRegression(
        C=C,
        max_iter=MAX_ITER,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )
    return Pipeline([("scale", StandardScaler()), ("clf", classifier)])


def main():
    data = load_classification(TARGET)
    features = data.rna if GENES is None else data.rna[GENES]
    print(f"{data.task}  mRNA logistic regression  n={len(data.y)}  genes={features.shape[1]}")
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="rna_logreg",
    )
    save_classification_result("classify_rna_logreg", data, scores, oof)


if __name__ == "__main__":
    main()
