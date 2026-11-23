#!/usr/bin/env python3
"""Subtype classification with L2 logistic regression on mRNA plus mutations.

Each mutation column is 1 when a protein change is recorded and 0 when the
gene is wild type. The columns are prefixed with ``mut_`` so they stay distinct
from the expression columns of the same gene.

    python models/classify_rna_mutation_logreg.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

import pandas as pd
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

# None means every gene in that block. Or set a list of gene symbols.
GENES = None
MUTATIONS = None  # for example ["tp53", "pik3ca", "gata3"]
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
    rna = data.rna if GENES is None else data.rna[GENES]
    mutations = data.mutations if MUTATIONS is None else data.mutations[MUTATIONS]
    features = pd.concat([rna, mutations.add_prefix("mut_")], axis=1)
    print(
        f"{data.task}  mRNA + mutation logistic regression  "
        f"n={len(data.y)}  genes={rna.shape[1]}  mutations={mutations.shape[1]}"
    )
    scores, oof = cross_validate_classifier(
        build_model(),
        features,
        data.y,
        data.classes,
        N_FOLDS,
        SEED,
        model_name="rna_mutation_logreg",
    )
    save_classification_result("classify_rna_mutation_logreg", data, scores, oof)


if __name__ == "__main__":
    main()
