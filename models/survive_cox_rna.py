#!/usr/bin/env python3
"""Ridge Cox model with clinical covariates, PAM50, mutations, and mRNA principal components.

The principal components are fit on the training fold only. This script asks
whether expression adds concordance once PAM50 is already in the model.
Change N_COMPONENTS to keep more or fewer components.

    python models/survive_cox_rna.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxPHSurvivalAnalysis

from common import (
    cross_validate_survival,
    hazard_ratios,
    load_survival,
    make_survival_preprocessor,
    structured_y,
    write_table,
)

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
ENDPOINT = "os"  # "os" = any death, "dss" = death from breast cancer

ALPHA = 0.1
N_ITER = 300
N_COMPONENTS = 15

NUMERIC = [
    "age",
    "grade",
    "log_tumor_size",
    "log_positive_nodes",
    "mutation_count",
    "tumor_stage",
]
BINARY = [
    "stage_missing",
    "er_positive",
    "pr_positive",
    "her2_positive",
    "tp53_mut",
    "pik3ca_mut",
]
INCLUDE_PAM50 = True
# ----------------------------------------------------------------------------


def build_model(rna_columns):
    preprocess = make_survival_preprocessor(
        numeric=NUMERIC,
        binary=BINARY,
        include_pam50=INCLUDE_PAM50,
        rna_columns=rna_columns,
        n_components=N_COMPONENTS,
        seed=SEED,
    )
    cox = CoxPHSurvivalAnalysis(alpha=ALPHA, n_iter=N_ITER)
    return Pipeline([("pre", preprocess), ("model", cox)])


def main():
    data = load_survival(ENDPOINT)
    n_events = int(data.frame[data.event_col].sum())
    print(
        f"{data.endpoint}  Cox + PAM50 + mutations + {N_COMPONENTS} mRNA PCs  "
        f"n={len(data.frame)}  events={n_events}"
    )

    def predict_risk(train, test, event_col):
        model = build_model(data.rna_columns)
        model.fit(train, structured_y(train[event_col].to_numpy(), train["time"].to_numpy()))
        return model.predict(test)

    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="cox_rna",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_cox_rna_folds.csv")

    fitted = build_model(data.rna_columns)
    fitted.fit(
        data.frame,
        structured_y(data.frame[data.event_col].to_numpy(), data.frame["time"].to_numpy()),
    )
    ratios = hazard_ratios(fitted)
    print(ratios.head(20).to_string(index=False))
    write_table(ratios, "survive_cox_rna_hazard_ratios.csv")


if __name__ == "__main__":
    main()
