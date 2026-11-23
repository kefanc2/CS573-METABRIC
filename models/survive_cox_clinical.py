#!/usr/bin/env python3
"""Ridge Cox model on clinical covariates, without subtype or mutation indicators.

Numeric covariates are median-imputed and scaled inside each training fold.
Binary covariates stay 0/1. Add a name to NUMERIC or BINARY to include it.
The column names are the ones built in models/common.py (load_survival).

NPI is omitted on purpose: it is computed from size, grade, and nodes.

    python models/survive_cox_clinical.py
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

ALPHA = 0.1  # ridge penalty on the log hazard ratios
N_ITER = 300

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
]
INCLUDE_PAM50 = False
# ----------------------------------------------------------------------------


def build_model():
    preprocess = make_survival_preprocessor(
        numeric=NUMERIC,
        binary=BINARY,
        include_pam50=INCLUDE_PAM50,
        seed=SEED,
    )
    cox = CoxPHSurvivalAnalysis(alpha=ALPHA, n_iter=N_ITER)
    return Pipeline([("pre", preprocess), ("model", cox)])


def predict_risk(train, test, event_col):
    model = build_model()
    model.fit(train, structured_y(train[event_col].to_numpy(), train["time"].to_numpy()))
    return model.predict(test)


def main():
    data = load_survival(ENDPOINT)
    n_events = int(data.frame[data.event_col].sum())
    print(f"{data.endpoint}  Cox clinical  n={len(data.frame)}  events={n_events}")
    print(f"numeric: {NUMERIC}")
    print(f"binary:  {BINARY}")
    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="cox_clinical",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_cox_clinical_folds.csv")

    fitted = build_model()
    fitted.fit(
        data.frame,
        structured_y(data.frame[data.event_col].to_numpy(), data.frame["time"].to_numpy()),
    )
    ratios = hazard_ratios(fitted)
    print(ratios.to_string(index=False))
    write_table(ratios, "survive_cox_clinical_hazard_ratios.csv")


if __name__ == "__main__":
    main()
