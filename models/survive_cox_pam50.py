#!/usr/bin/env python3
"""Ridge Cox model with clinical covariates, PAM50, and TP53/PIK3CA mutations.

PAM50 is one-hot coded with LumA as the reference, so each subtype coefficient
is a contrast versus LumA. This is the survival model to read hazard ratios from.

    python models/survive_cox_pam50.py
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
    "tp53_mut",
    "pik3ca_mut",
]
INCLUDE_PAM50 = True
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
    print(f"{data.endpoint}  Cox + PAM50 + TP53/PIK3CA  n={len(data.frame)}  events={n_events}")
    print(f"numeric: {NUMERIC}")
    print(f"binary:  {BINARY}")
    print(f"PAM50 included: {INCLUDE_PAM50} (reference level LumA)")
    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="cox_pam50",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_cox_pam50_folds.csv")

    fitted = build_model()
    fitted.fit(
        data.frame,
        structured_y(data.frame[data.event_col].to_numpy(), data.frame["time"].to_numpy()),
    )
    ratios = hazard_ratios(fitted)
    print(ratios.to_string(index=False))
    write_table(ratios, "survive_cox_pam50_hazard_ratios.csv")


if __name__ == "__main__":
    main()
