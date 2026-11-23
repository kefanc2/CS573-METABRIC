#!/usr/bin/env python3
"""Gradient boosting survival on clinical covariates, PAM50, and TP53/PIK3CA.

Same covariates as models/survive_cox_pam50.py. Use this when you want a
nonlinear check on that Cox model. The score is concordance, not a hazard ratio.

    python models/survive_gradient_boosting.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.pipeline import Pipeline
from sksurv.ensemble import GradientBoostingSurvivalAnalysis

from common import (
    cross_validate_survival,
    load_survival,
    make_survival_preprocessor,
    structured_y,
    write_table,
)

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
ENDPOINT = "os"  # "os" = any death, "dss" = death from breast cancer

N_ESTIMATORS = 150
LEARNING_RATE = 0.05
MAX_DEPTH = 2
SUBSAMPLE = 0.8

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
    booster = GradientBoostingSurvivalAnalysis(
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=MAX_DEPTH,
        subsample=SUBSAMPLE,
        random_state=SEED,
    )
    return Pipeline([("pre", preprocess), ("model", booster)])


def predict_risk(train, test, event_col):
    model = build_model()
    model.fit(train, structured_y(train[event_col].to_numpy(), train["time"].to_numpy()))
    return model.predict(test)


def main():
    data = load_survival(ENDPOINT)
    n_events = int(data.frame[data.event_col].sum())
    print(f"{data.endpoint}  gradient boosting survival  n={len(data.frame)}  events={n_events}")
    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="gradient_boosting",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_gradient_boosting_folds.csv")


if __name__ == "__main__":
    main()
