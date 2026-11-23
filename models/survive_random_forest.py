#!/usr/bin/env python3
"""Random survival forest on clinical covariates, PAM50, and TP53/PIK3CA.

Same covariates as models/survive_cox_pam50.py. The forest predicts a risk
score (higher means the event is expected sooner). Concordance is the score.

    python models/survive_random_forest.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from sklearn.pipeline import Pipeline
from sksurv.ensemble import RandomSurvivalForest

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

N_ESTIMATORS = 100
MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 15
MAX_FEATURES = "sqrt"
N_JOBS = -1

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
    forest = RandomSurvivalForest(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        n_jobs=N_JOBS,
        random_state=SEED,
    )
    return Pipeline([("pre", preprocess), ("model", forest)])


def predict_risk(train, test, event_col):
    model = build_model()
    model.fit(train, structured_y(train[event_col].to_numpy(), train["time"].to_numpy()))
    return model.predict(test)


def main():
    data = load_survival(ENDPOINT)
    n_events = int(data.frame[data.event_col].sum())
    print(f"{data.endpoint}  random survival forest  n={len(data.frame)}  events={n_events}")
    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="random_forest",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_random_forest_folds.csv")


if __name__ == "__main__":
    main()
