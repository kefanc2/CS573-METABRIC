#!/usr/bin/env python3
"""Ridge Cox model with clinical covariates, PAM50, and mutation class.

Replaces the binary TP53 / PIK3CA flags with:

- ``count_<class>``: how many panel tokens are missense, nonsense, frameshift,
  splice, in-frame deletion, insertion, or silent. These are scaled, so a
  hazard ratio is per standard deviation of that count.
- ``<gene>_<class>``: 1 if that gene carries that class. These stay 0/1, so a
  hazard ratio is for carrying that class versus not. LumA is the PAM50 reference.

The binary ``tp53_mut`` and ``pik3ca_mut`` columns are not included; they would
repeat the class indicators. ``mutation_count`` is left out for the same reason.
Add either name back into NUMERIC or BINARY to put it in.

    python models/survive_cox_mutation_class.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

import pandas as pd
from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxPHSurvivalAnalysis

from common import (
    aligned_mutation_classes,
    cross_validate_survival,
    filter_rare_gene_classes,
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

NUMERIC = [
    "age",
    "grade",
    "log_tumor_size",
    "log_positive_nodes",
    "tumor_stage",
]
BINARY = [
    "stage_missing",
    "er_positive",
    "pr_positive",
    "her2_positive",
]
INCLUDE_PAM50 = True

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


def mutation_columns(patient_id):
    features = aligned_mutation_classes(patient_id, DRIVER_GENES, MUTATION_CLASSES)
    features, dropped = filter_rare_gene_classes(features, MIN_GENE_CARRIERS)
    if not USE_PANEL_COUNTS:
        features = features.drop(columns=[c for c in features.columns if c.startswith("count_")])
    counts = [name for name in features.columns if name.startswith("count_")]
    flags = [name for name in features.columns if name not in counts]
    return features, counts, flags, dropped


def build_model(count_columns, flag_columns):
    preprocess = make_survival_preprocessor(
        numeric=list(NUMERIC) + count_columns,
        binary=list(BINARY) + flag_columns,
        include_pam50=INCLUDE_PAM50,
        seed=SEED,
    )
    cox = CoxPHSurvivalAnalysis(alpha=ALPHA, n_iter=N_ITER)
    return Pipeline([("pre", preprocess), ("model", cox)])


def main():
    data = load_survival(ENDPOINT)
    mutations, count_columns, flag_columns, dropped = mutation_columns(data.frame["patient_id"])
    frame = pd.concat([data.frame.reset_index(drop=True), mutations], axis=1)
    n_events = int(frame[data.event_col].sum())
    print(f"{data.endpoint}  Cox + mutation class  n={len(frame)}  events={n_events}")
    print(f"class counts: {count_columns}")
    print(f"gene classes: {flag_columns}")
    if dropped:
        print(f"dropped gene classes with < {MIN_GENE_CARRIERS} carriers: {dropped}")

    def predict_risk(train, test, event_col):
        model = build_model(count_columns, flag_columns)
        model.fit(train, structured_y(train[event_col].to_numpy(), train["time"].to_numpy()))
        return model.predict(test)

    scores = cross_validate_survival(
        predict_risk,
        frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="cox_mutation_class",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_cox_mutation_class_folds.csv")

    fitted = build_model(count_columns, flag_columns)
    fitted.fit(frame, structured_y(frame[data.event_col].to_numpy(), frame["time"].to_numpy()))
    ratios = hazard_ratios(fitted)
    print(ratios.to_string(index=False))
    write_table(ratios, "survive_cox_mutation_class_hazard_ratios.csv")


if __name__ == "__main__":
    main()
