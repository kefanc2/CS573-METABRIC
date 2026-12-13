"""Predict overall survival time in months with censoring-weighted ridge regression.

    python models/survive_ridge.py
    python models/survive_ridge.py --predict-csv new_patients.csv > predictions.csv

The default run writes nested five-fold scores, out-of-fold predictions, and
the alpha search results. Each training set selects alpha by mean inner-fold
C-index. For a new CSV, the same search runs on the full training cohort
and the refitted model writes predictions to stdout.
Supply patient_id, age_at_diagnosis, neoplasm_histologic_grade, tumor_size,
lymph_nodes_examined_positive, mutation_count, tumor_stage, er_status, pr_status,
and her2_status. Use METABRIC units and Positive/Negative receptor values.
Numeric covariates can be blank and are imputed from the training data.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sksurv.linear_model import IPCRidge
from sksurv.metrics import concordance_index_censored

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_survival,
    make_survival_preprocessor,
    observed_time_errors,
    structured_y,
    survival_folds,
    write_table,
)
from metabric_data import survival_clinical_features
from survive_cox_clinical import BINARY, NUMERIC

N_FOLDS = 5
SEED = 0
BASELINE_ALPHA = 1.0
ALPHAS = np.logspace(-4, 6, 21)


def build_model(rna_columns=()):
    """Fit log survival time using weights estimated from training follow-up."""
    return make_pipeline(
        make_survival_preprocessor(numeric=NUMERIC, binary=BINARY, rna_columns=rna_columns, whiten_rna=True),
        IPCRidge(alpha=BASELINE_ALPHA),
    )


def tune_model(X, y):
    # IPCRidge.score computes C-index with shorter predicted time as higher risk.
    search = GridSearchCV(
        build_model(),
        param_grid={"ipcridge__alpha": ALPHAS},
        cv=survival_folds(y["event"], N_FOLDS, SEED + 1),
        error_score="raise",
    )
    return search.fit(X, y)


def tuning_results(search, training_set):
    results = search.cv_results_
    return pd.DataFrame({
        "training_set": training_set,
        "alpha": results["param_ipcridge__alpha"],
        "mean_inner_c_index": results["mean_test_score"],
        "std_inner_c_index": results["std_test_score"],
        "selected": np.arange(len(results["params"])) == search.best_index_,
    })


def evaluate(X, y, patient_ids):
    predictions = pd.DataFrame({
        "patient_id": patient_ids,
        "follow_up_months": y["time"],
        "event_os": y["event"],
        "fold": 0,
        "predicted_survival_months": np.nan,
    })
    rows = []
    searches = []
    for fold, (train, test) in enumerate(survival_folds(y["event"], N_FOLDS, SEED), start=1):
        X_train, X_test = X.iloc[train], X.iloc[test]
        search = tune_model(X_train, y[train])
        searches.append(tuning_results(search, f"outer_fold_{fold}"))
        months = search.predict(X_test)
        baseline = build_model().fit(X_train, y[train]).predict(X_test)
        predictions.loc[test, "fold"] = fold
        predictions.loc[test, "predicted_survival_months"] = months
        event, time = y["event"][test], y["time"][test]
        # Shorter predicted survival means greater risk for concordance.
        rows.append({
            "endpoint": "OS",
            "model": "ridge_clinical",
            "fold": fold,
            "n_test": len(test),
            "n_deaths": int(event.sum()),
            "selected_alpha": search.best_params_["ipcridge__alpha"],
            "c_index": concordance_index_censored(event, time, -months)[0],
            **observed_time_errors(y[test], months),
            "fixed_alpha_1_c_index": concordance_index_censored(event, time, -baseline)[0],
            "fixed_alpha_1_mae_observed_deaths_months": np.abs(time[event] - baseline[event]).mean(),
        })

    full_search = tune_model(X, y)
    searches.append(tuning_results(full_search, "full_cohort"))
    scores = pd.DataFrame(rows)
    write_table(scores, "survive_ridge_folds.csv")
    write_table(predictions, "survive_ridge_oof.csv")
    write_table(pd.concat(searches, ignore_index=True), "survive_ridge_tuning.csv")
    print(f"Full-cohort alpha: {full_search.best_params_['ipcridge__alpha']:.6g}")
    print(f"Mean fold C-index: {scores.c_index.mean():.3f} ± {scores.c_index.std():.3f}")


def read_prediction_csv(path, rna_columns=()):
    """Read clinical predictors and, when requested, the training genes in order."""
    patients = pd.read_csv(path, dtype={"patient_id": str})
    try:
        for column in ("er_status", "pr_status", "her2_status"):
            if not patients[column].isin(["Positive", "Negative"]).all():
                raise ValueError(f"{column} requires a Positive or Negative value for every patient")
        features = survival_clinical_features(patients)[NUMERIC + BINARY]
        if rna_columns:
            missing = [gene for gene in rna_columns if gene not in patients.columns]
            if missing:
                raise ValueError(f"missing {len(missing)} required RNA column(s), including {missing[0]}")
            expression = patients[list(rna_columns)].astype(np.float32)
            if not np.isfinite(expression.to_numpy()).all():
                raise ValueError("RNA expression z-scores must be finite for every gene and patient")
            features = features.join(expression)
        return patients["patient_id"], features
    except KeyError as exc:
        raise ValueError(f"missing input column {exc}") from exc


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predict-csv", type=Path, help="score new METABRIC-format patient rows")
    args = parser.parse_args()

    data = load_survival("os")
    frame = data.frame
    X = frame[NUMERIC + BINARY]
    y = structured_y(frame[data.event_col].to_numpy(), frame["time"].to_numpy())
    if args.predict_csv is None:
        evaluate(X, y, frame["patient_id"].to_numpy())
        return

    try:
        ids, features = read_prediction_csv(args.predict_csv)
    except ValueError as exc:
        parser.error(str(exc))
    months = tune_model(X, y).predict(features)
    pd.DataFrame({"patient_id": ids, "predicted_survival_months": months}).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
