"""Compare overall survival models on the original five clinical ridge folds.

    python models/survive_prediction.py
    python models/survive_prediction.py --model mlp --predict-csv patients.csv > predictions.csv

Supply the same raw clinical CSV columns as survive_ridge.py. New-patient
mode tunes on the complete training cohort. Each AFT model returns mean time
in months and survival probabilities at 36 and 60 months. Ridge retains its
original exponentiated log-time prediction. Cox and forest return risk and
survival probabilities. Larger risk scores indicate shorter survival.

The comparison writes fold metrics, patient-level out-of-fold predictions,
inner tuning scores, and a summary to results/survival_prediction_*.csv.
C-index and Brier scores in the summary are fold means. MAE, RMSE and R² are
computed from all out-of-fold predictions for patients with an observed death.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sksurv.metrics import brier_score, concordance_index_censored
import torch

from common import (
    load_survival, make_survival_preprocessor, observed_time_errors, structured_y,
    survival_folds, write_table,
)
import survive_cox_clinical as cox
import survive_random_forest as forest
import survive_ridge as ridge
from survival_aft import CatBoostAFT, XGBoostAFT
from survival_mlp import MLPAFT

HORIZONS = np.array([36, 60])  # months
PROBABILITY_COLUMNS = [f"survival_prob_{month}m" for month in HORIZONS]
AFT_SEARCHES = {
    "xgboost": (XGBoostAFT, {"depth": [2, 4], "scale": [0.8, 1.0, 1.2]}),
    "catboost": (CatBoostAFT, {"depth": [2, 4], "scale": [0.8, 1.0, 1.2]}),
    "mlp": (MLPAFT, {"width": [16, 32], "scale": [0.8, 1.0, 1.2]}),
}
MODELS = ("ridge", *AFT_SEARCHES, "cox", "forest")


def fit_model(name, X, y):
    """Return a refitted model and its inner search, if applicable."""
    if name == "cox":
        return cox.build_model().fit(X, y), None
    if name == "forest":
        # Keep the existing forest settings, matching the clinical ridge inputs.
        model = forest.build_model().set_params(
            pre=make_survival_preprocessor(cox.NUMERIC, cox.BINARY), model__n_jobs=1
        )
        return model.fit(X, y), None
    if name == "ridge":
        search = ridge.tune_model(X, y)
    else:
        estimator, grid = AFT_SEARCHES[name]
        search = GridSearchCV(
            estimator(), grid, cv=survival_folds(y["event"], ridge.N_FOLDS, ridge.SEED + 1),
            error_score="raise", n_jobs=1,
        ).fit(X, y)
    return search.best_estimator_, search


def predictions(name, model, X):
    point = model.predict(X)
    if name in ("cox", "forest"):
        values = {"risk_score": point}
        probabilities = np.stack([fn(HORIZONS) for fn in model.predict_survival_function(X)])
    else:
        values = {"risk_score": -point, "predicted_survival_months": point}
        if name == "ridge":
            return pd.DataFrame(values)
        probabilities = model.survival_probability(X, HORIZONS)
    for i, column in enumerate(PROBABILITY_COLUMNS):
        values[column] = probabilities[:, i]
    return pd.DataFrame(values)


def fold_metrics(predicted, y_train, y_test):
    row = {"c_index": concordance_index_censored(
        y_test["event"], y_test["time"], predicted["risk_score"].to_numpy()
    )[0]}
    if "predicted_survival_months" in predicted:
        row.update(observed_time_errors(y_test, predicted["predicted_survival_months"].to_numpy()))
    if PROBABILITY_COLUMNS[0] in predicted:
        # Later follow-up contributes exactly "alive at horizon" to both scores.
        # Administratively censor just beyond the final horizon to avoid querying
        # the training censoring curve at unsupported held-out tail times.
        limit = np.nextafter(float(HORIZONS[-1]), np.inf)
        scoring_y = y_test.copy()
        scoring_y["event"] &= scoring_y["time"] <= limit
        scoring_y["time"] = np.minimum(scoring_y["time"], limit)
        probabilities = predicted[PROBABILITY_COLUMNS]
        _, scores = brier_score(y_train, scoring_y, probabilities.to_numpy(), HORIZONS)
        row.update({f"brier_{t}m": score for t, score in zip(HORIZONS, scores)})
    return row


def evaluate(X, y, ids):
    all_folds, all_predictions, tuning, summary = [], [], [], []
    for name in MODELS:
        folds, held_out = [], []
        for fold, (train, test) in enumerate(
            survival_folds(y["event"], ridge.N_FOLDS, ridge.SEED), start=1
        ):
            model, search = fit_model(name, X.iloc[train], y[train])
            predicted = predictions(name, model, X.iloc[test])
            metrics = fold_metrics(predicted, y[train], y[test])
            folds.append(dict(model=name, fold=fold, n_test=len(test),
                              n_deaths=y["event"][test].sum(), **metrics))
            held_out.append(predicted.assign(
                model=name, fold=fold, patient_id=ids[test],
                follow_up_months=y["time"][test], event_os=y["event"][test],
            ))
            if search is not None:
                for i, params in enumerate(search.cv_results_["params"]):
                    tuning.append({
                        "model": name, "fold": fold, "parameters": json.dumps(params, sort_keys=True),
                        "mean_inner_c_index": search.cv_results_["mean_test_score"][i],
                        "selected": i == search.best_index_,
                    })

        scores = pd.DataFrame(folds)
        patients = pd.concat(held_out, ignore_index=True)
        row = {"model": name, "n": len(patients), "c_index_mean": scores.c_index.mean(),
               "c_index_std": scores.c_index.std()}
        if "predicted_survival_months" in patients:
            labels = structured_y(patients.event_os.to_numpy(), patients.follow_up_months.to_numpy())
            row.update(observed_time_errors(labels, patients.predicted_survival_months.to_numpy()))
        for t in HORIZONS:
            if f"brier_{t}m" in scores:
                row[f"brier_{t}m_mean"] = scores[f"brier_{t}m"].mean()
        all_folds.append(scores)
        all_predictions.append(patients)
        summary.append(row)
        print(f"{name}: mean fold C-index {row['c_index_mean']:.4f}", flush=True)

    write_table(pd.concat(all_folds, ignore_index=True), "survival_prediction_folds.csv")
    write_table(pd.concat(all_predictions, ignore_index=True), "survival_prediction_oof.csv")
    write_table(pd.DataFrame(tuning), "survival_prediction_tuning.csv")
    write_table(pd.DataFrame(summary), "survival_prediction_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, help="model to fit for new-patient predictions")
    parser.add_argument("--predict-csv", type=Path, help="raw patient CSV to score")
    args = parser.parse_args()
    if bool(args.model) != bool(args.predict_csv):
        parser.error("--model and --predict-csv must be supplied together")
    torch.set_num_threads(1)
    data = load_survival("os")
    frame = data.frame
    X = frame[cox.NUMERIC + cox.BINARY]
    y = structured_y(frame[data.event_col].to_numpy(), frame["time"].to_numpy())
    if args.predict_csv is None:
        evaluate(X, y, frame["patient_id"].to_numpy())
        return
    try:
        ids, features = ridge.read_prediction_csv(args.predict_csv)
    except ValueError as exc:
        parser.error(str(exc))
    model, _ = fit_model(args.model, X, y)
    out = predictions(args.model, model, features)
    out.insert(0, "patient_id", ids.to_numpy())
    out.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
