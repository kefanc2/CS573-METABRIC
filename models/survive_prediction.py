"""Compare overall survival models on the original five clinical ridge folds.

    python models/survive_prediction.py
    python models/survive_prediction.py --model mlp --predict-csv patients.csv > predictions.csv
    python models/survive_prediction.py --compare-mlp-rna
    python models/survive_prediction.py --model mlp_rna --predict-csv patients_with_rna.csv
    python models/survive_prediction.py --model catboost_rna --select-by ipcw_mae --predict-csv patients_with_rna.csv
    python models/survive_prediction_rna.py

Supply the same raw clinical CSV columns as survive_ridge.py. New-patient
mode tunes on the complete training cohort. Each AFT model returns mean time
in months and survival probabilities at 36 and 60 months. Ridge retains its
original exponentiated log-time prediction. Cox and forest return risk and
survival probabilities. Larger risk scores indicate shorter survival.

The comparison writes fold metrics, patient-level out-of-fold predictions,
inner tuning scores, and a summary to results/survival_prediction_*.csv.
C-index and Brier scores in the summary are fold means. MAE, RMSE and R² are
computed from all out-of-fold predictions for patients with an observed death.
The paired MLP comparison writes survive_mlp_rna_*.csv. Both MLPs tune width
and scale by inner C-index. The RNA model adds 15 training-fold components
from the 489 METABRIC expression z-scores and requires those genes by name
in a new-patient CSV. All models support the _rna suffix. The separate
survive_prediction_rna.py comparison evaluates the five non-MLP models.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sksurv.metrics import brier_score, concordance_index_censored
import torch

from common import (
    TIME_ERROR_HORIZON, load_survival, make_survival_preprocessor, observed_time_errors,
    restricted_mae, restricted_weights, structured_y, survival_folds, write_table,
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


def model_and_grid(name, rna_columns=()):
    base = name.removesuffix("_rna")
    genes = tuple(rna_columns) if base != name else ()
    if base != name and not genes:
        raise ValueError(f"{name} requires RNA expression columns")
    if base == "ridge":
        return ridge.build_model(genes), {"ipcridge__alpha": ridge.ALPHAS}
    if base in ("cox", "forest"):
        pre = make_survival_preprocessor(
            cox.NUMERIC, cox.BINARY, rna_columns=genes, whiten_rna=True
        )
        if base == "cox":
            return cox.build_model().set_params(pre=pre), None
        return forest.build_model().set_params(pre=pre, model__n_jobs=1), None
    constructor, grid = AFT_SEARCHES[base]
    return constructor(rna_columns=genes), grid


def score_time_candidates(estimator, grid, X, y):
    """Score the same inner fits by concordance and restricted IPCW time error."""
    candidates = list(ParameterGrid(grid))
    rows = []
    for train, valid in survival_folds(y["event"], ridge.N_FOLDS, ridge.SEED + 1):
        held = y[valid]
        weights = restricted_weights(y[train], held, TIME_ERROR_HORIZON)
        X_train, X_valid = X.iloc[train], X.iloc[valid]
        for candidate, params in enumerate(candidates):
            model = clone(estimator).set_params(**params).fit(X_train, y[train])
            months = model.predict(X_valid)
            rows.append((candidate, concordance_index_censored(held["event"], held["time"], -months)[0],
                         restricted_mae(held["time"], months, weights)))
    scores = pd.DataFrame(rows, columns=["candidate", "c_index", "ipcw_mae"]).groupby("candidate").mean()
    scores["parameters"] = candidates
    return scores


def fit_model(name, X, y, rna_columns=(), *, select_by="c_index"):
    """Return the refitted model and its grid search for the original C-index path."""
    estimator, grid = model_and_grid(name, rna_columns)
    if not grid:
        return estimator.fit(X, y), None
    if select_by == "ipcw_mae":
        scores = score_time_candidates(estimator, grid, X, y)
        params = scores.at[scores.ipcw_mae.idxmin(), "parameters"]
        return estimator.set_params(**params).fit(X, y), None
    search = GridSearchCV(
        estimator, grid, cv=survival_folds(y["event"], ridge.N_FOLDS, ridge.SEED + 1),
        error_score="raise", n_jobs=1,
    ).fit(X, y)
    return search.best_estimator_, search


def predictions(name, model, X):
    name = name.removesuffix("_rna")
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


def death_time_correlations(patients):
    deaths = patients.loc[patients.event_os]
    return {
        f"{method}_observed_deaths": deaths.follow_up_months.corr(
            deaths.predicted_survival_months, method=method
        ) for method in ("pearson", "spearman")
    }


def time_metrics(patients):
    """Score held-out survival times with the same definitions across experiments."""
    y = structured_y(patients.event_os.to_numpy(), patients.follow_up_months.to_numpy())
    months = patients.predicted_survival_months.to_numpy()
    return {
        "ipcw_mae_240m": restricted_mae(y["time"], months, patients.ipcw_weight),
        **observed_time_errors(y, months), **death_time_correlations(patients),
    }


def evaluate(X, y, ids, *, rna_columns=()):
    all_folds, all_predictions, tuning, summary = [], [], [], []
    names = ("mlp", "mlp_rna") if rna_columns else MODELS
    prefix = "survive_mlp_rna" if rna_columns else "survival_prediction"
    for name in names:
        folds, held_out = [], []
        for fold, (train, test) in enumerate(
            survival_folds(y["event"], ridge.N_FOLDS, ridge.SEED), start=1
        ):
            model, search = fit_model(name, X.iloc[train], y[train], rna_columns)
            predicted = predictions(name, model, X.iloc[test])
            metrics = fold_metrics(predicted, y[train], y[test])
            patients = predicted.assign(
                model=name, fold=fold, patient_id=ids[test],
                follow_up_months=y["time"][test], event_os=y["event"][test],
            )
            if rna_columns:
                metrics.update(death_time_correlations(patients))
            folds.append(dict(model=name, fold=fold, n_test=len(test),
                              n_deaths=y["event"][test].sum(), **metrics))
            held_out.append(patients)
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
        if rna_columns:
            row.update(death_time_correlations(patients))
        for t in HORIZONS:
            if f"brier_{t}m" in scores:
                row[f"brier_{t}m_mean"] = scores[f"brier_{t}m"].mean()
        all_folds.append(scores)
        all_predictions.append(patients)
        summary.append(row)
        print(f"{name}: mean fold C-index {row['c_index_mean']:.4f}", flush=True)

    write_table(pd.concat(all_folds, ignore_index=True), f"{prefix}_folds.csv")
    write_table(pd.concat(all_predictions, ignore_index=True), f"{prefix}_oof.csv")
    write_table(pd.DataFrame(tuning), f"{prefix}_tuning.csv")
    write_table(pd.DataFrame(summary), f"{prefix}_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-mlp-rna", action="store_true", help="compare clinical and RNA-augmented MLPs")
    mode.add_argument("--model", choices=(*MODELS, *(f"{m}_rna" for m in MODELS)),
                      help="model to fit for new-patient predictions")
    parser.add_argument("--predict-csv", type=Path, help="raw patient CSV to score")
    parser.add_argument("--select-by", choices=("c_index", "ipcw_mae"), default="c_index",
                        help="inner tuning metric for time prediction on new patients")
    args = parser.parse_args()
    if bool(args.model) != bool(args.predict_csv):
        parser.error("--model and --predict-csv must be supplied together")
    if args.select_by == "ipcw_mae" and (not args.model or args.model.removesuffix("_rna") in ("cox", "forest")):
        parser.error("--select-by ipcw_mae requires a model that predicts survival time and --predict-csv")
    torch.set_num_threads(1)
    data = load_survival("os")
    frame = data.frame
    rna_columns = data.rna_columns if args.compare_mlp_rna or (args.model or "").endswith("_rna") else []
    X = frame[cox.NUMERIC + cox.BINARY + rna_columns]
    y = structured_y(frame[data.event_col].to_numpy(), frame["time"].to_numpy())
    if args.predict_csv is None:
        evaluate(X, y, frame["patient_id"].to_numpy(), rna_columns=rna_columns)
        return
    try:
        ids, features = ridge.read_prediction_csv(args.predict_csv, rna_columns)
    except ValueError as exc:
        parser.error(str(exc))
    model, _ = fit_model(args.model, X, y, rna_columns, select_by=args.select_by)
    out = predictions(args.model, model, features)
    out.insert(0, "patient_id", ids.to_numpy())
    out.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
