"""Compare 10 clinical predictors with and without 15 mRNA PCs for non-MLP survival models.

    python models/survive_prediction_rna.py --jobs 5

Both arms use identical nested patient splits. Inner folds tune point predictors
once by C-index and once by censoring-adjusted MAE through 240 months. Cox and
random survival forest use their original fixed settings. Reported correlations
and unrestricted time errors use patients with observed deaths.
"""

import argparse
import json

from joblib import Parallel, delayed, parallel_config
import pandas as pd
from sklearn.base import clone

from common import (
    TIME_ERROR_HORIZON, load_survival, restricted_mae, restricted_weights,
    structured_y, survival_folds, write_table,
)
from survive_cox_clinical import BINARY, NUMERIC
from survive_prediction import (
    death_time_correlations, fold_metrics, model_and_grid, predictions, score_time_candidates, time_metrics,
)
from survive_ridge import N_FOLDS, SEED

MODELS = ("ridge", "xgboost", "catboost", "cox", "forest")
PREFIX = "survive_prediction_rna"


def run_fold(frame, genes, y, fold, train, test):
    held = y[test]
    targets = pd.DataFrame({
        "fold": fold, "patient_id": frame.patient_id.to_numpy()[test], "event_os": held["event"],
        "follow_up_months": held["time"], "ipcw_weight": restricted_weights(y[train], held, TIME_ERROR_HORIZON),
    })
    folds, patients, tuning = [], [], []
    for features, rna in [("clinical", []), ("clinical_rna", genes)]:
        X = frame[NUMERIC + BINARY + list(rna)]
        X_train, X_test = X.iloc[train], X.iloc[test]
        for model_name in MODELS:
            name = f"{model_name}_rna" if rna else model_name
            estimator, grid = model_and_grid(name, rna)
            winners = {"fixed": {}}
            if grid:
                inner = score_time_candidates(estimator, grid, X_train, y[train])
                winners = {}
                for criterion, index in [("c_index", inner.c_index.idxmax()), ("ipcw_mae", inner.ipcw_mae.idxmin())]:
                    winners[criterion] = inner.at[index, "parameters"]
                    inner[f"selected_by_{criterion}"] = inner.index == index
                tuning.append(inner.assign(model=model_name, features=features, fold=fold,
                                           parameters=inner.parameters.map(json.dumps)))

            forecasts = {}
            for criterion, params in winners.items():
                key = json.dumps(params, sort_keys=True)
                if key not in forecasts:
                    fitted = clone(estimator).set_params(**params).fit(X_train, y[train])
                    forecasts[key] = predictions(name, fitted, X_test)
                prediction = forecasts[key]
                labels = {"model": model_name, "features": features, "criterion": criterion}
                rows = pd.concat([targets, prediction], axis=1).assign(**labels)
                metrics = fold_metrics(prediction, y[train], held)
                if "predicted_survival_months" in prediction:
                    metrics.update(death_time_correlations(rows))
                    metrics["ipcw_mae_240m"] = restricted_mae(held["time"], prediction.predicted_survival_months,
                                                               rows.ipcw_weight)
                folds.append({**labels, "fold": fold, "n": len(test), "deaths": held["event"].sum(),
                              "parameters": key, **metrics})
                patients.append(rows)
    print(f"Completed outer fold {fold}", flush=True)
    return pd.DataFrame(folds), pd.concat(patients, ignore_index=True), pd.concat(tuning, ignore_index=True)


def summarize(folds, patients):
    keys = ["model", "features", "criterion"]
    summary = folds.groupby(keys)[["c_index", "brier_36m", "brier_60m"]].mean().add_suffix("_mean")
    rows = []
    for group, people in patients.groupby(keys):
        row = dict(zip(keys, group), n=len(people), deaths=people.event_os.sum())
        if group[0] not in ("cox", "forest"):
            row.update(time_metrics(people))
        rows.append(row)
    return pd.DataFrame(rows).join(summary, on=keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, N_FOLDS + 1))
    args = parser.parse_args()
    data = load_survival("os")
    frame = data.frame
    y = structured_y(frame.event_os.to_numpy(), frame.time.to_numpy())
    splits = survival_folds(y["event"], N_FOLDS, SEED)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs)(
            delayed(run_fold)(frame, data.rna_columns, y, fold, train, test)
            for fold, (train, test) in enumerate(splits, 1)
        )
    folds, patients, tuning = [pd.concat(tables, ignore_index=True) for tables in zip(*results)]
    summary = summarize(folds, patients)
    for table, suffix in [(summary, "summary"), (folds, "folds"), (patients, "oof"), (tuning, "tuning")]:
        write_table(table, f"{PREFIX}_{suffix}.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
