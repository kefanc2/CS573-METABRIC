"""Compare tree depth and tree count for CatBoost with clinical and RNA inputs.

    python models/survive_catboost_capacity.py --jobs 5
    python models/survive_catboost_capacity.py --sweep-scale --jobs 5

Each training partition fits its own RNA PCA. The five inner folds select depth
and iterations by IPCW MAE through 240 months. In addition to that selection
procedure, report held-out results for each of the six prespecified settings.
The separate scale sweep fixes depth at four and tree count at 120.
"""

import argparse

from joblib import Parallel, delayed, parallel_config
import pandas as pd
from sklearn.base import clone

from common import TIME_ERROR_HORIZON, load_survival, restricted_weights, structured_y, survival_folds, write_table
from survival_aft import CatBoostAFT
from survive_cox_clinical import BINARY, NUMERIC
from survive_prediction import fold_metrics, predictions, score_time_candidates, time_metrics
from survive_ridge import N_FOLDS, SEED

GRID = {"depth": [4, 6, 8], "iterations": [120, 360]}


def evaluate_fold(X, y, ids, genes, fold, train, test, grid):
    estimator = CatBoostAFT(depth=4, iterations=120, scale=0.8, rna_columns=genes)
    scores = score_time_candidates(estimator, grid, X.iloc[train], y[train])
    winner = scores.ipcw_mae.idxmin()
    held = y[test]
    weights = restricted_weights(y[train], held, TIME_ERROR_HORIZON)
    folds, forecasts = [], []
    for index, candidate in scores.iterrows():
        params = candidate.parameters
        model = clone(estimator).set_params(**params).fit(X.iloc[train], y[train])
        predicted = predictions("catboost_rna", model, X.iloc[test])
        labels = dict(fold=fold, selected=(index == winner), **params)
        rows = predicted.assign(patient_id=ids[test], event_os=held["event"],
                                follow_up_months=held["time"], ipcw_weight=weights, **labels)
        folds.append({
            **labels, "inner_ipcw_mae": candidate.ipcw_mae, "inner_c_index": candidate.c_index,
            **fold_metrics(predicted, y[train], held), **time_metrics(rows),
        })
        forecasts.append(rows)
    print(f"Completed fold {fold}", flush=True)
    return pd.DataFrame(folds), pd.concat(forecasts, ignore_index=True)


def summarize(label, folds, patients):
    return {
        "model": label, "n": len(patients), "deaths": patients.event_os.sum(),
        **time_metrics(patients), "c_index_mean": folds.c_index.mean(),
        "brier_36m_mean": folds.brier_36m.mean(), "brier_60m_mean": folds.brier_60m.mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, N_FOLDS + 1))
    parser.add_argument("--sweep-scale", action="store_true", help="compare log-time scales at fixed capacity")
    args = parser.parse_args()
    grid = {"scale": [0.4, 0.6, 0.8]} if args.sweep_scale else GRID
    data = load_survival("os")
    frame = data.frame
    X = frame[NUMERIC + BINARY + data.rna_columns]
    y = structured_y(frame.event_os.to_numpy(), frame.time.to_numpy())
    splits = survival_folds(y["event"], N_FOLDS, SEED)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs)(
            delayed(evaluate_fold)(X, y, frame.patient_id.to_numpy(), tuple(data.rna_columns), fold, train, test, grid)
            for fold, (train, test) in enumerate(splits, 1)
        )
    folds, patients = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    summary = [summarize("inner_selected", folds[folds.selected], patients[patients.selected])]
    keys = list(grid)
    by_setting = patients.groupby(keys)
    for setting, group in folds.groupby(keys):
        label = f"scale_{setting[0]}" if args.sweep_scale else f"depth_{setting[0]}_trees_{setting[1]}"
        summary.append(summarize(label, group, by_setting.get_group(setting)))
    summary = pd.DataFrame(summary)
    prefix = "survive_catboost_scale" if args.sweep_scale else "survive_catboost_capacity"
    for suffix, table in [("folds", folds), ("oof", patients), ("summary", summary)]:
        write_table(table, f"{prefix}_{suffix}.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
