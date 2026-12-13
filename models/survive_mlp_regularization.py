"""Nested dropout and AdamW weight-decay sweep for clinical and RNA survival MLPs.

Run python models/survive_mlp_regularization.py --jobs 10 on ten CPU cores.
Each outer fold tunes on five inner folds. The original six candidates and an
expanded-scale grid with the original regularization are controls. Each grid
selects once by C-index and once by IPCW MAE through 240 months. All arms use
the original log-normal mean prediction, learning rate, epochs and seeds.
"""

import argparse

from joblib import Parallel, delayed, parallel_config
import pandas as pd
import torch

from common import (
    TIME_ERROR_HORIZON, load_survival, restricted_mae,
    restricted_weights, structured_y, survival_folds, write_table,
)
from survival_mlp import MLPAFT
from survive_cox_clinical import BINARY, NUMERIC
from survive_prediction import (
    AFT_SEARCHES, death_time_correlations, fold_metrics, predictions, score_time_candidates, time_metrics,
)
from survive_ridge import N_FOLDS, SEED

ORIGINAL_GRID = AFT_SEARCHES["mlp"][1]
GRID = {
    **ORIGINAL_GRID,
    "scale": [0.4, 0.6, *ORIGINAL_GRID["scale"]],
    "dropout": [0.0, 0.2, 0.4, 0.6, 0.8],
    "weight_decay": [0.0, MLPAFT().weight_decay, 0.5, 2.0, 5.0, 10.0],
}
PREFIX = "survive_mlp_regularization"


def inner_search(X, y, genes):
    scores = score_time_candidates(MLPAFT(rna_columns=genes), GRID, X, y)
    params = pd.DataFrame(scores.pop("parameters").tolist(), index=scores.index)
    return params.join(scores.add_prefix("inner_"))


def select_candidates(scores):
    baseline = MLPAFT()
    fixed = scores[(scores.dropout == baseline.dropout) & (scores.weight_decay == baseline.weight_decay)]
    original = fixed[fixed.scale.isin(ORIGINAL_GRID["scale"])]
    selected = []
    for grid, eligible in [("original", original), ("expanded_scale", fixed), ("full", scores)]:
        for criterion, winner in [("c_index", eligible.inner_c_index.idxmax()),
                                  ("ipcw_mae", eligible.inner_ipcw_mae.idxmin())]:
            selected.append((grid, criterion, winner))
    return selected


def run_fold(name, X, y, ids, genes, fold, train, test):
    torch.set_num_threads(1)
    X_train, X_test = X.iloc[train], X.iloc[test]
    scores = inner_search(X_train, y[train], genes)
    selections = select_candidates(scores)
    patients = pd.DataFrame({
        "patient_id": ids[test], "fold": fold, "model": name, "event_os": y["event"][test],
        "follow_up_months": y["time"][test], "ipcw_weight": restricted_weights(y[train], y[test], TIME_ERROR_HORIZON),
    })
    fold_rows, fitted = [], {}
    for grid, criterion, winner in selections:
        params = {key: scores.at[winner, key].item() for key in GRID}
        if winner not in fitted:
            model = MLPAFT(rna_columns=genes, **params).fit(X_train, y[train])
            fitted[winner] = predictions(name, model, X_test)
        predicted = fitted[winner]
        months = predicted.predicted_survival_months.to_numpy()
        patients[f"{grid}_{criterion}_months"] = months
        fold_rows.append({
            "model": name, "fold": fold, "grid": grid, "criterion": criterion, **params,
            "ipcw_mae_240m": restricted_mae(y["time"][test], months, patients.ipcw_weight),
            **fold_metrics(predicted, y[train], y[test]),
            **death_time_correlations(patients.assign(predicted_survival_months=months)),
        })
    print(f"Completed {name} fold {fold}", flush=True)
    return scores.assign(model=name, fold=fold), patients, pd.DataFrame(fold_rows)


def summarize(oof, folds):
    rows = []
    for (name, grid, criterion), group in folds.groupby(["model", "grid", "criterion"], sort=False):
        patients = oof[oof.model == name]
        months = patients[f"{grid}_{criterion}_months"].to_numpy()
        rows.append({
            "model": name, "grid": grid, "criterion": criterion, "n": len(patients), "deaths": patients.event_os.sum(),
            **time_metrics(patients.assign(predicted_survival_months=months)),
            "c_index_mean": group.c_index.mean(), "brier_36m_mean": group.brier_36m.mean(),
            "brier_60m_mean": group.brier_60m.mean(),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 2 * N_FOLDS + 1))
    args = parser.parse_args()
    data = load_survival("os")
    frame = data.frame
    y = structured_y(frame.event_os.to_numpy(), frame.time.to_numpy())
    splits = list(survival_folds(y["event"], N_FOLDS, SEED))
    tasks = []
    for name, genes in [("mlp", ()), ("mlp_rna", tuple(data.rna_columns))]:
        X = frame[NUMERIC + BINARY + list(genes)]
        for fold, (train, test) in enumerate(splits, 1):
            tasks.append(delayed(run_fold)(name, X, y, frame.patient_id.to_numpy(), genes, fold, train, test))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.jobs)(tasks)
    inner, oof, folds = [pd.concat(items, ignore_index=True) for items in zip(*results)]
    summary = summarize(oof, folds)
    for table, suffix in [(inner, "tuning"), (folds, "folds"), (oof, "oof"), (summary, "summary")]:
        write_table(table, f"{PREFIX}_{suffix}.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
