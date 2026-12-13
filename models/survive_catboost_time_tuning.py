"""Compare C-index and IPCW absolute-time-error selection for clinical CatBoost.

Run with python models/survive_catboost_time_tuning.py. Both selectors use the
original inner and outer folds, candidate grid, and predicted mean lifetime.
For IPCW MAE, cap both follow-up and prediction at 240 months. Estimate the
censoring distribution on the fitting partition of each split. The reported
observed-death errors and correlations use uncapped times and predictions.
"""

import pandas as pd
from sksurv.metrics import concordance_index_censored

from common import (
    TIME_ERROR_HORIZON, load_survival, restricted_weights, structured_y, survival_folds, write_table,
)
from survive_cox_clinical import BINARY, NUMERIC
from survive_prediction import AFT_SEARCHES, score_time_candidates, time_metrics
from survive_ridge import N_FOLDS, SEED

PREFIX = "survive_catboost_time_tuning"


def search(X, y):
    constructor, grid = AFT_SEARCHES["catboost"]
    scores = score_time_candidates(constructor(), grid, X, y)
    params = pd.DataFrame(scores.pop("parameters").tolist(), index=scores.index)
    scores = params.join(scores).set_index(["depth", "scale"])
    # Match GridSearchCV's first-candidate tie break.
    best = {"c_index": scores.c_index.idxmax(), "ipcw_mae": scores.ipcw_mae.idxmin()}
    for selector, params in best.items():
        scores[f"selected_by_{selector}"] = scores.index == params
    return scores.reset_index(), best


def metrics(rows, selector):
    return {
        "selector": selector,
        "n": len(rows),
        "deaths": rows.event_os.sum(),
        **time_metrics(rows.assign(predicted_survival_months=rows[f"{selector}_tuned_months"])),
    }


def main():
    frame = load_survival("os").frame
    X = frame[NUMERIC + BINARY]
    y = structured_y(frame.event_os.to_numpy(), frame.time.to_numpy())
    inner_scores, held_out, fold_scores = [], [], []
    constructor, _ = AFT_SEARCHES["catboost"]
    for fold, (train, test) in enumerate(survival_folds(y["event"], N_FOLDS, SEED), 1):
        X_train = X.iloc[train]
        scores, best = search(X_train, y[train])
        inner_scores.append(scores.assign(fold=fold))
        patients = pd.DataFrame({
            "patient_id": frame.patient_id.iloc[test].to_numpy(), "fold": fold,
            "event_os": y["event"][test], "follow_up_months": y["time"][test],
            "ipcw_weight": restricted_weights(y[train], y[test], TIME_ERROR_HORIZON),
        })
        for selector, (depth, scale) in best.items():
            model = constructor(depth=int(depth), scale=scale).fit(X_train, y[train])
            months = model.predict(X.iloc[test])
            patients[f"{selector}_tuned_months"] = months
            c_index = concordance_index_censored(y["event"][test], y["time"][test], -months)[0]
            fold_scores.append({
                "split": f"fold_{fold}", "depth": depth, "scale": scale, "c_index": c_index,
                **metrics(patients, selector),
            })
        held_out.append(patients)
        print(f"Fold {fold} selections (depth, scale): {best}", flush=True)

    oof = pd.concat(held_out, ignore_index=True)
    folds = pd.DataFrame(fold_scores)
    summary = pd.DataFrame([
        {"split": "overall", "c_index": group.c_index.mean(), **metrics(oof, selector)}
        for selector, group in folds.groupby("selector")
    ])
    write_table(pd.concat(inner_scores, ignore_index=True), f"{PREFIX}_inner.csv")
    write_table(oof, f"{PREFIX}_oof.csv")
    write_table(pd.concat([folds, summary], ignore_index=True), f"{PREFIX}_scores.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
