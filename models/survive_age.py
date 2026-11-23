#!/usr/bin/env python3
"""One-variable survival baseline: age at diagnosis.

Older age is scored as higher risk. No model is fit. The concordance index is
the floor for the Cox and ensemble scripts.

    python models/survive_age.py
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]

from common import cross_validate_survival, load_survival, write_table

# --- edit these -------------------------------------------------------------
SEED = 0
N_FOLDS = 5
ENDPOINT = "os"  # "os" = any death, "dss" = death from breast cancer
COLUMN = "age"  # higher value is treated as higher risk
# ----------------------------------------------------------------------------


def predict_risk(train, test, event_col):
    return test[COLUMN].to_numpy(dtype=float)


def main():
    data = load_survival(ENDPOINT)
    n_events = int(data.frame[data.event_col].sum())
    print(f"{data.endpoint}  age only  n={len(data.frame)}  events={n_events}")
    scores = cross_validate_survival(
        predict_risk,
        data.frame,
        data.event_col,
        N_FOLDS,
        SEED,
        model_name="age",
    )
    scores.insert(0, "endpoint", data.endpoint)
    write_table(scores, "survive_age_folds.csv")


if __name__ == "__main__":
    main()
