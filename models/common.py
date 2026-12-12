"""Data loading and cross-validation shared by the model scripts.

This module does not choose a model. Each script under models/ builds its own
estimator. What is here:

- load_classification(): patients, label, and the three feature blocks
- load_survival(): one row per patient with time, event, and covariates
- cross_validate_classifier() and cross_validate_survival()
- helpers that write a scores table, out-of-fold predictions, and a confusion plot

Run a script rather than this file, for example:

    python models/classify_rna_logreg.py
    python models/survive_cox_pam50.py
"""

from __future__ import annotations
from itertools import combinations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import CensoringDistributionEstimator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metabric_data import (  # noqa: E402
    INTCLUST_COL,
    INTCLUST_ORDER,
    PAM50_COL,
    PAM50_MODELED,
    THREE_GENE_COL,
    THREE_GENE_ORDER,
    clinical_features,
    column_groups,
    load,
    mutation_class_table,
    mutation_indicators,
    structured_y,
    survival_clinical_features,
    survival_table,
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Label name used by the classification scripts -> (column, kept classes, printed name).
# CLASSIFICATION_TARGETS = {
#     "pam50": (PAM50_COL, PAM50_MODELED, "PAM50"),
#     "3-gene": (THREE_GENE_COL, THREE_GENE_ORDER, "3-gene"),
#     "intclust": (INTCLUST_COL, INTCLUST_ORDER, "IntClust"),
# }

DETAILED_TARGET = "cancer_type_detailed"
CLASSIFICATION_TARGETS = {
    DETAILED_TARGET: (DETAILED_TARGET, None, DETAILED_TARGET),
    "pam50": (PAM50_COL, PAM50_MODELED, "PAM50"),
    "3-gene": (THREE_GENE_COL, THREE_GENE_ORDER, "3-gene"),
    "intclust": (INTCLUST_COL, INTCLUST_ORDER, "IntClust"),
}



class ClassificationData:
    """One modeling table for a subtype label."""

    def __init__(self, patient_id, y, classes, task, clinical, rna, mutations):
        self.patient_id = patient_id
        self.y = y
        self.classes = classes
        self.task = task
        self.clinical = clinical
        self.rna = rna
        self.mutations = mutations


class SurvivalData:
    """One modeling table for a survival endpoint.

    ``frame`` includes covariates, ``time``, and the event column named by
    ``event_col``. Extra columns are ignored by a ColumnTransformer that lists
    the columns it uses. ``rna_columns`` names the mRNA z-score columns.
    """

    def __init__(self, frame, event_col, rna_columns, endpoint):
        self.frame = frame
        self.event_col = event_col
        self.rna_columns = rna_columns
        self.endpoint = endpoint


def aligned_mutation_classes(patient_id, genes, classes) -> pd.DataFrame:
    """Mutation-class columns in the same row order as ``patient_id``."""
    table = mutation_class_table(genes=genes, classes=classes)
    aligned = table.reindex(pd.Index(patient_id.to_numpy()))
    if aligned.isna().to_numpy().any():
        raise KeyError("mutation class table is missing some patient ids")
    aligned.index = pd.RangeIndex(len(aligned))
    return aligned


def filter_rare_gene_classes(features: pd.DataFrame, min_gene_carriers: int):
    """Drop ``gene_class`` columns carried by fewer than ``min_gene_carriers`` patients.

    Panel-wide ``count_*`` columns are kept. Returns the filtered frame and the
    names that were removed.
    """
    count_columns = [name for name in features.columns if name.startswith("count_")]
    gene_columns = [name for name in features.columns if name not in count_columns]
    kept = [name for name in gene_columns if float(features[name].sum()) >= min_gene_carriers]
    dropped = [name for name in gene_columns if name not in kept]
    return features.loc[:, count_columns + kept].copy(), dropped

def load_classification(target: str = "pam50") -> ClassificationData:
    """Load labels and aligned clinical, RNA, and mutation features."""
    if target not in CLASSIFICATION_TARGETS:
        known = ", ".join(CLASSIFICATION_TARGETS)
        raise ValueError(f"target must be one of: {known}")

    column, classes, task = CLASSIFICATION_TARGETS[target]
    df = load()
    _, rna_columns, mutation_columns = column_groups(df)

    # For targets without a fixed class list, keep labels with at least two rows.
    if classes is None:
        counts = df[column].value_counts()
        classes = sorted(counts[counts >= 2].index)

    data = df.loc[df[column].isin(classes)].reset_index(drop=True)
    clinical = clinical_features(data).reset_index(drop=True)

    if target == "cancer_type_detailed":
        # Histology is derived from the target. Mutation count is molecular data.
        clinical = clinical.drop(columns=["histology", "mutation_count"])

    return ClassificationData(
        patient_id=data["patient_id"].reset_index(drop=True),
        y=data[column].astype(str).reset_index(drop=True),
        classes=list(classes),
        task=task,
        clinical=clinical,
        rna=data[rna_columns].astype(np.float32).reset_index(drop=True),
        mutations=mutation_indicators(data, mutation_columns).reset_index(drop=True),
    )

CLASSIFICATION_FEATURE_BLOCKS = (
    "clinical",
    "rna",
    "mutations",
    "mutation_class",
)

_CLASSIFICATION_COMBINATIONS = {
    "_".join(blocks): blocks
    for size in range(1, len(CLASSIFICATION_FEATURE_BLOCKS) + 1)
    for blocks in combinations(CLASSIFICATION_FEATURE_BLOCKS, size)
}

CLASSIFICATION_FEATURE_SETS = tuple(_CLASSIFICATION_COMBINATIONS)

MUTATION_CLASS_GENES = ("tp53", "pik3ca", "gata3", "map3k1", "cdh1")
CLASSIFICATION_MUTATION_CLASSES = (
    "missense",
    "nonsense",
    "frameshift",
    "splice",
    "deletion",
    "insertion",
    "silent",
)
MIN_GENE_CARRIERS = 10


def prepare_classification_features(data, feature_set, *, scale=True):
    """Return the selected feature table and an unfitted preprocessor."""
    if feature_set not in _CLASSIFICATION_COMBINATIONS:
        raise ValueError(
            f"Unknown feature set {feature_set!r}. "
            f"Choose from {CLASSIFICATION_FEATURE_SETS}."
        )

    selected_blocks = _CLASSIFICATION_COMBINATIONS[feature_set]
    tables = {
        "clinical": data.clinical,
        "rna": data.rna,
        "mutations": data.mutations.add_prefix("mut_"),
    }

    if "mutation_class" in selected_blocks:
        mutation_classes = aligned_mutation_classes(
            data.patient_id,
            MUTATION_CLASS_GENES,
            CLASSIFICATION_MUTATION_CLASSES,
        )
        mutation_classes, _ = filter_rare_gene_classes(
            mutation_classes, MIN_GENE_CARRIERS
        )
        tables["mutation_class"] = mutation_classes.add_prefix("mut_class_")

    features = pd.concat([tables[block] for block in selected_blocks], axis=1)
    numeric = list(features.select_dtypes(include="number").columns)
    categorical = list(features.columns.difference(numeric, sort=False))

    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical,
        ),
    ])
    return features, preprocess


def load_survival(endpoint: str = "os") -> SurvivalData:
    """Follow-up table for overall survival (``os``) or disease-specific (``dss``).

    Drops the 6 PAM50 = NC patients and the one patient with follow-up time 0,
    so every survival script scores the same cohort. ``os`` counts every death
    as an event. ``dss`` counts only "Died of Disease"; other deaths are censored.
    """
    endpoint = endpoint.lower()
    if endpoint not in {"os", "dss"}:
        raise ValueError("endpoint must be 'os' or 'dss'")

    df = load()
    _, rna_columns, mutation_columns = column_groups(df)
    keep = df[PAM50_COL].isin(PAM50_MODELED)
    base = df.loc[keep]
    follow_up = survival_table(base)
    base = base.loc[follow_up.index]
    mutations = mutation_indicators(base, mutation_columns)

    frame = pd.DataFrame(
        {
            "patient_id": follow_up["patient_id"].to_numpy(),
            "time": follow_up["time"].to_numpy(),
            "event_os": follow_up["event_os"].to_numpy(),
            "event_dss": follow_up["event_dss"].to_numpy(),
            **survival_clinical_features(base),
            "npi": base["nottingham_prognostic_index"].to_numpy(),
            "tp53_mut": mutations["tp53"].to_numpy(),
            "pik3ca_mut": mutations["pik3ca"].to_numpy(),
            "pam50": base[PAM50_COL].astype(str).to_numpy(),
        },
        index=base.index,
    )
    rna = base[rna_columns].astype(np.float32)
    rna.index = frame.index
    frame = pd.concat([frame, rna], axis=1).reset_index(drop=True)

    event_col = "event_os" if endpoint == "os" else "event_dss"
    frame = frame.dropna(subset=[event_col]).reset_index(drop=True)
    frame[event_col] = frame[event_col].astype(bool)
    return SurvivalData(
        frame=frame,
        event_col=event_col,
        rna_columns=list(rna_columns),
        endpoint=endpoint.upper(),
    )


def make_survival_preprocessor(
    numeric,
    binary,
    include_pam50=False,
    rna_columns=None,
    n_components=15,
    seed=0,
    whiten_rna=False,
) -> ColumnTransformer:
    """Impute and scale the columns a survival script lists.

    Numeric covariates are median-imputed and scaled. Binary covariates are
    left as 0/1. PAM50 is one-hot coded with LumA as the reference, so a
    coefficient is the contrast versus LumA. ``rna_columns`` are reduced with
    PCA inside each training fold when the caller passes them.
    """
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(numeric),
            )
        )
    if binary:
        transformers.append(("bin", "passthrough", list(binary)))
    if include_pam50:
        transformers.append(
            (
                "pam50",
                OneHotEncoder(
                    categories=[PAM50_MODELED],
                    drop=["LumA"],
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                ["pam50"],
            )
        )
    if rna_columns:
        transformers.append(
            ("rna", PCA(n_components=n_components, random_state=seed, whiten=whiten_rna), list(rna_columns))
        )
    return ColumnTransformer(transformers)


def cross_validate_classifier(estimator, X, y, classes, n_folds, seed, model_name):
    """Stratified K-fold. Returns a fold table and out-of-fold predictions."""
    y_array = y.to_numpy()
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    oof = np.empty(len(y), dtype=object)
    rows = []
    for fold, (train, test) in enumerate(folds.split(np.zeros(len(y)), y_array), start=1):
        model = clone(estimator)
        model.fit(X.iloc[train], y_array[train])
        predicted = model.predict(X.iloc[test])
        oof[test] = predicted
        row = {
            "model": model_name,
            "fold": fold,
            "n_test": int(len(test)),
            "accuracy": accuracy_score(y_array[test], predicted),
            "balanced_accuracy": balanced_accuracy_score(y_array[test], predicted),
            "macro_f1": f1_score(
                y_array[test],
                predicted,
                average="macro",
                labels=classes,
                zero_division=0,
            ),
        }
        rows.append(row)
        print(
            f"  fold {fold}: macro-F1 {row['macro_f1']:.3f}  "
            f"balanced accuracy {row['balanced_accuracy']:.3f}  "
            f"accuracy {row['accuracy']:.3f}"
        )
    scores = pd.DataFrame(rows)
    print(
        f"{model_name}: macro-F1 {scores['macro_f1'].mean():.3f} ± {scores['macro_f1'].std(ddof=1):.3f}"
    )
    return scores, oof


def survival_folds(event, n_folds, seed):
    """Use the same event-stratified splits for risk and time prediction."""
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return folds.split(np.zeros(len(event)), event.astype(int))


TIME_ERROR_HORIZON = 240.0


def restricted_weights(train, held_out, horizon):
    """Inverse probability of observing min(T, horizon), estimated on train."""
    if train["time"].max() < horizon:
        raise ValueError("The scoring horizon exceeds the training follow-up.")
    time = held_out["time"]
    known = held_out["event"] | (time >= horizon)
    censoring = CensoringDistributionEstimator().fit(train)
    # Use G(t-) since follow-up through t is sufficient, including a censor at t.
    needed = np.minimum(time[known], horizon)
    left = np.searchsorted(censoring.unique_time_, needed, side="left") - 1
    g = np.ones(len(needed))
    have_prior_time = left >= 0
    g[have_prior_time] = censoring.prob_[left[have_prior_time]]
    if not known.any() or np.any(g <= 0):
        raise ValueError("Insufficient censoring support for the requested score.")
    weights = np.zeros(len(held_out))
    weights[known] = 1.0 / g
    return weights


def restricted_mae(time, months, weights, horizon=TIME_ERROR_HORIZON):
    """Weighted absolute error after capping follow-up and predictions at the horizon."""
    errors = np.abs(np.minimum(time, horizon) - np.minimum(months, horizon))
    return np.average(errors, weights=weights)


def observed_time_errors(y, months):
    """Time errors for deaths with a known event time (conditional on observation)."""
    event = y["event"]
    observed, predicted = y["time"][event], months[event]
    return {
        "mae_observed_deaths_months": mean_absolute_error(observed, predicted),
        "rmse_observed_deaths_months": root_mean_squared_error(observed, predicted),
        "r2_observed_deaths": r2_score(observed, predicted),
    }


def cross_validate_survival(predict_risk, frame, event_col, n_folds, seed, model_name):
    """Stratified K-fold on the event indicator. ``predict_risk`` returns a risk score.

    Higher risk means the model expects the patient to die sooner. The score is
    the concordance index on the held-out fold.
    """
    event = frame[event_col].astype(bool)
    rows = []
    for fold, (train, test) in enumerate(survival_folds(event, n_folds, seed), start=1):
        risk = predict_risk(frame.iloc[train], frame.iloc[test], event_col)
        held_out = frame.iloc[test]
        score = concordance_index_censored(
            held_out[event_col].to_numpy().astype(bool),
            held_out["time"].to_numpy().astype(float),
            np.asarray(risk, dtype=float),
        )[0]
        rows.append({"model": model_name, "fold": fold, "n_test": int(len(test)), "c_index": float(score)})
        print(f"  fold {fold}: C-index {score:.3f}")
    scores = pd.DataFrame(rows)
    print(f"{model_name}: C-index {scores['c_index'].mean():.3f} ± {scores['c_index'].std(ddof=1):.3f}")
    return scores


def write_table(table: pd.DataFrame, filename: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / filename
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    return path


def save_classification_result(script_name, data, scores, oof) -> None:
    """Write fold scores, out-of-fold predictions, a report, and a confusion plot."""
    write_table(scores, f"{script_name}_folds.csv")
    predictions = pd.DataFrame(
        {
            "patient_id": data.patient_id.to_numpy(),
            "label": data.y.to_numpy(),
            "oof_prediction": oof,
        }
    )
    write_table(predictions, f"{script_name}_oof.csv")
    report = classification_report(data.y, oof, labels=data.classes, digits=3, zero_division=0)
    report_path = RESULTS / f"{script_name}_report.txt"
    report_path.write_text(report)
    print(report)
    print(f"wrote {report_path}")
    _plot_confusion(data.y, oof, data.classes, FIGURES / f"{script_name}_confusion.png", data.task)


def hazard_ratios(fitted_pipeline) -> pd.DataFrame:
    """Exponentiate Cox coefficients from a fitted Pipeline(pre, model)."""
    names = fitted_pipeline.named_steps["pre"].get_feature_names_out()
    coef = np.asarray(fitted_pipeline.named_steps["model"].coef_).ravel()
    table = pd.DataFrame(
        {"feature": names, "log_hazard": coef, "hazard_ratio": np.exp(coef)}
    )
    return table.sort_values("log_hazard", key=np.abs, ascending=False)


def _plot_confusion(y_true, y_pred, labels, path: Path, task: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel(f"True {task}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"{task} out-of-fold recall")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# Re-exported so survival scripts can build a structured label without
# importing metabric_data themselves.
__all__ = [
    "structured_y",
    "load_classification",
    "load_survival",
    "aligned_mutation_classes",
    "filter_rare_gene_classes",
    "make_survival_preprocessor",
    "cross_validate_classifier",
    "cross_validate_survival",
    "save_classification_result",
    "write_table",
    "hazard_ratios",
]
