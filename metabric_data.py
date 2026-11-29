"""Loaders and column roles for METABRIC_RNA_Mutation.csv.

The file is one row per patient (n=1904) and three blocks of columns:

- clinical, columns 0-30: pathology, receptors, treatment, subtype labels, survival
- mRNA, columns 31-519: 489 genes, already z-scored across the cohort (mean 0, sd 1)
- mutations, columns 520-692: 173 genes; "0" means wild type, otherwise a protein change

``overall_survival`` is 1 when the patient was alive at last follow-up and 0 when
they had died. ``overall_survival_months`` is the follow-up time. Death cause is
in ``death_from_cancer`` (Living, Died of Disease, Died of Other Causes).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "METABRIC_RNA_Mutation.csv"

CLINICAL_END = 31
RNA_END = 520

PAM50_COL = "pam50_+_claudin-low_subtype"
PAM50_ORDER = ["LumA", "LumB", "Her2", "Basal", "claudin-low", "Normal", "NC"]
PAM50_MODELED = ["LumA", "LumB", "Her2", "Basal", "claudin-low", "Normal"]
PAM50_COLORS = {
    "LumA": "#0072B2",
    "LumB": "#56B4E9",
    "Her2": "#D55E00",
    "Basal": "#CC79A7",
    "claudin-low": "#009E73",
    "Normal": "#E69F00",
    "NC": "#999999",
}

THREE_GENE_COL = "3-gene_classifier_subtype"
THREE_GENE_ORDER = [
    "ER+/HER2- Low Prolif",
    "ER+/HER2- High Prolif",
    "HER2+",
    "ER-/HER2-",
]
INTCLUST_COL = "integrative_cluster"
INTCLUST_ORDER = ["1", "2", "3", "4ER+", "4ER-", "5", "6", "7", "8", "9", "10"]

# Genes used only for distribution plots. All are present in the mRNA block.
MARKER_GENES = ["erbb2", "gata3", "aurka", "bcl2", "cdh1", "myc"]


def load(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    clinical = df.columns[:CLINICAL_END].tolist()
    rna = df.columns[CLINICAL_END:RNA_END].tolist()
    mutations = df.columns[RNA_END:].tolist()
    return clinical, rna, mutations


def mutation_indicators(df: pd.DataFrame, mutation_cols: list[str]) -> pd.DataFrame:
    """1 if a protein change is recorded, 0 if wild type ("0") or missing."""
    indicators = (df[mutation_cols].fillna("0").astype(str) != "0").astype(np.float32)
    indicators.columns = [c[: -len("_mut")] if c.endswith("_mut") else c for c in indicators.columns]
    return indicators


# Functional classes read off the protein-change string. "insertion" also covers
# delins and duplication, which are rare in this file. Frameshifts are the
# tokens that contain "fs"; an in-frame deletion does not.
MUTATION_CLASSES = (
    "missense",
    "nonsense",
    "frameshift",
    "splice",
    "deletion",
    "insertion",
    "silent",
    "other",
)


def classify_mutation_token(token: str) -> str:
    """Map one protein-change token to a functional class.

    A cell can hold several tokens separated by spaces (``H1047R I69N``).
    Classify each token, not the whole cell. Order matters: ``L1346Cfs*60``
    contains both ``fs`` and ``*`` and is a frameshift, not a nonsense mutation.
    """
    text = token.strip()
    lowered = text.lower()
    if "fs" in lowered:
        return "frameshift"
    if "splice" in lowered:
        return "splice"
    if "delins" in lowered or "dup" in lowered or "ins" in lowered:
        return "insertion"
    if "del" in lowered:
        return "deletion"
    if "*" in text:
        return "nonsense"
    if "=" in text:
        return "silent"
    if re.fullmatch(r"[A-Z]\d+[A-Z]", text):
        return "missense"
    return "other"


def mutation_class_table(genes, classes=None, df: pd.DataFrame = None) -> pd.DataFrame:
    """Patient-level mutation-class features, indexed by ``patient_id``.

    ``count_<class>`` is the number of tokens of that class across the 173-gene
    panel. ``<gene>_<class>`` is 1 when that gene has at least one token of that
    class. ``genes`` is a list of symbols such as ``tp53``; pass ``[]`` for
    counts only. ``classes`` defaults to every class in ``MUTATION_CLASSES``.
    """
    classes = list(MUTATION_CLASSES if classes is None else classes)
    unknown = [name for name in classes if name not in MUTATION_CLASSES]
    if unknown:
        raise ValueError(f"unknown mutation class {unknown}; known classes are {MUTATION_CLASSES}")

    if df is None:
        df = load()
    _, _, mutation_cols = column_groups(df)
    gene_of = {}
    for column in mutation_cols:
        name = column[: -len("_mut")] if column.endswith("_mut") else column
        gene_of[name] = column
    requested = []
    for gene in genes:
        key = gene[: -len("_mut")] if str(gene).endswith("_mut") else str(gene)
        if key not in gene_of:
            raise KeyError(f"{gene} is not in the mutation panel")
        requested.append(key)

    values = df[mutation_cols].fillna("0").astype(str).to_numpy()
    names = list(gene_of)
    counts = {name: np.zeros(len(df), dtype=np.float32) for name in classes}
    flags = {(gene, name): np.zeros(len(df), dtype=np.float32) for gene in requested for name in classes}
    class_set = set(classes)
    requested_set = set(requested)

    for column_index, gene in enumerate(names):
        track_gene = gene in requested_set
        for row_index, raw in enumerate(values[:, column_index]):
            if raw == "0":
                continue
            for token in raw.split():
                kind = classify_mutation_token(token)
                if kind not in class_set:
                    continue
                counts[kind][row_index] += 1
                if track_gene:
                    flags[(gene, kind)][row_index] = 1.0

    columns = {f"count_{name}": counts[name] for name in classes}
    for gene in requested:
        for name in classes:
            columns[f"{gene}_{name}"] = flags[(gene, name)]
    table = pd.DataFrame(columns, index=df["patient_id"].to_numpy())
    table.index.name = "patient_id"
    return table


def histology_group(series: pd.Series) -> pd.Series:
    detailed = series.fillna("Missing")
    grouped = pd.Series("Other", index=series.index, dtype=object)
    grouped[detailed.str.contains("Ductal", na=False) & ~detailed.str.contains("Mixed|Lobular", na=False)] = "Ductal"
    grouped[detailed.str.contains("Lobular", na=False) & ~detailed.str.contains("Mixed", na=False)] = "Lobular"
    grouped[detailed.str.contains("Mixed", na=False)] = "Mixed"
    grouped[detailed.eq("Missing")] = "Missing"
    return grouped


def clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pathology and receptor features for subtype classification.

    Treatment, study cohort, the 3-gene label, IntClust, and survival are left
    out. Treatment is chosen after subtype is known, and the other labels are
    alternate subtype systems rather than inputs.
    """
    return pd.DataFrame(
        {
            "age": df["age_at_diagnosis"].to_numpy(),
            "grade": df["neoplasm_histologic_grade"].to_numpy(),
            "log_tumor_size": np.log1p(df["tumor_size"].to_numpy()),
            "log_positive_nodes": np.log1p(df["lymph_nodes_examined_positive"].to_numpy()),
            "mutation_count": df["mutation_count"].to_numpy(),
            "er_positive": (df["er_status"] == "Positive").astype(np.float32),
            "pr_positive": (df["pr_status"] == "Positive").astype(np.float32),
            "her2_positive": (df["her2_status"] == "Positive").astype(np.float32),
            "cellularity": df["cellularity"].fillna("Missing").astype(str),
            "histology": histology_group(df["cancer_type_detailed"]),
        },
        index=df.index,
    )


def survival_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clinical survival predictors from raw METABRIC columns, in patient order."""
    return pd.DataFrame(
        {
            "age": df["age_at_diagnosis"],
            "grade": df["neoplasm_histologic_grade"],
            "log_tumor_size": np.log1p(df["tumor_size"]),
            "log_positive_nodes": np.log1p(df["lymph_nodes_examined_positive"]),
            "mutation_count": df["mutation_count"],
            "tumor_stage": df["tumor_stage"],
            "stage_missing": df["tumor_stage"].isna().astype(np.float32),
            "er_positive": df["er_status"].eq("Positive").astype(np.float32),
            "pr_positive": df["pr_status"].eq("Positive").astype(np.float32),
            "her2_positive": df["her2_status"].eq("Positive").astype(np.float32),
        },
        index=df.index,
    )


def survival_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with follow-up time and two event indicators.

    Overall survival: event is death from any cause (``overall_survival`` == 0).
    Disease-specific survival: event is ``Died of Disease``. Deaths from other
    causes are censored. Patients with time <= 0 are dropped; one METABRIC row
    has time 0, which Cox and Kaplan-Meier estimators reject.
    """
    time = df["overall_survival_months"].astype(float)
    keep = time > 0
    cause = df["death_from_cancer"]
    out = pd.DataFrame(
        {
            "patient_id": df.loc[keep, "patient_id"].to_numpy(),
            "time": time.loc[keep].to_numpy(),
            "event_os": df.loc[keep, "overall_survival"].eq(0).to_numpy(),
            "event_dss": np.where(
                cause.loc[keep].eq("Died of Disease"),
                True,
                np.where(cause.loc[keep].isna(), np.nan, False),
            ),
        },
        index=df.index[keep],
    )
    out["event_dss"] = out["event_dss"].astype(float)
    return out


def structured_y(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    return np.array(
        list(zip(event.astype(bool), time.astype(float))),
        dtype=[("event", bool), ("time", float)],
    )
