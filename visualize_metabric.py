#!/usr/bin/env python3
"""Plot the structure and distributions of METABRIC_RNA_Mutation.csv.

Writes PNGs to figures/ and a text profile to results/data_profile.txt.

Usage:
    python visualize_metabric.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator

from metabric_data import (
    INTCLUST_COL,
    INTCLUST_ORDER,
    MARKER_GENES,
    PAM50_COL,
    PAM50_COLORS,
    PAM50_ORDER,
    THREE_GENE_COL,
    THREE_GENE_ORDER,
    column_groups,
    load,
    mutation_indicators,
)

FIG = Path(__file__).resolve().parent / "figures"
OUT = Path(__file__).resolve().parent / "results"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    path = FIG / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plot_schema(n_patients: int, n_clinical: int, n_rna: int, n_mut: int) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    blocks = [
        (0.02, "#4C78A8", "Clinical", f"{n_clinical} columns", "age, grade, size, nodes\nER / PR / HER2\nPAM50, IntClust, 3-gene\ntreatment and survival"),
        (0.35, "#F58518", "mRNA", f"{n_rna} genes", "expression z-scores\nmean 0, sd 1 per gene\nno missing values\nexamples: erbb2, gata3, aurka"),
        (0.68, "#54A24B", "Mutations", f"{n_mut} genes", "protein change, or 0\n0 = wild type\npanel, not the full exome\nexamples: pik3ca, tp53"),
    ]
    for x, color, title, count, body in blocks:
        ax.add_patch(
            plt.Rectangle((x, 0.18), 0.30, 0.68, facecolor=color, alpha=0.18, edgecolor=color, lw=1.5)
        )
        ax.text(x + 0.15, 0.74, title, ha="center", va="center", fontsize=14, fontweight="semibold", color=color)
        ax.text(x + 0.15, 0.60, count, ha="center", va="center", fontsize=11)
        ax.text(x + 0.15, 0.38, body, ha="center", va="center", fontsize=9, color="#333333")
    ax.set_title(f"METABRIC table: {n_patients} patients × {n_clinical + n_rna + n_mut} columns", loc="left")
    save(fig, "01_column_blocks.png")


def plot_missingness(df: pd.DataFrame, clinical_cols: list[str]) -> None:
    miss = df[clinical_cols].isna().mean().sort_values(ascending=True)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(miss.index, miss.to_numpy() * 100, color="#4C78A8")
    for y, value in enumerate(miss.to_numpy() * 100):
        ax.text(value + 0.4, y, f"{value:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Missing (%)")
    ax.set_xlim(0, max(miss.to_numpy() * 100) + 8)
    ax.set_title("Clinical fields with missing values")
    save(fig, "02_missingness.png")


def plot_subtype_counts(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    specs = [
        (PAM50_COL, PAM50_ORDER, "PAM50 + claudin-low", PAM50_COLORS),
        (THREE_GENE_COL, THREE_GENE_ORDER, "3-gene classifier", None),
        (INTCLUST_COL, INTCLUST_ORDER, "Integrative cluster", None),
    ]
    fallback = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9D98", "#9D755D", "#BAB0AC", "#D4A6C8", "#86BCB6"]
    for ax, (col, order, title, colors) in zip(axes, specs):
        counts = df[col].value_counts(dropna=False)
        labels = order + [lab for lab in counts.index if lab not in order and pd.notna(lab)]
        if counts.index.isna().any():
            labels = labels + [np.nan]

        def height(lab):
            if pd.isna(lab):
                return int(counts.loc[counts.index.isna()].sum())
            return int(counts.get(lab, 0))

        heights = [height(lab) for lab in labels]
        tick = ["Missing" if pd.isna(lab) else str(lab) for lab in labels]
        if colors:
            bar_colors = ["#bbbbbb" if pd.isna(lab) else colors.get(lab, "#4C78A8") for lab in labels]
        else:
            bar_colors = ["#bbbbbb" if pd.isna(lab) else fallback[i % len(fallback)] for i, lab in enumerate(labels)]
        ax.bar(range(len(labels)), heights, color=bar_colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(tick, rotation=55, ha="right")
        ax.set_ylabel("Patients")
        ax.set_title(title)
        for i, h in enumerate(heights):
            ax.text(i, h + 8, str(h), ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(heights) * 1.15 if heights else 1)
    fig.tight_layout()
    save(fig, "03_subtype_counts.png")


def plot_clinical_distributions(df: pd.DataFrame) -> None:
    specs = [
        ("age_at_diagnosis", "Age at diagnosis (years)"),
        ("tumor_size", "Tumor size (mm)"),
        ("lymph_nodes_examined_positive", "Positive lymph nodes"),
        ("nottingham_prognostic_index", "Nottingham prognostic index"),
        ("mutation_count", "Mutation count (study field)"),
        ("overall_survival_months", "Follow-up (months)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (col, title) in zip(axes.ravel(), specs):
        values = df[col].dropna().to_numpy()
        ax.hist(values, bins=30, color="#4C78A8", edgecolor="white")
        ax.axvline(np.median(values), color="#E45756", lw=1.2, label=f"median {np.median(values):.1f}")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "04_clinical_distributions.png")


def plot_outcomes(df: pd.DataFrame) -> None:
    cause_order = ["Living", "Died of Disease", "Died of Other Causes"]
    cause_colors = ["#54A24B", "#E45756", "#F58518"]
    counts = pd.crosstab(df[PAM50_COL], df["death_from_cancer"])
    counts = counts.reindex(index=[c for c in PAM50_ORDER if c in counts.index], columns=cause_order)
    share = counts.div(counts.sum(axis=1), axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    left = np.zeros(len(share))
    x = np.arange(len(share))
    for cause, color in zip(cause_order, cause_colors):
        axes[0].bar(x, share[cause].to_numpy(), bottom=left, color=color, label=cause, width=0.8)
        left = left + share[cause].to_numpy()
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(share.index, rotation=40, ha="right")
    axes[0].set_ylabel("Share of patients")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Vital status by PAM50", pad=22)
    axes[0].legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        borderaxespad=0,
    )

    order = [c for c in PAM50_ORDER if c in set(df[PAM50_COL])]
    data = [df.loc[df[PAM50_COL].eq(g), "overall_survival_months"].to_numpy() for g in order]
    bp = axes[1].boxplot(data, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, group in zip(bp["boxes"], order):
        patch.set_facecolor(PAM50_COLORS[group])
        patch.set_alpha(0.85)
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].set_ylabel("Follow-up (months)")
    axes[1].set_title("Follow-up time by PAM50")
    fig.tight_layout()
    save(fig, "05_outcome_by_subtype.png")


def plot_kaplan_meier(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    order = [c for c in PAM50_ORDER if c in set(df[PAM50_COL]) and c != "NC"]
    for group in order:
        sub = df.loc[df[PAM50_COL].eq(group)]
        time = sub["overall_survival_months"].to_numpy()
        event = sub["overall_survival"].eq(0).to_numpy()
        keep = time > 0
        t, s = kaplan_meier_estimator(event[keep], time[keep])
        n_events = int(event[keep].sum())
        ax.step(t, s, where="post", color=PAM50_COLORS[group], lw=1.8, label=f"{group} (n={keep.sum()}, deaths={n_events})")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Months since diagnosis")
    ax.set_ylabel("Overall survival")
    ax.set_title("Kaplan–Meier overall survival by PAM50")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.text(
        0.98,
        0.98,
        "Event = death from any cause\nLiving patients are censored",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#444444",
    )
    save(fig, "06_km_by_pam50.png")


def plot_receptors_and_treatment(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    receptors = pd.DataFrame(
        {
            "ER+": df["er_status"].eq("Positive"),
            "PR+": df["pr_status"].eq("Positive"),
            "HER2+": df["her2_status"].eq("Positive"),
        }
    )
    rates = receptors.mean() * 100
    axes[0].bar(rates.index, rates.to_numpy(), color=["#4C78A8", "#72B7B2", "#E45756"])
    for i, value in enumerate(rates.to_numpy()):
        axes[0].text(i, value + 1.2, f"{value:.0f}%", ha="center")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Patients (%)")
    axes[0].set_title("Receptor status")

    treatment = pd.DataFrame(
        {
            "Chemotherapy": df["chemotherapy"].eq(1),
            "Hormone therapy": df["hormone_therapy"].eq(1),
            "Radiotherapy": df["radio_therapy"].eq(1),
        }
    )
    rates = treatment.mean() * 100
    axes[1].bar(rates.index, rates.to_numpy(), color=["#F58518", "#54A24B", "#4C78A8"])
    for i, value in enumerate(rates.to_numpy()):
        axes[1].text(i, value + 1.2, f"{value:.0f}%", ha="center")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Patients (%)")
    axes[1].set_title("Treatment received")
    fig.tight_layout()
    save(fig, "07_receptors_treatment.png")


def plot_mutations(df: pd.DataFrame, mutation_cols: list[str]) -> None:
    indicators = mutation_indicators(df, mutation_cols)
    rates = indicators.mean().sort_values(ascending=False).head(20).iloc[::-1]
    panel_count = indicators.sum(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    axes[0].barh(rates.index, rates.to_numpy() * 100, color="#54A24B")
    axes[0].set_xlabel("Patients with a mutation (%)")
    axes[0].set_title("Most often mutated genes in the panel")

    both = pd.DataFrame({"study_count": df["mutation_count"], "panel_count": panel_count}).dropna()
    axes[1].scatter(both["study_count"], both["panel_count"], s=10, alpha=0.35, color="#4C78A8", linewidths=0)
    axes[1].set_xlabel("mutation_count field (broader assay)")
    axes[1].set_ylabel("Mutations in the 173-gene panel")
    corr = both["study_count"].corr(both["panel_count"], method="spearman")
    axes[1].set_title(f"Two mutation tallies (Spearman {corr:.2f})")
    fig.tight_layout()
    save(fig, "08_mutation_frequency.png")


def plot_marker_genes(df: pd.DataFrame) -> None:
    order = [c for c in PAM50_ORDER if c != "NC"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for ax, gene in zip(axes.ravel(), MARKER_GENES):
        data = [df.loc[df[PAM50_COL].eq(g), gene].to_numpy() for g in order]
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False)
        for patch, group in zip(bp["boxes"], order):
            patch.set_facecolor(PAM50_COLORS[group])
            patch.set_alpha(0.85)
        ax.axhline(0, color="0.75", lw=0.8)
        ax.set_title(gene)
        ax.tick_params(axis="x", rotation=40)
        ax.set_ylabel("Expression z-score")
    fig.suptitle("Selected mRNA genes by PAM50", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    save(fig, "09_rna_by_subtype.png")


def plot_correlation(df: pd.DataFrame) -> None:
    cols = {
        "age_at_diagnosis": "age",
        "neoplasm_histologic_grade": "grade",
        "tumor_size": "size",
        "lymph_nodes_examined_positive": "nodes",
        "nottingham_prognostic_index": "NPI",
        "mutation_count": "mutations",
        "tumor_stage": "stage",
        "overall_survival_months": "follow-up",
    }
    corr = df[list(cols)].corr(method="spearman").rename(index=cols, columns=cols)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Spearman correlation, clinical numerics")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, "10_clinical_correlation.png")


def write_profile(
    df: pd.DataFrame,
    clinical_cols: list[str],
    rna_cols: list[str],
    mutation_cols: list[str],
) -> str:
    rna = df[rna_cols]
    indicators = mutation_indicators(df, mutation_cols)
    top = indicators.mean().sort_values(ascending=False).head(8)
    lines = [
        f"patients: {len(df)}",
        f"columns: {df.shape[1]} = {len(clinical_cols)} clinical + {len(rna_cols)} mRNA + {len(mutation_cols)} mutation",
        f"mRNA missing cells: {int(rna.isna().sum().sum())}",
        f"mRNA per-gene mean range: {rna.mean().min():.3e} to {rna.mean().max():.3e}",
        f"mRNA per-gene sd median: {rna.std().median():.3f}",
        f"PAM50 counts: {df[PAM50_COL].value_counts().to_dict()}",
        f"3-gene missing: {df[THREE_GENE_COL].isna().mean():.1%}",
        f"tumor_stage missing: {df['tumor_stage'].isna().mean():.1%}",
        f"alive (overall_survival=1): {int(df['overall_survival'].eq(1).sum())}",
        f"dead (overall_survival=0): {int(df['overall_survival'].eq(0).sum())}",
        f"died of disease: {int(df['death_from_cancer'].eq('Died of Disease').sum())}",
        f"died of other causes: {int(df['death_from_cancer'].eq('Died of Other Causes').sum())}",
        f"median follow-up months: {df['overall_survival_months'].median():.1f}",
        "top mutated panel genes: " + ", ".join(f"{g} {p:.1%}" for g, p in top.items()),
        "no copy-number matrix is in this file; IntClust was originally defined from copy number",
        "expression was z-scored on the full cohort before release, so later cross-validation is slightly optimistic",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "data_profile.txt").write_text(text)
    print(text)
    return text


def main() -> None:
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df = load()
    clinical_cols, rna_cols, mutation_cols = column_groups(df)
    print(f"loaded {df.shape[0]} rows × {df.shape[1]} columns")
    plot_schema(len(df), len(clinical_cols), len(rna_cols), len(mutation_cols))
    plot_missingness(df, clinical_cols)
    plot_subtype_counts(df)
    plot_clinical_distributions(df)
    plot_outcomes(df)
    plot_kaplan_meier(df)
    plot_receptors_and_treatment(df)
    plot_mutations(df, mutation_cols)
    plot_marker_genes(df)
    plot_correlation(df)
    write_profile(df, clinical_cols, rna_cols, mutation_cols)


if __name__ == "__main__":
    main()
