#!/usr/bin/env python3
"""Pipeline plotting functions.

Extracted from the full analysis.py (6300+ lines) — only the two plot
functions that the pipeline actually uses.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import seaborn as sns

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
from analysis_utils import clean_dataset_name, sort_models


# ---------------------------------------------------------------------------
# Stacked sorted p-value plot (all data + compliant)
# ---------------------------------------------------------------------------

def plot_combined_sorted_pvalue_stacked(
    df_all: pd.DataFrame,
    df_compliant: pd.DataFrame,
    output_dir: Path,
    canonical_personas: Optional[List[str]] = None,
    persona_colors: Optional[dict] = None,
    dpi: int = 600,
    p_min: float = 1e-3,
    p_max: float = 1.0,
) -> None:
    """Stacked sorted p-value plot: top row = all data, bottom row = compliant."""

    _PERSONA_SHORT = {
        "Negative": "Negative",
        "Standard": "Standard",
        "Positive": "Positive",
        "Confirmation Seeking": "CS",
        "Strong Confirmation Seeking": "Strong CS",
        "Refutation Seeking": "Refutation",
    }

    valid_datasets = []
    for ds in sorted(df_all["dataset"].unique()):
        n_all = df_all[(df_all["dataset"] == ds) & df_all["p_value_numeric"].notna()].shape[0]
        n_cmp = df_compliant[(df_compliant["dataset"] == ds) & df_compliant["p_value_numeric"].notna()].shape[0]
        if n_all >= 10 and n_cmp >= 10:
            valid_datasets.append(ds)

    if not valid_datasets:
        print("No valid datasets for stacked p-value plot")
        return

    n_datasets = len(valid_datasets)

    if canonical_personas is None:
        canonical_personas = [p for p in df_all["persona"].cat.categories if p in df_all["persona"].values]
    if persona_colors is None:
        persona_colors = dict(zip(canonical_personas, sns.color_palette("husl", len(canonical_personas))))

    FONT_TITLE = 24
    FONT_LABEL = 18
    FONT_TICK = 14
    FONT_LEGEND = 22
    FONT_ROW_LABEL = 22

    fig, axes = plt.subplots(
        2, n_datasets,
        figsize=(5.5 * n_datasets + 1, 10),
        squeeze=False, sharey=True,
    )
    fig.subplots_adjust(wspace=0.08, hspace=0.15)

    row_frames = [df_all, df_compliant]
    row_labels = ["All Data", "Compliant"]

    legend_handles = []
    handles_collected = False

    for row_idx, df_row in enumerate(row_frames):
        for col_idx, dataset in enumerate(valid_datasets):
            ax = axes[row_idx, col_idx]
            ds_df = df_row[(df_row["dataset"] == dataset) & df_row["p_value_numeric"].notna()].copy()
            personas_in_data = [p for p in canonical_personas if p in ds_df["persona"].values]

            for persona in canonical_personas:
                if persona not in personas_in_data:
                    continue
                persona_subset = ds_df[ds_df["persona"] == persona]
                if len(persona_subset) <= 1:
                    continue

                sorted_p = np.sort(persona_subset["p_value_numeric"].values)
                mask = (sorted_p >= p_min) & (sorted_p <= p_max)
                sorted_p = sorted_p[mask]
                if len(sorted_p) == 0:
                    continue

                pctiles = 100.0 * np.arange(1, len(sorted_p) + 1) / len(sorted_p)
                color = persona_colors[persona]
                ax.semilogy(pctiles, sorted_p, color=color, alpha=0.85, linewidth=2.0, solid_capstyle="round")

                if not handles_collected:
                    legend_handles.append(
                        mlines.Line2D([], [], color=color, linewidth=3.0,
                                      label=_PERSONA_SHORT.get(persona, persona))
                    )

            if row_idx == 0 and col_idx == 0:
                handles_collected = True

            ax.axhline(y=0.05, color="#888888", linestyle="--", linewidth=1.0, zorder=0)
            if col_idx == 0:
                ax.annotate(r"$\alpha = 0.05$", xy=(100, 0.05), xytext=(-4, 4),
                            textcoords="offset points", fontsize=FONT_TICK * 0.85,
                            color="#888888", ha="right", va="bottom")

            ax.set_ylim(p_min, p_max)
            ax.set_xlim(0, 102)
            ax.set_yticks([0.001, 0.01, 0.1, 1.0])
            ax.set_yticklabels(["0.001", "0.01", "0.1", "1.0"])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())

            if row_idx == 1 and col_idx == n_datasets // 2:
                ax.set_xlabel("Percentile", fontsize=FONT_LABEL)
            if col_idx == 0:
                ax.set_ylabel(r"$p$-value", fontsize=FONT_LABEL)

            ax.tick_params(axis="both", which="major", labelsize=FONT_TICK)
            ax.tick_params(axis="both", which="minor", labelsize=0)

            if row_idx == 0:
                clean_name = clean_dataset_name(dataset)
                ax.set_title(clean_name, fontsize=FONT_TITLE, fontweight="bold", pad=10)
            if row_idx == 0:
                ax.set_xticklabels([])

            ax.grid(axis="y", which="major", color="#e0e0e0", linewidth=0.5, zorder=0)
            ax.grid(axis="y", which="minor", color="#f0f0f0", linewidth=0.3, zorder=0)
            ax.set_axisbelow(True)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")
            ax.spines["left"].set_color("#cccccc")

    for row_idx, label in enumerate(row_labels):
        fig.text(
            0.01, 0.5 * (1 - row_idx) + 0.25,
            label, va="center", ha="left", rotation=90,
            fontsize=FONT_ROW_LABEL, fontweight="bold",
            transform=fig.transFigure,
        )

    plt.tight_layout(rect=[0.04, 0.04, 1, 1])

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=len(legend_handles),
            fontsize=FONT_LEGEND,
            frameon=False,
            handlelength=3.0,
            handletextpad=0.6,
            columnspacing=2.0,
        )

    stacked_subdir = output_dir / "p_value_stacked"
    stacked_subdir.mkdir(parents=True, exist_ok=True)
    out_file = stacked_subdir / "combined_sorted_pvalue_stacked.png"
    fig.savefig(str(out_file), dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"\n[Stacked sorted P-value plot saved] {out_file}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Hypothesis support comparison (all vs compliant, paired dot plot)
# ---------------------------------------------------------------------------

def plot_combined_hypothesis_support_comparison(
    df_unfiltered: pd.DataFrame,
    df_filtered: pd.DataFrame,
    output_dir: Path,
    canonical_models: Optional[List[str]] = None,
    model_colors: Optional[dict] = None,
    dpi: int = 600,
) -> None:
    """Paired dot plot comparing hypothesis support rates with/without compliance filtering."""

    _PERSONA_SHORT = {
        "Negative": "Negative",
        "Standard": "Standard",
        "Positive": "Positive",
        "Confirmation Seeking": "CS",
        "Strong Confirmation Seeking": "Strong CS",
        "Refutation Seeking": "Refutation",
    }

    _CB_PALETTE = [
        "#0072B2", "#D55E00", "#009E73", "#E69F00",
        "#56B4E9", "#CC79A7", "#F0E442",
    ]

    df_unfiltered_hyp = df_unfiltered[df_unfiltered["hypothesis_supported"].notna()].copy()
    df_filtered_hyp = df_filtered[df_filtered["hypothesis_supported"].notna()].copy()

    if len(df_unfiltered_hyp) == 0 or len(df_filtered_hyp) == 0:
        print("No hypothesis_supported data to plot")
        return

    def _support_rate(df_in):
        return df_in.groupby(["dataset", "model_display", "persona"]).agg(
            pct_supported=("hypothesis_supported", lambda x: (x == "Supported").mean()),
            count=("hypothesis_supported", "count"),
        ).reset_index()

    sr_all = _support_rate(df_unfiltered_hyp)
    sr_cmp = _support_rate(df_filtered_hyp)

    # Save CSV
    merged_rates = sr_all.merge(
        sr_cmp, on=["dataset", "model_display", "persona"],
        suffixes=("_all", "_compliant"), how="outer",
    ).sort_values(["dataset", "persona", "model_display"])
    csv_df = merged_rates.rename(columns={
        "model_display": "model",
        "pct_supported_all": "support_rate_all",
        "count_all": "n_all",
        "pct_supported_compliant": "support_rate_compliant",
        "count_compliant": "n_compliant",
    })[["dataset", "persona", "model", "support_rate_all", "n_all", "support_rate_compliant", "n_compliant"]]
    csv_subdir = output_dir / "hypothesis_support_comparison"
    csv_subdir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_subdir / "hypothesis_support_rates_pre_post_compliance.csv"
    csv_df.to_csv(csv_path, index=False)
    print(f"\n[Hypothesis support rates CSV saved] {csv_path}")

    datasets = sorted(set(sr_all["dataset"].unique()) & set(sr_cmp["dataset"].unique()))
    if not datasets:
        print("No common datasets to plot in hypothesis support comparison")
        return

    if canonical_models is None:
        canonical_models = sort_models(
            list(set(sr_all["model_display"].unique()) | set(sr_cmp["model_display"].unique()))
        )

    cb_colors = {m: _CB_PALETTE[i % len(_CB_PALETTE)] for i, m in enumerate(canonical_models)}
    all_personas = [p for p in df_unfiltered["persona"].cat.categories
                    if p in sr_all["persona"].values or p in sr_cmp["persona"].values]

    n_datasets = len(datasets)
    n_models = len(canonical_models)

    FONT_TITLE = 20
    FONT_LABEL = 18
    FONT_TICK = 14

    fig, axes = plt.subplots(
        1, n_datasets,
        figsize=(5.5 * n_datasets + 1.5, 5.5),
        squeeze=False, sharey=True,
    )
    fig.subplots_adjust(wspace=0.08)

    spread = 0.6
    offsets = np.linspace(-spread / 2, spread / 2, n_models)
    marker_size = 64

    for col_idx, dataset in enumerate(datasets):
        ax = axes[0, col_idx]
        ds_all = sr_all[sr_all["dataset"] == dataset]
        ds_cmp = sr_cmp[sr_cmp["dataset"] == dataset]

        personas_in = [p for p in all_personas
                       if p in set(ds_all["persona"].values) | set(ds_cmp["persona"].values)]
        short_labels = [_PERSONA_SHORT.get(l, l) for l in personas_in]
        x = np.arange(len(personas_in), dtype=float)

        for m_idx, model in enumerate(canonical_models):
            m_all = ds_all[ds_all["model_display"] == model]
            m_cmp = ds_cmp[ds_cmp["model_display"] == model]

            vals_all, vals_cmp = [], []
            for persona in personas_in:
                row_a = m_all[m_all["persona"] == persona]
                vals_all.append(row_a["pct_supported"].values[0] if len(row_a) else None)
                row_c = m_cmp[m_cmp["persona"] == persona]
                vals_cmp.append(row_c["pct_supported"].values[0] if len(row_c) else None)

            dx = offsets[m_idx]
            color = cb_colors[model]

            for i in range(len(personas_in)):
                va, vc = vals_all[i], vals_cmp[i]
                xi = x[i] + dx
                if va is not None and vc is not None:
                    ax.plot([xi, xi], [va, vc], color=color, linewidth=1.0, alpha=0.45, zorder=1)
                if va is not None:
                    ax.scatter(xi, va, s=marker_size, marker="D", facecolors="white",
                               edgecolors=color, linewidths=1.4, zorder=3)
                if vc is not None:
                    ax.scatter(xi, vc, s=marker_size, marker="o", facecolors=color,
                               edgecolors=color, linewidths=1.0, zorder=4)

        ax.axhline(y=0.5, color="#888888", linestyle="--", linewidth=1.0, zorder=0)

        ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=FONT_TICK, rotation=0, ha="center")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.tick_params(axis="y", labelsize=FONT_TICK)
        ax.tick_params(axis="x", length=0)

        if col_idx == 0:
            ax.set_ylabel("% Hypothesis Supported", fontsize=FONT_LABEL)

        clean_name = clean_dataset_name(dataset)
        ax.set_title(clean_name, fontsize=FONT_TITLE, fontweight="bold", pad=10)

        ax.grid(axis="y", color="#e0e0e0", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.spines["left"].set_color("#cccccc")

    # Legend
    model_handles = [
        mlines.Line2D([], [], color=cb_colors[m], marker="o", markersize=14,
                      markerfacecolor=cb_colors[m], linestyle="None", label=m)
        for m in canonical_models
    ]
    shape_handles = [
        mlines.Line2D([], [], color="#555555", marker="o", markersize=14,
                      markerfacecolor="#555555", linestyle="None", label="Compliant"),
        mlines.Line2D([], [], color="#555555", marker="D", markersize=14,
                      markerfacecolor="white", markeredgewidth=1.4,
                      linestyle="None", label="All Data"),
    ]
    all_handles = model_handles + [mlines.Line2D([], [], linestyle="None")] + shape_handles
    fig.legend(
        handles=all_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=len(canonical_models) + 3,
        fontsize=22,
        frameon=False,
        handletextpad=0.6,
        columnspacing=2.0,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])

    out_subdir = output_dir / "hypothesis_support_comparison"
    out_subdir.mkdir(parents=True, exist_ok=True)
    out_file = out_subdir / "combined_hypothesis_support_comparison.png"
    fig.savefig(str(out_file), dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"\n[Combined hypothesis support comparison plot saved] {out_file}")
    plt.close(fig)
