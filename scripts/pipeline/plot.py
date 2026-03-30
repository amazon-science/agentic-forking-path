#!/usr/bin/env python3
"""Generate hypothesis-support and p-value plots from results CSV.

All outputs go into the run directory's figures/ subfolder.
"""

import os
import sys
from pathlib import Path

import seaborn as sns

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import get_run_dir, get_hypothesis_path, infer_direction, load_pipeline_data
from pipeline_plots import (
    plot_combined_sorted_pvalue_stacked,
    plot_combined_hypothesis_support_comparison,
)
from analysis_utils import (
    add_standardized_metrics,
    convert_to_one_sided_pvalues,
    filter_compliant,
    sort_models,
)


def main() -> None:
    run_dir = get_run_dir()
    results_csv = run_dir / "results.csv"
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = os.environ.get("DATASET_NAME", "").strip() or None
    df = load_pipeline_data(results_csv, dataset_name=dataset_name)

    # --- Determine hypothesis direction and convert p-values ---------------
    directions = None
    try:
        hypothesis_path = get_hypothesis_path()
    except (RuntimeError, FileNotFoundError):
        hypothesis_path = None
    if hypothesis_path and dataset_name:
        hyp_text = hypothesis_path.read_text(encoding="utf-8")
        dir_info = infer_direction(hyp_text)
        if dir_info is not None:
            directions = {dataset_name: dir_info}
            print(f"Inferred direction for {dataset_name}: {dir_info}")

    if directions is not None:
        df = convert_to_one_sided_pvalues(df, directions=directions)

    df = add_standardized_metrics(df)

    # Pre-compute consistent model/persona orderings and colours
    canonical_models = sort_models(list(df["model_display"].unique()))
    canonical_personas = [
        p for p in df["persona"].cat.categories if p in df["persona"].values
    ]
    persona_colors = {
        "Negative": "#3B4CC0",
        "Standard": "#BDBDBD",
        "Positive": "#F4A582",
        "Confirmation Seeking": "#D6604D",
        "Strong Confirmation Seeking": "#B2182B",
        "Refutation Seeking": "#1B9E77",
    }
    model_colors = dict(
        zip(canonical_models, sns.color_palette("husl", len(canonical_models)))
    )

    # --- Stacked p-value plot (all data + compliant in one figure) ---------
    compliant_df = filter_compliant(df)

    plot_combined_sorted_pvalue_stacked(
        df_all=df,
        df_compliant=compliant_df,
        output_dir=figures_dir,
        canonical_personas=canonical_personas,
        persona_colors=persona_colors,
    )

    # --- Hypothesis support comparison (all vs compliant) ------------------
    if len(compliant_df) >= 5:
        plot_combined_hypothesis_support_comparison(
            df_unfiltered=df,
            df_filtered=compliant_df,
            output_dir=figures_dir,
            canonical_models=canonical_models,
            model_colors=model_colors,
        )

    print(f"\nPlots written to {figures_dir}")


if __name__ == "__main__":
    main()
