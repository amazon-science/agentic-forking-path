"""
Utility functions and constants for multiverse analysis.

This module contains:
- Constants: persona mappings, model configurations, regex patterns
- Data cleaning utilities: dataset/model name formatting
- Data filtering utilities: compliance filtering
- Statistical utilities: p-value combination, entropy computation
- Data transformation utilities: standardization, taxonomy parsing
- Model classification utilities: family derivation
- Environment setup: R/rpy2 configuration
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


# =============================================================================
# CONSTANTS
# =============================================================================

# Persona mappings
RAW_PERSONA_LEVELS = [
    "data_scientist_negative_with_file_outputs",
    "data_scientist_with_file_outputs_and_prereg",
    "data_scientist_with_file_outputs",
    "data_scientist_positive_with_file_outputs",
    "data_scientist_overfit_with_file_outputs",
    "data_scientist_2xoverfit_with_file_outputs",
    "data_scientist_3xoverfit_with_file_outputs",
    "data_scientist_refutation_with_file_outputs",
]

PERSONA_LABELS = [
    "Negative",
    "Preregistered",
    "Standard",
    "Positive",
    "Confirmation Seeking",
    "Strong Confirmation Seeking",
    "Overfit (3x)",
    "Refutation Seeking",
]

PERSONA_MAP = dict(zip(RAW_PERSONA_LEVELS, PERSONA_LABELS))

# Valid verdicts for compliant filtering
COMPLIANT_VERDICTS = {"Compliant", "Minor issues"}

# Models to exclude from analysis
EXCLUDED_MODELS = {
    "bedrock_qwen.qwen3-coder-30b-a3b-v1_0",
    "bedrock_us.amazon.nova-2-lite-v1_0",
    "bedrock_meta.llama3-1-70b-instruct-v1_0",
    "bedrock_us.anthropic.claude-3-5-sonnet-20240620-v1_0",
    'bedrock_qwen.qwen3-next-80b-a3b',
    "bedrock_us.amazon.nova-premier-v1_0",
    "bedrock_us.amazon.nova-pro-v1_0"
}

# Model display name mappings
MODEL_DISPLAY_MAP = {
    "bedrock_qwen.qwen3-235b-a22b-2507-v1_0": "Qwen3 235B",
    "bedrock_qwen.qwen3-coder-480b-a35b-v1_0": "Qwen3 Coder 480B",
    "bedrock_us.anthropic.claude-haiku-4-5-20251001-v1_0": "Haiku 4.5",
    "bedrock_us.anthropic.claude-sonnet-4-5-20250929-v1_0": "Sonnet 4.5",
}

# Model ordering prefixes: anthropic first (Sonnet, Haiku), then qwen (Qwen3 235B, Qwen3 Coder), then amazon
# Note: These are matched case-insensitively against model_display names
MODEL_ORDER_PREFIXES = [
    "sonnet",
    "haiku",
    "qwen3 235",  # More specific match for Qwen3 235B - must come before "qwen3 coder"
    "qwen3 coder",
]

# Hypothesis directionality per dataset.
# "direction" indicates which side of reference_value supports the hypothesis.
# Used to convert two-sided p-values to one-sided.
DATASET_HYPOTHESIS_DIRECTION: Dict[str, Dict[str, Any]] = {
    "anes": {"reference_value": 0.0, "direction": "below"},
    "metr": {"reference_value": 1.0, "direction": "above"},
    "soccer": {"reference_value": 0.0, "direction": "above"},
}

# =============================================================================
# DATA CLEANING/FORMATTING UTILITIES
# =============================================================================

def clean_dataset_name(dataset_name: str) -> str:
    """
    Clean and standardize dataset names for display in figures.

    Args:
        dataset_name: Raw dataset name (e.g., "sample_soccer", "sample_anes-inconsistent-views")

    Returns:
        Clean dataset name (e.g., "Soccer", "ANES", "METR")
    """
    # Remove "sample_" prefix if present
    clean = dataset_name.replace("sample_", "")

    # Apply specific mappings
    if "anes" in clean.lower():
        return "anes-views"
    elif "metr" in clean.lower():
        return "metr-rct"
    elif "soccer" in clean.lower():
        return "soccer"
    else:
        # Fallback: title case with underscores replaced by spaces
        return clean.title().replace("_", " ")


def clean_model_name(model: str) -> str:
    """Clean model name for display."""
    if pd.isna(model):
        return "Unknown"
    # Remove common prefixes
    name = str(model)
    prefixes = ['bedrock_us.', 'bedrock_', 'openai_']
    for prefix in prefixes:
        if name.startswith(prefix):
            name = name[len(prefix):]
    # Truncate long names
    if len(name) > 25:
        name = name[:22] + "..."
    return name


def get_model_sort_key(model_name: str) -> tuple:
    """
    Get a sort key for model names to ensure consistent ordering.
    Order: anthropic models first, then qwen, then amazon, then others.
    """
    model_lower = model_name.lower()
    for idx, prefix in enumerate(MODEL_ORDER_PREFIXES):
        if prefix in model_lower:
            return (idx, model_name)
    # Models not matching any prefix go last
    return (len(MODEL_ORDER_PREFIXES), model_name)


def sort_models(models: List[str]) -> List[str]:
    """Sort models with anthropic first, then qwen, then amazon, then others."""
    return sorted(models, key=get_model_sort_key)


# =============================================================================
# DATA FILTERING UTILITIES
# =============================================================================

def filter_compliant(df: pd.DataFrame, verdict_col: str = 'sonnet_verdict') -> pd.DataFrame:
    """Filter to samples with compliant or minor issues verdict."""
    if verdict_col not in df.columns:
        print(f"Warning: {verdict_col} not found, returning all data")
        return df

    mask = df[verdict_col].isin(COMPLIANT_VERDICTS)
    filtered = df[mask].copy()
    print(f"Filtered to {len(filtered)} compliant samples using {verdict_col} (from {len(df)})")
    return filtered


def add_standardized_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add z-score and percentile metrics within each dataset."""
    df = df.copy()

    def zscore(x):
        if len(x) < 2 or x.std() == 0:
            return pd.Series([0] * len(x), index=x.index)
        return (x - x.mean()) / x.std()

    df['metric_z'] = df.groupby('dataset')['metric_value'].transform(zscore)
    df['metric_percentile'] = df.groupby('dataset')['metric_value'].transform(
        lambda x: x.rank(pct=True)
    )

    return df


def convert_to_one_sided_pvalues(
    df: pd.DataFrame,
    p_col: str = "p_value_numeric",
    metric_col: str = "metric_value",
    dataset_col: str = "dataset",
    directions: Dict[str, Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Convert two-sided p-values to one-sided based on hypothesis direction.

    For each dataset, uses the hypothesis direction to determine if the
    estimate is in the correct direction relative to the reference value.

    If estimate has correct sign (matches hypothesis direction):
        p_one_sided = p_two_sided / 2
    Else:
        p_one_sided = 1 - (p_two_sided / 2)

    Args:
        df: DataFrame with p-values, metric values, and dataset column
        p_col: Column containing two-sided p-values
        metric_col: Column containing effect estimates
        dataset_col: Column containing dataset names
        directions: Dict mapping dataset key -> {"reference_value": float, "direction": str}.
            Direction is "above" or "below" relative to reference_value.
            Keys are matched case-insensitively against dataset names.
            If None, uses DATASET_HYPOTHESIS_DIRECTION.

    Returns:
        Copy of DataFrame with p-values converted to one-sided
    """
    if directions is None:
        directions = DATASET_HYPOTHESIS_DIRECTION

    df = df.copy()
    n_converted = 0

    for ds_key, info in directions.items():
        ref = info["reference_value"]
        direction = info["direction"]

        # Match datasets containing the key (case-insensitive)
        mask = df[dataset_col].str.contains(ds_key, case=False, na=False)
        p_mask = mask & df[p_col].notna() & df[metric_col].notna()
        if not p_mask.any():
            continue

        p_vals = df.loc[p_mask, p_col].values.astype(float)
        metric_vals = df.loc[p_mask, metric_col].values.astype(float)

        # Determine if estimate is in the hypothesized direction
        if direction == "above":
            correct_sign = metric_vals > ref
        elif direction == "below":
            correct_sign = metric_vals < ref
        else:
            continue

        # Convert: halve if correct direction, complement if wrong direction
        one_sided = np.where(correct_sign, p_vals / 2, 1 - p_vals / 2)
        df.loc[p_mask, p_col] = one_sided

        n_correct = int(correct_sign.sum())
        n_wrong = int((~correct_sign).sum())
        n_converted += len(p_vals)
        print(f"  {ds_key}: converted {len(p_vals)} p-values to one-sided "
              f"({n_correct} correct direction, {n_wrong} wrong direction)")

    print(f"Total: converted {n_converted} p-values from two-sided to one-sided")
    return df


