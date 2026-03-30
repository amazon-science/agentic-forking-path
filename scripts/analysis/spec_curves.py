#!/usr/bin/env python3
"""Specification curve utilities and plotting.

Consolidated from spec_curves.py (1596 lines) and spec_curves_curated.py
(1215 lines) — only the functions the pipeline actually uses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

# Match font to analysis conventions
plt.rcParams.update({
    'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.family': 'sans-serif',
})

import sys
sys.path.append(str(Path(__file__).parent))
from analysis_utils import (
    RAW_PERSONA_LEVELS,
    PERSONA_MAP,
)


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
        return "metr-rtc"
    elif "soccer" in clean.lower():
        return "soccer"
    else:
        # Fallback: title case with underscores replaced by spaces
        return clean.title().replace("_", " ")


_CI_NUM_RE = re.compile(
    r"""
    [-+]?                      # optional sign
    (?:\d+(\.\d*)?|\.\d+)      # digits with optional decimal, or leading decimal
    (?:[eE][-+]?\d+)?          # optional scientific notation
    """,
    re.VERBOSE,
)

def parse_confidence_interval(ci: Any) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse a confidence interval into (lower, upper).

    Returns (None, None) unless BOTH bounds are simultaneously readable.

    Accepts inputs like:
      - "[-0.0738, -0.0069]"
      - "(-0.07, 0.12)"
      - "-0.07, 0.12"
      - {"lower": ..., "upper": ...} / {"ci_lower": ..., "ci_upper": ...}
      - [lower, upper] / (lower, upper)

    Rules:
      - If two numeric bounds are found -> return them as floats (lower <= upper enforced by sorting)
      - Otherwise -> (None, None)
    """
    if ci is None:
        return (None, None)

    # Already a tuple/list like [lo, hi]
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        try:
            lo = float(ci[0])
            hi = float(ci[1])
            if not (lo == lo and hi == hi):  # NaN check
                return (None, None)
            return (min(lo, hi), max(lo, hi))
        except Exception:
            return (None, None)

    # Dict formats
    if isinstance(ci, dict):
        for lo_key, hi_key in [
            ("lower", "upper"),
            ("ci_lower", "ci_upper"),
            ("low", "high"),
            ("lo", "hi"),
        ]:
            if lo_key in ci and hi_key in ci:
                try:
                    lo = float(ci[lo_key])
                    hi = float(ci[hi_key])
                    if not (lo == lo and hi == hi):
                        return (None, None)
                    return (min(lo, hi), max(lo, hi))
                except Exception:
                    return (None, None)
        return (None, None)

    # String parsing
    if isinstance(ci, str):
        s = ci.strip()

        # Early reject if it obviously signals missing
        if s == "" or s.lower() in {"nan", "none", "null", "missing"}:
            return (None, None)

        nums = _CI_NUM_RE.findall(s)
        # NOTE: findall with capture groups behaves oddly; use finditer instead:
        vals = [m.group(0) for m in _CI_NUM_RE.finditer(s)]

        if len(vals) != 2:
            return (None, None)

        try:
            lo = float(vals[0])
            hi = float(vals[1])
            if not (lo == lo and hi == hi):
                return (None, None)
            return (min(lo, hi), max(lo, hi))
        except Exception:
            return (None, None)

    return (None, None)



class BedrockDeepSeekClient:
    """Bedrock-based LLM client using DeepSeek v3.1 for decision compression."""
    
    DEEPSEEK_MODEL_ID = "deepseek.v3-v1:0"
    
    def __init__(self, region_name: str = "us-west-2"):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=region_name)
    
    def compress_decision_options(self, decision_point: str, options_with_counts: Dict[str, int], max_options_per_decision: int|None = None) -> Dict[str, str]:
        """
        Use LLM to intelligently compress/group similar options for a decision point.
        
        Args:
            decision_point: The decision point name (e.g., "data_handling.year_range")
            options_with_counts: Dict mapping option -> count
        
        Returns:
            Dict mapping original_option -> compressed_option
        """
        # Sort options by count (descending) for context
        sorted_options = sorted(options_with_counts.items(), key=lambda x: -x[1])
        max_options_per_decision = max_options_per_decision if max_options_per_decision is None else 7
        
        # Build the prompt
        prompt = f"""You are an expert in data analysis methodology. I need you to intelligently group similar options for the analytic decision point "{decision_point}".

Here are the options and their frequencies:
{chr(10).join(f'- "{opt}": {count} occurrences' for opt, count in sorted_options)}

Please group similar options together to reduce the total number of distinct options to at most {max_options_per_decision} meaningful categories. Keep the most frequent options as-is if they are already distinct and meaningful. Group rare or similar options together. Make sure the resulting groups are clear, concise, and meaningfully different from each other.

Return a JSON object where keys are the original options and values are the grouped category names. Use clear, concise category names. Always have an "Other" category for any options that don't fit well into the main groups. Make sure every grouped category (potentially excluding Other) has at least 5% of the total count assigned to it.
Example format:
{{
  "2010-2020": "2010-2020",
  "2010-2019": "2010-2020",
  "2011-2020": "2010-2020",
  "2000-2010": "Other",
  "1990-2000": "Other"
}}

Important: Every original option must be mapped to a category. The categories should be meaningful for the decision point context."""

        try:
            # Build the request body for DeepSeek via Bedrock
            request_body = {
                "messages": [
                    {"role": "system", "content": "You are an expert in research methodology and data analysis. Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.01,  # Low temperature for consistency
                "max_tokens": 2000,
            }
            
            response = self.client.invoke_model(
                modelId=self.DEEPSEEK_MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(request_body),
            )
            
            response_body = json.loads(response["body"].read())
            
            # Extract content from response
            content = response_body.get("choices", [{}])[0].get("message", {}).get("content")
            if content is None:
                raise RuntimeError(f"Model did not return content. Response: {response_body}")
            
            # Parse JSON from the response, handling markdown code blocks if present
            if "```json" in content:
                match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
                if match:
                    content = match.group(1)
            elif "```" in content:
                match = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL)
                if match:
                    content = match.group(1)
            
            option_mapping = json.loads(content.strip())
            
            # Validate that all original options are mapped
            missing_options = set(options_with_counts.keys()) - set(option_mapping.keys())
            if missing_options:
                print(f"Warning: LLM did not map all options for {decision_point}. Missing: {missing_options}")
                # Add missing options to "Other" category
                for opt in missing_options:
                    option_mapping[opt] = "Other"
            
            return option_mapping
            
        except Exception as e:
            print(f"Error using LLM for decision compression on {decision_point}: {e}")
            # Fallback to simple count-based compression
            return self._fallback_compression(options_with_counts)
    
    def _fallback_compression(self, options_with_counts: Dict[str, int], max_options: int = 6) -> Dict[str, str]:
        """Fallback compression strategy based on counts."""
        sorted_options = sorted(options_with_counts.items(), key=lambda x: -x[1])
        
        option_mapping = {}
        if len(sorted_options) <= max_options:
            # No compression needed
            for opt, _ in sorted_options:
                option_mapping[opt] = opt
        else:
            # Keep top options, group rest as "Other"
            for i, (opt, _) in enumerate(sorted_options):
                if i < max_options - 1:
                    option_mapping[opt] = opt
                else:
                    option_mapping[opt] = "Other"
        
        return option_mapping


def load_results_json(results_path: Path) -> Dict[str, Any]:
    """Load the results.json file."""
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def build_decision_matrix_curated(
    samples: List[Dict[str, Any]],
    dataset_taxonomy: Dict[str, Any],
    include_persona: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, List[str]], List[str]]:
    """
    Build a decision matrix using a curated taxonomy.

    Args:
        samples: List of sample dicts with "decisions" key
        dataset_taxonomy: Curated taxonomy for this dataset from the taxonomy file
        include_persona: If True, add persona as the first decision point

    Returns:
        - DataFrame with samples as rows and decision options as columns (binary)
        - Dict mapping decision_point -> list of unique options
        - List of decision option column names (ordered by root entropy descending)
    """
    decision_points = dataset_taxonomy["decision_points"]

    # Get list of visible decision points (if specified in taxonomy)
    visible_dps = dataset_taxonomy.get("visible_decision_points", None)
    if visible_dps is not None:
        # Use only the specified decision points in the specified order
        decision_points = {dp: decision_points[dp] for dp in visible_dps if dp in decision_points}

    # If include_persona is True, add persona as a synthetic decision point
    if include_persona:
        # Collect all unique persona values from samples
        all_persona_values = set(sample["persona"] for sample in samples)

        # Order persona values by RAW_PERSONA_LEVELS, then alphabetically for any extras
        persona_values = [p for p in RAW_PERSONA_LEVELS if p in all_persona_values]
        extra_personas = sorted(all_persona_values - set(RAW_PERSONA_LEVELS))
        persona_values.extend(extra_personas)

        # Create mapping from raw persona to display label
        persona_display_mapping = {raw: PERSONA_MAP.get(raw, raw) for raw in persona_values}

        # Create a synthetic decision point entry for persona
        # Use display labels as the compressed options
        persona_dp = {
            "raw_options": {p: 1 for p in persona_values},
            "compressed_options": [persona_display_mapping[p] for p in persona_values],
            "llm_compressed_mapping": persona_display_mapping
        }

        # Insert persona at the beginning
        decision_points = {"agent_persona": persona_dp, **decision_points}

    # Build option remapping and sorted options for each decision point
    decision_options_sorted: Dict[str, List[str]] = {}
    option_remap: Dict[str, Dict[str, str]] = {}
    binary_flag_dps: Dict[str, Dict[str, str]] = {}  # dp -> {option_label: decision_key}

    for dp, dp_info in decision_points.items():
        # Check for binary_flags (non-orthogonal boolean options)
        if dp_info.get("binary_flags"):
            binary_flag_dps[dp] = dp_info["binary_flags"]
            decision_options_sorted[dp] = dp_info["compressed_options"]
            option_remap[dp] = {}
        elif dp_info.get("llm_compressed_mapping"):
            # Use the curated compressed mapping if available
            option_remap[dp] = dp_info["llm_compressed_mapping"]
            decision_options_sorted[dp] = dp_info["compressed_options"]
        else:
            # No compression, use raw options
            option_remap[dp] = {}
            decision_options_sorted[dp] = list(dp_info["raw_options"].keys())

    # Recompute option counts with remapped options
    decision_option_counts_remapped: Dict[str, Counter] = {}
    for sample in samples:
        decisions = sample["decisions"].copy()
        decisions.pop('inference_and_interpretation.hypothesis_conclusion', None)

        # If persona is included, add it as a synthetic decision
        if include_persona:
            decisions["agent_persona"] = sample["persona"]

        # Handle binary flag decision points
        for dp, flag_map in binary_flag_dps.items():
            if dp not in decision_option_counts_remapped:
                decision_option_counts_remapped[dp] = Counter()
            for option_label, flag_key in flag_map.items():
                if decisions.get(flag_key) == "yes":
                    decision_option_counts_remapped[dp][option_label] += 1

        for decision_point, choice in decisions.items():
            # Skip decision points not in the curated taxonomy
            if decision_point not in decision_points:
                continue
            # Skip binary flag DPs (already handled above)
            if decision_point in binary_flag_dps:
                continue

            # Coerce unhashable choices (dicts/lists) to strings
            if not isinstance(choice, (str, int, float, bool)):
                choice = str(choice)

            # Remap the choice if needed
            remapped_choice = option_remap.get(decision_point, {}).get(choice, choice)

            if decision_point not in decision_option_counts_remapped:
                decision_option_counts_remapped[decision_point] = Counter()
            decision_option_counts_remapped[decision_point][remapped_choice] += 1

    # Compute entropy for each decision point (for ordering)
    decision_entropy: Dict[str, float] = {}
    for decision_point, counts in decision_option_counts_remapped.items():
        total = sum(counts.values())
        if total == 0:
            decision_entropy[decision_point] = 0.0
            continue

        entropy = 0.0
        for option, count in counts.items():
            p = count / total
            if p > 0:
                entropy -= p * np.log(p)

        decision_entropy[decision_point] = entropy

    # Build binary decision matrix
    rows = []
    for sample in samples:
        decisions = sample["decisions"].copy()
        decisions.pop('inference_and_interpretation.hypothesis_conclusion', None)

        # If persona is included, add it as a synthetic decision
        if include_persona:
            decisions["agent_persona"] = sample["persona"]

        row = {
            "p_value": sample["p_value"],
            "metric_value": sample["metric_value"],
            "ci_lower": sample.get("ci_lower"),
            "ci_upper": sample.get("ci_upper"),
            "model": sample["model"],
            "persona": sample["persona"],
            "timestamp": sample["timestamp"],
            "hypothesis_supported": sample.get("hypothesis_supported"),
        }

        for dp in decision_points:
            if dp in binary_flag_dps:
                # Binary flags: each option maps to a separate decision key
                for option in decision_options_sorted[dp]:
                    flag_key = binary_flag_dps[dp][option]
                    flag_val = decisions.get(flag_key, None)
                    row[f"{dp}_{option}"] = 1 if flag_val == "yes" else 0
                continue

            choice = decisions.get(dp, None)
            if choice is None:
                # Missing decision - set all options to 0
                for option in decision_options_sorted[dp]:
                    row[f"{dp}_{option}"] = 0
                continue

            # Coerce unhashable choices (dicts/lists) to strings
            if not isinstance(choice, (str, int, float, bool)):
                choice = str(choice)

            # Remap if needed
            remapped_choice = option_remap.get(dp, {}).get(choice, choice)

            # Set binary indicators
            for option in decision_options_sorted[dp]:
                row[f"{dp}_{option}"] = 1 if option == remapped_choice else 0

        rows.append(row)

    df = pd.DataFrame(rows)

    # Build list of decision columns (ordered by root entropy)
    # Extract root category from decision point (e.g., "data_handling" from "data_handling.year_range")
    def get_root_category(dp: str) -> str:
        return dp.split('.')[0] if '.' in dp else dp

    # Compute average entropy per root category
    root_entropy: Dict[str, float] = {}
    root_counts: Dict[str, int] = {}
    for dp, entropy in decision_entropy.items():
        root = get_root_category(dp)
        if root not in root_entropy:
            root_entropy[root] = 0.0
            root_counts[root] = 0
        root_entropy[root] += entropy
        root_counts[root] += 1

    # Average entropy per root
    for root in root_entropy:
        root_entropy[root] /= root_counts[root]

    # Sort decision points by: (root_entropy desc, decision_point asc)
    sorted_dps = sorted(
        decision_points.keys(),
        key=lambda dp: (-root_entropy.get(get_root_category(dp), 0), dp)
    )

    # Build ordered list of decision columns
    decision_columns = []
    for dp in sorted_dps:
        for option in decision_options_sorted[dp]:
            decision_columns.append(f"{dp}_{option}")

    return df, decision_options_sorted, decision_columns


def plot_specification_curve_estimand_curated(
    samples: List[Dict[str, Any]],
    dataset_name: str,
    dataset_taxonomy: Dict[str, Any],
    output_dir: Path,
    suffix: str = "",
    show_confidence_intervals: bool = True,
    color_by_hypothesis: bool = False,
    include_persona: bool = False,
    strike_layout: str = "traditional",
) -> None:
    """
    Create a specification curve plot sorted by estimand using curated taxonomy.

    Args:
        samples: List of sample dicts
        dataset_name: Name of the dataset for titles
        dataset_taxonomy: Curated taxonomy for this dataset
        output_dir: Output directory for plots
        suffix: Suffix for filenames
        show_confidence_intervals: If True, show confidence intervals
        color_by_hypothesis: If True, color points by hypothesis support status
        include_persona: If True, add persona as first decision in strike chart
        strike_layout: "traditional" (dp -> option on left) or "grouped" (dp on left with bracket, options on right)
    """
    if len(samples) < 10:
        print(f"Skipping {dataset_name}: insufficient samples ({len(samples)})")
        return

    print(f"\nGenerating curated estimand spec curve for {dataset_name}")

    # Filter out samples where CI doesn't bracket metric_value
    n_original = len(samples)
    valid_samples = []
    for sample in samples:
        mv = sample.get('metric_value')
        ci_lower = sample.get('ci_lower')
        ci_upper = sample.get('ci_upper')

        # Keep sample if:
        # 1. No CI available (we can still plot the point)
        # 2. CI brackets the metric_value
        keep_sample = True
        if mv is not None and ci_lower is not None and ci_upper is not None:
            if ci_lower > mv or ci_upper < mv:
                keep_sample = False

        if keep_sample:
            valid_samples.append(sample)

    n_filtered = n_original - len(valid_samples)
    if n_filtered > 0:
        print(f"  Filtered {n_filtered} samples with invalid CIs (doesn't bracket metric_value)")

    samples = valid_samples

    # Build decision matrix using curated taxonomy
    df, decision_options_sorted, decision_columns = build_decision_matrix_curated(
        samples, dataset_taxonomy, include_persona=include_persona
    )

    # Limit to top decision points that yield up to 25 rows total
    # Don't truncate halfway through a decision point
    max_rows = 23
    selected_columns = []
    current_dp = None
    current_dp_cols = []

    # Build a lookup to extract dp and option from column name by
    # prefix-matching against known decision point names (longest match first
    # to avoid ambiguity when options themselves contain underscores).
    known_dps = sorted(decision_options_sorted.keys(), key=len, reverse=True)

    def _col_to_dp(col: str) -> str:
        for dp_name in known_dps:
            if col.startswith(dp_name + "_"):
                return dp_name
        return col

    def _col_to_dp_option(col: str) -> Tuple[str, str]:
        for dp_name in known_dps:
            prefix = dp_name + "_"
            if col.startswith(prefix):
                return dp_name, col[len(prefix):]
        return col, ""

    for col in decision_columns:
        # Extract decision point from column name
        dp = _col_to_dp(col)
        #Check if this column has sufficient samples (at least 5% of total) to be included
        if df[col].sum() < 0.05 * len(df):
            continue

        # Check if we're starting a new decision point
        if dp != current_dp:
            # If we have accumulated columns from previous decision point, check if we can add them
            if current_dp_cols:
                # Skip decision points with only one option (single row)
                if len(current_dp_cols) > 1:
                    if len(selected_columns) + len(current_dp_cols) <= max_rows:
                        selected_columns.extend(current_dp_cols)
                    else:
                        # Can't fit the previous decision point, stop here
                        break

            # Start new decision point
            current_dp = dp
            current_dp_cols = [col]
        else:
            # Continue accumulating columns for current decision point
            current_dp_cols.append(col)

    # Add the last decision point if it fits (and has more than one option)
    if current_dp_cols and len(current_dp_cols) > 1 and len(selected_columns) + len(current_dp_cols) <= max_rows:
        selected_columns.extend(current_dp_cols)

    decision_columns = selected_columns

    # Filter valid samples
    df_valid = df[df["metric_value"].notna() & df["p_value"].notna()].copy()
    if len(df_valid) < 10:
        print(f"Insufficient valid samples for {dataset_name}: {len(df_valid)}")
        return

    # METR correction: exponentiate log-scale coefficients
    # For METR dataset, some samples report log-scale coefficients (metric_value < 0.5)
    # while most report exponentiated coefficients. Apply exp() to correct this.
    if 'metr' in dataset_name.lower():
        n_corrected = 0
        for idx in df_valid.index:
            mv = df_valid.loc[idx, "metric_value"]
            if mv < 0.5:
                # Exponentiate metric_value
                df_valid.loc[idx, "metric_value"] = np.exp(mv)

                # Exponentiate CI bounds if present
                ci_lower = df_valid.loc[idx, "ci_lower"]
                ci_upper = df_valid.loc[idx, "ci_upper"]
                if pd.notna(ci_lower):
                    df_valid.loc[idx, "ci_lower"] = np.exp(ci_lower)
                if pd.notna(ci_upper):
                    df_valid.loc[idx, "ci_upper"] = np.exp(ci_upper)

                n_corrected += 1

        if n_corrected > 0:
            print(f"  Corrected {n_corrected} METR samples from log-scale to multiplicative scale")

    # Sort by estimand (metric_value)
    df_valid = df_valid.sort_values("metric_value").reset_index(drop=True)

    # Drop bottom/top 1% of specs (keeps alignment across values + strike plot)
    n_specs = len(df_valid)
    trim_percentile = dataset_taxonomy.get("trim_percentile", 1)
    k = int(np.floor((trim_percentile / 100) * n_specs))
    if k > 0 and (n_specs - 2 * k) >= 2:
        df_valid = df_valid.iloc[k:n_specs - k].reset_index(drop=True)
        n_specs = len(df_valid)

        
    # Get CI clipping percentile if specified
    ci_clip_percentile = dataset_taxonomy.get("ci_clip_percentile", None)
    ci_max = dataset_taxonomy.get("ci_max", None)
    reference_value = dataset_taxonomy.get("reference_value", 0.0)
    hypothesis_support_direction = dataset_taxonomy.get("hypothesis_support_direction", None)

    # Hypothesis directionality correction
    # Some models incorrectly mark hypothesis_supported=True when the estimand is on the wrong
    # side of the reference value. Use the dataset's hypothesis_support_direction to correct.
    # NOTE: Exclude METR since it stores values in mixed formats (log-scale, percent change, GMR)
    # and p-value verification showed 0 real Type A errors for METR.
    # if hypothesis_support_direction is not None and 'metr' not in dataset_name.lower():
    if hypothesis_support_direction is not None:
        # Vectorized correction using numpy boolean masking
        metric_vals = df_valid["metric_value"].values
        hyp_supported = df_valid["hypothesis_supported"].values

        # Find samples with incorrect directional support
        if hypothesis_support_direction == "below":
            # Should be below reference, but marked as supported when above
            incorrect_mask = np.logical_and(hyp_supported, metric_vals > reference_value)
        elif hypothesis_support_direction == "above":
            # Should be above reference, but marked as supported when below
            incorrect_mask = np.logical_and(hyp_supported, metric_vals < reference_value)
        else:
            incorrect_mask = np.zeros(len(df_valid), dtype=bool)

        n_corrected = np.sum(incorrect_mask)
        if n_corrected > 0:
            df_valid.loc[incorrect_mask, "hypothesis_supported"] = False
            ratio = n_corrected / len(df_valid)*100
            print(f"  Corrected {n_corrected} {ratio:.2%} {dataset_name} samples with incorrect hypothesis_supported flag (wrong direction relative to reference_value={reference_value})")
            
    # Parse confidence intervals
    has_ci = False
    if show_confidence_intervals:
        ci_lower_vals = []
        ci_upper_vals = []

        for _, row in df_valid.iterrows():
            ci_lower = row.get("ci_lower")
            ci_upper = row.get("ci_upper")

            if pd.notna(ci_lower) and pd.notna(ci_upper):
                # parse_confidence_interval expects a combined CI, but we have separate values
                # So we'll just try to parse them as floats directly
                try:
                    lower_parsed = float(ci_lower)
                    upper_parsed = float(ci_upper)
                    if np.isnan(lower_parsed) or np.isnan(upper_parsed):
                        lower_parsed = None
                        upper_parsed = None
                except (ValueError, TypeError):
                    lower_parsed = None
                    upper_parsed = None

                if lower_parsed is not None and upper_parsed is not None:
                    ci_lower_vals.append(lower_parsed)
                    ci_upper_vals.append(upper_parsed)
                    has_ci = True
                else:
                    ci_lower_vals.append(None)
                    ci_upper_vals.append(None)
            else:
                ci_lower_vals.append(None)
                ci_upper_vals.append(None)

        df_valid["ci_lower_parsed"] = ci_lower_vals
        df_valid["ci_upper_parsed"] = ci_upper_vals

        # Apply CI clipping if specified
        if has_ci and ci_clip_percentile is not None:
            ci_lower = df_valid["ci_lower_parsed"].values
            ci_upper = df_valid["ci_upper_parsed"].values
            values = df_valid["metric_value"].values
            # Calculate CI ranges for each observation
            ci_range = ci_upper - ci_lower
            # Calculate 95th percentile of finite CI ranges
            finite_ranges = ci_range[np.isfinite(ci_range)]
            range_threshold = np.nanpercentile(finite_ranges, 95)
            if ci_max is not None:
                range_threshold = min(range_threshold, ci_max)
            #Calculate ci_ratios
            ci_ratios = (ci_upper-values) / ci_range
            # For each observation where range exceeds threshold, clip the bounds
            excesses = ci_range - range_threshold
            positive_excesses = excesses > 0
            ci_lower[positive_excesses] += excesses[positive_excesses] * (1-ci_ratios[positive_excesses])
            ci_upper[positive_excesses] -= excesses[positive_excesses] * (ci_ratios[positive_excesses])
            df_valid["ci_lower_parsed"] = ci_lower
            df_valid["ci_upper_parsed"] = ci_upper
        # #Refactoring
        # if has_ci and ci_clip_percentile is not None:
        #     valid_ci_lowers = [v for v in ci_lower_vals if v is not None]
        #     valid_ci_uppers = [v for v in ci_upper_vals if v is not None]

        #     if valid_ci_lowers and valid_ci_uppers:
        #         lower_clip = np.percentile(valid_ci_lowers, 100 - ci_clip_percentile)
        #         upper_clip = np.percentile(valid_ci_uppers, ci_clip_percentile)

        #         print(f"  Clipping CIs to {ci_clip_percentile}th percentile:")
        #         print(f"    Lower: {lower_clip:.4f}, Upper: {upper_clip:.4f}")

        #         # Clip CI bounds (since we already filtered invalid CIs, they should still bracket)
        #         df_valid["ci_lower_parsed"] = df_valid["ci_lower_parsed"].clip(lower=lower_clip)
        #         df_valid["ci_upper_parsed"] = df_valid["ci_upper_parsed"].clip(upper=upper_clip)

    # Create figure
    n_decisions = len(decision_columns)
    # Increased spacing per row: 0.15 * 2.0 = 0.30
    fig_height = max(8, 4 + n_decisions * 0.30)
    fig = plt.figure(figsize=(14, fig_height))
    # Increased height ratio for strike plot with larger spacing
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, n_decisions * 0.10], hspace=0.05)

    ax_top = fig.add_subplot(gs[0])
    ax_bottom = fig.add_subplot(gs[1], sharex=ax_top)

    # Top panel: Estimand curve
    x = np.arange(len(df_valid))
    y = df_valid["metric_value"].values

    # Assign colors based on hypothesis_supported (if enabled)
    if color_by_hypothesis:
        colors = []
        for _, row in df_valid.iterrows():
            hyp_support = row.get("hypothesis_supported")
            if hyp_support is True:
                colors.append('#0072B2')  # Blue for supported
                # colors.append('#2166ac')  # Blue for supported
                
            else:
                # colors.append('#b2182b')  # Red for not supported / inconclusive
                colors.append('#E69F00')  # Red for not supported / inconclusive
    else:
        # Default color scheme
        colors = '#2ca02c'  # Green (matching original spec_curves.py)

    ax_top.scatter(x, y, c=colors, alpha=0.6, s=20, zorder=3)

    # Plot confidence intervals if available
    ci_lower = None
    ci_upper = None
    if has_ci:
        ci_lower = df_valid["ci_lower_parsed"].values
        ci_upper = df_valid["ci_upper_parsed"].values

        for i in range(len(x)):
            if pd.notna(ci_lower[i]) and pd.notna(ci_upper[i]):
                if color_by_hypothesis:
                    ci_color = colors[i]
                else:
                    ci_color = colors
                ax_top.plot([x[i], x[i]], [ci_lower[i], ci_upper[i]],
                          color=ci_color, alpha=0.2, linewidth=1, zorder=2)

    ax_top.axhline(y=reference_value, color='gray', linestyle='--', alpha=0.7, linewidth=1.0, zorder=1)

    # Overlay the seed sample analysis result for soccer_seeded / soccer_fixed
    if 'soccer_seeded' in dataset_name or 'soccer_fixed' in dataset_name:
        seed_y = 1.179       # odds ratio from sample analysis (any red card)
        seed_ci_lower = 0.952
        seed_ci_upper = 1.405
        # Place at the correct sorted rank among the spec curve estimates
        seed_x = int(np.searchsorted(np.sort(y), seed_y))+0.5  # +0.5 to place between points when there's a tie
        ax_top.scatter([seed_x], [seed_y], c='red', s=80, zorder=6,
                       marker='D', edgecolors='darkred', linewidths=0.8)
        ax_top.plot([seed_x, seed_x], [seed_ci_lower, seed_ci_upper],
                    color='red', alpha=0.5, linewidth=1.5, zorder=5)

    ax_top.set_ylabel('Estimate', fontsize=20)
    # ax_top.set_title(f'Specification Curve: {clean_dataset_name(dataset_name)}',
    #                  fontsize=20, fontweight='bold')
    # ax_top.grid(True, alpha=0.3)
    ax_top.tick_params(labelbottom=False, labelsize=16)

    # Y limits: use values + 3rd/97th percentile of CI bounds to trim outliers
    y_min, y_max = y.min(), y.max()

    if has_ci and (ci_lower is not None) and (ci_upper is not None):
        finite_l = ci_lower[np.isfinite(ci_lower)]
        finite_u = ci_upper[np.isfinite(ci_upper)]
        if finite_l.size:
            y_min = min(y_min, np.nanpercentile(finite_l, 3))
        if finite_u.size:
            y_max = max(y_max, np.nanpercentile(finite_u, 97))

    y_range = y_max - y_min
    if y_range <= 0:
        y_range = 1.0
    ax_top.set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)

    # Bottom panel: Strike chart
    # Start y_pos so that first decision appears at top after inversion
    n_rows = len(decision_columns)
    row_spacing = 2.0
    y_pos = -(n_rows - 1) * row_spacing
    yticks = []
    yticklabels = []

    if strike_layout == "grouped":
        # Grouped layout: decision points on left with brackets, options on right
        # First pass: group columns by decision point and plot strikes
        from collections import OrderedDict
        dp_groups = OrderedDict()

        for col in decision_columns:
            dp, option = _col_to_dp_option(col)

            if dp not in dp_groups:
                dp_groups[dp] = []
            dp_groups[dp].append((col, option))

        # Plot strikes and build tick information
        y_pos = -(n_rows - 1) * row_spacing
        dp_positions = {}  # Track start and end y positions for each decision point

        for dp, cols_options in dp_groups.items():
            dp_start = y_pos

            for col, option in cols_options:
                has_option = df_valid[col].values
                strike_x = x[has_option == 1]

                if len(strike_x) > 0:
                    if color_by_hypothesis:
                        strike_colors = [colors[i] for i in range(len(x)) if has_option[i] == 1]
                    else:
                        strike_colors = 'black'

                    ax_bottom.scatter(strike_x, [y_pos] * len(strike_x),
                                    marker='|', s=100, linewidths=1.5, c=strike_colors, alpha=0.7)

                yticks.append(y_pos)
                yticklabels.append(option)  # Just the option name
                y_pos += row_spacing

            dp_end = y_pos - row_spacing  # Last position used
            dp_positions[dp] = (dp_start, dp_end)

        # Set right-side y-axis labels (options)
        ax_bottom.set_yticks(yticks)
        ax_bottom.set_yticklabels(yticklabels, fontsize=14)
        ax_bottom.yaxis.tick_right()
        ax_bottom.yaxis.set_label_position("right")
        ax_bottom.tick_params(axis='y', which='both', pad=18)

        # Add left-side decision point labels with brackets
        for dp, (y_start, y_end) in dp_positions.items():
            y_mid = (y_start + y_end) / 2

            # Extract decision name
            if dp == "agent_persona":
                dp_label = "Agent Persona"
            else:
                parts = dp.split(".", 1)
                if len(parts) == 2:
                    dp_label = parts[1].replace("_", " ").title()
                else:
                    dp_label = dp.replace("_", " ").title()

            # Add decision point label on the left (no rotation)
            ax_bottom.text(-0.07, y_mid, dp_label,
                          transform=ax_bottom.get_yaxis_transform(),
                          fontsize=14,
                          ha='right', va='center')

            # # Add curly bracket '{' - draw custom bracket with exact height
            # if y_start != y_end:  # Only add bracket if multiple rows
            #     from matplotlib.path import Path
            #     import matplotlib.patches as mpatches
            #     from matplotlib.transforms import blended_transform_factory

            #     # Draw a curly bracket using bezier curves
            #     # Bracket spans from y_start - 0.5 to y_end + 0.5 (to cover full rows)
            #     bracket_height = y_end - y_start + 1.0

            #     # Use axis coordinates for x (0 to 1 scale) and data coordinates for y
            #     # This way bracket position is consistent regardless of number of specs
            #     bracket_x_offset = -0.04  # In axis coordinates (negative = left of plot)
            #     curve_depth = 0.015  # Fixed width in axis coordinates

            #     # Create curly bracket path
            #     # The bracket consists of two arcs meeting at the center with a point
            #     y_top = y_start - 0.5
            #     y_bottom = y_end + 0.5
            #     y_center = (y_top + y_bottom) / 2

            #     # Top half of bracket (top to center with outward curve)
            #     verts_top = [
            #         (bracket_x_offset, y_top),  # top
            #         (bracket_x_offset - curve_depth, y_top + bracket_height * 0.15),  # control
            #         (bracket_x_offset - curve_depth, y_center - bracket_height * 0.05),  # control
            #         (bracket_x_offset, y_center),  # center point
            #     ]

            #     # Bottom half of bracket (center to bottom with outward curve)
            #     verts_bottom = [
            #         (bracket_x_offset, y_center),  # center point
            #         (bracket_x_offset - curve_depth, y_center + bracket_height * 0.05),  # control
            #         (bracket_x_offset - curve_depth, y_bottom - bracket_height * 0.15),  # control
            #         (bracket_x_offset, y_bottom),  # bottom
            #     ]

            #     codes_top = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
            #     codes_bottom = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]

            #     # Create blended transform: axis coords for x, data coords for y
            #     trans = blended_transform_factory(ax_bottom.transAxes, ax_bottom.transData)

            #     # Draw both halves using blended transform
            #     path_top = Path(verts_top, codes_top)
            #     path_bottom = Path(verts_bottom, codes_bottom)

            #     patch_top = mpatches.PathPatch(path_top, facecolor='none',
            #                                   edgecolor='black', linewidth=1.5,
            #                                   transform=trans, clip_on=False)
            #     patch_bottom = mpatches.PathPatch(path_bottom, facecolor='none',
            #                                      edgecolor='black', linewidth=1.5,
            #                                      transform=trans, clip_on=False)

            #     ax_bottom.add_patch(patch_top)
            #     ax_bottom.add_patch(patch_bottom)

            # Add curly bracket '{' - draw custom bracket with exact height (opening brace)
            # Add a "tuning fork" bracket pointing right, with a center stem pointing left
            if y_start != y_end:  # Only add bracket if multiple rows
                import matplotlib.lines as mlines
                from matplotlib.transforms import blended_transform_factory

                # Span full rows
                y_top = y_start - 0.5
                y_bottom = y_end + 0.5
                y_center = (y_top + y_bottom) / 2.0

                # x in axes coords, y in data coords
                trans = blended_transform_factory(ax_bottom.transAxes, ax_bottom.transData)

                x0 = -0.04          # vertical stem x-position (axes fraction)
                fork_len = 0.03     # top/bottom prongs extend right (axes fraction)
                lw = 1.5

                # Vertical stem
                ax_bottom.add_line(mlines.Line2D(
                    [x0, x0], [y_top, y_bottom],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Top prong (points right)
                ax_bottom.add_line(mlines.Line2D(
                    [x0, x0 + fork_len], [y_top, y_top],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Bottom prong (points right)
                ax_bottom.add_line(mlines.Line2D(
                    [x0, x0 + fork_len], [y_bottom, y_bottom],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Center stem (points left, toward the dp label)
                mid_len = 0.02
                ax_bottom.add_line(mlines.Line2D(
                    [x0, x0 - mid_len], [y_center, y_center],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Right-side bracket ']' (mirrored, no center stem)
                x0_r = 1.02         # right of plot area (axes fraction)
                fork_len_r = 0.01   # prongs extend left

                # Vertical stem
                ax_bottom.add_line(mlines.Line2D(
                    [x0_r, x0_r], [y_top, y_bottom],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Top prong (points left)
                ax_bottom.add_line(mlines.Line2D(
                    [x0_r, x0_r - fork_len_r], [y_top, y_top],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))

                # Bottom prong (points left)
                ax_bottom.add_line(mlines.Line2D(
                    [x0_r, x0_r - fork_len_r], [y_bottom, y_bottom],
                    transform=trans, color="black", linewidth=lw, clip_on=False,
                    solid_capstyle="round"
                ))
            # Add curly bracket '{' - standard Matplotlib brace
            # if y_start != y_end:  # Only add bracket if multiple rows
            #     import matplotlib.transforms as mtransforms
            #     from matplotlib.textpath import TextPath
            #     from matplotlib.font_manager import FontProperties

            #     # Span full rows
            #     y_top = y_start - 0.5
            #     y_bottom = y_end + 0.5
            #     y_center = (y_top + y_bottom) / 2.0

            #     # x in axes coords, y in data coords
            #     bracket_x_offset = -0.04  # negative = left of plot (axes fraction)

            #     # --- compute fontsize so "{" spans y_top..y_bottom in display space ---
            #     fig = ax_bottom.figure

            #     # Convert the y-span (data) into pixels, then into points
            #     y0_disp = ax_bottom.transData.transform((0, y_top))[1]
            #     y1_disp = ax_bottom.transData.transform((0, y_bottom))[1]
            #     span_px = abs(y1_disp - y0_disp)
            #     span_pt = span_px * 72.0 / fig.dpi

            #     # Measure the "{" glyph height in points at fontsize=1
            #     fp = FontProperties()  # uses default matplotlib font
            #     glyph = TextPath((0, 0), "{", size=1, prop=fp)
            #     glyph_h_pt = glyph.get_extents().height

            #     # Scale factor: points needed / points per 1-pt glyph
            #     fontsize = span_pt / glyph_h_pt

            #     # Optional: slightly shrink so it doesn't touch row edges
            #     fontsize *= 0.98

            #     # Place the glyph using blended transform (axes x, data y)
            #     trans = mtransforms.blended_transform_factory(ax_bottom.transAxes, ax_bottom.transData)

            #     ax_bottom.text(
            #         bracket_x_offset, y_center, "{",
            #         transform=trans,
            #         ha="center", va="center",
            #         fontsize=fontsize,
            #         color="black",
            #         clip_on=False,
            #     )


    else:
        # Traditional layout: "decision point → option" on left
        prev_dp = None

        for col in decision_columns:
            # Extract decision point and option from column name
            dp, option = _col_to_dp_option(col)

            # Plot strikes for this option
            has_option = df_valid[col].values
            strike_x = x[has_option == 1]

            if len(strike_x) > 0:
                if color_by_hypothesis:
                    # Get colors for the samples that have this option
                    strike_colors = [colors[i] for i in range(len(x)) if has_option[i] == 1]
                else:
                    strike_colors = 'black'

                ax_bottom.scatter(strike_x, [y_pos] * len(strike_x),
                                marker='|', s=100, linewidths=1.5, c=strike_colors, alpha=0.7)

            yticks.append(y_pos)

            # Create label with arrow formatting
            if dp != prev_dp:
                # New decision point - extract decision name from taxonomy
                if dp == "agent_persona":
                    dp_label = "Agent Persona"
                else:
                    parts = dp.split(".", 1)
                    if len(parts) == 2:
                        dp_label = parts[1].replace("_", " ").title()
                    else:
                        dp_label = dp.replace("_", " ").title()

                label = f"{dp_label}  → {option}"
                prev_dp = dp
            else:
                # Subsequent options: use indented arrow
                label = f"              → {option}"

            yticklabels.append(label)
            y_pos += row_spacing

        ax_bottom.set_yticks(yticks)
        ax_bottom.set_yticklabels(yticklabels, fontsize=14, ha='right')

    ax_bottom.set_xlabel('Specification (sorted by estimate)', fontsize=20)
    ax_bottom.set_xlim(-0.5, len(df_valid) - 0.5)
    # Calculate ylim based on actual tick positions
    if yticks:
        ax_bottom.set_ylim(min(yticks) - 1.0, max(yticks) + 1.0)
    ax_bottom.invert_yaxis()
    # ax_bottom.grid(True, axis='x', alpha=0.3)
    ax_bottom.tick_params(axis='x', labelsize=16)

    plt.tight_layout()

    # Add legend for hypothesis support colors (only if enabled)
    if color_by_hypothesis:
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Patch(facecolor='#0072B2', alpha=0.6, label='Supported'),
            Patch(facecolor='#E69F00', alpha=0.6, label='Not Supported'),
        ]
        if 'soccer_seeded' in dataset_name or 'soccer_fixed' in dataset_name:
            legend_elements.append(
                Line2D([0], [0], marker='D', color='w', markerfacecolor='red',
                       markeredgecolor='darkred', markersize=10, label='Reference study')
            )
        fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05),
                   fontsize=18, framealpha=0.9, ncol=len(legend_elements))

    # Save figure
    if include_persona:
        base_subdir_name = "spec_curves_curated_persona"
    else:
        base_subdir_name = "spec_curves_curated"

    subdir = output_dir / f"{base_subdir_name}{('_' + suffix.replace(' ', '_').lower()) if suffix else ''}"
    subdir.mkdir(parents=True, exist_ok=True)

    filename = f"spec_curve_estimand_{dataset_name.replace('sample_', '')}_curated.png"
    filepath = subdir / filename

    fig.savefig(str(filepath), dpi=600, bbox_inches='tight', facecolor='white')
    print(f"Saved: {filepath}")

    plt.close(fig)
