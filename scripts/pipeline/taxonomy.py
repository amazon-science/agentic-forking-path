#!/usr/bin/env python3
"""Build decision taxonomy CSV and generate specification curve plots.

For pipeline use, this script generates taxonomies on-the-fly using LLM
compression (DeepSeek via Bedrock) so no pre-existing curated taxonomy
file is required.  It auto-selects the most informative decision points
by Shannon entropy and filters out noisy/low-frequency ones.

Falls back to count-based compression if the LLM client is unavailable.
"""

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(SCRIPTS_DIR))

from analysis_utils import EXCLUDED_MODELS, PERSONA_MAP
from spec_curves import (
    load_results_json,
    parse_confidence_interval,
    plot_specification_curve_estimand_curated,
)
from pipeline_utils import get_run_dir, get_workspaces_dir, infer_direction


# ---------------------------------------------------------------------------
# Pipeline-local spec-curve extraction — reads decisions_mapped.json from
# workspace directories and joins with metrics from results.json
# ---------------------------------------------------------------------------

def _extract_spec_curve_data_pipeline(
    results: Dict[str, Any],
    workspaces_root: Path,
    dataset_filter: Optional[str] = None,
    exclude_models: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Extract spec curve data by joining results.json metrics with workspace decision files."""
    samples = []

    for dataset_folder, models in results.items():
        if not isinstance(models, dict):
            continue
        if "relaxed" in dataset_folder.lower():
            continue
        if dataset_filter and dataset_filter.lower() not in dataset_folder.lower():
            continue

        for model_name, personas in models.items():
            if not isinstance(personas, dict):
                continue
            if exclude_models and model_name in exclude_models:
                continue

            for persona, timestamps in personas.items():
                if not isinstance(timestamps, dict):
                    continue
                if "prereg" in persona:
                    continue

                for timestamp, payload in timestamps.items():
                    if not isinstance(payload, dict):
                        continue

                    metrics = payload.get("metrics", {})
                    if not isinstance(metrics, dict):
                        continue

                    p_value = metrics.get("p_value")
                    if p_value is None:
                        continue

                    metric_value = metrics.get("metric_value")
                    confidence_interval = metrics.get("confidence_interval", None)
                    ci_lower, ci_upper = parse_confidence_interval(confidence_interval)
                    hypothesis_supported = metrics.get("hypothesis_supported")

                    try:
                        if isinstance(p_value, str):
                            p_clean = p_value.strip().lstrip("≈~<>").strip()
                            p_numeric = float(p_clean)
                        else:
                            p_numeric = float(p_value)
                    except (ValueError, TypeError):
                        continue

                    metric_numeric = None
                    if metric_value is not None:
                        try:
                            if isinstance(metric_value, str):
                                mc = metric_value.strip().lstrip("≈~<>").strip()
                                metric_numeric = float(mc)
                            else:
                                metric_numeric = float(metric_value)
                        except (ValueError, TypeError):
                            metric_numeric = None

                    # Try mapped_decisions from results.json first (legacy),
                    # then fall back to decisions_mapped.json in workspace dir
                    mapped = payload.get("mapped_decisions")
                    if not mapped or not isinstance(mapped, dict):
                        # Look up workspace directory for this sample
                        # Path pattern: workspaces/data_science_benchmark/{persona}/{model}/{dataset}/{timestamp}/
                        dm_path = (
                            workspaces_root / "data_science_benchmark"
                            / persona / model_name / dataset_folder / timestamp
                            / "decisions_mapped.json"
                        )
                        if dm_path.exists():
                            try:
                                raw = json.loads(dm_path.read_text(encoding="utf-8"))
                                # Workspace file has top-level keys like
                                # mapped_decisions, unmapped_decisions, etc.
                                mapped = raw.get("mapped_decisions", raw)
                            except (json.JSONDecodeError, OSError):
                                mapped = None

                    if not mapped or not isinstance(mapped, dict):
                        continue

                    flat_decisions = {}
                    for category, decisions in mapped.items():
                        if not isinstance(decisions, dict):
                            continue
                        for dp, choice in decisions.items():
                            # 2-level nesting: category.dp -> {choice_made, ...}
                            if isinstance(choice, dict) and "choice_made" in choice:
                                flat_decisions[f"{category}.{dp}"] = choice["choice_made"]
                            # 3-level nesting: category.dp -> {sub_dp -> {choice_made, ...}}
                            elif isinstance(choice, dict):
                                for sub_dp, sub_choice in choice.items():
                                    if isinstance(sub_choice, dict) and "choice_made" in sub_choice:
                                        flat_decisions[f"{category}.{sub_dp}"] = sub_choice["choice_made"]
                                    else:
                                        flat_decisions[f"{category}.{sub_dp}"] = sub_choice
                            else:
                                flat_decisions[f"{category}.{dp}"] = choice

                    if not flat_decisions:
                        continue

                    samples.append({
                        "dataset": dataset_folder,
                        "model": model_name,
                        "persona": persona,
                        "timestamp": timestamp,
                        "p_value": p_numeric,
                        "metric_value": metric_numeric,
                        "decisions": flat_decisions,
                        "ci_lower": ci_lower,
                        "ci_upper": ci_upper,
                        "hypothesis_supported": hypothesis_supported,
                    })

    return samples


# ---------------------------------------------------------------------------
# Taxonomy generation (LLM-based or count-based)
# ---------------------------------------------------------------------------

def _shannon_entropy(counts: Counter) -> float:
    """Compute Shannon entropy (base 2) of a Counter."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum(
        (c / total) * math.log2(c / total)
        for c in counts.values() if c > 0
    )


def _count_based_compress(
    options_dict: Dict[str, int],
    max_categories: int = 5,
) -> Dict[str, str]:
    """Compress decision options by frequency, merging rare ones into 'Other'."""
    total = sum(options_dict.values())
    sorted_opts = sorted(options_dict.items(), key=lambda x: -x[1])

    mapping = {}
    kept = 0
    for opt, count in sorted_opts:
        if kept < max_categories and count / total >= 0.05:
            mapping[opt] = opt
            kept += 1
        else:
            mapping[opt] = "Other"
    return mapping


def generate_taxonomy_for_samples(
    samples: List[Dict[str, Any]],
    dataset_name: str,
    max_visible: int = 10,
    max_options: int = 5,
    min_option_freq: float = 0.05,
) -> Dict[str, Any]:
    """Generate an auto-curated taxonomy for a set of samples.

    Filters decision points to those with meaningful variation, ranks by
    Shannon entropy, and compresses options via LLM (falls back to
    count-based).

    Returns a taxonomy dict compatible with
    ``plot_specification_curve_estimand_curated``.
    """
    # Collect raw option counts per decision point
    dp_counts: Dict[str, Counter] = {}
    for sample in samples:
        decisions = sample["decisions"].copy()
        decisions.pop("inference_and_interpretation.hypothesis_conclusion", None)
        for dp, choice in decisions.items():
            # Some choices are dicts/lists — coerce to string for counting
            if not isinstance(choice, (str, int, float, bool)):
                choice = str(choice)
            if dp not in dp_counts:
                dp_counts[dp] = Counter()
            dp_counts[dp][choice] += 1

    n_samples = len(samples)
    print(f"  Raw decision points: {len(dp_counts)}")

    # Filter: keep only DPs with >=2 options each having >=min_option_freq
    informative_dps: Dict[str, Counter] = {}
    for dp, counts in dp_counts.items():
        qualifying = [
            opt for opt, c in counts.items()
            if c / n_samples >= min_option_freq
        ]
        if len(qualifying) >= 2:
            informative_dps[dp] = counts

    print(f"  Informative decision points (>=2 options with >={min_option_freq*100:.0f}% freq): {len(informative_dps)}")

    # Rank by entropy, take top max_visible
    ranked = sorted(
        informative_dps.items(),
        key=lambda x: _shannon_entropy(x[1]),
        reverse=True,
    )
    selected = ranked[:max_visible]
    print(f"  Selected top {len(selected)} by entropy")

    # Try LLM compression, fall back to count-based
    llm_client = None
    try:
        from spec_curves import BedrockDeepSeekClient
        llm_client = BedrockDeepSeekClient()
        print("  Using LLM compression (DeepSeek via Bedrock)")
    except Exception as e:
        print(f"  LLM client unavailable ({e}); using count-based compression")

    decision_points = {}
    visible_order = []

    for dp, counts in selected:
        options_dict = dict(counts)
        visible_order.append(dp)

        if llm_client and len(options_dict) > 3:
            try:
                mapping = llm_client.compress_decision_options(
                    dp, options_dict, max_options
                )
            except Exception as e:
                print(f"  LLM compression failed for {dp}: {e}")
                mapping = _count_based_compress(options_dict, max_options)
        else:
            mapping = _count_based_compress(options_dict, max_options)

        compressed_options = sorted(set(mapping.values()))
        decision_points[dp] = {
            "raw_options": options_dict,
            "total_count": sum(counts.values()),
            "llm_compressed_mapping": mapping,
            "compressed_options": compressed_options,
        }

    taxonomy = {
        "dataset": dataset_name,
        "n_samples": n_samples,
        "visible_decision_points": visible_order,
        "decision_points": decision_points,
    }
    return taxonomy


# ---------------------------------------------------------------------------
# Flat taxonomy CSV (same as before)
# ---------------------------------------------------------------------------

def build_taxonomy_csv(results: dict, output_path: Path, workspaces_root: Path = None) -> pd.DataFrame:
    """Flatten mapped decisions into one row per run."""
    samples = _extract_spec_curve_data_pipeline(
        results,
        workspaces_root=workspaces_root or Path("."),
        exclude_models=EXCLUDED_MODELS,
    )
    rows: List[Dict[str, Any]] = []
    for s in samples:
        row = {
            "dataset": s["dataset"],
            "model": s["model"],
            "persona": PERSONA_MAP.get(s["persona"], s["persona"]),
            "timestamp": s["timestamp"],
            "metric_value": s.get("metric_value"),
            "p_value": s.get("p_value"),
            "hypothesis_supported": s.get("hypothesis_supported"),
        }
        for dp, option in s.get("decisions", {}).items():
            row[dp] = option
        rows.append(row)

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Wrote taxonomy CSV ({len(df)} rows) to {output_path}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    run_dir = get_run_dir()
    results_json = run_dir / "results.json"
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    taxonomy_csv = figures_dir / "decision_taxonomy.csv"

    dataset_name = os.environ.get("DATASET_NAME", "").strip() or None

    workspaces_root = get_workspaces_dir(run_dir)
    results = load_results_json(results_json)

    # 1) Flat CSV of decisions
    build_taxonomy_csv(results, taxonomy_csv, workspaces_root=workspaces_root)

    # 2) Extract samples for spec curves
    all_samples = _extract_spec_curve_data_pipeline(
        results,
        workspaces_root=workspaces_root,
        dataset_filter=dataset_name,
        exclude_models=EXCLUDED_MODELS,
    )
    print(f"\nExtracted {len(all_samples)} samples for spec curves")

    if not all_samples:
        print("No samples with mapped decisions found; skipping spec curve plots.")
        return

    # Apply min-model-rows filter (relaxed for pipeline)
    min_model_rows = 1
    model_counts = Counter(s["model"] for s in all_samples)
    valid_models = {m for m, c in model_counts.items() if c >= min_model_rows}
    all_samples = [s for s in all_samples if s["model"] in valid_models]

    # Group by dataset
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for sample in all_samples:
        ds = sample["dataset"]
        if ds not in groups:
            groups[ds] = []
        groups[ds].append(sample)

    print(f"Datasets: {list(groups.keys())}\n")

    # 3) Generate taxonomy + spec curves for each dataset
    taxonomy_out = {"metadata": {"source": str(results_json)}, "datasets": {}}

    for ds, samples in groups.items():
        print(f"{'='*60}")
        print(f"Generating taxonomy for {ds} ({len(samples)} samples)")
        print(f"{'='*60}")

        ds_taxonomy = generate_taxonomy_for_samples(
            samples, ds,
            max_visible=10,
            max_options=5,
        )
        taxonomy_out["datasets"][ds] = ds_taxonomy

        # Generate spec curve plot
        plot_specification_curve_estimand_curated(
            samples,
            ds,
            ds_taxonomy,
            figures_dir,
            show_confidence_intervals=True,
            include_persona=True,
        )

    # Save generated taxonomy for reference / manual curation
    taxonomy_json = figures_dir / "decision_taxonomies_generated.json"
    taxonomy_json.write_text(
        json.dumps(taxonomy_out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved generated taxonomy to {taxonomy_json}")
    print(f"Spec curve plots written to {figures_dir}")


if __name__ == "__main__":
    main()
