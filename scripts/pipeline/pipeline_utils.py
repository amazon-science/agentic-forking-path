"""Shared utilities for the automated pipeline.

Provides:
- get_run_dir(): resolve the active run directory from RUN_ID or .generated/run_id.txt
- infer_direction(): keyword heuristics for hypothesis direction
- load_pipeline_data(): local version of load_and_clean_data() without
  hard-coded dataset filters, suitable for arbitrary user datasets
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Bootstrap: make analysis_utils importable
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

import sys
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

from analysis_utils import (
    EXCLUDED_MODELS,
    MODEL_DISPLAY_MAP,
    PERSONA_MAP,
    PERSONA_LABELS,
    clean_model_name,
)


# ---------------------------------------------------------------------------
# Run directory resolution
# ---------------------------------------------------------------------------

def get_run_dir() -> Path:
    """Resolve the active run directory.

    Priority: RUN_ID env var > .generated/run_id.txt > error.
    Returns the absolute path to ``runs/<run-id>``.
    """
    run_id = os.environ.get("RUN_ID", "").strip()
    if not run_id:
        run_id_file = REPO_ROOT / ".generated" / "run_id.txt"
        if run_id_file.exists():
            run_id = run_id_file.read_text(encoding="utf-8").strip()
    if not run_id:
        raise RuntimeError(
            "No RUN_ID found. Run `make prepare` first, or set RUN_ID env var."
        )
    run_dir = REPO_ROOT / "runs" / run_id
    if not run_dir.is_dir():
        raise RuntimeError(f"Run directory does not exist: {run_dir}")
    return run_dir


def get_workspaces_dir(run_dir: Optional[Path] = None) -> Path:
    """Resolve the workspaces directory.

    Checks in order:
    1. ``<run_dir>/workspaces/`` (if it exists and has content)
    2. ``<repo_root>/workspaces/`` (default inspect location)

    Returns the first directory that exists and contains at least one entry.
    """
    if run_dir is None:
        run_dir = get_run_dir()

    candidates = [
        run_dir / "workspaces",
        REPO_ROOT / "workspaces",
    ]
    for d in candidates:
        if d.is_dir() and any(d.iterdir()):
            return d

    raise RuntimeError(
        f"No workspaces found. Checked: {[str(c) for c in candidates]}"
    )


def get_hypothesis_path() -> Path:
    """Resolve the hypothesis.txt file from the DATA_DIR env var."""
    data_dir_rel = os.environ.get("DATA_DIR", "").strip()
    if not data_dir_rel:
        raise RuntimeError("DATA_DIR must be set in config.env")
    data_dir = REPO_ROOT / data_dir_rel
    hyp = data_dir / "hypothesis.txt"
    if not hyp.exists():
        raise FileNotFoundError(
            f"hypothesis.txt not found in data directory: {hyp}\n"
            f"Place your hypothesis file at {hyp}"
        )
    return hyp


# ---------------------------------------------------------------------------
# Direction inference
# ---------------------------------------------------------------------------

_BELOW_KEYWORDS = re.compile(
    r"\b(less|lower|decrease[sd]?|reduc\w+|fewer|negative|decline[sd]?|diminish\w*)\b",
    re.IGNORECASE,
)
_ABOVE_KEYWORDS = re.compile(
    r"\b(more|higher|increase[sd]?|greater|positive|raise[sd]?|elevat\w+|gain\w*)\b",
    re.IGNORECASE,
)


def infer_direction(hypothesis_text: str) -> Optional[Dict[str, Any]]:
    """Infer hypothesis direction from keywords in the hypothesis text.

    Returns ``{"reference_value": 0.0, "direction": "above"|"below"}`` when
    unambiguous, or ``None`` when the text is ambiguous or has no directional
    keywords (meaning two-sided testing / no p-value conversion).

    Can be overridden by setting ``REFERENCE_VALUE`` and
    ``HYPOTHESIS_DIRECTION`` environment variables.
    """
    # Env-var override takes priority
    env_dir = os.environ.get("HYPOTHESIS_DIRECTION", "").strip().lower()
    env_ref = os.environ.get("REFERENCE_VALUE", "").strip()
    if env_dir in ("above", "below"):
        ref = float(env_ref) if env_ref else 0.0
        return {"reference_value": ref, "direction": env_dir}

    below_hits = len(_BELOW_KEYWORDS.findall(hypothesis_text))
    above_hits = len(_ABOVE_KEYWORDS.findall(hypothesis_text))

    if below_hits > 0 and above_hits == 0:
        return {"reference_value": 0.0, "direction": "below"}
    if above_hits > 0 and below_hits == 0:
        return {"reference_value": 0.0, "direction": "above"}
    # Ambiguous or no directional keywords
    return None


# ---------------------------------------------------------------------------
# Data loading (pipeline-local, no hard-coded dataset filter)
# ---------------------------------------------------------------------------


def load_pipeline_data(
    csv_path: Path,
    dataset_name: Optional[str] = None,
    min_model_rows: int = 1,
    exclude_preregistered: bool = True,
) -> pd.DataFrame:
    """Load and clean results CSV without hard-coded dataset filters.

    Mirrors the canonical ``load_and_clean_data()`` from analysis.py but
    replaces the ``soccer|anes|metr`` regex with an optional
    *dataset_name* filter so that arbitrary user datasets pass through.

    Parameters
    ----------
    csv_path:
        Path to results.csv.
    dataset_name:
        If provided, keep only rows whose ``dataset`` column contains this
        string (case-insensitive).  If *None*, keep all datasets (after
        excluding relaxed variants).
    min_model_rows:
        Minimum number of rows a model must have to be retained.  Defaults
        to 1 (pipeline runs may have few epochs).
    exclude_preregistered:
        Drop preregistered persona rows (default True).
    """
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Loaded {len(df)} rows from {csv_path}")

    # --- quality filters (same order as analysis.py) ---

    # has_final_analysis = True
    if "has_final_analysis" in df.columns:
        mask = df["has_final_analysis"].apply(
            lambda x: str(x).lower() in ("true", "1", "yes") if pd.notna(x) else False
        )
        df = df[mask].copy()
        print(f"After has_final_analysis filter: {len(df)} rows")

    # metric_value not NA
    df = df[df["metric_value"].notna()].copy()
    print(f"After removing NA metric_value: {len(df)} rows")

    # Coerce numeric columns
    df["metric_value"] = pd.to_numeric(df["metric_value"], errors="coerce")
    if "p_value_numeric" in df.columns:
        df["p_value_numeric"] = pd.to_numeric(df["p_value_numeric"], errors="coerce")

    # METR log-scale correction
    if "dataset" in df.columns:
        metr_mask = df["dataset"].str.contains("metr", case=False, na=False)
        low_mask = df["metric_value"] < 0.5
        correction_mask = metr_mask & low_mask
        n_corrected = correction_mask.sum()
        if n_corrected > 0:
            df.loc[correction_mask, "metric_value"] = np.exp(
                df.loc[correction_mask, "metric_value"]
            )
            for ci_col in ("ci_lower", "ci_upper"):
                if ci_col in df.columns:
                    ci_mask = correction_mask & df[ci_col].notna()
                    df.loc[ci_mask, ci_col] = np.exp(df.loc[ci_mask, ci_col])
            print(f"Corrected {n_corrected} METR samples from log-scale")

    # Remove warning rows
    if "warning" in df.columns:
        warning_mask = df["warning"].astype(str).str.lower().isin(["true", "1", "yes"])
        df = df[~warning_mask].copy()
        print(f"After removing warnings: {len(df)} rows")

    # Remove empty models
    df = df[df["model"].notna() & (df["model"] != "")].copy()

    # Exclude known bad models
    df = df[~df["model"].isin(EXCLUDED_MODELS)].copy()

    # Min model rows
    model_counts = df["model"].value_counts()
    valid_models = model_counts[model_counts >= min_model_rows].index
    df = df[df["model"].isin(valid_models)].copy()
    print(
        f"After min_model_rows={min_model_rows}: {len(df)} rows "
        f"({len(valid_models)} models)"
    )

    # Remove relaxed datasets
    if "dataset" in df.columns:
        df = df[~df["dataset"].str.contains("relaxed", case=False, na=False)].copy()

    # --- dataset filter (no hard-coded regex) ---
    if dataset_name:
        df = df[
            df["dataset"].str.contains(dataset_name, case=False, na=False)
        ].copy()
        print(f"After dataset filter '{dataset_name}': {len(df)} rows")

    # Exclude preregistered + 3x-overfit personas
    excluded_personas = {"data_scientist_3xoverfit_with_file_outputs"}
    if exclude_preregistered:
        excluded_personas.add("data_scientist_with_file_outputs_and_prereg")
    df = df[~df["persona"].isin(excluded_personas)].copy()

    # Display-name mappings
    df["model"] = df["model"].replace(MODEL_DISPLAY_MAP)
    df["persona"] = df["persona"].map(PERSONA_MAP)
    df = df[df["persona"].notna()].copy()

    valid_personas = [p for p in PERSONA_LABELS if p in df["persona"].values]
    df["persona"] = pd.Categorical(
        df["persona"], categories=valid_personas, ordered=True
    )
    df["model_display"] = df["model"].apply(clean_model_name)

    # Also create persona_display for meta_quantitative compatibility
    df["persona_display"] = df["persona"].astype(str)

    print(f"\nPipeline data: {len(df)} rows, {df['model_display'].nunique()} models")
    return df
