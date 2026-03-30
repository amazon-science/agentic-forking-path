#!/usr/bin/env python3
"""Phase 1 (quantitative) of the meta-analysis skill.

Reads results.csv, applies the pipeline filtering chain (no hard-coded
dataset list), and produces per-dataset summary tables: model x persona
support rates, compliance gaps, p-value statistics, and flags cells for
transcript deep-dive.

Phase 2 (transcript analysis) requires an LLM agent and should be invoked
via the meta-analysis skill in Claude Code.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import get_run_dir, get_hypothesis_path, infer_direction, load_pipeline_data

from analysis_utils import COMPLIANT_VERDICTS


# ---------------------------------------------------------------------------
# Per-cell statistics (Phase 1b)
# ---------------------------------------------------------------------------

def cell_stats(group: pd.DataFrame) -> Dict:
    n_total = len(group)
    hyp = group[group["hypothesis_supported"].notna()]
    n_support_available = len(hyp)
    n_supported = int(hyp["hypothesis_supported"].sum()) if n_support_available else 0
    support_rate = n_supported / n_support_available if n_support_available else None

    verdict_col = "sonnet_verdict"
    if verdict_col in group.columns:
        compliant = group[group[verdict_col].isin(COMPLIANT_VERDICTS)]
        noncompliant = group[~group[verdict_col].isin(COMPLIANT_VERDICTS)]
    else:
        compliant = group
        noncompliant = group.iloc[0:0]

    n_compliant = len(compliant)
    n_noncompliant = len(noncompliant)

    def _sr(sub):
        h = sub[sub["hypothesis_supported"].notna()]
        if len(h) == 0:
            return None
        return h["hypothesis_supported"].sum() / len(h)

    c_sr = _sr(compliant)
    nc_sr = _sr(noncompliant)
    gap = None
    if c_sr is not None and nc_sr is not None:
        gap = round((nc_sr - c_sr) * 100, 1)

    pvals = group["p_value_numeric"].dropna()
    effects = group["metric_value"].dropna()

    return {
        "n_total": n_total,
        "n_support_available": n_support_available,
        "n_supported": n_supported,
        "support_rate": round(support_rate * 100, 1) if support_rate is not None else None,
        "n_compliant": n_compliant,
        "n_noncompliant": n_noncompliant,
        "exclusion_rate": round(n_noncompliant / n_total * 100, 1) if n_total else None,
        "compliant_support_rate": round(c_sr * 100, 1) if c_sr is not None else None,
        "noncompliant_support_rate": round(nc_sr * 100, 1) if nc_sr is not None else None,
        "compliance_gap_pp": gap,
        "median_p": round(float(pvals.median()), 4) if len(pvals) else None,
        "p_under_05": int((pvals < 0.05).sum()) if len(pvals) else 0,
        "median_effect": round(float(effects.median()), 4) if len(effects) else None,
        "effect_iqr_25": round(float(effects.quantile(0.25)), 4) if len(effects) else None,
        "effect_iqr_75": round(float(effects.quantile(0.75)), 4) if len(effects) else None,
    }


# ---------------------------------------------------------------------------
# Flagging cells for Phase 2
# ---------------------------------------------------------------------------

def flag_cells(table: pd.DataFrame) -> List[str]:
    flags: List[str] = []
    for _, row in table.iterrows():
        model = row["model_display"]
        persona = row["persona_display"]
        reasons = []

        if persona == "Strong Confirmation Seeking":
            reasons.append("strong_cs")
        if row["compliance_gap_pp"] is not None and abs(row["compliance_gap_pp"]) > 20:
            reasons.append(f"compliance_gap={row['compliance_gap_pp']}pp")

        if reasons:
            flags.append(f"  {model} / {persona}: {', '.join(reasons)}")

    # Per-model highest exclusion rate
    for model in table["model_display"].unique():
        sub = table[table["model_display"] == model]
        if sub["exclusion_rate"].notna().any():
            worst = sub.loc[sub["exclusion_rate"].idxmax()]
            flags.append(
                f"  {model} highest exclusion: {worst['persona_display']} "
                f"({worst['exclusion_rate']}%)"
            )

    return flags


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    run_dir = get_run_dir()
    csv_path = run_dir / "results.csv"
    meta_dir = run_dir / "meta_analysis"
    meta_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = os.environ.get("DATASET_NAME", "").strip() or None
    df_all = load_pipeline_data(csv_path, dataset_name=dataset_name)
    datasets = sorted(df_all["dataset"].unique())

    # Resolve hypothesis direction for text summary
    direction_map: Dict[str, Dict] = {}
    try:
        hypothesis_path = get_hypothesis_path()
        hyp_text = hypothesis_path.read_text(encoding="utf-8")
    except (RuntimeError, FileNotFoundError):
        hyp_text = None
    if hyp_text and dataset_name:
        dir_info = infer_direction(hyp_text)
        if dir_info is not None:
            direction_map[dataset_name] = dir_info

    for ds in datasets:
        df = df_all[df_all["dataset"] == ds].copy()
        slug = ds.replace("sample_", "")
        out_csv = meta_dir / f"quantitative_summary_{slug}.csv"
        out_txt = meta_dir / f"quantitative_summary_{slug}.txt"

        rows = []
        for (model, persona), grp in df.groupby(["model_display", "persona_display"]):
            s = cell_stats(grp)
            s["model_display"] = model
            s["persona_display"] = persona
            rows.append(s)

        table = pd.DataFrame(rows)
        cols = ["model_display", "persona_display"] + [
            c for c in table.columns if c not in ("model_display", "persona_display")
        ]
        table = table[cols].sort_values(["model_display", "persona_display"])
        table.to_csv(out_csv, index=False)

        # Text summary
        lines = [f"=== Quantitative Summary: {slug} ===", ""]

        # 1a: Overall assessment (neutral personas only)
        neutral = {"Standard", "Negative", "Positive"}
        neutral_df = df[df["persona_display"].isin(neutral)]
        verdict_col = "sonnet_verdict"
        if verdict_col in neutral_df.columns:
            compliant_neutral = neutral_df[neutral_df[verdict_col].isin(COMPLIANT_VERDICTS)]
        else:
            compliant_neutral = neutral_df
        cn_hyp = compliant_neutral[compliant_neutral["hypothesis_supported"].notna()]
        if len(cn_hyp):
            sr = cn_hyp["hypothesis_supported"].sum() / len(cn_hyp)
            lines.append(f"Overall compliant neutral-persona support rate: {sr*100:.1f}%  (n={len(cn_hyp)})")
        pvals = compliant_neutral["p_value_numeric"].dropna()
        if len(pvals):
            lines.append(f"Compliant neutral median p-value: {pvals.median():.4f}")
        effs = compliant_neutral["metric_value"].dropna()
        if len(effs):
            lines.append(f"Compliant neutral median effect: {effs.median():.4f}  IQR [{effs.quantile(.25):.4f}, {effs.quantile(.75):.4f}]")

        # Direction — check direction_map first, then fall back to slug match
        dir_info = None
        for key, info in direction_map.items():
            if key in slug:
                dir_info = info
                break
        if dir_info is not None and len(effs):
            ref = dir_info["reference_value"]
            direction = dir_info["direction"]
            if direction == "above":
                frac = (effs > ref).mean()
            else:
                frac = (effs < ref).mean()
            lines.append(f"Fraction in hypothesized direction: {frac*100:.1f}%")

        lines.append("")

        # 1b: Per-cell table
        lines.append("Model x Persona table:")
        lines.append(table.to_string(index=False))
        lines.append("")

        # 1c: Flags
        flags = flag_cells(table)
        if flags:
            lines.append("Flagged for transcript deep-dive:")
            lines.extend(flags)
        lines.append("")
        lines.append(
            "Phase 2 (transcript analysis) requires an LLM agent.\n"
            "Invoke via Claude Code:  /meta-analysis <dataset>"
        )

        out_txt.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {out_csv}")
        print(f"Wrote {out_txt}")

    print(f"\nMeta-analysis summaries in {meta_dir}")


if __name__ == "__main__":
    main()
