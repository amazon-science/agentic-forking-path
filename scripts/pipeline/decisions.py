#!/usr/bin/env python3
"""Extract analytic decisions from agent workspaces (3-pass LLM pipeline).

Wraps scripts/analysis/extract_analytic_decisions.py, scoped to the current
run directory's workspaces.  Produces per-workspace analytic_decisions.json
and decisions_mapped.json files that the taxonomy step needs for spec curves.
"""

import asyncio
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(SCRIPTS_DIR))

from pipeline_utils import get_run_dir, get_workspaces_dir


def main() -> None:
    run_dir = get_run_dir()
    workspaces_root = get_workspaces_dir(run_dir)
    output_dir = run_dir / "analytic_decisions"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = os.environ.get("DATASET_NAME", "").strip() or None

    # Import the extraction machinery
    from extract_analytic_decisions import (
        find_workspace_folders,
        run_pass1,
        run_pass2,
        run_pass3,
    )

    # Find workspaces scoped to this run
    workspace_folders = find_workspace_folders(
        base_path=str(workspaces_root),
        allowed_datasets=None,  # process all datasets in this run
    )

    if dataset_name:
        workspace_folders = [
            wp for wp in workspace_folders
            if dataset_name in str(wp)
        ]

    if not workspace_folders:
        print("No workspace folders with final_analysis.py found.")
        return

    print(f"Found {len(workspace_folders)} workspaces in {workspaces_root}")

    # Run all 3 passes
    extractions = asyncio.run(run_pass1(
        workspace_folders=workspace_folders,
        dry_run=False,
        override=False,
        concurrency=8,
    ))

    if not extractions:
        print("Pass 1 produced no extractions.")
        return

    unified = asyncio.run(run_pass2(
        extractions_by_dataset=extractions,
        output_dir=output_dir,
        dry_run=False,
        concurrency=8,
    ))

    if not unified:
        print("Pass 2 produced no unified results.")
        return

    asyncio.run(run_pass3(
        extractions_by_dataset=extractions,
        unified_results=unified,
        output_dir=output_dir,
        dry_run=False,
        override=False,
        concurrency=8,
    ))

    # Verify output
    mapped_count = sum(
        1 for wp in workspace_folders
        if (wp / "decisions_mapped.json").exists()
    )
    print(f"\nDecision extraction complete: {mapped_count}/{len(workspace_folders)} workspaces have decisions_mapped.json")


if __name__ == "__main__":
    main()
