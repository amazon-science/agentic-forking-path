#!/usr/bin/env python3
"""Gather results from workspace runs and convert to CSV.

Wraps the existing gather_results.py and json_results_to_csv.py scripts.

If a pipeline-generated datasets.json exists (from ``make prepare``), the
dataset entry is injected into gather_results so that the new dataset is
processed without editing the repo-root datasets.json.

Scopes the workspace scan to the run directory's workspaces/ folder so that
only the current run's data is processed (fast, self-contained).
"""

import json
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(SCRIPTS_DIR))

import gather_results
from gather_results import gather_and_extract, write_results
from json_results_to_csv import convert_results
from pipeline_utils import get_run_dir, get_workspaces_dir


def _patch_dataset_instructions(run_dir: Path) -> None:
    """Monkey-patch load_dataset_instructions to include our pipeline dataset."""
    generated = run_dir / "datasets.json"
    if not generated.exists():
        return

    extra_entries = json.loads(generated.read_text(encoding="utf-8"))
    extra_map = {e["id"]: e["input"] for e in extra_entries}

    _orig = gather_results.load_dataset_instructions

    def _patched(path):
        try:
            instructions = _orig(path)
        except FileNotFoundError:
            instructions = {}
        instructions.update(extra_map)
        return instructions

    gather_results.load_dataset_instructions = _patched
    print(f"Injected pipeline dataset(s): {list(extra_map.keys())}")


def main() -> None:
    run_dir = get_run_dir()
    results_json = run_dir / "results.json"
    results_csv = run_dir / "results.csv"

    # Scope workspace scan: prefer run-dir workspaces, fall back to repo root
    workspaces_root = get_workspaces_dir(run_dir)

    # Inject pipeline dataset into gather_results before calling it
    _patch_dataset_instructions(run_dir)

    # Step 1: gather reports + extract metrics -> results.json
    print(f"Gathering results from {workspaces_root} ...")
    results = gather_and_extract(
        REPO_ROOT,
        workspaces_root=workspaces_root,
        results_path=results_json,
    )
    out = write_results(REPO_ROOT, results, results_path=results_json)
    print(f"Wrote JSON results to {out}")

    # Step 2: flatten JSON -> CSV
    print("Converting JSON to CSV ...")
    n = convert_results(results_json, results_csv)
    print(f"Wrote {n} rows to {results_csv}")


if __name__ == "__main__":
    main()
