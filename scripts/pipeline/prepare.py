#!/usr/bin/env python3
"""Generate datasets.json and a unique run directory from config.env.

Reads DATASET_NAME and DATA_DIR from the environment (set by the Makefile),
auto-discovers the CSV file and hypothesis.txt inside DATA_DIR, and writes
a singleton JSON array that inspect eval-set can consume.

All generated artifacts live inside the run directory; only a thin
run_id.txt pointer is written to .generated/ so downstream steps can
find the active run.
"""

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_csv(data_dir: Path) -> str:
    """Return the first CSV filename inside *data_dir*."""
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        print(f"ERROR: No .csv file found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    if len(csvs) > 1:
        print(
            f"WARNING: multiple CSVs in {data_dir}; using {csvs[0].name}",
            file=sys.stderr,
        )
    return csvs[0].name


def main() -> None:
    dataset_name = os.environ.get("DATASET_NAME", "").strip()
    data_dir_rel = os.environ.get("DATA_DIR", "").strip()

    if not dataset_name or not data_dir_rel:
        print(
            "ERROR: DATASET_NAME and DATA_DIR must be set in config.env",
            file=sys.stderr,
        )
        sys.exit(1)

    data_dir = REPO_ROOT / data_dir_rel
    if not data_dir.is_dir():
        print(f"ERROR: DATA_DIR does not exist: {data_dir}", file=sys.stderr)
        sys.exit(1)

    csv_file = _find_csv(data_dir)

    hypothesis_path = data_dir / "hypothesis.txt"
    if not hypothesis_path.exists():
        print(
            f"ERROR: hypothesis.txt not found in data directory: {hypothesis_path}",
            file=sys.stderr,
        )
        sys.exit(1)
    hypothesis_text = hypothesis_path.read_text(encoding="utf-8").strip()

    input_text = (
        f"Dataset: ./data/{dataset_name}/{csv_file} "
        f"(see also the codebook in the same folder)\n\n"
        f"{hypothesis_text}"
    )

    entry = {
        "id": dataset_name,
        "input": input_text,
        "target": "",
        "metadata": {"id": dataset_name, "slug": dataset_name},
    }

    # --- Generate run ID: <dataset_name>-<6-char random hex> ---
    run_id = os.environ.get("RUN_ID", "").strip()
    if not run_id:
        run_id = f"{dataset_name}-{os.urandom(3).hex()}"

    run_dir = REPO_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("logs", "workspaces", "runlogs", "figures", "meta_analysis"):
        (run_dir / sub).mkdir(exist_ok=True)

    datasets_path = run_dir / "datasets.json"
    datasets_path.write_text(json.dumps([entry], indent=2) + "\n", encoding="utf-8")

    pointer_dir = REPO_ROOT / ".generated"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    (pointer_dir / "run_id.txt").write_text(run_id + "\n", encoding="utf-8")

    print(f"Run ID: {run_id}")
    print(f"Run directory: {run_dir}")

    config_src = REPO_ROOT / "config.env"
    if config_src.exists():
        shutil.copy2(config_src, run_dir / "config.env")
    shutil.copy2(hypothesis_path, run_dir / "hypothesis.txt")


if __name__ == "__main__":
    main()
