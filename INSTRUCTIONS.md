# Pipeline Instructions

Follow these steps in order. After each step, verify it succeeded before continuing.
If a step fails, diagnose the error and retry once before stopping to report the issue.

## Step 1: Prepare
Run: `make prepare`
This creates a unique run directory under `runs/` and generates `datasets.json`.
Verify: Check that `.generated/run_id.txt` exists and print the run ID.

## Step 2: Run experiments
Run: `make run`
This launches `inspect eval-set` for each model x persona combination.
This is the longest step -- it runs AI agents in Docker sandboxes.
Verify: Check that workspaces exist in the run directory and contain `final_analysis.py` files.

## Step 3: Collect results
Run: `make collect`
This gathers results from workspaces into `results.json` and `results.csv`.
Verify: Print the number of rows in `results.csv` and confirm it's > 0.

## Step 4: Extract analytic decisions
Run: `make decisions`
This runs a 3-pass LLM pipeline to extract structured analytic decisions from each workspace.
Verify: Check that `decisions_mapped.json` files exist in workspaces.

## Step 5: Generate plots
Run: `make plot`
Verify: List the generated figure files.

## Step 6: Build taxonomy and spec curves
Run: `make taxonomy`
This auto-generates a decision taxonomy and specification curve plots.
Verify: Confirm `decision_taxonomies_generated.json` exists in the run's `figures/` directory.

## Step 7: Curate the taxonomy
Read the file `runs/<run-id>/figures/decision_taxonomies_generated.json`.
The auto-generated taxonomy has machine-readable labels. Rewrite it to be more
human-readable:
- Rename decision point keys from dotted paths (e.g., `data_preparation.missing_data_handling`)
  to readable titles (e.g., "Missing Data Handling")
- Clean up option labels: collapse overly-specific variants, fix casing, remove jargon
- Remove any "Other" buckets that have < 3% of samples
- Keep the same JSON structure but with cleaner labels
- Save the curated version as `runs/<run-id>/figures/decision_taxonomies_curated.json`
Then re-run taxonomy plotting with the curated labels by calling:
`python scripts/pipeline/taxonomy.py`

## Step 8: Meta-analysis summary
Run: `make meta`
Verify: Print the contents of the quantitative summary text file.

## Step 9: Final report
Print a concise summary of the run:
- Run ID and directory
- Number of successful runs per persona
- Overall hypothesis support rate
- Key findings from the meta-analysis
- List of generated figures
