#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# run_with_claude.sh -- Orchestrate the DS-Multiverse pipeline via Claude Code
#
# This script launches a Claude Code session that runs each pipeline phase
# sequentially, with an interactive taxonomy curation step where Claude
# rewrites the auto-generated taxonomy labels to be more human-readable.
#
# Prerequisites:
#   - claude (Claude Code CLI) installed and authenticated
#   - AWS credentials configured (~/.aws/credentials)
#   - Docker running (for inspect eval-set sandboxes)
#   - config.env configured and data/<name>/hypothesis.txt present
#
# Usage:
#   bash run_with_claude.sh                # full pipeline
#   bash run_with_claude.sh --from collect # resume from collect step
# ============================================================================

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

# Parse --from flag for resuming from a specific step
START_FROM="${1:-}"
if [[ "$START_FROM" == "--from" ]]; then
  START_FROM="${2:-}"
fi

PROMPT=$(cat <<'CLAUDE_PROMPT'
You are orchestrating the DS-Multiverse automated analysis pipeline. This pipeline
runs AI data scientist agents on a dataset+hypothesis, then collects results, extracts
analytic decisions, builds a taxonomy of those decisions, and generates plots and
quantitative summaries.

Execute each step below in order. After each step, verify it succeeded before continuing.
If a step fails, diagnose the error and retry once before stopping to report the issue.

## Step 1: Prepare
Run: make prepare
This creates a unique run directory under runs/ and generates datasets.json.
Verify: Check that .generated/run_id.txt exists and print the run ID.

## Step 2: Run experiments
Run: make run
This launches inspect eval-set for each model x persona combination.
This is the longest step -- it runs AI agents in Docker sandboxes.
Verify: Check that workspaces exist in the run directory and contain final_analysis.py files.

## Step 3: Collect results
Run: make collect
This gathers results from workspaces into results.json and results.csv.
Verify: Print the number of rows in results.csv and confirm it's > 0.

## Step 4: Extract analytic decisions
Run: make decisions
This runs a 3-pass LLM pipeline to extract structured analytic decisions from each workspace.
Verify: Check that decisions_mapped.json files exist in workspaces.

## Step 5: Generate plots
Run: make plot
Verify: List the generated figure files.

## Step 6: Build taxonomy and spec curves
Run: make taxonomy
This auto-generates a decision taxonomy and specification curve plots.
Verify: Confirm decision_taxonomies_generated.json exists.

## Step 7: Curate the taxonomy
Read the file runs/<run-id>/figures/decision_taxonomies_generated.json.
The auto-generated taxonomy has machine-readable labels. Rewrite it to be more
human-readable:
- Rename decision point keys from dotted paths (e.g., "data_preparation.missing_data_handling")
  to readable titles (e.g., "Missing Data Handling")
- Clean up option labels: collapse overly-specific variants, fix casing, remove jargon
- Remove any "Other" buckets that have < 3% of samples
- Keep the same JSON structure but with cleaner labels
- Save the curated version as runs/<run-id>/figures/decision_taxonomies_curated.json
Then re-run taxonomy plotting with the curated labels by calling:
  python scripts/pipeline/taxonomy.py
with the curated taxonomy (edit the script call or do it inline).

## Step 8: Meta-analysis summary
Run: make meta
Verify: Print the contents of the quantitative summary text file.

## Step 9: Final report
Print a concise summary of the run:
- Run ID and directory
- Number of successful runs per persona
- Overall hypothesis support rate
- Key findings from the meta-analysis
- List of generated figures
CLAUDE_PROMPT
)

# If resuming from a specific step, modify the prompt
if [[ -n "$START_FROM" ]]; then
  PROMPT="Resume the pipeline from the '$START_FROM' step. The prepare and run steps have already completed. The run ID is in .generated/run_id.txt. $PROMPT"
fi

echo "============================================"
echo "DS-Multiverse Pipeline -- Claude Code Runner"
echo "============================================"
echo ""
echo "Repo root: $REPO_ROOT"
echo ""
echo "Launching Claude Code session..."
echo ""

cd "$REPO_ROOT"
claude --print "$PROMPT"
