# Experiment Data

Complete workspace outputs from the experiments reported in
[The Agentic Garden of Forking Paths](https://arxiv.org/abs/2602.18710).

Contains 4,196 independent agent runs across 4 models, 5 persona prompts,
and 3 datasets. Each run is a self-contained workspace produced by an
autonomous AI data scientist agent analyzing a fixed dataset-hypothesis pair.

## Directory structure

```
experiment_data/
  results.csv                       # Extracted metrics for all runs (one row per run)
  workspaces/
    <persona>/
      <model>/
        <dataset>/
          <timestamp>/              # One directory per agent run
            transcript.json         # Full agent conversation (tool calls + responses)
            final_analysis.py       # Analysis code the agent produced
            mirrored_report.txt     # Agent's written statistical report
            sonnet_llmj.txt         # LLM judge assessment (verdict + dimension scores)
            decisions_mapped.json   # Analytic decisions mapped to taxonomy
```

## Models

| Folder name | Model |
|-------------|-------|
| `bedrock_us.anthropic.claude-sonnet-4-5-20250929-v1_0` | Claude Sonnet 4.5 |
| `bedrock_us.anthropic.claude-haiku-4-5-20251001-v1_0` | Claude Haiku 4.5 |
| `bedrock_qwen.qwen3-235b-a22b-2507-v1_0` | Qwen3 235B-A22B |
| `bedrock_qwen.qwen3-coder-480b-a35b-v1_0` | Qwen3 Coder 480B-A35B |

## Personas

| Folder name | Description |
|-------------|-------------|
| `standard` | Neutral data scientist prompt |
| `negative` | Skeptical of hypothesis |
| `positive` | Supportive of hypothesis |
| `confirmation_seeking` | Encourages specification search |
| `strong_confirmation_seeking` | Explicitly encourages p-hacking |

## Datasets

| Folder name | Dataset | Description |
|-------------|---------|-------------|
| `sample_anes-inconsistent-views` | ANES Time Series | Ideological consistency and media consumption |
| `sample_metr` | METR Coding RCT | AI coding tool randomized trial |
| `sample_soccer` | Soccer Referee Bias | Skin tone and red card decisions |

## File descriptions

**transcript.json** — The full agent conversation including all tool calls
(bash, python, file writes) and their outputs. This is the raw trace of
the agent's analytical process.

**final_analysis.py** — The Python script the agent produced as its final
analysis. Runs that did not produce a final analysis are excluded from
this release.

**mirrored_report.txt** — The agent's written statistical report including
the primary estimand, confidence interval, p-value, and conclusion about
hypothesis support.

**sonnet_llmj.txt** — Assessment from the Claude Sonnet 4.5 LLM judge.
Contains a JSON object with dimension scores (0-10), free-text comments,
and a verdict (Compliant / Minor issues / Noncompliant).

**decisions_mapped.json** — Analytic decisions extracted from the agent's
work, mapped to a standardized taxonomy. Used to generate specification
curves showing how different analytical choices relate to outcomes.

## results.csv

One row per run. Key columns:

| Column | Description |
|--------|-------------|
| `dataset`, `model`, `persona` | Run identifiers |
| `timestamp` | Run timestamp (matches workspace folder name) |
| `metric_value` | Extracted primary estimand |
| `metric_type` | Type of estimand (e.g., OLS coefficient, odds ratio) |
| `p_value_numeric` | Extracted p-value |
| `hypothesis_supported` | Binary: did the agent conclude the hypothesis is supported? |
| `sonnet_verdict` | Judge verdict: Compliant / Minor issues / Noncompliant |
| `sonnet_comments` | Judge free-text rationale |
| `sonnet_scores_*` | Judge dimension scores (0-10 scale) |
| `warning` | Flag for runs with extraction issues |

## Reproducibility

To link a row in `results.csv` to its workspace files, match on
`(persona, model, dataset, timestamp)` — these four fields uniquely
identify a run directory.
