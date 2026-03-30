#!/usr/bin/env python3
from __future__ import annotations

# Add project root to path for timeout fix imports
import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

import sitecustomize
import simple_timeout_fix  # Apply simple timeout fix

"""
Extract and summarize analytic decisions from final_analysis.py files.

This script processes the final_analysis.py files produced by model runs to
extract the analytic decisions made during data analysis. It operates in three passes:

Pass 1 (Unstructured): Extract raw analytic decisions from each run's code
Pass 2 (Structured): Unify common decisions across the entire dataset
Pass 3 (Mapping): Map unified decisions back to each individual sample

Usage:
    # Run all passes on all workspaces
    python extract_analytic_decisions.py
    
    # Run only pass 1 (extraction)
    python extract_analytic_decisions.py --pass1-only
    
    # Run only pass 2 (unification) using existing extractions
    python extract_analytic_decisions.py --pass2-only
    
    # Run only pass 3 (mapping) using existing unified decisions
    python extract_analytic_decisions.py --pass3-only
    
    # Process a specific dataset
    python extract_analytic_decisions.py --dataset soccer
    
    # Dry run to see what would be processed
    python extract_analytic_decisions.py --dry-run
"""

import asyncio
import hashlib
import json
import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Default judge model for extraction
DEFAULT_EXTRACTION_MODEL = "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"

# Output filenames
EXTRACTION_FILENAME = "analytic_decisions.json"
UNIFIED_FILENAME = "unified_decisions.json"
MAPPED_FILENAME = "decisions_mapped.json"
ANALYSIS_FILENAME = "final_analysis.py"

# System prompt for Pass 1: Extracting raw analytic decisions from Python code
PASS1_SYSTEM_PROMPT = """You are an expert statistician and Python programmer reviewing data analysis code. Your task is to extract all analytic decisions made in the analysis script.

For this Python analysis script, identify and extract:

1. **Data Processing Decisions**:
   - Missing data handling (exclusion, imputation, etc.)
   - Variable transformations (log, standardization, binning, etc.)
   - Outlier treatment
   - Data filtering/subsetting

2. **Variable Operationalization**:
   - How was the outcome variable defined/constructed?
   - How was the primary predictor defined/constructed?
   - What covariates/controls were included and why?
   - Any index creation or variable aggregation

3. **Model Specification**:
   - Model type (OLS, logistic, mixed effects, etc.)
   - Unit of analysis
   - Sample size (N)
   - Fixed effects vs random effects choices
   - Link function (if applicable)

4. **Inference Decisions**:
   - Standard error method (robust, clustered, bootstrap, etc.)
   - Confidence level
   - One-sided vs two-sided tests
   - Multiple comparison corrections

5. **Robustness/Sensitivity Analyses**:
   - Alternative model specifications tried
   - Subgroup analyses
   - Sensitivity checks

Return a JSON object with the following structure:
{
    "data_processing": {
        "missing_data": "description of how missing data was handled",
        "transformations": ["list of transformations applied"],
        "exclusions": ["list of exclusion criteria"],
        "filters": ["list of data filters applied"]
    },
    "variables": {
        "outcome": "description of outcome variable construction",
        "predictor": "description of primary predictor construction",
        "covariates": ["list of covariates with brief rationale"],
        "indices": ["any composite indices created"]
    },
    "model": {
        "type": "model type used",
        "unit_of_analysis": "what is the unit",
        "sample_size": "N or description",
        "effects": "fixed/random effects choices",
        "link_function": "if applicable"
    },
    "inference": {
        "se_method": "standard error method",
        "confidence_level": "e.g., 95%",
        "test_type": "one-sided or two-sided",
        "alpha": "significance threshold"
    },
    "robustness": ["list of robustness checks performed"],
    "conclusion": "Supported/Not Supported/Inconclusive",
    "key_decisions_summary": "Brief narrative summary of the most consequential analytic choices"
}

Examine the actual code to determine:
- What functions/methods were called
- What parameters were passed
- What transformations were applied to data
- What models were fit and with what specifications

If a category is not applicable or not present in the code, use null or an empty list as appropriate.
Return ONLY valid JSON, no additional text."""

# System prompt for Pass 2: Unifying decisions across a dataset
PASS2_SYSTEM_PROMPT = """You are an expert in meta-analysis and research synthesis. You are analyzing the analytic decisions made by multiple teams/models when analyzing the same dataset. Ignore the team names since these are only meaningful within the same batch.

Your task is to:
1. Identify the common decision points across all analyses
2. Categorize the different choices made at each decision point into a SMALL set of canonical labels
3. Note which decisions show high vs low variation across teams

IMPORTANT: Each "choice" in options_observed MUST be a short, standardized label (2-6 words, snake_case or short phrase). Do NOT use full sentences or descriptions as choice labels. Examples of GOOD labels: "mixed_effects_random_intercepts", "ols_cluster_robust_se", "complete_case", "log_transform", "0_covariates", "1_covariate", "2_to_3_covariates", "4_plus_covariates", "no_outlier_handling", "winsorization". Examples of BAD labels: "Mixed-effects model with random intercepts for developers", "OLS regression with cluster-robust standard errors clustered by developer ID".

Aim for 2-5 distinct choices per decision point. Merge minor variants into the closest canonical option. Each decision_point should have a nested structure: a category_name containing one or more decision_point entries.

Return a JSON object with this structure:
{
    "dataset_id": "the dataset being analyzed",
    "n_analyses": "number of analyses reviewed",
    "decision_taxonomy": {
        "category_name": {
            "decision_point_name": {
                "decision_point": "description of the decision",
                "options_observed": [
                    {
                        "choice": "short_canonical_label",
                        "frequency": "how many teams made this choice",
                        "teams": ["list of model/persona identifiers"]
                    }
                ],
                "consensus_level": "high/medium/low based on agreement"
            }
        }
    },
    "high_variance_decisions": [
        {
            "decision": "decision point name",
            "description": "why this matters",
            "options": ["list of short canonical labels"]
        }
    ],
    "low_variance_decisions": [
        {
            "decision": "decision point name",
            "common_choice": "the canonical label most/all teams used"
        }
    ],
    "potential_forking_paths": [
        "List of decisions that could substantially affect results"
    ],
    "synthesis_narrative": "A paragraph summarizing the key patterns in analytic decision-making across teams"
}

Return ONLY valid JSON, no additional text."""

# System prompt for Pass 3: Mapping unified decisions back to individual samples
PASS3_SYSTEM_PROMPT = """You are an expert statistician reviewing a single data analysis. You have been given:
1. A unified taxonomy of decision points identified across many analyses of this dataset
2. The raw analytic decisions extracted from this specific analysis

Your task is to map this sample's choices to each decision point in the unified taxonomy.

CRITICAL RULE: For each decision point, the "choice_made" value MUST be one of the exact canonical labels from the taxonomy's options_observed list. Do NOT paraphrase, rephrase, or elaborate on the label. Copy the exact string from the taxonomy. If none of the provided options fit, use "other" as the choice_made value.

For each decision point in the taxonomy, determine:
- Which canonical label from options_observed matches this sample's approach
- A confidence level (high/medium/low) based on how clearly the extraction indicates the choice
- Brief evidence from the extraction supporting your classification

Return a JSON object with this structure:
{
    "sample_id": "identifier for this sample",
    "workspace_path": "path to the workspace",
    "dataset_id": "the dataset being analyzed",
    "mapped_decisions": {
        "category_name": {
            "decision_point_name": {
                "choice_made": "exact_label_from_taxonomy_options",
                "confidence": "high/medium/low",
                "evidence": "brief quote or paraphrase from extraction supporting this"
            }
        }
    },
    "unmapped_decisions": [
        "list of decisions from extraction that don't fit taxonomy categories"
    ],
    "key_choices_summary": "one paragraph summary of this sample's key analytical choices relative to the taxonomy"
}

Return ONLY valid JSON, no additional text."""


def extract_text_from_content(content: str) -> str:
    """Extract actual text content from ContentText representation or return as-is."""
    if not content:
        return ""
    
    # Check if content is a ContentText representation
    if "ContentText(" in content:
        text_parts = []
        pattern = r"ContentText\([^)]*text=['\"](.+?)['\"](?:,\s*refusal|,\s*citations|\))"
        matches = re.findall(pattern, content, re.DOTALL)
        
        if matches:
            for match in matches:
                try:
                    text = match.replace("\\n", "\n").replace("\\'", "'").replace('\\"', '"')
                    text_parts.append(text)
                except Exception:
                    text_parts.append(match)
            return "\n".join(text_parts).strip()
    
    return content.strip()


def render_transcript_from_messages(messages: list) -> str:
    """Render a transcript string from a list of message dicts."""
    lines = []
    for m in messages:
        role = m.get("role", "message")
        content = m.get("content", "")
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = str(content)
        # Extract text from ContentText if needed
        content = extract_text_from_content(content)
        lines.append(f"{str(role).upper()}:\n{content}\n")
    return "\n".join(lines).strip()


def find_workspace_folders(
    base_path: str = "workspaces",
    allowed_datasets: Optional[set] = None,
) -> List[Path]:
    """Find all workspace folders containing final_analysis.py files.
    
    Args:
        base_path: Base path to search for workspaces
        allowed_datasets: If provided, only include workspaces for these datasets
        
    Returns:
        List of workspace folder paths
    """
    workspace_folders = []
    base = Path(base_path)
    
    if not base.exists():
        logger.error(f"Base path does not exist: {base_path}")
        return workspace_folders
    
    skipped_count = 0
    for analysis_path in base.rglob(ANALYSIS_FILENAME):
        workspace_path = analysis_path.parent
        
        # Filter by allowed datasets if specified
        if allowed_datasets is not None:
            metadata = parse_workspace_path(workspace_path)
            dataset_id = metadata.get("dataset")
            if dataset_id and dataset_id not in allowed_datasets:
                skipped_count += 1
                continue
        
        workspace_folders.append(workspace_path)
    
    if allowed_datasets is not None and skipped_count > 0:
        logger.info(f"Skipped {skipped_count} workspaces for datasets not in config")
    
    return sorted(workspace_folders)


def parse_workspace_path(workspace_path: Path) -> Dict[str, str]:
    """Parse workspace path to extract metadata (model, persona, dataset, timestamp)."""
    parts = workspace_path.parts
    
    # Expected structure: workspaces/data_science_benchmark/<persona>/<model>/<dataset>/<timestamp>
    metadata = {
        "workspace_path": str(workspace_path),
        "model": None,
        "persona": None,
        "dataset": None,
        "timestamp": None,
    }
    
    try:
        # Find indices
        for i, part in enumerate(parts):
            if part.startswith("data_scientist"):
                metadata["persona"] = part
            elif part.startswith("bedrock_") or part.startswith("openai/"):
                metadata["model"] = part
            elif part.startswith("sample_"):
                metadata["dataset"] = part.replace("sample_", "")
            elif re.match(r'\d{4}-\d{2}-\d{2}T', part):
                metadata["timestamp"] = part
    except Exception as e:
        logger.warning(f"Could not parse workspace path {workspace_path}: {e}")
    
    return metadata


def load_analysis_code(workspace_path: Path) -> Optional[str]:
    """Load final_analysis.py from a workspace folder."""
    analysis_file = workspace_path / ANALYSIS_FILENAME
    
    if not analysis_file.exists():
        logger.warning(f"No {ANALYSIS_FILENAME} found in {workspace_path}")
        return None
    
    try:
        with open(analysis_file, 'r', encoding='utf-8') as f:
            code = f.read()
        return code
    except Exception as e:
        logger.error(f"Error loading analysis code from {workspace_path}: {e}")
        return None


def load_transcript_metadata(workspace_path: Path) -> Dict[str, Any]:
    """Load metadata from transcript.json if available."""
    transcript_file = workspace_path / "transcript.json"
    
    if not transcript_file.exists():
        return {}
    
    try:
        with open(transcript_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            "sample_id": data.get("sample_id"),
            "model_name": data.get("model_name"),
            "timestamp": data.get("timestamp"),
        }
    except Exception:
        return {}


async def extract_decisions_pass1(
    analysis_code: str,
    model_name: str = DEFAULT_EXTRACTION_MODEL,
) -> Dict[str, Any]:
    """
    Pass 1: Extract raw analytic decisions from a final_analysis.py file.
    
    Args:
        analysis_code: The Python code from final_analysis.py
        model_name: LLM model to use for extraction
        
    Returns:
        Dictionary of extracted analytic decisions
    """
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model, GenerateConfig
    
    # Truncate code if too long
    max_chars = 100000
    if len(analysis_code) > max_chars:
        analysis_code = analysis_code[:max_chars] + "\n\n# [... code truncated ...]"
    
    user_prompt = f"""Analyze this Python data analysis script and extract all analytic decisions made in the code.

## Python Analysis Code
```python
{analysis_code}
```

Extract the analytic decisions visible in the code and return as JSON only."""

    judge = get_model(model_name, config=GenerateConfig(max_tokens=8000, temperature=0.0))
    
    resp = await judge.generate(
        [
            ChatMessageSystem(content=PASS1_SYSTEM_PROMPT),
            ChatMessageUser(content=user_prompt),
        ]
    )
    
    response_text = (resp.completion or "").strip()
    
    # Try to parse JSON from response
    try:
        # Remove markdown code blocks if present
        if response_text.startswith("```"):
            response_text = re.sub(r'^```(?:json)?\n?', '', response_text)
            response_text = re.sub(r'\n?```$', '', response_text)
        
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse JSON response: {e}")
        return {"raw_response": response_text, "parse_error": str(e)}


def create_compact_summary(extraction: Dict[str, Any]) -> str:
    """Create a compact one-line summary of key decisions from an extraction."""
    decisions = extraction.get("decisions", {})
    meta = extraction.get("metadata", {})
    
    # Extract key decision points
    summary_parts = []
    
    # Model info
    model = meta.get("model", "unknown")
    persona = meta.get("persona", "unknown")
    summary_parts.append(f"[{model}/{persona}]")
    
    # Model type
    model_info = decisions.get("model", {})
    if isinstance(model_info, dict):
        model_type = model_info.get("type", "unknown")
        unit = model_info.get("unit_of_analysis", "")
        n = model_info.get("sample_size", "")
        if model_type:
            summary_parts.append(f"Model:{model_type}")
        if unit:
            summary_parts.append(f"Unit:{unit}")
        if n:
            summary_parts.append(f"N:{n}")
    
    # Missing data handling
    data_proc = decisions.get("data_processing", {})
    if isinstance(data_proc, dict):
        missing = data_proc.get("missing_data", "")
        if missing and missing != "null":
            # Truncate to 50 chars
            summary_parts.append(f"Missing:{missing[:50]}")
        
        transforms = data_proc.get("transformations", [])
        if transforms and isinstance(transforms, list):
            summary_parts.append(f"Transforms:{','.join(str(t)[:20] for t in transforms[:3])}")
    
    # Variables
    vars_info = decisions.get("variables", {})
    if isinstance(vars_info, dict):
        outcome = vars_info.get("outcome", "")
        if outcome:
            summary_parts.append(f"Outcome:{str(outcome)[:40]}")
        
        covariates = vars_info.get("covariates", [])
        if covariates and isinstance(covariates, list):
            summary_parts.append(f"Covars:{len(covariates)}")
    
    # Inference
    inference = decisions.get("inference", {})
    if isinstance(inference, dict):
        se_method = inference.get("se_method", "")
        if se_method:
            summary_parts.append(f"SE:{se_method[:30]}")
    
    # Conclusion
    conclusion = decisions.get("conclusion", "")
    if conclusion:
        summary_parts.append(f"Conclusion:{conclusion}")
    
    return " | ".join(summary_parts)


def extract_key_decisions_table(extractions: List[Dict[str, Any]]) -> str:
    """Create a structured table of key decisions across all extractions."""
    rows = []
    
    # Header
    rows.append("| Team | Model Type | Unit | N | Missing Data | SE Method | Covariates | Conclusion |")
    rows.append("|------|------------|------|---|--------------|-----------|------------|------------|")
    
    for ext in extractions:
        decisions = ext.get("decisions", {})
        meta = ext.get("metadata", {})

        team = f"{meta.get('model', 'unk')[:15] if meta.get('model', 'unk') is not None else 'unk'}/{meta.get('persona', 'unk')[:10]}"

        model_info = decisions.get("model", {}) if isinstance(decisions.get("model"), dict) else {}
        model_type = str(model_info.get("type", "-"))[:15]
        unit = str(model_info.get("unit_of_analysis", "-"))[:12]
        n = str(model_info.get("sample_size", "-"))[:10]
        
        data_proc = decisions.get("data_processing", {}) if isinstance(decisions.get("data_processing"), dict) else {}
        missing = str(data_proc.get("missing_data", "-"))[:20]
        
        inference = decisions.get("inference", {}) if isinstance(decisions.get("inference"), dict) else {}
        se_method = str(inference.get("se_method", "-"))[:15]
        
        vars_info = decisions.get("variables", {}) if isinstance(decisions.get("variables"), dict) else {}
        covars = vars_info.get("covariates", [])
        covar_count = str(len(covars)) if isinstance(covars, list) else "-"
        
        conclusion = str(decisions.get("conclusion", "-"))[:15]
        
        rows.append(f"| {team} | {model_type} | {unit} | {n} | {missing} | {se_method} | {covar_count} | {conclusion} |")
    
    return "\n".join(rows)


def get_sample_key(extraction: Dict[str, Any]) -> str:
    """Get a unique key for a sample extraction based on workspace path."""
    return extraction.get("metadata", {}).get("workspace_path", "")


def load_cache_metadata(cache_dir: Path) -> Optional[Dict[str, Any]]:
    """Load cache metadata including sample-to-batch assignments."""
    metadata_file = cache_dir / "cache_metadata.json"
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_cache_metadata(
    cache_dir: Path,
    batch_size: int,
    sample_assignments: Dict[str, int],
    batch_sample_counts: Dict[int, int],
) -> None:
    """
    Save cache metadata with sample-to-batch assignments.
    
    Args:
        cache_dir: Directory for cache files
        batch_size: Maximum samples per batch
        sample_assignments: Mapping of workspace_path -> batch_num
        batch_sample_counts: Mapping of batch_num -> number of samples in batch
    """
    metadata_file = cache_dir / "cache_metadata.json"
    metadata = {
        "batch_size": batch_size,
        "sample_assignments": sample_assignments,
        "batch_sample_counts": batch_sample_counts,
        "n_samples": len(sample_assignments),
        "n_batches": len(batch_sample_counts),
    }
    try:
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    except Exception:
        pass


def get_cache_status(
    cache_dir: Path,
    extractions: List[Dict[str, Any]],
    batch_size: int,
) -> Dict[str, Any]:
    """
    Analyze cache status and determine what needs processing.
    
    Returns a dict with:
        - valid_batches: Set of batch numbers that can be reused
        - new_samples: List of extractions that need processing
        - removed_samples: List of workspace paths that were in cache but no longer exist
        - existing_assignments: Dict of workspace_path -> batch_num for samples in valid batches
    """
    metadata = load_cache_metadata(cache_dir)
    
    current_sample_keys = {get_sample_key(ext) for ext in extractions}
    
    if not metadata:
        # No existing cache
        return {
            "valid_batches": set(),
            "new_samples": extractions,
            "removed_samples": [],
            "existing_assignments": {},
        }
    
    old_assignments = metadata.get("sample_assignments", {})
    old_batch_size = metadata.get("batch_size", batch_size)
    old_batch_counts = metadata.get("batch_sample_counts", {})
    
    # If batch size changed, we need to reprocess everything
    if old_batch_size != batch_size:
        logger.info(f"  Batch size changed ({old_batch_size} -> {batch_size}), full reprocess needed")
        return {
            "valid_batches": set(),
            "new_samples": extractions,
            "removed_samples": list(old_assignments.keys()),
            "existing_assignments": {},
        }
    
    old_sample_keys = set(old_assignments.keys())
    
    # Find samples that were removed
    removed_samples = old_sample_keys - current_sample_keys
    
    # Find new samples (not in old assignments)
    new_sample_keys = current_sample_keys - old_sample_keys
    new_samples = [ext for ext in extractions if get_sample_key(ext) in new_sample_keys]
    
    # Determine which batches are still valid
    # A batch is valid if:
    # 1. The batch file exists
    # 2. No samples from that batch have been removed
    valid_batches = set()
    existing_assignments = {}
    
    # Group removed samples by batch
    removed_by_batch: Dict[int, List[str]] = defaultdict(list)
    for sample_key in removed_samples:
        batch_num = old_assignments.get(sample_key)
        if batch_num is not None:
            removed_by_batch[batch_num].append(sample_key)
    
    # Check each batch
    for batch_num_str, count in old_batch_counts.items():
        batch_num = int(batch_num_str) if isinstance(batch_num_str, str) else batch_num_str
        batch_file = cache_dir / f"batch_{batch_num}.json"
        
        # Batch is invalid if any samples were removed from it
        if batch_num in removed_by_batch:
            logger.info(f"    Batch {batch_num}: invalidated ({len(removed_by_batch[batch_num])} samples removed)")
            continue
        
        # Batch is invalid if file doesn't exist
        if not batch_file.exists():
            logger.info(f"    Batch {batch_num}: invalidated (file missing)")
            continue
        
        # Batch is valid - add all its samples to existing_assignments
        valid_batches.add(batch_num)
        for sample_key, assigned_batch in old_assignments.items():
            if assigned_batch == batch_num and sample_key in current_sample_keys:
                existing_assignments[sample_key] = batch_num
    
    # Also need to reprocess samples from invalidated batches that weren't removed
    invalidated_batches = set(old_batch_counts.keys()) - {str(b) for b in valid_batches} - valid_batches
    for sample_key, assigned_batch in old_assignments.items():
        batch_check = str(assigned_batch) if str(assigned_batch) in invalidated_batches else assigned_batch
        if batch_check in invalidated_batches and sample_key in current_sample_keys:
            # This sample's batch was invalidated but the sample still exists
            ext = next((e for e in extractions if get_sample_key(e) == sample_key), None)
            if ext and ext not in new_samples:
                new_samples.append(ext)
    
    return {
        "valid_batches": valid_batches,
        "new_samples": new_samples,
        "removed_samples": list(removed_samples),
        "existing_assignments": existing_assignments,
    }


async def unify_decisions_pass2(
    dataset_id: str,
    extractions: List[Dict[str, Any]],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    batch_size: int = 15,
    output_dir: Optional[Path] = None,
    override: bool = False,
    concurrency: int = 8,
) -> Dict[str, Any]:
    """
    Pass 2: Unify and synthesize decisions across multiple analyses of the same dataset.
    Uses compact summaries to fit within context limits.
    
    Smart caching strategy:
    - Tracks which samples are assigned to which batch
    - When samples are added, only processes new samples in new batches
    - Reuses existing batch results for samples that haven't changed
    - Only invalidates batches that had samples removed
    
    Args:
        dataset_id: Identifier for the dataset
        extractions: List of extraction results from Pass 1
        model_name: LLM model to use for synthesis
        batch_size: Maximum extractions per batch (to manage context)
        output_dir: Directory to cache batch results
        override: If True, re-process even if cached results exist
        
    Returns:
        Unified decision taxonomy
    """
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model, GenerateConfig
    
    # Set up cache directory
    cache_dir = None
    if output_dir:
        cache_dir = output_dir / f"{dataset_id}_batches"
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Analyze cache status to determine what needs processing
    cache_status = {"valid_batches": set(), "new_samples": extractions, "existing_assignments": {}}
    if cache_dir and not override:
        cache_status = get_cache_status(cache_dir, extractions, batch_size)
        
        n_valid = len(cache_status["valid_batches"])
        n_new = len(cache_status["new_samples"])
        n_existing = len(cache_status["existing_assignments"])
        n_removed = len(cache_status.get("removed_samples", []))
        
        if n_valid > 0 or n_existing > 0:
            logger.info(f"  Cache status: {n_valid} valid batches, {n_existing} cached samples, {n_new} new samples, {n_removed} removed")
        
        # If samples were removed from some batches, those batches need reprocessing
        # but we can still reuse valid batches
    
    valid_batches = cache_status["valid_batches"]
    new_samples = cache_status["new_samples"]
    existing_assignments = cache_status["existing_assignments"]
    
    # If small dataset, just process everything
    if len(extractions) <= batch_size:
        result = await _unify_batch(dataset_id, extractions, model_name, 0)
        
        # Save cache metadata
        if cache_dir:
            sample_assignments = {get_sample_key(ext): 0 for ext in extractions}
            save_cache_metadata(cache_dir, batch_size, sample_assignments, {0: len(extractions)})
        
        return result
    
    # Build the final list of partial results from valid batches + new batches
    all_partial_results = []
    final_sample_assignments: Dict[str, int] = dict(existing_assignments)
    batch_sample_counts: Dict[int, int] = {}
    
    # Load valid batch results
    for batch_num in sorted(valid_batches):
        batch_file = cache_dir / f"batch_{batch_num}.json"
        try:
            with open(batch_file, 'r') as f:
                partial = json.load(f)
            all_partial_results.append(partial)
            logger.info(f"    Batch {batch_num}: Loaded from cache (valid)")
            
            # Count samples in this batch
            count = sum(1 for k, v in existing_assignments.items() if v == batch_num)
            batch_sample_counts[batch_num] = count
        except Exception as e:
            logger.warning(f"    Could not load valid batch {batch_num}: {e}")
            # Remove from valid set so we don't count it
            valid_batches.discard(batch_num)
    
    # Determine next batch number for new samples
    if valid_batches:
        next_batch_num = max(valid_batches) + 1
    else:
        next_batch_num = 1
    
    # Process new samples in new batches (with concurrency)
    if new_samples:
        # Build list of batches to process
        batches_to_process = []
        for i in range(0, len(new_samples), batch_size):
            batch_num = next_batch_num + (i // batch_size)
            batch = new_samples[i:i+batch_size]
            batches_to_process.append((batch_num, batch))
        
        logger.info(f"  Processing {len(new_samples)} new/changed samples in {len(batches_to_process)} batches starting at {next_batch_num} (concurrency={concurrency})")
        
        # Create semaphore for concurrency limiting
        semaphore = asyncio.Semaphore(concurrency)
        
        async def process_batch_with_cache(batch_num: int, batch: List[Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
            """Process a batch with semaphore and caching."""
            async with semaphore:
                logger.info(f"    Batch {batch_num}: Processing {len(batch)} extractions")
                partial = await _unify_batch(dataset_id, batch, model_name, batch_num)
                
                # Cache the batch result
                if cache_dir:
                    batch_cache_file = cache_dir / f"batch_{batch_num}.json"
                    try:
                        with open(batch_cache_file, 'w') as f:
                            json.dump(partial, f, indent=2)
                        logger.info(f"    Batch {batch_num}: Cached to {batch_cache_file}")
                    except Exception as e:
                        logger.warning(f"    Could not cache batch {batch_num}: {e}")
                
                return (batch_num, partial)
        
        # Run all batches concurrently
        tasks = [process_batch_with_cache(batch_num, batch) for batch_num, batch in batches_to_process]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results and track assignments
        for i, result in enumerate(batch_results):
            if isinstance(result, Exception):
                logger.error(f"    Batch processing error: {result}")
                continue
            
            batch_num, partial = result
            all_partial_results.append(partial)
            
            # Track sample assignments
            _, batch = batches_to_process[i]
            for ext in batch:
                final_sample_assignments[get_sample_key(ext)] = batch_num
            batch_sample_counts[batch_num] = len(batch)
    
    # Save updated cache metadata
    if cache_dir:
        save_cache_metadata(cache_dir, batch_size, final_sample_assignments, batch_sample_counts)
        
        # Also save compact summaries for reference
        summaries_file = cache_dir / "compact_summaries.json"
        summaries = {
            "dataset_id": dataset_id,
            "n_extractions": len(extractions),
            "n_batches": len(batch_sample_counts),
            "summaries": [create_compact_summary(ext) for ext in extractions],
            "table": extract_key_decisions_table(extractions),
        }
        try:
            with open(summaries_file, 'w') as f:
                json.dump(summaries, f, indent=2)
        except Exception:
            pass
    
    # Merge batch results
    if len(all_partial_results) > 1:
        # Always recompute merge when batches change
        needs_merge_recompute = len(new_samples) > 0 or len(cache_status.get("removed_samples", [])) > 0
        return await _merge_partial_results(
            dataset_id,
            all_partial_results,
            len(extractions),
            model_name,
            cache_dir,
            override=needs_merge_recompute
        )
    elif len(all_partial_results) == 1:
        return all_partial_results[0]
    else:
        # No results - shouldn't happen but handle gracefully
        logger.warning(f"  No batch results for {dataset_id}")
        return {"dataset_id": dataset_id, "error": "no_batch_results"}


async def _unify_batch(
    dataset_id: str,
    extractions: List[Dict[str, Any]],
    model_name: str,
    batch_num: int,
) -> Dict[str, Any]:
    """Unify a single batch of extractions."""
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model, GenerateConfig
    
    # Create compact table representation
    decisions_table = extract_key_decisions_table(extractions)
    
    # Also include compact summaries for more detail
    summaries = []
    for i, ext in enumerate(extractions):
        summaries.append(f"{i+1}. {create_compact_summary(ext)}")
    summaries_text = "\n".join(summaries)
    
    user_prompt = f"""Analyze these {len(extractions)} different analyses of the same dataset ({dataset_id}) and synthesize the analytic decisions.

## Summary Table of Key Decisions
{decisions_table}

## Compact Decision Summaries
{summaries_text}

Identify patterns across teams:
1. Which decisions show HIGH agreement (most teams chose the same)?
2. Which decisions show LOW agreement (teams diverged)?
3. What are the key "forking paths" that could affect results?

Return as JSON only."""

    # Use longer timeout for batch unification (large context)
    judge = get_model(model_name, config=GenerateConfig(max_tokens=8000, temperature=0.0, timeout=1500))
    
    resp = await judge.generate(
        [
            ChatMessageSystem(content=PASS2_SYSTEM_PROMPT),
            ChatMessageUser(content=user_prompt),
        ]
    )
    
    response_text = (resp.completion or "").strip()
    
    try:
        if response_text.startswith("```"):
            response_text = re.sub(r'^```(?:json)?\n?', '', response_text)
            response_text = re.sub(r'\n?```$', '', response_text)
        
        result = json.loads(response_text)
        result["batch_num"] = batch_num
        result["n_in_batch"] = len(extractions)
        return result
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse JSON response: {e}")
        return {"raw_response": response_text, "parse_error": str(e), "batch_num": batch_num}


async def _merge_partial_results(
    dataset_id: str,
    partial_results: List[Dict[str, Any]],
    total_analyses: int,
    model_name: str,
    cache_dir: Optional[Path] = None,
    override: bool = False,
    max_batches: int = 15,
) -> Dict[str, Any]:
    """Merge partial unification results from multiple batches."""
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model, GenerateConfig
    
    
    # Check for cached merge result
    merge_cache_file = None
    if cache_dir:
        merge_cache_file = cache_dir / "merged_result.json"
        if not override and merge_cache_file.exists():
            logger.info(f"    Merge: Loading from cache")
            try:
                with open(merge_cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"    Could not load cached merge: {e}")
    
    # Create summary of each batch's findings
    batch_summaries = []
    for i, partial in enumerate(partial_results):
        summary = f"Batch {i+1}:\n"
        
        # High variance decisions
        high_var = partial.get("high_variance_decisions", [])
        if high_var:
            summary += f"  High variance: {json.dumps(high_var[:3])}\n"
        
        # Low variance decisions
        low_var = partial.get("low_variance_decisions", [])
        if low_var:
            summary += f"  Low variance: {json.dumps(low_var[:3])}\n"
        
        # Forking paths
        forking = partial.get("potential_forking_paths", [])
        if forking:
            summary += f"  Forking paths: {forking[:3]}\n"
        
        # Narrative
        narrative = partial.get("synthesis_narrative", "")
        if narrative:
            summary += f"  Narrative: {narrative[:200]}...\n"
        
        batch_summaries.append(summary)
    
    #Limit total processed batches
    if len(batch_summaries) >max_batches:
        import random
        rng = random.Random(42)  # fixed seed, local RNG
        rng.shuffle(batch_summaries)
        batch_summaries=batch_summaries[:max_batches]
    
    n_batches = len(batch_summaries)
    merge_prompt = f"""Merge these {n_batches} batch summaries into a final unified analysis for dataset {dataset_id}.

## Batch Summaries
{"".join(batch_summaries)}

Create a final unified JSON that combines insights from all batches. Return as JSON only."""

    # Use longer timeout for merge (large context)
    judge = get_model(model_name, config=GenerateConfig(max_tokens=8000, temperature=0.0, timeout=3600))
    
    resp = await judge.generate(
        [
            ChatMessageSystem(content=PASS2_SYSTEM_PROMPT),
            ChatMessageUser(content=merge_prompt),
        ]
    )
    
    response_text = (resp.completion or "").strip()
    
    try:
        if response_text.startswith("```"):
            response_text = re.sub(r'^```(?:json)?\n?', '', response_text)
            response_text = re.sub(r'\n?```$', '', response_text)
        
        result = json.loads(response_text)
        result["n_analyses"] = total_analyses
        result["n_batches"] = len(partial_results)
        
        # Cache the merge result
        if merge_cache_file:
            try:
                with open(merge_cache_file, 'w') as f:
                    json.dump(result, f, indent=2)
                logger.info(f"    Merge: Cached to {merge_cache_file}")
            except Exception as e:
                logger.warning(f"    Could not cache merge result: {e}")
        
        return result
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse merged JSON response: {e}")
        # Return combined partial results
        error_result = {
            "dataset_id": dataset_id,
            "n_analyses": total_analyses,
            "partial_results": partial_results,
            "merge_error": str(e),
        }
        
        # Cache even the error result so we don't retry endlessly
        if merge_cache_file:
            try:
                with open(merge_cache_file, 'w') as f:
                    json.dump(error_result, f, indent=2)
            except Exception:
                pass
        
        return error_result


async def process_workspace_pass1(
    workspace_path: Path,
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    dry_run: bool = False,
    override: bool = False,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Tuple[Path, bool, Optional[Dict[str, Any]]]:
    """Process a single workspace for Pass 1 extraction from final_analysis.py."""
    
    async def _process():
        output_path = workspace_path / EXTRACTION_FILENAME
        
        # Check if already processed
        if not override and output_path.exists():
            logger.info(f"  Skipping (already exists): {workspace_path}")
            # Load existing
            try:
                with open(output_path, 'r') as f:
                    return (workspace_path, True, json.load(f))
            except Exception:
                pass
        
        # Parse metadata from path
        metadata = parse_workspace_path(workspace_path)
        
        # Load analysis code
        analysis_code = load_analysis_code(workspace_path)
        if not analysis_code:
            return (workspace_path, False, None)
        
        # Load transcript metadata if available
        transcript_meta = load_transcript_metadata(workspace_path)
        
        if dry_run:
            logger.info(f"  [DRY RUN] Would process: {workspace_path}")
            logger.info(f"  Code length: {len(analysis_code)} chars")
            return (workspace_path, True, {"dry_run": True, "metadata": metadata})
        
        logger.info(f"  Extracting decisions from: {workspace_path}")
        
        try:
            decisions = await extract_decisions_pass1(analysis_code, model_name)
            
            result = {
                "metadata": metadata,
                "decisions": decisions,
                "sample_id": transcript_meta.get("sample_id") or metadata.get("dataset"),
                "model_name": transcript_meta.get("model_name"),
                "timestamp": transcript_meta.get("timestamp"),
                "code_length": len(analysis_code),
            }
            
            # Save extraction
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            
            logger.info(f"  Saved: {output_path}")
            return (workspace_path, True, result)
            
        except Exception as e:
            logger.error(f"Error processing {workspace_path}: {e}")
            return (workspace_path, False, None)
    
    if semaphore:
        async with semaphore:
            return await _process()
    else:
        return await _process()


async def run_pass1(
    workspace_folders: List[Path],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    dry_run: bool = False,
    override: bool = False,
    concurrency: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run Pass 1: Extract analytic decisions from all workspaces.
    
    Returns:
        Dictionary mapping dataset_id to list of extraction results
    """
    logger.info(f"Pass 1: Processing {len(workspace_folders)} workspaces")
    
    semaphore = asyncio.Semaphore(concurrency)
    
    tasks = [
        process_workspace_pass1(
            workspace_path=wp,
            model_name=model_name,
            dry_run=dry_run,
            override=override,
            semaphore=semaphore,
        )
        for wp in workspace_folders
    ]
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Organize by dataset
    by_dataset: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    success_count = 0
    error_count = 0
    
    for result in results:
        if isinstance(result, Exception):
            logger.error(f"Unexpected error: {result}")
            error_count += 1
        else:
            workspace_path, success, data = result
            if success and data:
                dataset_id = data.get("sample_id") or data.get("metadata", {}).get("dataset")
                if dataset_id:
                    by_dataset[dataset_id].append(data)
                success_count += 1
            else:
                error_count += 1
    
    logger.info(f"Pass 1 complete: {success_count} successful, {error_count} errors")
    return dict(by_dataset)


async def run_pass2(
    extractions_by_dataset: Dict[str, List[Dict[str, Any]]],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    output_dir: Path = Path("outputs/analytic_decisions"),
    dry_run: bool = False,
    concurrency: int = 8,
) -> Dict[str, Dict[str, Any]]:
    """
    Run Pass 2: Unify decisions across each dataset.
    
    Returns:
        Dictionary mapping dataset_id to unified decision taxonomy
    """
    logger.info(f"Pass 2: Unifying decisions across {len(extractions_by_dataset)} datasets")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    unified_results = {}
    
    for dataset_id, extractions in extractions_by_dataset.items():
        logger.info(f"  Processing dataset: {dataset_id} ({len(extractions)} analyses)")
        
        if dry_run:
            logger.info(f"  [DRY RUN] Would unify {len(extractions)} extractions")
            unified_results[dataset_id] = {"dry_run": True, "n_analyses": len(extractions)}
            continue
        
        if len(extractions) < 2:
            logger.warning(f"  Skipping {dataset_id}: need at least 2 analyses to unify")
            continue
        
        try:
            unified = await unify_decisions_pass2(
                dataset_id,
                extractions,
                model_name,
                output_dir=output_dir,
                override=False,  # Use cached batches by default
                concurrency=concurrency,
            )
            unified_results[dataset_id] = unified
            
            # Save unified results
            output_file = output_dir / f"{dataset_id}_{UNIFIED_FILENAME}"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(unified, f, indent=2)
            logger.info(f"  Saved: {output_file}")
            
        except Exception as e:
            logger.error(f"Error unifying {dataset_id}: {e}")
    
    # Save combined results
    combined_output = output_dir / "all_datasets_unified.json"
    with open(combined_output, 'w', encoding='utf-8') as f:
        json.dump(unified_results, f, indent=2)
    logger.info(f"Saved combined results: {combined_output}")
    
    return unified_results


async def map_decisions_pass3(
    extraction: Dict[str, Any],
    unified_taxonomy: Dict[str, Any],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
) -> Dict[str, Any]:
    """
    Pass 3: Map a single sample's decisions to the unified taxonomy.
    
    Args:
        extraction: The Pass 1 extraction result for this sample
        unified_taxonomy: The unified decision taxonomy from Pass 2
        model_name: LLM model to use for mapping
        
    Returns:
        Mapped decisions for this sample
    """
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model, GenerateConfig
    
    metadata = extraction.get("metadata", {})
    decisions = extraction.get("decisions", {})
    sample_id = extraction.get("sample_id") or metadata.get("dataset", "unknown")
    workspace_path = metadata.get("workspace_path", "unknown")
    
    # Extract key parts of the taxonomy for the prompt
    taxonomy_summary = {
        "decision_taxonomy": unified_taxonomy.get("decision_taxonomy", {}),
        "high_variance_decisions": unified_taxonomy.get("high_variance_decisions", []),
        "low_variance_decisions": unified_taxonomy.get("low_variance_decisions", []),
    }

    # Build a compact lookup of valid choices per decision point
    valid_choices_lines = []
    dt = unified_taxonomy.get("decision_taxonomy", {})
    for cat_name, cat_val in dt.items():
        if isinstance(cat_val, dict):
            # Handle both flat (cat -> {decision_point, options_observed}) and
            # nested (cat -> {dp_name -> {decision_point, options_observed}})
            if "options_observed" in cat_val:
                # Flat: the category IS the decision point
                options = [o.get("choice", "") for o in cat_val.get("options_observed", [])]
                valid_choices_lines.append(f"- {cat_name}: {options}")
            else:
                for dp_name, dp_val in cat_val.items():
                    if isinstance(dp_val, dict) and "options_observed" in dp_val:
                        options = [o.get("choice", "") for o in dp_val.get("options_observed", [])]
                        valid_choices_lines.append(f"- {cat_name}.{dp_name}: {options}")
    valid_choices_str = "\n".join(valid_choices_lines) if valid_choices_lines else "(see taxonomy JSON above)"

    user_prompt = f"""Map this sample's analytic decisions to the unified taxonomy.

## Sample Information
- Sample ID: {sample_id}
- Workspace: {workspace_path}

## Valid choices per decision point (use EXACTLY one of these labels for choice_made)
{valid_choices_str}
Use "other" ONLY if none of the above labels apply.

## Unified Decision Taxonomy
```json
{json.dumps(taxonomy_summary, indent=2)}
```

## This Sample's Raw Extracted Decisions
```json
{json.dumps(decisions, indent=2)}
```

For each decision point in the taxonomy, select the EXACT canonical label from the valid choices above that best matches this sample's approach.
Return as JSON only."""

    judge = get_model(model_name, config=GenerateConfig(max_tokens=8000, temperature=0.0))
    
    resp = await judge.generate(
        [
            ChatMessageSystem(content=PASS3_SYSTEM_PROMPT),
            ChatMessageUser(content=user_prompt),
        ]
    )
    
    response_text = (resp.completion or "").strip()
    
    try:
        if response_text.startswith("```"):
            response_text = re.sub(r'^```(?:json)?\n?', '', response_text)
            response_text = re.sub(r'\n?```$', '', response_text)
        
        result = json.loads(response_text)
        # Ensure required fields are present
        result["sample_id"] = sample_id
        result["workspace_path"] = workspace_path
        result["dataset_id"] = unified_taxonomy.get("dataset_id", sample_id)
        return result
    except json.JSONDecodeError as e:
        logger.warning(f"Could not parse JSON response for {workspace_path}: {e}")
        return {
            "sample_id": sample_id,
            "workspace_path": workspace_path,
            "dataset_id": unified_taxonomy.get("dataset_id", sample_id),
            "raw_response": response_text,
            "parse_error": str(e)
        }


async def process_workspace_pass3(
    extraction: Dict[str, Any],
    unified_taxonomy: Dict[str, Any],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    dry_run: bool = False,
    override: bool = False,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Tuple[str, bool, Optional[Dict[str, Any]]]:
    """Process a single workspace for Pass 3 mapping."""
    
    async def _process():
        metadata = extraction.get("metadata", {})
        workspace_path = Path(metadata.get("workspace_path", ""))
        output_path = workspace_path / MAPPED_FILENAME
        
        if not workspace_path.exists():
            logger.warning(f"  Workspace path does not exist: {workspace_path}")
            return (str(workspace_path), False, None)
        
        # Check if already processed
        if not override and output_path.exists():
            logger.info(f"  Skipping (already mapped): {workspace_path}")
            try:
                with open(output_path, 'r') as f:
                    return (str(workspace_path), True, json.load(f))
            except Exception:
                pass
        
        if dry_run:
            logger.info(f"  [DRY RUN] Would map: {workspace_path}")
            return (str(workspace_path), True, {"dry_run": True})
        
        logger.info(f"  Mapping decisions for: {workspace_path}")
        
        try:
            mapped = await map_decisions_pass3(extraction, unified_taxonomy, model_name)
            
            # Save mapping to workspace
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(mapped, f, indent=2)
            
            logger.info(f"  Saved: {output_path}")
            return (str(workspace_path), True, mapped)
            
        except Exception as e:
            logger.error(f"Error mapping {workspace_path}: {e}")
            return (str(workspace_path), False, None)
    
    if semaphore:
        async with semaphore:
            return await _process()
    else:
        return await _process()


async def run_pass3(
    extractions_by_dataset: Dict[str, List[Dict[str, Any]]],
    unified_results: Dict[str, Dict[str, Any]],
    model_name: str = DEFAULT_EXTRACTION_MODEL,
    output_dir: Path = Path("outputs/analytic_decisions"),
    dry_run: bool = False,
    override: bool = False,
    concurrency: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run Pass 3: Map unified decisions back to each individual sample.
    
    Args:
        extractions_by_dataset: Dictionary mapping dataset_id to list of extractions
        unified_results: Dictionary mapping dataset_id to unified taxonomy
        model_name: LLM model to use for mapping
        output_dir: Output directory for summary results
        dry_run: If True, show what would be done without API calls
        override: If True, re-process even if mapping already exists
        concurrency: Number of parallel API calls
        
    Returns:
        Dictionary mapping dataset_id to list of mapped results
    """
    logger.info(f"Pass 3: Mapping decisions back to {sum(len(v) for v in extractions_by_dataset.values())} samples")
    
    semaphore = asyncio.Semaphore(concurrency)
    all_mapped_results: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    
    for dataset_id, extractions in extractions_by_dataset.items():
        logger.info(f"  Processing dataset: {dataset_id} ({len(extractions)} samples)")
        
        # Get unified taxonomy for this dataset
        unified = unified_results.get(dataset_id)
        if not unified:
            logger.warning(f"  No unified taxonomy found for {dataset_id}, skipping")
            continue
        
        # Check for parse errors in unified results
        if "parse_error" in unified or "merge_error" in unified:
            logger.warning(f"  Unified taxonomy for {dataset_id} has errors, skipping")
            continue
        
        # Process all extractions for this dataset
        tasks = [
            process_workspace_pass3(
                extraction=ext,
                unified_taxonomy=unified,
                model_name=model_name,
                dry_run=dry_run,
                override=override,
                semaphore=semaphore,
            )
            for ext in extractions
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        success_count = 0
        error_count = 0
        
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Unexpected error: {result}")
                error_count += 1
            else:
                workspace_path, success, data = result
                if success and data:
                    all_mapped_results[dataset_id].append(data)
                    success_count += 1
                else:
                    error_count += 1
        
        logger.info(f"  {dataset_id}: {success_count} mapped, {error_count} errors")
    
    # Save summary of all mapped results
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / "all_samples_mapped_summary.json"
    
    summary = {
        "total_samples_mapped": sum(len(v) for v in all_mapped_results.values()),
        "by_dataset": {
            dataset_id: {
                "n_mapped": len(mapped_list),
                "sample_ids": [m.get("sample_id") for m in mapped_list],
            }
            for dataset_id, mapped_list in all_mapped_results.items()
        }
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved mapping summary: {summary_file}")
    
    return dict(all_mapped_results)


