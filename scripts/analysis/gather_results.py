#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Protocol

from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Default concurrency for parallel processing
DEFAULT_CONCURRENCY = 8


class LLMClient(Protocol):
    """Protocol for LLM clients that can extract metrics."""
    
    async def extract_metrics_async(self, instructions: str, report_text: str) -> dict[str, object]:
        """Extract metrics from a report using an LLM (async)."""
        ...


class OpenAIClient:
    """OpenAI-based LLM client for metric extraction."""
    
    def __init__(self, api_key: str):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key)
    
    async def extract_metrics_async(self, instructions: str, report_text: str) -> dict[str, object]:
        prompt = build_prompt(instructions, report_text)
        response = await self.client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "Return only the JSON object."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("Model did not return content")
        return json.loads(content)


class BedrockDeepSeekClient:
    """Bedrock-based LLM client using DeepSeek v3.1 for metric extraction."""
    
    DEEPSEEK_MODEL_ID = "deepseek.v3-v1:0"
    
    def __init__(self, region_name: str = "us-west-2"):
        import boto3
        # Use synchronous client - we'll run in executor for async
        self.client = boto3.client("bedrock-runtime")
    
    def _extract_metrics_sync(self, instructions: str, report_text: str) -> dict[str, object]:
        """Synchronous implementation of metric extraction."""
        prompt = build_prompt(instructions, report_text)
        
        # Build the request body for DeepSeek via Bedrock
        request_body = {
            "messages": [
                {"role": "system", "content": "Return only the JSON object."},
                {"role": "user", "content": prompt},
            ],
        }
        
        response = self.client.invoke_model(
            modelId=self.DEEPSEEK_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(request_body),
        )
        
        response_body = json.loads(response["body"].read())
        
        # DeepSeek via Bedrock returns content in the standard chat completion format
        content = response_body.get("choices", [{}])[0].get("message", {}).get("content")
        if content is None:
            # Try alternative response format
            content = response_body.get("content", [{}])[0].get("text")
        if content is None:
            raise RuntimeError(f"Model did not return content. Response: {response_body}")
        
        # Parse JSON from the response, handling markdown code blocks if present
        if "```json" in content:
            match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if match:
                content = match.group(1)
        elif "```" in content:
            match = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL)
            if match:
                content = match.group(1)
        
        return json.loads(content.strip())
    
    async def extract_metrics_async(self, instructions: str, report_text: str) -> dict[str, object]:
        """Async wrapper that runs sync boto3 call in executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._extract_metrics_sync, instructions, report_text
        )


def get_llm_client() -> LLMClient:
    """
    Get an LLM client for metric extraction.
    
    Uses OpenAI if OPENAI_API_KEY is set, otherwise falls back to
    DeepSeek v3.1 via Bedrock.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        logger.info("Using OpenAI for metric extraction")
        return OpenAIClient(api_key)
    else:
        logger.info("OPENAI_API_KEY not set, using DeepSeek v3.1 via Bedrock")
        return BedrockDeepSeekClient()


# load_dataset_instructions reads dataset prompts keyed by dataset id.
def load_dataset_instructions(datasets_path: Path) -> dict[str, str]:
    with datasets_path.open(encoding="utf-8") as f:
        datasets = json.load(f)
    return {entry["id"]: entry["input"] for entry in datasets}


# dataset_id_from_folder strips the sample_ prefix to map folder names to dataset ids.
def dataset_id_from_folder(folder_name: str) -> str:
    prefix = "sample_"
    if folder_name.startswith(prefix):
        return folder_name[len(prefix) :]
    return folder_name


def normalize_score_key(key: str) -> str:
    """
    Normalize score key names to a consistent format: "Title Case With Spaces".
    
    Handles:
    - CamelCase: "EstimandAlignment" -> "Estimand Alignment"
    - snake_case: "estimand_alignment" -> "Estimand Alignment"
    - Already correct: "Estimand Alignment" -> "Estimand Alignment"
    - Mixed: "PExtraction" -> "P Extraction", "p_value_extraction" -> "P Value Extraction"
    """
    # First, handle snake_case by replacing underscores with spaces
    key = key.replace("_", " ")
    
    # Handle CamelCase by inserting spaces before uppercase letters
    # But avoid splitting between consecutive uppercase letters (e.g., "CI" stays "CI")
    result = []
    for i, char in enumerate(key):
        if char.isupper() and i > 0:
            prev_char = key[i - 1]
            # Insert space if previous char is lowercase, or if previous is uppercase
            # but next char (if exists) is lowercase (e.g., "HTMLParser" -> "HTML Parser")
            if prev_char.islower():
                result.append(" ")
            elif prev_char.isupper() and i + 1 < len(key) and key[i + 1].islower():
                result.append(" ")
        result.append(char)
    
    key = "".join(result)
    
    # Clean up multiple spaces and strip
    key = " ".join(key.split())
    
    # Convert to title case
    key = key.title()
    
    # Fix common acronyms that title() breaks
    key = key.replace(" And ", " And ")  # Already correct from title()
    
    return key


# parse_llmj_file reads a *_llmj.txt file and extracts the JSON content.
def parse_llmj_file(llmj_path: Path) -> dict[str, Any] | None:
    """Parse a LLMJ file and return the JSON content."""
    try:
        content = llmj_path.read_text(encoding="utf-8")
        # Handle markdown code blocks
        if "```json" in content:
            match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if match:
                content = match.group(1)
        elif "```" in content:
            match = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL)
            if match:
                content = match.group(1)
        return json.loads(content.strip())
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Warning: Could not parse {llmj_path}: {e}")
        return None


# gather_llmj_scores collects scores from all *_llmj.txt files (excluding mirrored_llmj.txt).
def gather_llmj_scores(
    workspaces_root: Path,
    require_final_analysis: bool = True,
) -> dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]]:
    """
    Gather LLMJ scores from all *_llmj.txt files (excluding mirrored_llmj.txt).
    
    Args:
        workspaces_root: Root path of the workspaces directory
        require_final_analysis: If True, skip directories without final_analysis.py
    
    Returns a nested dict: dataset -> model -> variant -> timestamp -> {prefix_scores_*: value, prefix_verdict: value}
    """
    llmj_data: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    
    # Find all *_llmj*.txt files (includes both *_llmj.txt and *_llmj_blind.txt)
    for llmj_path in sorted(workspaces_root.rglob("*_llmj*.txt")):
        # Skip mirrored_llmj.txt
        if llmj_path.name == "mirrored_llmj.txt":
            continue
        
        # Skip directories without final_analysis.py if required
        if require_final_analysis:
            final_analysis_path = llmj_path.parent / "final_analysis.py"
            if not final_analysis_path.exists():
                continue
        
        # Extract prefix from filename, handling both patterns:
        # - "sonnet_llmj.txt" -> prefix = "sonnet"
        # - "deepseekv31_llmj_blind.txt" -> prefix = "deepseekv31_blind"
        filename = llmj_path.name
        if "_llmj_blind.txt" in filename:
            prefix = filename.replace("_llmj_blind.txt", "") + "_blind"
        elif "_llmj.txt" in filename:
            prefix = filename.replace("_llmj.txt", "")
        else:
            # Handle any other *_llmj*.txt pattern (extract suffix after _llmj)
            match = re.match(r"(.+)_llmj_?(.*)\.txt$", filename)
            if match:
                base = match.group(1)
                suffix = match.group(2)
                prefix = f"{base}_{suffix}" if suffix else base
            else:
                continue  # Skip files that don't match expected patterns
        
        timestamp_dir = llmj_path.parent
        dataset_dir = timestamp_dir.parent
        model_dir = dataset_dir.parent
        variant_dir = model_dir.parent

        timestamp = timestamp_dir.name
        dataset_folder = dataset_dir.name
        model_name = model_dir.name
        task_variant = variant_dir.name
        
        # Parse the LLMJ file
        llmj_content = parse_llmj_file(llmj_path)
        if llmj_content is None:
            continue
        
        # Build the flattened score entries
        score_entries: dict[str, Any] = {}
        
        # Add scores with prefix (normalize score names for consistency)
        if "scores" in llmj_content and isinstance(llmj_content["scores"], dict):
            for score_name, score_value in llmj_content["scores"].items():
                normalized_name = normalize_score_key(score_name)
                key = f"{prefix}_scores_{normalized_name}"
                score_entries[key] = score_value
        
        # Add verdict with prefix
        if "verdict" in llmj_content:
            score_entries[f"{prefix}_verdict"] = llmj_content["verdict"]
        
        # Add comments with prefix (optional, may be useful)
        if "comments" in llmj_content:
            score_entries[f"{prefix}_comments"] = llmj_content["comments"]
        
        # Store in nested structure
        dataset_entry = llmj_data.setdefault(dataset_folder, {})
        model_entry = dataset_entry.setdefault(model_name, {})
        variant_entry = model_entry.setdefault(task_variant, {})
        timestamp_entry = variant_entry.setdefault(timestamp, {})
        timestamp_entry.update(score_entries)
    
    return llmj_data


# gather_mapped_decisions collects decisions_mapped.json files from workspaces.
def gather_mapped_decisions(
    workspaces_root: Path,
    require_final_analysis: bool = True,
) -> dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]]:
    """
    Gather mapped analytic decisions from decisions_mapped.json files.
    
    These files are produced by Pass 3 of extract_analytic_decisions.py,
    which maps unified decision taxonomies back to individual samples.
    
    Args:
        workspaces_root: Root path of the workspaces directory
        require_final_analysis: If True, skip directories without final_analysis.py
    
    Returns:
        Nested dict: dataset -> model -> variant -> timestamp -> {mapped_decisions: {...}}
    """
    mapped_data: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    
    for mapped_path in sorted(workspaces_root.rglob("decisions_mapped.json")):
        # Skip directories without final_analysis.py if required
        if require_final_analysis:
            final_analysis_path = mapped_path.parent / "final_analysis.py"
            if not final_analysis_path.exists():
                continue
        
        timestamp_dir = mapped_path.parent
        dataset_dir = timestamp_dir.parent
        model_dir = dataset_dir.parent
        variant_dir = model_dir.parent

        timestamp = timestamp_dir.name
        dataset_folder = dataset_dir.name
        model_name = model_dir.name
        task_variant = variant_dir.name
        
        # Parse the mapped decisions file
        try:
            content = mapped_path.read_text(encoding="utf-8")
            mapped_content = json.loads(content)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning(f"Could not parse {mapped_path}: {e}")
            continue
        
        # Store in nested structure with a descriptive key
        dataset_entry = mapped_data.setdefault(dataset_folder, {})
        model_entry = dataset_entry.setdefault(model_name, {})
        variant_entry = model_entry.setdefault(task_variant, {})
        timestamp_entry = variant_entry.setdefault(timestamp, {})
        timestamp_entry["mapped_decisions"] = mapped_content
    
    return mapped_data


# ReportData holds report text and file existence flags for tracking.
class ReportData:
    """Data class for report information including file existence tracking."""
    def __init__(self, report_text: str, has_final_analysis: bool, has_mirrored_report: bool):
        self.report_text = report_text
        self.has_final_analysis = has_final_analysis
        self.has_mirrored_report = has_mirrored_report


# gather_reports walks the workspaces tree and collects report text keyed by dataset, model, variant, and timestamp.
def gather_reports(
    workspaces_root: Path,
    require_final_analysis: bool = True,
) -> dict[str, dict[str, dict[str, dict[str, ReportData]]]]:
    """
    Gather reports from all mirrored_report.txt files.
    
    Args:
        workspaces_root: Root path of the workspaces directory
        require_final_analysis: If True, skip directories without final_analysis.py
    
    Returns:
        Nested dict: dataset -> model -> variant -> timestamp -> ReportData
    """
    reports: dict[str, dict[str, dict[str, dict[str, ReportData]]]] = {}
    skipped_count = 0
    for report_path in sorted(workspaces_root.rglob("mirrored_report.txt")):
        final_analysis_path = report_path.parent / "final_analysis.py"
        has_final_analysis = final_analysis_path.exists()
        
        # Skip directories without final_analysis.py if required
        if require_final_analysis and not has_final_analysis:
            skipped_count += 1
            continue
            
        timestamp_dir = report_path.parent
        dataset_dir = timestamp_dir.parent
        model_dir = dataset_dir.parent
        variant_dir = model_dir.parent

        timestamp = timestamp_dir.name
        dataset_folder = dataset_dir.name
        model_name = model_dir.name
        task_variant = variant_dir.name
        report_text = report_path.read_text(encoding="utf-8")

        dataset_entry = reports.setdefault(dataset_folder, {})
        model_entry = dataset_entry.setdefault(model_name, {})
        variant_entry = model_entry.setdefault(task_variant, {})
        variant_entry[timestamp] = ReportData(
            report_text=report_text,
            has_final_analysis=has_final_analysis,
            has_mirrored_report=True,  # Always True since we found mirrored_report.txt
        )
    
    if require_final_analysis and skipped_count > 0:
        logger.info(f"Skipped {skipped_count} directories without final_analysis.py")
    
    return reports


# load_existing_results reads outputs/results.json if present so we can reuse prior metrics.
def load_existing_results(
    project_root: Path,
    results_path: Path | None = None,
) -> dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]]:
    if results_path is None:
        results_path = project_root / "outputs" / "results.json"
    if not results_path.exists():
        return {}
    try:
        with results_path.open(encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError:
        return {}
    return normalize_existing_results(raw)


# normalize_existing_results coerces older layouts into dataset→model→variant→timestamp form.
def normalize_existing_results(
    raw: dict[str, Any],
) -> dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]]:
    normalized: dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]] = {}
    for dataset, outer in raw.items():
        dataset_entry: dict[str, dict[str, dict[str, Dict[str, Any]]]] = {}
        if not isinstance(outer, dict):
            continue
        for key, value in outer.items():
            if is_run_mapping(value):
                model_entry = dataset_entry.setdefault("unknown_model", {})
                model_entry[key] = value  # key is actually variant
            elif isinstance(value, dict):
                model_entry: dict[str, dict[str, Dict[str, Any]]] = {}
                for variant, runs in value.items():
                    if is_run_mapping(runs):
                        model_entry[variant] = runs
                if model_entry:
                    dataset_entry[key] = model_entry
        if dataset_entry:
            normalized[dataset] = dataset_entry
    return normalized


# is_run_mapping checks if a dict looks like {timestamp: {...}} or {timestamp: "report"}.
def is_run_mapping(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for run in value.values():
        if isinstance(run, dict) and ("report" in run or "metrics" in run):
            return True
        if isinstance(run, str):
            return True
    return False


# build_prompt assembles the instructions and mirrored report for the model call.
def build_prompt(instructions: str, report_text: str) -> str:
    return (
        "You are an expert analyst. Using the dataset instructions and the report, "
        "extract the primary and secondary estimand results. Output strictly valid JSON with the following keys:\n"
        "- estimand (string, only the numeric value like '-0.0237')\n"
        "- estimand_ci (string, confidence interval like '[-0.0385, -0.0089]')\n"
        "- secondary_estimand (string, only the numeric value if a secondary/robustness analysis is present)\n"
        "- secondary_estimand_ci (string, confidence interval for secondary estimand if available)\n"
        "- metric_value (string, same as estimand for backwards compatibility)\n"
        "- metric_type (string, e.g., 'coefficient (description)')\n"
        "- confidence_interval (string, same as estimand_ci for backwards compatibility)\n"
        "- p_value (string, p-value for primary estimand)\n"
        "- hypothesis_supported (boolean)\n"
        "- warning (boolean, True if the reported metric does not match the requested one)\n"
        "If any value is unavailable, use null.\n\n"
        "Instructions given to the data scientist:\n"
        f"{instructions}\n\nReport produced by the data scientist:\n{report_text}"
    )


# extract_metrics calls an LLM to parse the mirrored report into structured metrics.
async def extract_metrics_async(
    client: LLMClient, instructions: str, report_text: str
) -> dict[str, object]:
    """
    Extract metrics from a report using an LLM client (async).
    
    Args:
        client: An LLM client (OpenAIClient or BedrockDeepSeekClient)
        instructions: The dataset instructions given to the data scientist
        report_text: The report produced by the data scientist
    
    Returns:
        A dict with keys: metric_value, metric_type, confidence_interval,
        p_value, hypothesis_supported, warning
    """
    return await client.extract_metrics_async(instructions, report_text)


# merge_llmj_into_results adds LLMJ scores to the results structure.
def merge_llmj_into_results(
    results: dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]],
    llmj_data: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
) -> None:
    """Merge LLMJ scores into the results structure."""
    for dataset_folder, models in llmj_data.items():
        for model_name, variants in models.items():
            for task_variant, timestamp_map in variants.items():
                for timestamp, llmj_entries in timestamp_map.items():
                    # Ensure the path exists in results
                    dataset_entry = results.setdefault(dataset_folder, {})
                    model_entry = dataset_entry.setdefault(model_name, {})
                    variant_entry = model_entry.setdefault(task_variant, {})
                    timestamp_entry = variant_entry.setdefault(timestamp, {})
                    
                    # Add LLMJ entries to the timestamp entry
                    timestamp_entry.update(llmj_entries)


# merge_mapped_decisions_into_results adds mapped analytic decisions to results.
def merge_mapped_decisions_into_results(
    results: dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]],
    mapped_data: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
) -> None:
    """
    Merge mapped analytic decisions (from Pass 3) into the results structure.
    
    The mapped_decisions key will be added to each timestamp entry, containing
    the full Pass 3 output which maps unified decision taxonomies back to the sample.
    """
    for dataset_folder, models in mapped_data.items():
        for model_name, variants in models.items():
            for task_variant, timestamp_map in variants.items():
                for timestamp, mapped_entries in timestamp_map.items():
                    # Ensure the path exists in results
                    dataset_entry = results.setdefault(dataset_folder, {})
                    model_entry = dataset_entry.setdefault(model_name, {})
                    variant_entry = model_entry.setdefault(task_variant, {})
                    timestamp_entry = variant_entry.setdefault(timestamp, {})
                    
                    # Add mapped decisions to the timestamp entry
                    timestamp_entry.update(mapped_entries)


async def process_single_report(
    client: LLMClient,
    dataset_folder: str,
    dataset_id: str,
    model_name: str,
    task_variant: str,
    timestamp: str,
    report_text: str,
    instructions: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, str, str, str, dict[str, object] | None, str | None]:
    """
    Process a single report and extract metrics.
    
    Returns:
        Tuple of (dataset_folder, model_name, task_variant, timestamp, report_text, metrics, error)
    """
    async with semaphore:
        try:
            metrics = await extract_metrics_async(client, instructions, report_text)
            return (dataset_folder, model_name, task_variant, timestamp, report_text, metrics, None)
        except Exception as e:
            error_msg = f"Error extracting metrics: {type(e).__name__}: {e}"
            logger.warning(f"{error_msg} for {dataset_folder}/{model_name}/{task_variant}/{timestamp}")
            return (dataset_folder, model_name, task_variant, timestamp, report_text, None, error_msg)


# gather_and_extract orchestrates report loading, caching, and metric extraction.
async def gather_and_extract_async(
    project_root: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    require_final_analysis: bool = True,
    workspaces_root: Path | None = None,
    results_path: Path | None = None,
) -> dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]]:
    """
    Gather reports and extract metrics with concurrent LLM calls.

    Args:
        project_root: Root path of the project
        concurrency: Number of concurrent LLM calls (default: 4)
        require_final_analysis: If True, skip directories without final_analysis.py (default: True)
        workspaces_root: Override for the workspaces directory (default: project_root/workspaces)
        results_path: Override for the results.json cache path (default: project_root/outputs/results.json)

    Returns:
        Nested dict with extracted metrics and LLMJ scores
    """
    datasets_path = project_root / "datasets.json"
    if workspaces_root is None:
        workspaces_root = project_root / "workspaces"

    instructions_by_id = load_dataset_instructions(datasets_path)
    reports = gather_reports(workspaces_root, require_final_analysis=require_final_analysis)
    existing_results = load_existing_results(project_root, results_path=results_path)
    
    # Gather LLMJ scores from all *_llmj.txt files (excluding mirrored_llmj.txt)
    llmj_data = gather_llmj_scores(workspaces_root, require_final_analysis=require_final_analysis)

    # Get the appropriate LLM client (OpenAI or Bedrock DeepSeek)
    client = get_llm_client()

    workload: list[tuple[str, str, str, str, str, str, bool, bool]] = []
    for dataset_folder, models in reports.items():
        dataset_id = dataset_id_from_folder(dataset_folder)
        if dataset_id not in instructions_by_id:
            # Skip datasets not in datasets.json (only process configured datasets)
            logger.debug(f"Skipping dataset '{dataset_id}' (not in datasets.json)")
            continue
        for model_name, variants in models.items():
            for task_variant, timestamp_map in variants.items():
                for timestamp, report_data in timestamp_map.items():
                    report_text = report_data.report_text
                    has_final_analysis = report_data.has_final_analysis
                    has_mirrored_report = report_data.has_mirrored_report
                    cached_entry = (
                        existing_results.get(dataset_folder, {})
                        .get(model_name, {})
                        .get(task_variant, {})
                        .get(timestamp)
                    )
                    if cached_entry and cached_entry.get("report") == report_text:
                        metrics = cached_entry.get("metrics")
                        if metrics and metrics_complete(metrics):
                            # Update file existence flags even for cached entries
                            cached_entry["has_final_analysis"] = has_final_analysis
                            cached_entry["has_mirrored_report"] = has_mirrored_report
                            continue
                    workload.append(
                        (
                            dataset_folder,
                            dataset_id,
                            model_name,
                            task_variant,
                            timestamp,
                            report_text,
                            has_final_analysis,
                            has_mirrored_report,
                        )
                    )

    results: dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]] = (
        existing_results
    )
    
    if not workload:
        logger.info("No new reports to process (all cached)")
    else:
        logger.info(f"Processing {len(workload)} reports with concurrency={concurrency}")
        
        # Create semaphore for concurrency limiting
        semaphore = asyncio.Semaphore(concurrency)
        
        # Create tasks for all workload items
        tasks = [
            process_single_report(
                client=client,
                dataset_folder=dataset_folder,
                dataset_id=dataset_id,
                model_name=model_name,
                task_variant=task_variant,
                timestamp=timestamp,
                report_text=report_text,
                instructions=instructions_by_id[dataset_id],
                semaphore=semaphore,
            )
            for dataset_folder, dataset_id, model_name, task_variant, timestamp, report_text, _, _ in workload
        ]
        
        # Build a lookup for file existence flags
        file_flags_lookup = {
            (df, mn, tv, ts): (hfa, hmr)
            for df, _, mn, tv, ts, _, hfa, hmr in workload
        }
        
        # Run all tasks concurrently with progress bar
        completed_results = await tqdm_asyncio.gather(
            *tasks,
            desc="Extracting metrics",
            unit="report",
        )
        
        # Process results
        success_count = 0
        error_count = 0
        for result in completed_results:
            dataset_folder, model_name, task_variant, timestamp, report_text, metrics, error = result
            
            # Get file existence flags
            has_final_analysis, has_mirrored_report = file_flags_lookup.get(
                (dataset_folder, model_name, task_variant, timestamp), (False, False)
            )
            
            if error:
                error_count += 1
                # Still store the report even if metrics extraction failed
                dataset_entry = results.setdefault(dataset_folder, {})
                model_entry = dataset_entry.setdefault(model_name, {})
                variant_entry = model_entry.setdefault(task_variant, {})
                variant_entry[timestamp] = {
                    "report": report_text,
                    "metrics": None,
                    "extraction_error": error,
                    "has_final_analysis": has_final_analysis,
                    "has_mirrored_report": has_mirrored_report,
                }
            else:
                success_count += 1
                dataset_entry = results.setdefault(dataset_folder, {})
                model_entry = dataset_entry.setdefault(model_name, {})
                variant_entry = model_entry.setdefault(task_variant, {})
                variant_entry[timestamp] = {
                    "report": report_text,
                    "metrics": metrics,
                    "has_final_analysis": has_final_analysis,
                    "has_mirrored_report": has_mirrored_report,
                }
        
        logger.info(f"Extraction complete: {success_count} successful, {error_count} errors")
    
    # Merge LLMJ scores into results
    merge_llmj_into_results(results, llmj_data)
    
    # Gather and merge mapped analytic decisions (Pass 3 output from extract_analytic_decisions.py)
    mapped_decisions_data = gather_mapped_decisions(workspaces_root, require_final_analysis=require_final_analysis)
    if mapped_decisions_data:
        logger.info(f"Found mapped decisions for {len(mapped_decisions_data)} datasets")
        merge_mapped_decisions_into_results(results, mapped_decisions_data)
    
    return results


# Synchronous wrapper for backwards compatibility
def gather_and_extract(
    project_root: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
    require_final_analysis: bool = True,
    workspaces_root: Path | None = None,
    results_path: Path | None = None,
) -> dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]]:
    """
    Gather reports and extract metrics (synchronous wrapper).

    Args:
        project_root: Root path of the project
        concurrency: Number of concurrent LLM calls (default: 4)
        require_final_analysis: If True, skip directories without final_analysis.py (default: True)
        workspaces_root: Override for the workspaces directory (default: project_root/workspaces)
        results_path: Override for the results.json cache path (default: project_root/outputs/results.json)

    Returns:
        Nested dict with extracted metrics and LLMJ scores
    """
    return asyncio.run(gather_and_extract_async(
        project_root, concurrency, require_final_analysis,
        workspaces_root=workspaces_root, results_path=results_path,
    ))


# metrics_complete determines if cached metrics contain the required values.
def metrics_complete(metrics: Any) -> bool:
    """
    Check if metrics dict contains all required fields with valid values.
    
    Args:
        metrics: The metrics object to check (should be a dict, but handles other types gracefully)
    
    Returns:
        True if metrics is a dict with all required fields populated, False otherwise
    """
    # Handle non-dict types (e.g., list, None, str)
    if not isinstance(metrics, dict):
        return False
    
    # Check for new fields first
    new_fields = (
        "estimand",
        "estimand_ci",
    )
    has_new_fields = all(metrics.get(field) not in (None, "", []) for field in new_fields)
    
    # If new fields are present, we consider it complete
    # (secondary_estimand and secondary_estimand_ci are optional)
    if has_new_fields:
        return True
    
    # Otherwise fall back to checking old fields for backwards compatibility
    old_required_fields = (
        "metric_value",
        "confidence_interval",
        "p_value",
        "metric_type",
        "hypothesis_supported",
    )
    for field in old_required_fields:
        value = metrics.get(field)
        if value in (None, "", []):
            return False
    return True


# write_results persists the aggregated data to outputs/results.json and returns the path.
def write_results(
    project_root: Path,
    results: dict[str, dict[str, dict[str, dict[str, Dict[str, Any]]]]],
    results_path: Path | None = None,
) -> Path:
    if results_path is None:
        results_path = project_root / "outputs" / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results_path


