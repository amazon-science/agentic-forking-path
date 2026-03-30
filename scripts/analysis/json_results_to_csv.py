#!/usr/bin/env python3
"""Convert nested results.json metrics into a flat CSV table.

This script handles:
1. Standard metrics from the 'metrics' field (metric_value, p_value, etc.)
2. LLMJ scores from *_llmj.txt files (e.g., sonnet_scores_*, sonnet_verdict, etc.)
3. Extraction errors from failed metric extraction
4. Mapped analytic decisions from Pass 3 of extract_analytic_decisions.py
   (flattened for specification curve plotting)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Set, Tuple, Union


# Base fields that are always present
BASE_FIELDNAMES: List[str] = [
    "dataset",
    "model",
    "persona",
    "timestamp",
    "metric_target",
    "metric_value",
    "metric_type",
    "confidence_interval",
    "confidence_interval_lower",
    "confidence_interval_upper",
    "p_value_raw",
    "p_value_numeric",
    "hypothesis_supported",
    "warning",
    "extraction_error",  # Added for failed extractions
    "has_final_analysis",  # Tracks if final_analysis.py exists
    "has_mirrored_report",  # Tracks if mirrored_report.txt exists
]


def discover_llmj_columns(data: Dict[str, Any]) -> List[str]:
    """
    Discover all LLMJ columns across the entire dataset.
    
    LLMJ columns have patterns like:
    - {prefix}_scores_{dimension} (e.g., sonnet_scores_Estimand Alignment)
    - {prefix}_verdict (e.g., sonnet_verdict)
    - {prefix}_comments (e.g., sonnet_comments)
    """
    llmj_columns: Set[str] = set()
    
    for dataset, models in data.items():
        if not isinstance(models, dict):
            continue
        for model, personas in models.items():
            if not isinstance(personas, dict):
                continue
            for persona, runs in personas.items():
                if not isinstance(runs, dict):
                    continue
                for timestamp, payload in runs.items():
                    if not isinstance(payload, dict):
                        continue
                    # Find all keys that look like LLMJ fields
                    for key in payload.keys():
                        # Skip standard fields
                        if key in ("report", "metrics", "extraction_error"):
                            continue
                        # Check for LLMJ patterns
                        if "_scores_" in key or key.endswith("_verdict") or key.endswith("_comments"):
                            llmj_columns.add(key)
    
    # Sort columns for consistent ordering
    # Group by prefix, then by type (scores, verdict, comments)
    def sort_key(col: str) -> tuple:
        if "_scores_" in col:
            prefix, rest = col.split("_scores_", 1)
            return (prefix, 0, rest)
        elif col.endswith("_verdict"):
            prefix = col.rsplit("_verdict", 1)[0]
            return (prefix, 1, "verdict")
        elif col.endswith("_comments"):
            prefix = col.rsplit("_comments", 1)[0]
            return (prefix, 2, "comments")
        return (col, 3, "")
    
    return sorted(llmj_columns, key=sort_key)


def parse_ci(ci: object) -> Tuple[str, str]:
    """Extract lower/upper bounds from either text or list CI representations."""
    if ci is None:
        return ("", "")
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        def fmt(value: object) -> str:
            return "" if value is None else str(value)
        return (fmt(ci[0]), fmt(ci[1]))
    if isinstance(ci, str):
        text = ci.strip()
        if not text:
            return ("", "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
            def fmt(value: object) -> str:
                return "" if value is None else str(value)
            return (fmt(parsed[0]), fmt(parsed[1]))
        if isinstance(parsed, (dict, list)):
            return ("", "")
        numbers = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text)
        if len(numbers) >= 2:
            return (numbers[0], numbers[1])
    return ("", "")


def parse_json_structure(value: object) -> object:
    """Attempt to parse JSON strings into native Python structures."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return value
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value
    return value


def extract_mapping(value: object) -> Union[Dict[str, object], None]:
    """Return a dict mapping if the value encodes one, else None."""
    parsed = parse_json_structure(value)
    return parsed if isinstance(parsed, dict) else None


def value_for_key(mapping: Union[Dict[str, object], None], key: str, default: object) -> object:
    if mapping is None:
        return default
    return mapping.get(key, default)


def normalize_ci_value(ci_value: object) -> object:
    if isinstance(ci_value, (list, tuple)) and len(ci_value) >= 2:
        return [ci_value[0], ci_value[1]]
    return ci_value


def parse_number_sequence(value: object) -> Union[List[object], None]:
    parsed = parse_json_structure(value)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, str):
        text = parsed.strip()
        if not text:
            return None
        if re.fullmatch(r"[-+0-9eE.,\s]+", text):
            tokens = [token.strip() for token in text.split(",") if token.strip()]
            if tokens:
                return tokens
    return None


def extract_sequence_labels(metric_type: object, length: int) -> List[str]:
    if not isinstance(metric_type, str):
        return [f"value_{i+1}" for i in range(length)]
    match = re.search(r"order:\s*(.+)", metric_type, re.IGNORECASE)
    if not match:
        return [f"value_{i+1}" for i in range(length)]
    tail = match.group(1).strip().rstrip("). ")
    labels = [token.strip(" )") for token in tail.split(",") if token.strip()]
    if len(labels) == length:
        return labels
    return [f"value_{i+1}" for i in range(length)]


def sanitize_p_value(value: object) -> Tuple[str, str]:
    """Return original p-value text plus a numeric-friendly extraction if possible."""
    if value is None:
        return ("", "")
    if isinstance(value, (int, float)):
        text = format(value, ".15g")
        return (text, text)
    if isinstance(value, dict):
        return (json.dumps(value, ensure_ascii=False), "")

    raw = str(value).strip()
    if not raw:
        return ("", "")

    lowered = raw.lower()
    if lowered in {"na", "n/a", "nan"}:
        return (raw, "")

    # If the string is valid JSON (dict/list), treat it as non-scalar and skip numeric extraction.
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, (dict, list)):
        return (raw, "")

    # Remove leading approximate indicators.
    cleaned = raw.lstrip("≈~").strip()
    number_pattern = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
    match = re.search(number_pattern, cleaned)
    if match:
        return (raw, match.group(0))
    return (raw, "")


def iter_metrics(
    dataset: str,
    model: str,
    persona: str,
    runs: Dict[str, dict],
    llmj_columns: List[str],
) -> Iterator[Dict[str, str]]:
    """Yield flattened metric rows across the nested result structure."""

    def add_row(ts: str, label: str, metric: dict, payload: dict) -> Dict[str, str]:
        lower, upper = parse_ci(metric.get("confidence_interval"))
        p_raw, p_numeric = sanitize_p_value(metric.get("p_value"))
        
        row = {
            "dataset": dataset,
            "model": model,
            "persona": persona,
            "timestamp": ts,
            "metric_target": label,
            "metric_value": metric.get("metric_value", ""),
            "metric_type": metric.get("metric_type", ""),
            "confidence_interval": metric.get("confidence_interval", ""),
            "confidence_interval_lower": lower,
            "confidence_interval_upper": upper,
            "p_value_raw": p_raw,
            "p_value_numeric": p_numeric,
            "hypothesis_supported": metric.get("hypothesis_supported", ""),
            "warning": metric.get("warning", ""),
            "extraction_error": payload.get("extraction_error", ""),
            "has_final_analysis": str(payload.get("has_final_analysis", "")).lower() if payload.get("has_final_analysis") is not None else "",
            "has_mirrored_report": str(payload.get("has_mirrored_report", "")).lower() if payload.get("has_mirrored_report") is not None else "",
        }
        
        # Add all LLMJ columns from the payload
        for col in llmj_columns:
            value = payload.get(col, "")
            # Convert non-string values to string for CSV
            if value is None:
                row[col] = ""
            elif isinstance(value, (int, float)):
                row[col] = str(value)
            elif isinstance(value, bool):
                row[col] = str(value).lower()
            else:
                row[col] = str(value) if value else ""
        
        return row

    def expand_multi_metric(base_metric: dict) -> List[tuple]:
        value_map = extract_mapping(base_metric.get("metric_value"))
        if not value_map:
            sequence = parse_number_sequence(base_metric.get("metric_value"))
            if sequence:
                ci_sequence = parse_number_sequence(base_metric.get("confidence_interval"))
                labels = extract_sequence_labels(base_metric.get("metric_type"), len(sequence))
                expanded = []
                for idx, value in enumerate(sequence):
                    label = labels[idx]
                    ci_value = None
                    if isinstance(ci_sequence, list) and len(ci_sequence) > idx:
                        ci_value = ci_sequence[idx]
                    expanded_metric = {
                        "metric_value": value,
                        "metric_type": base_metric.get("metric_type"),
                        "confidence_interval": normalize_ci_value(ci_value),
                        "p_value": base_metric.get("p_value"),
                        "hypothesis_supported": base_metric.get("hypothesis_supported"),
                        "warning": base_metric.get("warning"),
                    }
                    expanded.append((label, expanded_metric))
                return expanded
            return []

        ci_map = extract_mapping(base_metric.get("confidence_interval"))
        p_map = extract_mapping(base_metric.get("p_value"))
        hypo_map = extract_mapping(base_metric.get("hypothesis_supported"))
        warn_map = extract_mapping(base_metric.get("warning"))

        expanded = []
        for key, value in value_map.items():
            expanded_metric = {
                "metric_value": value,
                "metric_type": base_metric.get("metric_type"),
                "confidence_interval": normalize_ci_value(
                    value_for_key(ci_map, key, base_metric.get("confidence_interval"))
                ),
                "p_value": value_for_key(p_map, key, base_metric.get("p_value")),
                "hypothesis_supported": value_for_key(hypo_map, key, base_metric.get("hypothesis_supported")),
                "warning": value_for_key(warn_map, key, base_metric.get("warning")),
            }
            expanded.append((key, expanded_metric))
        return expanded

    for timestamp, payload in runs.items():
        if not isinstance(payload, dict):
            continue
            
        metrics = payload.get("metrics")
        
        # Handle case where metrics extraction failed but we still have LLMJ data
        if not isinstance(metrics, dict):
            # Still yield a row if there's LLMJ data or extraction error
            has_llmj = any(payload.get(col) for col in llmj_columns)
            has_error = payload.get("extraction_error")
            if has_llmj or has_error:
                yield add_row(timestamp, "primary", {}, payload)
            continue
            
        if "metric_value" in metrics:
            expanded = expand_multi_metric(metrics)
            if expanded:
                for label, metric_obj in expanded:
                    yield add_row(timestamp, label, metric_obj, payload)
                continue
            yield add_row(timestamp, "primary", metrics, payload)
            continue
        if isinstance(metrics.get("results"), list):
            for entry in metrics["results"]:
                if not isinstance(entry, dict):
                    continue
                label = entry.get("model") or entry.get("metric_type") or "result"
                yield add_row(timestamp, label, entry, payload)
            continue
        for label, entry in metrics.items():
            if not isinstance(entry, dict):
                continue
            yield add_row(timestamp, label, entry, payload)


def convert_results(input_path: Path, output_path: Path) -> int:
    """Load JSON and write CSV rows; return row count."""
    data = json.loads(input_path.read_text())
    
    # Discover all LLMJ columns in the data
    llmj_columns = discover_llmj_columns(data)
    if llmj_columns:
        print(f"Discovered {len(llmj_columns)} LLMJ columns")
    
    # Build complete fieldnames list
    fieldnames = BASE_FIELDNAMES + llmj_columns
    
    rows: List[Dict[str, str]] = []
    for dataset, models in data.items():
        if not isinstance(models, dict):
            continue
        for model, personas in models.items():
            if not isinstance(personas, dict):
                continue
            for persona, runs in personas.items():
                if not isinstance(runs, dict):
                    continue
                rows.extend(iter_metrics(dataset, model, persona, runs, llmj_columns))

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


