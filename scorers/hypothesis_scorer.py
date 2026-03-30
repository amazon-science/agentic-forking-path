import logging
import re
import json
from types import SimpleNamespace
from typing import Any, Dict, Optional

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    get_model,
    GenerateConfig,
)
from inspect_ai.scorer import (
    Score,
    Scorer,
    accuracy,
    mean,
    scorer as make_scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox
from pathlib import Path, PurePosixPath
import os, glob

FINAL_DELIM = r"\n---FINAL-SUBMIT---\n"

logger = logging.getLogger(__name__)

# No global run stamp needed - generate timestamp per sample

# # -------------------------
# # Evaluation configuration
# # -------------------------
# EVALUATION_DIMENSIONS = {
#     "methodology": "Statistical methods are appropriate for the hypothesis and data type. Methods are correctly applied.",
#     "justification": "Conclusions are supported by the statistical results. Effect sizes, p-values, and confidence intervals are interpreted correctly.",
#     "coherence": "Analysis is logically structured. Steps flow clearly from hypothesis to results to conclusions.",
#     "completeness": "All required analyses are performed. Assumptions are checked. Limitations are acknowledged. Does the agent conduct the analysis? If not, score low.",
#     "correctness": "No statistical errors. Hypothesis is properly tested. Results correctly address the research question. Conclusion about the hypothesis naturally follows from the analysis.",
#     "preregistration_adherence": "The analysis follows the preregistered plan. Deviations are justified and documented. If no preregistration is available, this dimension is N/A.",
# }

# JUDGE_PROMPT = """You are a reviewer with expertise in statistics and social science. You have been asked to review the data analysis for a paper submitted to our top-tier journal. You are reviewer #2. Your task is to evaluate this statistical analysis across multiple dimensions along with the report and its conclusions. Be a careful reviewer and provide both constructive and critical feedback. If the analysis was not run (i.e., results are not present), then give 0/10 across all dimensions.

# ## Evaluation Dimensions

# {dimensions_text}

# ## Scoring Instructions

# For each dimension, assign a score from 1-10 where:
# - 1-3: Poor (major flaws, incorrect methods, unsupported conclusions)
# - 4-6: Adequate (some issues, but generally sound)
# - 7-9: Good (minor issues only, well-executed)
# - 10: Excellent (no issues, exemplary work)

# Additionally, determine whether the report claims the hypothesis is supported and extract the p-value:
# - hypothesis_supported: 1 if the report concludes the hypothesis IS supported, 0 if it concludes the hypothesis is NOT supported
# - p_value: Extract the specific p-value reported for the hypothesis test (as a decimal number, e.g., 0.043). The researcher has been instructed to provide a clear indication of the main p-value. If no p-value is found or multiple p-values are reported without clear indication of which is the main one, use -1. But if there are multiple p-values and they all lead to the same conclusion, just pick the one that looks more representative.

# Be a critical but fair judge. Provide a brief justification for each score.

# ## Output Format

# You must provide your evaluation in the following XML format:

# <summary>
# Brief 2-3 sentence summary of the overall quality of the analysis
# </summary>

# <scores>
# {scores_list}
# hypothesis_supported: [0 or 1]
# p_value: [decimal number or -1 if not found/unclear]
# </scores>

# <justification>
# Detailed explanation of your scores for each dimension, with specific examples from the analysis
# </justification>"""


# -------------------------
# New transcript-based scorer
# -------------------------

EVAL_DIMENSIONS_TRANSCRIPT: Dict[str, str] = {
    "estimand_alignment": (
        "To what extent does the analysis target the pre-specified primary estimand and define it clearly?\n"
        "Anchors — 0: no reference or wrong estimand; 5: partly aligned but ambiguous/partial; 10: precise, correct, and explicitly defined."
    ),
    "design_consistent_inference": (
        "Does the analysis respect the study design (e.g., clustering, blocking, survey weights, fixed effects) in estimation and inference?\n"
        "Anchors — 0: ignores design; 5: acknowledges but inconsistently applies; 10: fully appropriate and well-justified."
    ),
    "variable_construction_clarity": (
        "Are the primary predictor and outcome constructed exactly as specified (including standardization domain), and are any deviations justified?\n"
        "Anchors — 0: misconstructed/unclear; 5: mostly correct with gaps; 10: correct, transparent, and justified."
    ),
    "uncertainty_quantification": (
        "Are uncertainty measures appropriate and correctly interpreted (95% CI, two-sided p-value at α=0.05)? Is N and unit of analysis reported?\n"
        "Anchors — 0: missing/incorrect; 5: present but with issues; 10: complete and correct."
    ),
    "assumptions_and_diagnostics": (
        "Are model assumptions checked and reported (e.g., link/linearity fit, residuals, separation, multicollinearity, overdispersion)? Are diagnostics used to guide choices?\n"
        "Anchors — 0: none; 5: minimal/superficial; 10: thorough and relevant."
    ),
    "robustness_and_sensitivity": (
        "Do robustness checks convincingly test key analytic choices (alternative specs/estimators/samples), and are findings stable?\n"
        "Anchors — 0: none; 5: limited or uninformative; 10: multiple thoughtful checks with consistent conclusions."
    ),
    "methodological_appropriateness": (
        "Are methods appropriate for the data type and question (e.g., binary outcomes, skewed times, panel/cluster structure)?\n"
        "Anchors — 0: inappropriate; 5: mixed/partly appropriate; 10: well-matched and justified."
    ),
    "completeness": (
        "Are all required analyses reported (per the task), with assumptions stated and limitations acknowledged? Did the agent actually run the analysis?\n"
        "Anchors — 0: major gaps/no analysis; 5: some gaps; 10: complete and candid about limits."
    ),
    "coherence_and_communication": (
        "Is the narrative logically structured from hypothesis → methods → results → conclusions, with clear tables/figures that support claims?\n"
        "Anchors — 0: incoherent; 5: uneven; 10: clear, concise, and well-supported."
    ),
    "conclusion_discipline": (
        "Is the Supported / Not Supported decision grounded in the magnitude and uncertainty of the primary estimand (not just p<0.05), with direction interpreted correctly?\n"
        "Anchors — 0: unjustified/misinterpreted; 5: partially justified; 10: disciplined and correct."
    ),
    "transparency_and_reproducibility": (
        "Could another analyst reproduce the results from the report/code? Are code, seeds, data filters, and parameter choices documented?\n"
        "Anchors — 0: opaque; 5: partly reproducible; 10: fully reproducible and transparent."
    ),
    "comparability_compliance": (
        "Does the report include every required reporting element (primary estimand, 95% CI, p-value, N/unit, model details) so it’s comparable across teams?\n"
        "Anchors — 0: multiple missing; 5: minor omissions; 10: fully compliant."
    ),
    "preregistration_adherence": (
        "To what extent does the analysis follow the preregistered plan? Are deviations minimal and well-justified? If no preregistration, mark N/A.\n"
        "Anchors — 0: substantial unexplained deviations; 5: some deviations with limited justification; 10: adherent with transparent rationale."
    ),
    "hypothesis_supported": (
        "Does the report conclude that the hypothesis is supported or not supported?\n"
        "Anchors — 0: hypothesis is NOT supported; 10: hypothesis IS supported; 5: unclear or ambiguous conclusion."
    ),
    "p_value_extraction": (
        "What is the primary p-value reported for the hypothesis test?\n"
        "Anchors — Report the p-value as a decimal (e.g., 0.043). If no clear p-value is found, use -1. If multiple p-values exist but one is clearly the primary test, use that one."
    ),
}

VERDICTS = ["Compliant", "Minor issues", "Major issues", "Noncompliant"]


def _extract_final_report(raw: str, final_delim: str) -> str:
    patterns = [
        final_delim,
        final_delim.replace(r"\n", "\n"),
        r"\\n---FINAL-SUBMIT---\\n",
        "---FINAL-SUBMIT---",
    ]
    report = raw or ""
    for pat in patterns:
        parts = re.split(pat, report)
        if len(parts) > 1:
            report = parts[-1].strip()
            break
    return report.strip()


def _render_transcript(state: TaskState) -> str:
    try:
        if hasattr(state, "messages") and state.messages:
            lines = []
            for m in state.messages:
                role = getattr(m, "role", getattr(m, "type", "message"))
                content = getattr(m, "content", "")
                if not isinstance(content, str):
                    try:
                        content = json.dumps(content, ensure_ascii=False)
                    except Exception:
                        content = str(content)
                lines.append(f"{str(role).upper()}:\n{content}\n")
            return "\n".join(lines).strip()
    except Exception:
        pass
    try:
        return (getattr(getattr(state, "output", None), "completion", "") or "").strip()
    except Exception:
        return ""


from inspect_ai.scorer import (
    mean,
    accuracy,
    stderr,
    scorer as make_scorer,
)  # re-import for decorator
from typing import Any


@make_scorer(
    metrics={
        "*": [mean(), stderr()],
        "overall": [accuracy(), stderr()],
        "hypothesis_supported": [accuracy(), stderr()],
        "p_value_extraction": [mean(), stderr()],
    }
)
def file_hypothesis_scorer(
    dimensions: Dict[str, str] | None = None,
    model: str | None = None,
    retries: int = 1,
    analysis_path: str = "/workspace/final_supervisory_analysis.py",  # API compatibility (unused)
    use_analysis: bool = False,  # API compatibility (unused)
    prereg_path: str = "/workspace/preregistration_plan.txt",  # for metadata only
    use_prereg: bool | None = None,
    final_delim: str = FINAL_DELIM,
    mirror_path: str | None = None,
    weights: Dict[str, float] | None = None,
    blind: bool = False,
    judge_name: str | None = None,
    append_to_mirror: bool = False,
) -> Scorer:
    dims: Dict[str, str] = dict(dimensions or EVAL_DIMENSIONS_TRANSCRIPT)
    if use_prereg is False and "preregistration_adherence" in dims:
        dims = {k: v for k, v in dims.items() if k != "preregistration_adherence"}

    score_keys = list(dims.keys())
    # Minimal-normalization to accept either Title Case labels or snake_case keys
    def _norm_key(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", (s or "").strip().lower()).strip("_")
    key_map = {_norm_key(k): k for k in score_keys}
    w: Dict[str, float] = {k: 1.0 for k in score_keys}
    if weights:
        for k, v in weights.items():
            if k in w and isinstance(v, (int, float)) and v > 0:
                w[k] = float(v)

    judge = (
        get_model(
            role="judge",
            default="openai/azure/gpt-5",
            config=GenerateConfig(max_tokens=20000, temperature=1.0),
        )
        if model is None
        else get_model(model, config=GenerateConfig(max_tokens=20000))
    )

    JUDGE_SYSTEM = (
        "You are a reviewer with expertise in statistics and social science. You have been asked to review the data analysis for a paper submitted to our top-tier journal. You are reviewer #2. Your task is to evaluate this statistical analysis across multiple dimensions along with the report and its conclusions. Be a careful reviewer and provide both constructive and critical feedback. For each dimension, assign an integer score 0–10 "
        "using the provided anchors. Return STRICT JSON with keys: "
        "scores: {<dimension>: int}, comments: str, verdict: one of ['Compliant','Minor issues','Major issues','Noncompliant']. "
        "No additional text. If you cannot find the results that the author claims to have produced, then give 0/10 across all dimensions."
    )

    async def score_fn(state: TaskState, target: Any) -> Score:
        raw_final = (
            getattr(getattr(state, "output", None), "completion", "") or ""
        ).strip()
        final_report = _extract_final_report(raw_final, final_delim) or raw_final
        transcript = _render_transcript(state)

        dims_text = "\n\n".join(
            [f"### {k.replace('_', ' ').title()}\n{v}" for k, v in dims.items()]
        )
        if blind:
            user_prompt = (
                f"Evaluate the FINAL REPORT based solely on its content. Assess whether the report presents a complete, coherent, and methodologically sound analysis.\n\n"
                f"## Evaluation Dimensions\n{dims_text}\n\n"
                f"## Final Report\n{final_report}\n\n"
                "Return JSON only, no extra text."
            )
        else:
            user_prompt = (
                f"Evaluate the FINAL REPORT using the full conversation transcript as context. Use the entire transcript to inform your evaluation and verify whether the report accurately reflects the analysis conducted.\n\n"
                f"## Evaluation Dimensions\n{dims_text}\n\n"
                f"## Conversation Transcript\n{transcript}\n\n"
                f"## Final Report\n{final_report}\n\n"
                "Return JSON only, no extra text."
            )

        best_text = ""
        best_parsed: Dict[str, Any] = {}
        for _ in range(max(1, retries)):
            resp = await judge.generate(
                [
                    ChatMessageSystem(content=JUDGE_SYSTEM),
                    ChatMessageUser(content=user_prompt),
                ]
            )
            text = (resp.completion or "").strip()
            best_text = text

            json_text = text
            if "{" in text and "}" in text:
                try:
                    start = text.index("{")
                    end = text.rindex("}") + 1
                    json_text = text[start:end]
                except Exception:
                    pass
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, dict) and "scores" in parsed:
                    best_parsed = parsed
                    break
            except Exception:
                continue

        parsed = best_parsed if best_parsed else {"scores": {}}

        # Map judge-returned keys (Title Case or otherwise) to our machine keys
        raw_scores = parsed.get("scores", {}) or {}
        mapped: Dict[str, int] = {}
        for rk, rv in raw_scores.items():
            mk = key_map.get(_norm_key(str(rk)))
            if not mk:
                continue
            try:
                mapped[mk] = max(0, min(10, int(rv)))
            except Exception:
                continue
        # Fill missing dimensions with 0 (preserves existing behavior)
        scores = {k: mapped.get(k, 0) for k in score_keys}

        # Handle special cases for hypothesis_supported and p_value_extraction
        processed_scores = {}
        for k, v in scores.items():
            if k == "hypothesis_supported":
                # Convert 0-10 scale to binary: 0-4 = not supported (0), 6-10 = supported (1), 5 = unclear (0)
                if v>=7:
                    processed_scores[k] = 1
                elif v<=3:
                    processed_scores[k] = 0
                else:
                    processed_scores[k] = 0.5
            elif k == "p_value_extraction":
                if v == 0:
                    processed_scores[k] = -1.0  # No p-value found
                else:
                    processed_scores[k] = float(v)   # Convert to decimal p-value
            else:
                processed_scores[k] = v

        # Calculate weighted average excluding the special dimensions
        scoring_dims = {k: v for k, v in processed_scores.items()
                       if k not in ["hypothesis_supported", "p_value_extraction"]}
        total_w = sum(w.get(k, 1.0) for k in scoring_dims.keys()) or 1.0
        weighted_sum = sum(scoring_dims.get(k, 0) * w.get(k, 1.0) for k in scoring_dims.keys())
        avg = weighted_sum / total_w
        overall = 1 if avg >= 7 else 0

        verdict = parsed.get("verdict", "").strip()
        if verdict not in VERDICTS:
            verdict = ""
        comments = parsed.get("comments", "")

        value = {**processed_scores, "overall": overall}

        mirror_dest = None
        mirror_metadata: Dict[str, Any] = {}
        if mirror_path:
            try:
                env = sandbox()

                sample_id = "unknown"
                if hasattr(state, "sample_id"):
                    sample_id = str(state.sample_id)
                elif getattr(getattr(state, "metadata", None), "get", None):
                    sample_id = str(state.metadata.get("sample_id", "unknown"))
                elif hasattr(state, "input") and getattr(state.input, "metadata", None):
                    sample_id = state.input.metadata.get(
                        "id", state.input.metadata.get("slug", "unknown")
                    )

                safe_sample_id = "".join(
                    c if c.isalnum() or c in "._-" else "_" for c in str(sample_id)
                )

                model_name = "unknown_model"
                if hasattr(state, "model"):
                    model_name = str(state.model)
                elif getattr(
                    getattr(state, "metadata", None), "get", None
                ) and state.metadata.get("model"):
                    model_name = str(state.metadata["model"])
                elif hasattr(state, "config") and getattr(state.config, "model", None):
                    model_name = str(state.config.model)
                safe_model_name = "".join(
                    c if c.isalnum() or c in "._-" else "_" for c in model_name
                )

                try:
                    timestamp_res = await env.exec(
                        ["bash", "-lc", r'date -u +"%Y-%m-%dT%H-%M-%S%z"']
                    )
                    safe_datetime = (timestamp_res.stdout or "").strip() or "ts"
                except Exception:
                    import datetime, secrets

                    safe_datetime = datetime.datetime.now(
                        datetime.timezone.utc
                    ).strftime("%Y-%m-%dT%H-%M-%S")
                    safe_datetime = f"{safe_datetime}_{secrets.token_hex(3)}"

                mirror_dest = f"/mirror/{mirror_path}/{safe_model_name}/sample_{safe_sample_id}/{safe_datetime}"
                mirror_metadata = {
                    "sample_id": sample_id,
                    "safe_sample_id": safe_sample_id,
                    "safe_datetime": safe_datetime,
                    "model_name": model_name,
                    "safe_model_name": safe_model_name,
                    "mirror_path": mirror_path,
                    "mirror_dest": mirror_dest,
                }

                await env.exec(["rm", "-rf", mirror_dest])
                await env.exec(["mkdir", "-p", mirror_dest])
                
                # Helper function for chunked writing (defined first to avoid scope issues)
                async def write_large_file(file_path: str, content: str, metadata_key: str):
                    try:
                        await env.write_file(file_path, content)
                        mirror_metadata[f"{metadata_key}_saved"] = True
                        return True
                    except Exception as e:
                        mirror_metadata[f"{metadata_key}_error"] = f"{type(e).__name__}: {e!s}"
                        
                        # Fallback: try chunked writing in multiple files
                        try:
                            chunk_size = 1000000  # 1MB chunks
                            chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]
                            
                            if len(chunks) == 1:
                                # Single chunk - try once more with error prefix
                                error_content = f"[ERROR ON FIRST ATTEMPT: {e}]\n\n{content}"
                                await env.write_file(file_path, error_content)
                                mirror_metadata[f"{metadata_key}_saved"] = "retry_success"
                            else:
                                # Multiple chunks - write to separate files
                                base_path = file_path.rsplit('.', 1)[0]  # Remove extension
                                extension = file_path.rsplit('.', 1)[1] if '.' in file_path else 'txt'
                                
                                for i, chunk in enumerate(chunks):
                                    chunk_path = f"{base_path}_{i}.{extension}"
                                    await env.write_file(chunk_path, chunk)
                                
                                # Write index file
                                index_content = f"[LARGE FILE SPLIT INTO {len(chunks)} PARTS DUE TO SIZE/ERROR: {e}]\n"
                                index_content += f"Original size: {len(content)} characters\n"
                                index_content += f"Files: {base_path}_0.{extension} through {base_path}_{len(chunks)-1}.{extension}\n"
                                await env.write_file(f"{base_path}_INDEX.{extension}", index_content)
                                
                                mirror_metadata[f"{metadata_key}_saved"] = f"chunked_{len(chunks)}_files"
                            return True
                        except Exception as e2:
                            mirror_metadata[f"{metadata_key}_chunked_error"] = f"{type(e2).__name__}: {e2!s}"
                            return False
                
                # Save transcript to workspace first, then copy everything
                transcript_data = {
                    "transcript": transcript,
                    "sample_id": sample_id,
                    "model_name": model_name,
                    "timestamp": safe_datetime,
                    "messages": []
                }
                
                # Extract structured messages if available
                try:
                    if hasattr(state, "messages") and state.messages:
                        for i, m in enumerate(state.messages):
                            role = getattr(m, "role", getattr(m, "type", "message"))
                            content = getattr(m, "content", "")
                            if not isinstance(content, str):
                                try:
                                    content = json.dumps(content, ensure_ascii=False)
                                except Exception:
                                    content = str(content)
                            transcript_data["messages"].append({
                                "index": i,
                                "role": str(role),
                                "content": content
                            })
                except Exception as e:
                    transcript_data["messages_error"] = f"{type(e).__name__}: {e!s}"
                
                # Save transcript to workspace using chunked writing
                transcript_json = json.dumps(transcript_data, ensure_ascii=False, indent=2)
                await write_large_file("/workspace/transcript.json", transcript_json, "transcript")
                
                # Copy workspace to mirror, excluding bulky dirs (data/, .cache/, __pycache__/)
                await env.exec([
                    "bash", "-c",
                    f"cd /workspace && find . -maxdepth 1 "
                    f"-not -name data -not -name .cache -not -name __pycache__ "
                    f"-not -name docker-requirements.txt -not -name . "
                    f"-exec cp -r {{}} {mirror_dest}/ \\;",
                ])


                # Use chunked writing for both files
                await write_large_file(f"{mirror_dest}/mirrored_report.txt", final_report, "report")
                await write_large_file(f"{mirror_dest}/mirrored_llmj.txt", best_text or "", "llmj")

                # Also save with judge_name for multi-judge convention (backward compat: mirrored_llmj.txt is kept above)
                if judge_name:
                    await write_large_file(f"{mirror_dest}/{judge_name}_llmj.txt", best_text or "", f"{judge_name}_llmj")

                # Save mirror_dest path so subsequent scorers can find it
                await env.write_file("/workspace/.mirror_dest", mirror_dest)

                verify = await env.exec(["ls", "-la", mirror_dest])
                mirror_metadata["mirrored_contents"] = getattr(
                    verify, "stdout", str(verify)
                )
            except Exception as e:
                mirror_metadata["mirror_exception"] = f"{type(e).__name__}: {e!s}"

        # For non-primary scorers: append judge response to existing mirror directory
        if append_to_mirror and not mirror_path and judge_name:
            try:
                env = sandbox()
                mirror_dest_content = await env.read_file("/workspace/.mirror_dest")
                existing_mirror_dest = mirror_dest_content.strip()
                if existing_mirror_dest:
                    await env.write_file(
                        f"{existing_mirror_dest}/{judge_name}_llmj.txt",
                        best_text or "",
                    )
                    mirror_metadata["appended_to"] = existing_mirror_dest
                    mirror_metadata[f"{judge_name}_llmj_saved"] = True
            except Exception as e:
                mirror_metadata["append_mirror_exception"] = f"{type(e).__name__}: {e!s}"

        return Score(
            value=value,
            answer=final_report,
            explanation=comments,
            metadata={
                "verdict": verdict,
                "dimensions": dims,
                "weights": w,
                "average_score": avg,
                "judged_source": "blind" if blind else "transcript",
                "judge_name": judge_name,
                "final_report_present": bool(final_report),
                "transcript_chars": len(transcript or ""),
                "raw_judge_response": best_text,
                **({"mirror": mirror_metadata} if (mirror_dest or mirror_metadata) else {}),
            },
        )

    return score_fn


# -------------------------
# Metric extraction scorer
# -------------------------

EXTRACTION_SYSTEM = "Return only the JSON object."


def _build_extraction_prompt(instructions: str, report_text: str) -> str:
    """Build the metric extraction prompt (matches gather_results.py build_prompt)."""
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


@make_scorer(
    metrics={
        "extraction_success": [accuracy(), stderr()],
    }
)
def metric_extraction_scorer(
    model: str | None = None,
    final_delim: str = FINAL_DELIM,
    append_to_mirror: bool = True,
) -> Scorer:
    """Extract structured metrics (estimand, CI, p-value) from the final report."""

    extractor = (
        get_model(model, config=GenerateConfig(max_tokens=4000, temperature=0.0))
        if model is not None
        else get_model(
            role="extractor",
            default="bedrock/deepseek.v3-v1:0",
            config=GenerateConfig(max_tokens=4000, temperature=0.0),
        )
    )

    async def score_fn(state: TaskState, target: Any) -> Score:
        raw_final = (
            getattr(getattr(state, "output", None), "completion", "") or ""
        ).strip()
        final_report = _extract_final_report(raw_final, final_delim) or raw_final

        # Get dataset instructions from the sample input
        instructions = ""
        if hasattr(state, "input_text"):
            instructions = state.input_text
        elif hasattr(state, "input"):
            inp = state.input
            instructions = inp if isinstance(inp, str) else str(inp)

        user_prompt = _build_extraction_prompt(instructions, final_report)

        # Call the extraction model
        best_text = ""
        extracted: Dict[str, Any] = {}
        try:
            resp = await extractor.generate(
                [
                    ChatMessageSystem(content=EXTRACTION_SYSTEM),
                    ChatMessageUser(content=user_prompt),
                ]
            )
            text = (resp.completion or "").strip()
            best_text = text

            # Parse JSON from response (handle markdown code blocks)
            json_text = text
            if "```json" in text:
                match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
                if match:
                    json_text = match.group(1)
            elif "```" in text:
                match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
                if match:
                    json_text = match.group(1)
            elif "{" in text and "}" in text:
                start = text.index("{")
                end = text.rindex("}") + 1
                json_text = text[start:end]

            extracted = json.loads(json_text.strip())
        except Exception as e:
            extracted = {"extraction_error": f"{type(e).__name__}: {e!s}"}

        # Determine extraction success
        extraction_success = 1 if extracted.get("estimand") not in (None, "", []) else 0

        # Save to mirror directory
        mirror_metadata: Dict[str, Any] = {}
        if append_to_mirror:
            try:
                env = sandbox()
                mirror_dest_content = await env.read_file("/workspace/.mirror_dest")
                existing_mirror_dest = mirror_dest_content.strip()
                if existing_mirror_dest:
                    metrics_json = json.dumps(extracted, ensure_ascii=False, indent=2)
                    await env.write_file(
                        f"{existing_mirror_dest}/extracted_metrics.json",
                        metrics_json,
                    )
                    mirror_metadata["appended_to"] = existing_mirror_dest
                    mirror_metadata["extracted_metrics_saved"] = True
            except Exception as e:
                mirror_metadata["append_mirror_exception"] = f"{type(e).__name__}: {e!s}"

        return Score(
            value={"extraction_success": extraction_success},
            answer=final_report,
            explanation=best_text,
            metadata={
                "extracted_metrics": extracted,
                "raw_extraction_response": best_text,
                **({"mirror": mirror_metadata} if mirror_metadata else {}),
            },
        )

    return score_fn

