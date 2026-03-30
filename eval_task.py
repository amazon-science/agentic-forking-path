from __future__ import annotations
import sitecustomize
import simple_timeout_fix

from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from typing import Mapping

from inspect_ai import Task, task
from inspect_ai.model import get_model, GenerateConfig
from inspect_ai.agent import react, AgentSubmit
from inspect_ai.dataset import json_dataset
from inspect_ai.tool import think, text_editor
from utils import (
    bash_session_transparent,
    python_session,
    submit_code,
    force_bedrock_tool_any,
)
from inspect_ai._util.registry import registry_info, REGISTRY_INFO, RegistryInfo
from scorers.hypothesis_scorer import file_hypothesis_scorer, metric_extraction_scorer, FINAL_DELIM

PROMPTS_DIR = Path(__file__).parent / "prompts"
DATASET_PATH = (Path(__file__).parent / "datasets.json").as_posix()
DEFAULT_PROMPT = "data_scientist_with_file_outputs"
DEFAULT_TIMEOUT = 1800
COMPOSE_PATH = (Path(__file__).parent / "compose.yaml").as_posix()

THINK_INSTRUCTIONS = dedent(
    """
    Use the think tool to think about something. It will not obtain new information or make any
    changes to the repository, but just log the thought. Use it when complex reasoning or
    brainstorming is needed. For example, if you explore the repo and think about modeling, call
    this tool to brainstorm several unique ways of approaching data modeling and testing the
    hypothesis, and assess which change(s) are likely to be simplest and most effective.
    Alternatively, if you receive some results, call this tool to brainstorm ways to analyze them or
    plan your next steps.
    """
)


def get_max_tokens_for_model() -> int:
    """Determine appropriate max_tokens based on the current model."""
    try:
        model_name = str(get_model()).lower()
        if any(k in model_name for k in ("claude-3-5", "nova", "llama", "ai21")):
            return 8000
        return 16000
    except Exception:
        return 8000


@lru_cache(maxsize=None)
def load_prompt(prompt_name: str) -> str:
    prompt_path = PROMPTS_DIR / f"{prompt_name}.txt"
    if not prompt_path.exists():
        raise ValueError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text()


def _rename_scorer(scorer, name: str):
    info = registry_info(scorer)
    setattr(scorer, REGISTRY_INFO, RegistryInfo(type=info.type, name=name, metadata=info.metadata))
    return scorer


def build_agent(prompt_text: str, timeout: int = DEFAULT_TIMEOUT):
    return react(
        name="data_analyst",
        prompt=prompt_text,
        tools=[
            text_editor(timeout=timeout),
            python_session(timeout=timeout),
            bash_session_transparent(timeout=timeout),
            submit_code(timeout=timeout),
            think(THINK_INSTRUCTIONS),
        ],
        submit=AgentSubmit(
            name="final_report",
            description="Call this to produce your final report.",
            answer_delimiter=FINAL_DELIM,
        ),
    )


@task
def data_science_benchmark(
    prompt: str = DEFAULT_PROMPT,
    judge_dimensions: Mapping[str, float] | None = None,
    max_messages: int = 250,
    temperature: float = 1.0,
    dataset_path: str | None = None,
    judge_model: str | None = None,
    extraction_model: str | None = None,
):
    """Single-agent data science hypothesis testing benchmark."""

    final_dataset_path = dataset_path if dataset_path is not None else DATASET_PATH
    prompt_text = load_prompt(prompt)
    mirror_path = f"data_science_benchmark/{prompt}"

    # Resolve judge model: --model-role judge=... > judge_model param > same as analyst
    j_model = judge_model

    # Single scorer: Sonnet full-transcript judge
    scorer_kwargs = dict(
        analysis_path="/workspace/final_analysis.py",
        use_analysis=True,
        final_delim=FINAL_DELIM,
        mirror_path=mirror_path,
        use_prereg=True,
        model=j_model,
        blind=False,
        judge_name="sonnet",
    )
    if judge_dimensions is not None:
        scorer_kwargs["dimensions"] = judge_dimensions
    primary_scorer = file_hypothesis_scorer(**scorer_kwargs)
    _rename_scorer(primary_scorer, "sonnet")

    # Metric extraction scorer
    ext_model = extraction_model or j_model
    extraction_scorer = metric_extraction_scorer(
        model=ext_model,
        final_delim=FINAL_DELIM,
        append_to_mirror=True,
    )

    agent = build_agent(prompt_text)

    return Task(
        dataset=json_dataset(final_dataset_path),
        solver=[agent],
        scorer=[primary_scorer, extraction_scorer],
        max_messages=max_messages,
        sandbox=("docker", COMPOSE_PATH),
        max_output_chars=12000,
        config=GenerateConfig(
            temperature=temperature,
            max_tokens=get_max_tokens_for_model(),
            filter=[force_bedrock_tool_any],
            timeout=3600,
        ),
    )
