# force_bedrock_any.py
from __future__ import annotations

from typing import Optional

from inspect_ai.model import GenerateFilter, GenerateInput, Model
from inspect_ai.tool import ToolChoice

def force_bedrock_tool_any(
    model: Model,
    messages,
    tools,
    tool_choice: Optional[ToolChoice],
    config,
):
    """
    GenerateFilter that forces Bedrock tool_choice to 'any'
    whenever tools are available (i.e., we're in a tool-using turn).

    This is specifically to fix models that, under 'auto', like to
    "think out loud" instead of emitting a tool call.
    """

    # Only touch Bedrock models
    model_name = getattr(model, "name", None) or ""
    if not model_name.startswith("bedrock/"):
        return None

    # If there are no tools in play, don't interfere
    if not tools:
        return None

    # If the solver isn't asking for tools, don't interfere
    if tool_choice is None:
        return None

    # If tool_choice is already “none”, leave it alone
    # (this would be a final-answer step, etc.)
    if isinstance(tool_choice, str) and tool_choice.lower() in {"none"}:
        return None

    # At this point we know: Bedrock model + tools in play + solver wants tools.
    # Treat whatever Inspect is passing ("auto", etc.) as “any”.
    new_tool_choice: ToolChoice = "any"  # Inspect’s ToolChoice supports this literal

    return GenerateInput(
        messages=messages,
        tools=tools,
        tool_choice=new_tool_choice,
        config=config,
    )
