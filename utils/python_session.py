"""
Stateful Python REPL tool built on top of inspect.ai's ``bash_session``.

This exposes a ``python_session`` tool that the agents can call to execute Python
snippets in a persistent interpreter running inside the task sandbox. Variables,
imports, and filesystem effects survive across calls for each logical session.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Literal, Optional

from inspect_ai.tool import ToolError, bash_session as base_bash_session, tool
from inspect_ai.util import StoreModel, store_as

DEFAULT_START_COMMAND = "python3 -u -i -q"
MAX_PAYLOAD_CHARS = 32000  # Increased from 8000 to support longer data science scripts

PROMPT_SENTINEL = "__INSPECT_PYREADY__"
MAX_WAIT_SECONDS = 300  # 5 minutes
POLL_INTERVAL_SECONDS = 2  # how long each inner read waits for output (int for bash_session)


class PythonSessionStore(StoreModel):
    """Per-session interpreter lifecycle flags."""

    started: bool = False
    start_command: str = DEFAULT_START_COMMAND
    command_running: bool = False


@dataclass
class PythonSessionConfig:
    start_command: str
    timeout: int | None
    user: str | None


def _encode_for_exec(snippet: str) -> str:
    """Encode arbitrary Python source for safe, single-line submission."""
    encoded = base64.b64encode(snippet.encode("utf-8")).decode("ascii")
    return (
        "__inspect_code = __import__('base64').b64decode(\""
        + encoded
        + "\").decode('utf-8')\n"
        "exec(compile(__inspect_code, '<python_session>', 'exec'), globals(), locals())\n"
        "del __inspect_code\n"
    )


def _has_prompt(text: str) -> bool:
    """Check if accumulated output contains the prompt sentinel."""
    return PROMPT_SENTINEL in text


def _strip_sentinel(text: str) -> str:
    """Remove all prompt sentinel occurrences from output."""
    result = text.replace(PROMPT_SENTINEL + "\n", "")
    result = result.replace(PROMPT_SENTINEL, "")
    return result


@tool()
def python_session(
    timeout: int | None = None,
    user: str | None = None,
    instance: str | None = None,
    start_command: str = DEFAULT_START_COMMAND,
):
    """
    Persistent Python interpreter session (stateful, sandboxed).

    Use this tool when you need a long-lived Python environment inside the task sandbox.
    State (imports, variables, files) persists across calls for a given logical session.

    Example:
        ```
        python_session()(action="run", payload="x = 2\nprint(x)")
        python_session()(action="run", payload="print(x * 5)")
        python_session()(action="read")
        ```
        Use `instance="analysis-1"` (or similar) when you need multiple parallel interpreters.

    Args:
        timeout: Optional per-call timeout (seconds) passed through to ``bash_session``.
        user: Optional user/uid for the interpreter process (advanced; usually leave unset).
        instance: Default logical session id. Supply unique values to isolate parallel REPLs.
        start_command: Shell command used to launch the interpreter (default: ``python3 -u -i -q``).
            If you customise this value, provide a unique ``instance`` to avoid reusing an
            existing interpreter started with a different command.

    Tool call arguments (from the agent/model):
        action: One of ``{"run","input","read","interrupt","restart"}``.
        payload: Text payload for ``run``/``input`` actions.
        instance: Optional per-call logical session id (overrides the default ``instance``).
    """

    base_config = PythonSessionConfig(
        start_command=start_command,
        timeout=timeout,
        user=user,
    )
    default_instance = instance

    def _normalize_instance(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        return value or None

    async def execute(
        action: Literal["run", "input", "read", "interrupt", "restart"],
        payload: Optional[str] = None,
        instance: Optional[str] = None,
    ) -> str:
        """Interact with a persistent Python interpreter inside the sandbox.

        Args:
            action: One of ``{"run", "input", "read", "interrupt", "restart"}``.
                ``run`` executes the provided code snippet, ``input`` sends raw
                stdin (useful for responding to ``input()`` prompts), ``read``
                fetches any buffered output without sending input, ``interrupt``
                issues a Ctrl+C, and ``restart`` restarts the interpreter.
            payload: Text payload for ``run`` or ``input`` actions. Ignored for
                other actions. May be an empty string when ``action="input"``.
            instance: Optional logical session id to isolate parallel REPLs. When
                omitted, calls share the default session configured on tool creation.

        Returns:
            Accumulated stdout/stderr produced by the interpreter during this call.
        """
        session_id = _normalize_instance(instance) or _normalize_instance(default_instance)
        # If no instance specified, use a distinct default to avoid conflicts with bash_session tools
        if session_id is None:
            session_id = "python_default"
        # Ensure distinct sessions get their own bash_session + interpreter state.
        # Use a short wait_for_output so our polling loop controls the cadence,
        # not the default 30-second wait inside bash_session.
        inner = base_bash_session(
            timeout=base_config.timeout,
            wait_for_output=POLL_INTERVAL_SECONDS,
            user=base_config.user,
            instance=session_id,
        )

        store = store_as(PythonSessionStore, instance=session_id)
        start_command_changed = store.started and store.start_command != base_config.start_command
        # Keep the launch command in sync with the tool configuration (allows restart/new sessions).
        store.start_command = base_config.start_command
        outputs: list[str] = []

        async def ensure_started() -> str:
            if store.started:
                return ""
            # Start the interpreter
            await inner(action="type_submit", input=store.start_command)
            # Set unique prompt for completion detection
            prompt_setup = (
                f"import sys; sys.ps1 = '{PROMPT_SENTINEL}\\n'; sys.ps2 = ''"
            )
            await inner(action="type_submit", input=prompt_setup)
            store.started = True
            store.command_running = False
            return ""  # Suppress startup/prompt-setup noise

        def require_payload(kind: str, *, allow_blank: bool = False) -> str:
            if payload is None or (not allow_blank and not payload.strip()):
                raise ToolError(
                    f"`payload` is required for action='{kind}'. "
                    f"Provide the Python code or stdin text to send."
                )
            if len(payload) > MAX_PAYLOAD_CHARS:
                raise ToolError(
                    f"Python snippet too long ({len(payload)} chars). "
                    f"Limit is {MAX_PAYLOAD_CHARS} characters per call."
                )
            return payload

        auto_restart_needed = start_command_changed and action != "restart"
        if auto_restart_needed:
            outputs.append(await inner(action="restart"))
            store.started = False
            outputs.append(await ensure_started())

        async def _poll_for_output(wait_for_prompt: bool) -> str:
            """Poll bash_session read, accumulating output.

            Args:
                wait_for_prompt: If True (for 'run'), keep polling until the
                    prompt sentinel appears or timeout. If False (for 'read'),
                    return as soon as any non-empty output arrives.

            Returns:
                Accumulated output with sentinel stripped.
            """
            accumulated: list[str] = []
            start = time.monotonic()

            while time.monotonic() - start < MAX_WAIT_SECONDS:
                chunk = await inner(action="read")
                if chunk:
                    accumulated.append(chunk)
                    full = "".join(accumulated)

                    if _has_prompt(full):
                        store.command_running = False
                        return _strip_sentinel(full)

                    if not wait_for_prompt:
                        # For 'read': got some output, do one more read
                        # to capture any rapid subsequent output, then return.
                        # The inner read blocks up to POLL_INTERVAL_SECONDS
                        # if idle, so no extra sleep needed.
                        extra = await inner(action="read")
                        if extra:
                            accumulated.append(extra)
                            full = "".join(accumulated)
                            if _has_prompt(full):
                                store.command_running = False
                        return _strip_sentinel("".join(accumulated))

                # No output yet — inner read already waited POLL_INTERVAL_SECONDS,
                # so loop immediately for the next poll.

            # Timeout — return whatever we accumulated
            full = "".join(accumulated)
            if _has_prompt(full):
                store.command_running = False
            return _strip_sentinel(full)

        if action == "restart":
            store.started = False
            store.command_running = False
            outputs.append(await inner(action="restart"))
            outputs.append(await ensure_started())
            return "".join(filter(None, outputs))

        if action in ("run", "input"):
            outputs.append(await ensure_started())

        match action:
            case "run":
                snippet = require_payload("run")
                store.command_running = True
                initial = await inner(
                    action="type_submit", input=_encode_for_exec(snippet)
                )

                # Check if initial output already contains prompt (fast commands)
                if initial and _has_prompt(initial):
                    store.command_running = False
                    return _strip_sentinel(initial)

                # Slow path — poll until prompt or timeout
                accumulated = [initial] if initial else []
                more = await _poll_for_output(wait_for_prompt=True)
                if accumulated:
                    return _strip_sentinel("".join(accumulated)) + more
                return more

            case "input":
                stdin_text = require_payload("input", allow_blank=True)
                initial = await inner(action="type_submit", input=stdin_text)

                if initial and _has_prompt(initial):
                    store.command_running = False
                    return _strip_sentinel(initial)

                # Poll for completion
                accumulated = [initial] if initial else []
                more = await _poll_for_output(wait_for_prompt=True)
                if accumulated:
                    return _strip_sentinel("".join(accumulated)) + more
                return more

            case "read":
                if not store.started:
                    return ""
                if not store.command_running:
                    # Interpreter is idle — quick single read
                    chunk = await inner(action="read")
                    return _strip_sentinel(chunk) if chunk else ""
                # Command running — wait for output or prompt
                return await _poll_for_output(wait_for_prompt=False)

            case "interrupt":
                if not store.started:
                    return ""
                store.command_running = False
                outputs.append(await inner(action="interrupt"))

            case _:
                raise ToolError(f"Unsupported action '{action}'.")

        return "".join(filter(None, outputs))

    return execute
