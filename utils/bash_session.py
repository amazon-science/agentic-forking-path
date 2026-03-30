# bash_session_strict.py
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from inspect_ai.tool import tool, bash_session as base_bash_session, ToolError
from inspect_ai.tool._tool import  ToolError
# from inspect_ai.util import sandbox
import time


def raise_and_return(msg: str):
    """Raise a ToolError (for Inspect) and return msg (for Anthropic)."""
    try:
        raise ToolError(msg)
    finally:
        # Always return text so content is non-empty
        return f"[tool_error] {msg}"

class BashArgs(BaseModel):
    action: Literal["type_submit", "restart", "read", "interrupt", "type"] = Field(
        description="Action to perform for the interactive bash session."
    )
    input: Optional[str] = Field(
        default=None,
        description="Command or interactive input when action='type_submit' or 'type'; ignored for other actions.",
        max_length=32000,  # Increased from 8000 to support longer commands and scripts
    )
    instance: Optional[str] = Field(
        default=None,
        description="Session id. Provide a stable value to reuse a long-lived shell; omit for the default session."
    )

@tool()
def bash_session_strict(
    timeout: int | None = None,
    user: str | None = None,
    instance: str | None = None,
):
    """
    Interactive bash session .

    Use this tool to run shell commands and interact with a long-lived bash process.

    Args:
        timeout: Optional per-call timeout (seconds) applied to the underlying shell action.
        user: Optional user name/uid for the shell process (advanced; usually leave unset).
        sandbox: Optional sandbox name/type; inherit the task’s active sandbox by default.
        instance: Optional default session id to pre-set on the tool. You can still pass a
                  different `instance` per call in the tool arguments to isolate sessions.

    Tool call arguments (from the model / agent):
        action: One of {"type_submit","restart","read","interrupt"} controlling how to interact:
                - "type_submit": send `input` to bash, add newline, wait for output.
                - "restart": restart the bash process for the given `instance`.
                - "read": fetch any pending stdout/stderr without sending input.
                - "interrupt": send SIGINT to the running process.
        input:  Command or interactive text to send (required for "type_submit"; ignored otherwise).
        instance: Session id to select or create an isolated long-lived bash process.

    Notes:
        - This wrapper **reuses the existing task sandbox** (no new containers), avoiding “empty directory”
          issues from starting a separate environment.
        - For multiple parallel subtasks, choose distinct `instance` ids to isolate sessions.
    """

    # Bind to the official tool so behavior/sessions match the stock implementation.
    inner = base_bash_session(timeout=timeout, user=user, instance=instance)

    async def execute(        action: Literal["type_submit", "read", "interrupt"],
        input: str = "",):
        r"""
        Interact with a bash shell by sending it input text and retrieving output
        from it. There is no guarantee that all output will be returned in a
        single call. Call this function multiple times to retrieve additional
        output from the shell.

        If action='type_submit', you MUST provide `input` with the command to run.
        If action in {'read', 'interrupt'}, `input` is ignored (but required by schema).
        To recover from an error: retry with action='type_submit' and a concrete `input` command
        (e.g., `ls -la`), or use action='read' to fetch output without sending input.

        USAGE NOTES:
        - Ensure that the shell is at a command prompt (typically when the
          output ends in "$ " or "# ") before submitting a new command.
        - Control characters must be sent as Unicode escape sequences (e.g., use
          "\u0003" for Ctrl+C/ETX, "\u0004" for Ctrl+D/EOT). The literal string
          "Ctrl+C" will not be interpreted as a control character.
        - Use the "read" action to retrieve output from the shell without
          sending any input. This is useful for long-running commands that
          produce output over time. The "read" action will return any new output
          since the last call.
        - If a long-running command is in progress, additional input to execute
          a new command will not be processed until the previous completes. To
          abort a long-running command, use the "interrupt" action:
          `bash_session_strict(action="interrupt")`

        Example use case:
        - For a short-running command with a nominal amount of output, a single
          call may suffice.
          ```
          bash_session_strict(action="type_submit", input="echo foo") -> "foo\nuser@host:/# "
          ```
        - For a long-running command with output over time, multiple calls to are needed.
          ```
          bash_session_strict(action="type_submit", input="tail -f /tmp/foo.log") -> <some output>
          bash_session_strict(action="read") -> <more output>
          # Send interrupt (Ctrl+C)
          bash_session_strict(action="interrupt") -> "<final output>^Cuser@host:/# "
          ```
        - Interactive command awaiting more input from the user.
          ```
          bash_session_strict(action="type_submit", input="ssh fred@foo.com") -> "foo.com's password: "
          bash_session_strict(action="type_submit", input="secret") -> "fred@foo.com:~$ "
          ```
        - Multi-line Python script:
          ```
          bash_session_strict(action="type_submit", input="cat > script.py << 'EOF'\\\\nimport pandas as pd\\\\nprint('hello')\\\\nEOF")
          ```
        Args:
          action: The action to execute:
                - "type_submit": Send input followed by a return key
                - "read": Read any new output without sending input
                - "interrupt": Send a Ctrl+C (ETX character) to interrupt the current process
          input: The input to send to the shell.
                **REQUIRED** for "type_submit" actions. 
                Will be ignored for "read", or "interrupt" actions.

        Returns:
          The accumulated output of the shell.
        """

        # 1) Strict validation of per-call args

        match action:
            case "type_submit":
                if input is None or input == "":
                    return ToolError(
                        f"'input' is required for '{action}' action. "
                        f"You must provide the text/command to send to bash. "
                        f"Example: bash_session_strict(action='type_submit', input='ls -la'). "
                        f"Use action='read' to retrieve output without sending input."
                    )
            case "read" | "interrupt":
                input = None

        # # 2) Touch the active sandbox so we attach to the SAME environment as the task
        # #    (this ensures mounts/workspace are the same; no fresh/empty FS).
        # await sandbox()

        # 3) Delegate to the official tool with the validated args
        return await inner(action=action, input=input)

    return execute


@tool()
def bash_session_transparent(
    timeout: Optional[int] = None,
    user: Optional[str] = None,
    instance: Optional[str] = None,
):
    """
    Interactive Bash session (stateful, sandboxed).

    Use this tool to run shell commands inside a long-lived Bash process. The same
    session persists across calls for a given `instance`, so files and working
    directory state are preserved.

    Session actions (model MUST follow these rules):
      - action="type_submit": Execute a concrete command. You MUST provide non-empty `input`.
      - action="read": Retrieve any new stdout/stderr without sending input. Use this to:
          * check whether the previous command finished
          * flush/collect incremental output
          * confirm you’re at a shell prompt
      - action="interrupt": Send Ctrl+C (SIGINT) to stop the running process.

    Do NOT call "type_submit" with an empty or whitespace `input`. If you need to
       probe the shell or flush output, call action="read" instead. Blank submits
       waste tokens and can trigger tool errors.

    Args:
        timeout: Per-call timeout (seconds) enforced by the underlying shell tool.
        user:    Optional user/uid for the shell process (advanced; usually unset).
        instance:Logical session id. Use distinct ids to isolate parallel subtasks.

    Tool call arguments (from the model/agent):
        action: {"type_submit","read","interrupt"}
        input:  Command text for "type_submit" (REQUIRED). Ignored for "read"/"interrupt".
        instance: Optional override of the default session id per call.

    Notes:
        - This wrapper reuses the task’s active sandbox so paths/mounts match the task.
        - For parallel work, choose distinct `instance` ids (e.g., "sample-17", "epoch-2").
        - If you see a password prompt or other interactive program, you must provide
          the next expected input explicitly via "type_submit".

    Examples:
        bash_session_transparent(action="type_submit", input="ls -la")
        bash_session_transparent(action="read")      # fetch more output / confirm prompt
        bash_session_transparent(action="interrupt") # stop a long-running command
    """

    inner = base_bash_session(timeout=timeout, user=user, instance=instance)

    # simple, per-instance soft guard against rapid-fire empty submits
    last_read_at = {"ts": 0.0}

    async def execute(
        action: Literal["type_submit", "read", "interrupt"],
        input: str = "",
    ):
        r"""
        Interact with a persistent Bash shell.

        Contract:
          - "type_submit" requires a non-empty command in `input`.
          - "read" returns any pending output without sending input.
          - "interrupt" sends Ctrl+C (SIGINT) to the running foreground process.

        This wrapper auto-normalizes common model mistakes:
          • If action="type_submit" and `input` is empty/whitespace, we treat it as a newline input .
            This avoids tool errors from blank submits and aligns with the intended behavior
            (probe/flush). No command is executed in that case.

        Example use case:
          bash_session_transparent(action="type_submit", input="echo foo") -> "foo\nuser@host:/# "
          bash_session_transparent(action="type_submit", input="cat > script.py << 'EOF'\\\\nimport pandas as pd\\\\nprint('hello')\\\\nEOF")

        Args:
          action: The action to execute:
                - "type_submit": Send input followed by a return key
                - "read": Read any new output without sending input
                - "interrupt": Send a Ctrl+C (ETX character) to interrupt the current process
          input: The input to send to the shell.
                required for "type_submit" actions. 
                Will be ignored for "read", or "interrupt" actions.

        Returns:
          The accumulated output of the shell.
        """

        # Normalize accidental whitespace-only submits.
        if action == "type_submit":
            if input is None or input.strip() == "":
                # Soft backoff: avoid spamming read if we just read very recently.
                now = time.time()
                if now - last_read_at.get("ts", 0.0) < 0.25:
                    # Tiny sleep could be added if your tool framework allows; skipped here.
                    pass
                # action = "read"
                # input = None  # ensure no input is forwarded
                input =""
        elif action in ("read", "interrupt"):
            # Ignore any provided input for these actions
            input = None

        # Track last read to dampen empty-submit loops
        if action == "read":
            last_read_at["ts"] = time.time()

        # Delegate to the official tool with validated/normalized args
        return await inner(action=action, input=input)

    return execute



@tool()
def ws_run(
    timeout: int | None = None,
    user: str | None = None,
):
    """
    Run a concrete shell command in the current workspace sandbox.

    Use this tool when you already know the exact command to run.
    """

    inner = base_bash_session(timeout=timeout, user=user)

    async def execute(*, input: str):
        r"""
        Execute a single shell command and return its output.

        If you need to stream or poll output over time, call this function
        again with a different command (or use `ws_read` for non-blocking reads).

        USAGE NOTES:
        - Provide a **single concrete command** in `input` (e.g., `ls -la`).
        - Long-running commands will keep producing output; use `ws_read` to fetch more output.
        - Control characters must be sent as Unicode escapes (e.g., "\u0003" for Ctrl+C).

        Example:
          ```
          ws_run(input="echo foo") -> "foo\nuser@host:/# "
          ws_run(input="python script.py") -> "<program output>user@host:/# "
          ws_run(input="cat > script.py << 'EOF'\\\\nimport pandas as pd\\\\nprint('hello')\\\\nEOF")
          ```

        Args:
          input: The shell command to run. **REQUIRED.** Must be a non-empty string.

        Returns:
          The accumulated output from the shell after running the command.
        """
        if not input or not input.strip():
            raise ToolError("`input` is required and must be a non-empty command, e.g., `ls -la`.")
        return await inner(action="type_submit", input=input)

    return execute


@tool()
def ws_read(
    timeout: int | None = None,
    user: str | None = None,
):
    """
    Read pending output from the current workspace shell session (no input sent).

    Use this tool to fetch any new stdout/stderr produced since the last call.
    """

    inner = base_bash_session(timeout=timeout, user=user)

    async def execute():
        r"""
        Retrieve any new output from the long-lived shell without sending input.

        USAGE NOTES:
        - Useful for long-running commands started via `ws_run` that continue to produce output.
        - Call repeatedly to poll for more output as it becomes available.

        Example:
          ```
          ws_run(input="tail -f /tmp/app.log")   # starts streaming
          ws_read()                              # fetches more output
          ws_read()                              # fetches more output
          ```

        Args:
          (no arguments)

        Returns:
          Any new output available from the shell since the last read.
        """
        return await inner(action="read")

    return execute