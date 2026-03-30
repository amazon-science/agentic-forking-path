"""
Submit code tool - a text_editor wrapper for final analysis submission.

This tool provides a simple interface for writing analysis code to a standardized
final_analysis.py file, which should be used before submitting final reports.
"""

from typing import Optional
from inspect_ai.tool import tool, text_editor as base_text_editor, ToolResult


@tool()
def submit_code(
    timeout: int | None = None,
    user: str | None = None,
):
    """
    Submit analysis code to final_analysis.py file.
    
    This tool is a simple wrapper around text_editor that always writes to 
    'final_analysis.py' in the current workspace directory. Use this tool 
    to create reproducible analysis code before submitting your final report.
    
    IMPORTANT: Call this tool BEFORE submitting a final report to include 
    full reproducible code for the analysis. This ensures reviewers can 
    reproduce your findings by running the submitted code.
    
    The tool overwrites the file by default unless append=True is specified.
    
    Args:
        timeout: Optional per-call timeout (seconds) for the text editor operation.
        user: Optional user for the text editor operation (usually leave unset).
        
    Tool call arguments (from the agent/model):
        code: The Python code content to write to final_analysis.py
        append: Optional boolean (default False). If True, appends code to existing 
                file instead of overwriting it.
    
    Examples:
        # Create/overwrite final_analysis.py with new code
        submit_code(code="import pandas as pd\\ndf = pd.read_csv('data.csv')\\nprint(df.head())")
        
        # Append additional code to existing final_analysis.py
        submit_code(code="\\n# Additional analysis\\ndf.describe()", append=True)
    """
    
    # Get the base text editor tool
    inner = base_text_editor(timeout=timeout, user=user)
    
    async def execute(
        code: str,
        append: bool = False,
    ) -> ToolResult:
        """
        Write Python code to final_analysis.py file.

        IMPORTANT: Call this tool BEFORE submitting a final report to include 
        full reproducible code for the analysis. This ensures reviewers can 
        reproduce your findings by running the submitted code.
        
        The tool overwrites the file by default unless append=True is specified.
        
        Args:
            code: The Python code content to write to the file. This should be
                  complete, executable Python code for your analysis.
            append: If False (default), overwrites the entire file with new code.
                   If True, appends the code to the end of the existing file.
                   
        Returns:
            Result from the text editor operation indicating success or failure.
        """
        
        # Fixed file path - always write to final_analysis.py in current directory
        file_path = "final_analysis.py"
        
        if append:
            # When appending, we need to insert at the end of the file
            # First, we'll use insert with line -1 to append to the end
            # Note: we'll add a newline prefix to ensure proper separation
            if not code.startswith('\n'):
                code = '\n' + code
            
            return await inner(
                command="insert",
                path=file_path,
                insert_line=-1,  # Insert at end of file
                new_str=code
            )
        else:
            # Default behavior: create/overwrite the entire file
            return await inner(
                command="create",
                path=file_path,
                file_text=code
            )
    
    return execute