# file_editor_tool.py

from .base import BaseTool, register_tool
from typing import Union, Dict, Any, Optional, List
import json
from pathlib import Path

from openhands.tools.file_editor.editor import FileEditor  # 假设原类在 editor.py 中
from openhands.tools.file_editor.definition import CommandLiteral
from openhands.tools.file_editor.exceptions import EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError
from openhands.tools.file_editor.utils.constants import MAX_RESPONSE_LEN_CHAR

# test_file_editor_tool.py

import unittest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

# 导入要测试的类
from openhands.tools.file_editor.exceptions import EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError

@register_tool("edit_txt")
class FileEditorTool(BaseTool):
    """
    A powerful filesystem editing tool that enables viewing, creating, editing,
    and undoing changes to files and directories. Supports text and image files,
    with automatic encoding detection, size limits, and history management.

    This tool is used to operate the memory file in the workspace.

    Use this tool when:
    - You need to read, write, or modify memory files in the workspace
    - You need to perform precise text replacements or insertions

    Supported commands:
    - create: Create a new file with given content
    - str_replace: Replace all occurrences of `old_str` with `new_str` (requires uniqueness)
    - insert: Insert `new_str` at a specific line number

    Note: All paths must be absolute. Maximum file size is 10MB by default.
    """

    name = "edit_txt"
    description = __doc__.strip()

    # Define the JSON schema for tool parameters (Claude-compatible)
    parameters = {
        "type": "object",
        "required": ["command", "path"],
        "properties": {
            "command": {
                "type": "string",
                "enum": ["create", "str_replace", "insert"],
                "description": "The operation to perform on the txt memory system."
            },
            "path": {
                "type": "string",
                "description": "Absolute path to the target file or directory."
            },
            "file_text": {
                "type": "string",
                "description": "Required for 'create' and 'insert'/'str_replace' in some contexts. The text content to write or insert."
            },
            "old_str": {
                "type": "string",
                "description": "Required for 'str_replace'. The exact string to be replaced.",
            },
            "new_str": {
                "type": "string",
                "description": "Required for 'str_replace' and 'insert'. The new string to insert or replace with.",
            },
            "insert_line": {
                "type": "integer",
                "description": "Required for 'insert'. Line number (1-based) where new content should be inserted. Use 0 to insert at beginning.",
            }
        },
        "additionalProperties": False
    }

    def __init__(self, workspace_root: Optional[str] = None, max_file_size_mb: Optional[int] = 10):
        """
        Initialize the FileEditorTool with a workspace root and file size limit.

        Args:
            workspace_root: Absolute path to the root workspace directory.
            max_file_size_mb: Maximum allowed file size in MB for read/write operations.
        """
        self.editor = FileEditor(
            workspace_root=workspace_root,
            max_file_size_mb=max_file_size_mb
        )

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Execute the file editor command based on provided parameters.

        Args:
            params: Either a JSON string or a dict containing command and arguments.
            **kwargs: Additional context (ignored here).

        Returns:
            A string representation of the result (text, error, or structured message).
        """
        # Parse input parameters
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                return f"Error: Invalid JSON input: {params}"

        if not isinstance(params, dict):
            return "Error: Parameters must be a dictionary or valid JSON string."

        command = params.get("command")
        path_str = params.get("path")

        if not command:
            return "Error: Missing required parameter 'command'."
        if not path_str:
            return "Error: Missing required parameter 'path'."

        path = Path(path_str)

        try:
            # Dispatch based on command
            if command == "view":
                view_range = params.get("view_range")
                result = self.editor.view(path, view_range=view_range)

            elif command == "create":
                if path.exists():
                    return f"create failed: {path} already exists, please create a file with a new name or append to the existed file"

                file_text = params.get("file_text")
                if file_text is None:
                    # raise EditorToolParameterMissingError(command, "file_text")
                    file_text = ''
                result = self.editor.write_file(path=path, file_text=file_text)
                return f"create sucessfully: {path}"

            elif command == "str_replace":
                old_str = params.get("old_str")
                new_str = params.get("new_str")
                if old_str is None:
                    raise EditorToolParameterMissingError(command, "old_str")
                if new_str is None:
                    raise EditorToolParameterMissingError(command, "new_str")
                result = self.editor.str_replace(path=path, old_str=old_str, new_str=new_str)

            elif command == "insert":
                insert_line = params.get("insert_line")
                new_str = params.get("new_str")
                if insert_line is None:
                    raise EditorToolParameterMissingError(command, "insert_line")
                if new_str is None:
                    raise EditorToolParameterMissingError(command, "new_str")
                result = self.editor.insert(path=path, insert_line=insert_line, new_str=new_str)

            elif command == "undo_edit":
                result = self.editor.undo_edit(path=path)

            else:
                return f"Error: Unknown command '{command}'. Valid commands: view, create, str_replace, insert, undo_edit."

            # Convert FileEditorObservation to string response
            if result.is_error:
                return f"Error: {result.text}"
            else:
                # Truncate long outputs for safety
                output = result.text
                if len(output) > MAX_RESPONSE_LEN_CHAR:
                    output = output[:MAX_RESPONSE_LEN_CHAR] + "\n\n[Output truncated due to length]"
                return output


        except (EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError) as e:
            return f"Tool Error: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"
    