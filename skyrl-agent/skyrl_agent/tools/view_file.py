from .base import BaseTool, register_tool
from typing import Union
import json
import os
from .file_editor import FileEditorTool
from pathlib import Path
from openhands.tools.file_editor.utils.constants import MAX_RESPONSE_LEN_CHAR

@register_tool("range_search_txt")
class ViewTool(FileEditorTool):
    name = "range_search_txt"
    description = (
        "It is a view tool and you use this tool when you want to search the content of a txt file (optionally by line range)\n"
        "- If you do not send the 'search_range' parameter, the search result would be content of the whole file."
    )

    parameters = {
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to view (e.g., './tmp/guest/example.txt')"
            },
            "search_range": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Optional. [start_line, end_line] (1-based, inclusive). Example: [10, 20]",
                "example": [10, 20]
            },
            "max_chars": {
                "type": "integer",
                "description": "Optional. Max characters to return (truncate if exceeded). Default: 50000"
            },
        },
        "additionalProperties": False,
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        View file content, optionally by line range.

        Args:
            params: Dict/JSON string containing path and optional view_range/max_chars
            **kwargs: Additional parameters

        Returns:
            File content (or selected range) as string.
        """
        # Parse input parameters
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                return f"Error: Invalid JSON input: {params}"

        if not isinstance(params, dict):
            return "Error: Parameters must be a dictionary or valid JSON string."

        path = params.get("path")
        search_range = params.get("search_range")

        if not path:
            return "Error: Missing required parameter 'command'."

        path = Path(path)

        try:
            result = self.editor.view(path, view_range=search_range)

            # Convert FileEditorObservation to string response
            if result.is_error:
                return f"Error: {result.text}"
            else:
                # Truncate long outputs for safety
                output = result.text
                if len(output) > MAX_RESPONSE_LEN_CHAR:
                    output = output[:MAX_RESPONSE_LEN_CHAR] + "\n\n[Output truncated due to length]"
                return output
        except Exception as e:
            return f"Unexpected error: {str(e)}"
