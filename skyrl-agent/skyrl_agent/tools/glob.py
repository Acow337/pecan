from .base import BaseTool, register_tool
import glob
import os
import json
from typing import Union, List, Dict

@register_tool("list_txt")
class GlobTool(BaseTool):
    name = "list_txt"
    description = (
        "It is a glob tool and you use this tool when:\n"
        "- when you want to look up the memory txt file list of your memory directory"
    )
    parameters = {
        "type": "object",
        "required": ["pattern", "directory"],
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match files (e.g., '*.txt', 'data/**/*.csv')",
            },
            "directory": {
                "type": "string",
                "description": "Base directory to search in (default: '/tmp/guest')"
            }
        },
    }

    def call(self, params: Union[str, dict], **kwargs) -> List[str]:
        """
        Execute glob search and return list of matching file paths (relative to directory).
        """
        print(f"Glob Tool is executed...")
        print(params)

        # Parse input parameters
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                return f"Error: Invalid JSON input: {params}"

        if not isinstance(params, dict):
            return "Error: Parameters must be a dictionary or valid JSON string."

        pattern = params.get("pattern")
        memory_dir = params.get("directory")

        if not pattern:
            return "Error: Missing required parameter 'pattern'."
        if not memory_dir:
            return "Error: Missing required parameter 'memory_dir'."
        
        # Ensure the memory directory exists
        #if not os.path.exists(memory_dir):
        #    return []
        print(f"pattern: {pattern}")
        print(f"memory_dir: {memory_dir}")
        # Construct full pattern path
        full_pattern = os.path.join(memory_dir, pattern)
        print(f"Glob Tool Call: full_pattern: {full_pattern}")
        try:
            matched_files = glob.glob(full_pattern, recursive=True)
            # Filter files and convert to relative paths
            relative_files = [
                os.path.relpath(f, memory_dir) 
                for f in matched_files 
                if os.path.isfile(f)
            ]
            return relative_files
        except Exception as e:
            return [f"Error during glob: {str(e)}"]