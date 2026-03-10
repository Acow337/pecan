from .base import BaseTool, register_tool
from typing import Union
import re
import json

@register_tool("line_search_txt")
class GrepTool(BaseTool):
    name = "line_search_txt"
    description = (
        "It is a grep tool and you Use this tool when:\n"
        "- You want to search some related memory item in a specific txt file\n"
        "- The result will be the line number and the line of the memory item\n"
    )
    parameters = {
        "type": "object",
        "required": ["path", "pattern"],
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to search in (e.g., '/tmp/guest/example.txt')"
            },
            "pattern": {
                "type": "string",
                "description": "Text pattern to search for"
            },
        },
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Execute grep-like search on a file
        
        Args:
            params: Dictionary containing file_path, pattern, and optional flags
            **kwargs: Additional parameters
            
        Returns:
            String containing matching lines or count
        """

        # Parse input parameters
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                return f"Error: Invalid JSON input: {params}"

        if not isinstance(params, dict):
            return "Error: Parameters must be a dictionary or valid JSON string."

        file_path = params.get("path")
        pattern = params.get("pattern")

        case_sensitive = False
        line_numbers = True
        count_only = False
        
        if not file_path or not pattern:
            return "Error: Both file_path and pattern are required parameters"
        
        try:
            # Compile regex pattern with appropriate flags
            flags = 0 if case_sensitive else re.IGNORECASE
            compiled_pattern = re.compile(pattern, flags)
            
            matches = []
            match_count = 0
            
            # Read file and search for pattern
            with open(file_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.rstrip('\n\r')  # Remove trailing newlines
                    if compiled_pattern.search(line):
                        match_count += 1
                        if not count_only:
                            if line_numbers:
                                matches.append(f"line {line_num}:{line}")
                            else:
                                matches.append(line)
            
            # Return results based on count_only flag
            if count_only:
                return f"Found {match_count} matching lines"
            elif matches:
                return "\n".join(matches)
            else:
                return "No matches found"
                
        except FileNotFoundError:
            return f"Error: File not found at path '{file_path}'"
        except PermissionError:
            return f"Error: Permission denied when reading file '{file_path}'"
        except re.error as e:
            return f"Error: Invalid regular expression pattern - {str(e)}"
        except Exception as e:
            return f"Error: An unexpected error occurred - {str(e)}"

