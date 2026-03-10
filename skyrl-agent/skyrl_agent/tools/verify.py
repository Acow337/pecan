from .base import BaseTool, register_tool
from typing import Union


@register_tool("verify")
class VerifyTool(BaseTool):
    name = "verify"
    description = (
        "Instructs the agent to verify that its answer is correct and sufficiently supported.\n\n"
        "Use when:\n"
        "- A solution/answer has been produced and needs validation.\n"
        "- The agent performed actions (commands, searches, extraction) that must be confirmed.\n"
        "- Evidence/outputs must be checked for relevance, completeness, and errors."
    )
    parameters = {
        "type": "object",
        "required": [],
        "properties": {
            
        },
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            params = self._verify_json_format_args(params)
        except ValueError as e:
            return {"error": f"Invalid parameters: {str(e)}"}

        # If the parameters are valid, we can proceed to finish the task.
        
        return """
Verify:
- After each action, observe again to confirm the answer worked:
  - did the command produce the expected output file?
  - are the extracted snippets relevant and sufficiently small?
  - did the script run successfully (no errors)?
  - do you have enough evidence to answer accurately?
- If the answer is confirmed, then use 'finish' tool to answer the final answer.
- If not, refine your plan and then execute your plan again to get a better answer.
"""
