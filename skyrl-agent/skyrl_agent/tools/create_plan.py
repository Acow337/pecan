from .base import BaseTool, register_tool
import glob
import os
import json
from typing import Union, List, Dict

# 你的固定工作目录
working_dir = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"

@register_tool("create_plan")
class CreatePlanTool(BaseTool):
    name = "create_plan"
    description = (
        "It is a glob tool and you use this tool when:\n"
        "- when you want to look up the memory txt file list of your memory directory"
    )
    parameters = {
        "type": "object",
        "required": ["content"],
        "properties": {
            "pattern": {
                "type": "string",
                "description": "The content of your plan (should be in markdown format)",
            }
        },
    }

    def call(self, params: Union[str, dict], **kwargs) -> List[str]:
        
        return "ds"