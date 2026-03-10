# file_editor_tool.py
import os 
from .base import BaseTool, register_tool
from typing import Union, Dict, Any, Optional, List
import json
from pathlib import Path

from openhands.sdk.context import (
    KeywordTrigger,
    Skill,
)

from openhands.tools.terminal import TerminalTool, TerminalAction, TerminalObservation, TerminalExecutor
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.tool import ToolExecutor
from openhands.tools.file_editor.exceptions import EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError
from openhands.tools.file_editor.utils.constants import MAX_RESPONSE_LEN_CHAR
from skyrl_agent.tools.plan_prompt import *


import json
from typing import Optional, Union


# 你的固定工作目录
working_dir = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"

tool_desc = ""


@register_tool("execute_bash")
class ExecuteBashTool(BaseTool):
    """
    Execute a bash command in a persistent terminal session.
    
    """

    name = "execute_bash"
    description = __doc__.strip()

    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "The bash command to execute."
                ),
                "default": "",
            }
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    '''
    def get_system_prompt_prefix(self) -> Optional[str]:
        
        return BASH_EXECUTOR_1
        #return BASH_PLANNER_V2
    '''

    
    def __init__(self, conv_state: Optional[ConversationState] = None):
        """
        Initialize with conversation state to access workspace.
        """
        self.conv_state: Optional[ConversationState] = conv_state
        self._terminal: Optional[TerminalExecutor] = None

        # 优先使用 conv_state 指定的 workspace（如果你的 ConversationState 里有该字段）
        self._working_dir: str = getattr(conv_state, "workspace", None) or working_dir

    def _ensure_terminal_tool(self):
        """Initialize TerminalExecutor on first use."""
        if self._terminal is not None:
            return

        self._terminal = TerminalExecutor(
            working_dir=self._working_dir,
            username=None,
            no_change_timeout_seconds=None,
            terminal_type=None,          # 自动探测 tmux/subprocess
            shell_path=None,
            full_output_save_dir=None,
        )

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Run a bash command in the persistent session.

        Special handling:
        - command == "C-c" or "ctrl+c": send Ctrl+C (is_input=True)
        - command startswith "reset": reset the terminal session (reset=True)
        - command == "": fetch more output/logs from running process (session-dependent)
        """
        self._ensure_terminal_tool()

        if isinstance(params, str):
            try:
                params = json.loads(params)
            except Exception:
                params = {"command": params}

        command = (params.get("command") or "").strip()

        timeout = kwargs.get("timeout")  # 允许外部传入 timeout（可选）

        # Ctrl+C 输入流
        if command.lower() in {"c-c", "ctrl+c", "control+c"}:
            action = TerminalAction(command="\x03", is_input=True, timeout=timeout)
            obs = self._terminal(action, conversation=kwargs.get("conversation"))
            return obs.text or ""

        # reset：允许 "reset" 或 "reset && <cmd>" / "reset; <cmd>"
        if command.lower() == "reset":
            action = TerminalAction(command="", reset=True, timeout=timeout, is_input=False)
            obs = self._terminal(action, conversation=kwargs.get("conversation"))
            return obs.text or ""

        if command.lower().startswith("reset "):
            rest = command[len("reset ") :].lstrip(" ;&")
            action = TerminalAction(command=rest, reset=True, timeout=timeout, is_input=False)
            obs = self._terminal(action, conversation=kwargs.get("conversation"))
            return obs.text or ""

        # 正常命令（也支持 command 为空：用于“继续拉取输出”）
        action = TerminalAction(command=command, is_input=False, timeout=timeout)
        obs = self._terminal(action, conversation=kwargs.get("conversation"))

        action_file_check = TerminalAction(command="find . -maxdepth 2 -print", is_input=False, timeout=timeout)
        obs = self._terminal(action, conversation=kwargs.get("conversation"))
        obs_file_check = self._terminal(action_file_check, conversation=kwargs.get("conversation"))
        return "The observation of the bash execution: \n"+ obs.text 
