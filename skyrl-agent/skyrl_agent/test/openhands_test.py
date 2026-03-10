from typing import Union, Dict, Any, Optional, List
import json
from pathlib import Path

from openhands.tools.file_editor.editor import FileEditor  # 假设原类在 editor.py 中
from openhands.tools.file_editor.definition import CommandLiteral
from openhands.tools.file_editor.exceptions import EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError
from openhands.tools.file_editor.utils.constants import MAX_RESPONSE_LEN_CHAR

workspace_root="/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/test_workspace"

editor = FileEditor(workspace_root=workspace_root)
# 列出 src 目录下两级文件结构（排除隐藏文件）
result = editor(
    command="view",
    path=f"{workspace_root}"
)
print(result.text)