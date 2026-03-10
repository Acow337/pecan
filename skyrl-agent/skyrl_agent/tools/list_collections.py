
# list_collections_tool.py
from .base import BaseTool, register_tool
from typing import Union, Any
from pathlib import Path
import json
import os

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()

from .chroma import VectorDBTool

@register_tool("list_collection")
class ListCollectionsTool(VectorDBTool):
    """
    List all ChromaDB collections.

    Env:
      CHROMA_PERSIST_DIR: persistent path (default: ./chroma_db)
      CHROMA_IN_MEMORY: "1"/"true" => use in-memory (default: false)
    """

    name = "list_collection"
    description = "List all vector collections."

    parameters = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            # 兼容：允许传空/{} 或 JSON 字符串
            if params in (None, ""):
                params = {}
            if isinstance(params, str):
                params = json.loads(params) if params.strip() else {}
            if not isinstance(params, dict):
                return self._err("params must be a dict or JSON string")

            cols = self.client.list_collections()
            return self._ok([c.name for c in cols])
        except Exception as e:
            return self._err("exception", message=str(e))
