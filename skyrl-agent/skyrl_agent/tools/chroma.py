# file_editor_tool.py

from .base import BaseTool, register_tool
from typing import Union, Dict, Any, Optional, List
from pathlib import Path
import json
import os

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


@register_tool("edit_vector")
class VectorDBTool(BaseTool):
    """
    A powerful vector database tool that enables inserting or updating vector db collections.

    Supported operations:
    - create_collection
    - insert_data

    Configuration via environment variables (Chroma):
      CHROMA_PERSIST_DIR: persistent path (default: ./chroma_db)
      CHROMA_IN_MEMORY: "1"/"true" => use in-memory (default: false)
    """

    name = "edit_vector"
    description = __doc__.strip()

    # JSON Schema for Claude/LLM-compatible parameter validation
    parameters = {
    "type": "object",
    "required": ["op"],
    "properties": {
        "op": {
            "type": "string",
            "enum": [
                "create",
                "insert",
                "get_collection_info",
            ],
            "description": "The operation to perform.",
        },

        "collection_name": {
            "type": "string",
            "description": "Required for: 'create', 'get_collection_info', 'insert'. Target collection name.",
        },

        # create_collection
        "metadata": {
            "type": "object",
            "description": "Optional. Collection-level metadata used when creating a collection.",
        },

        # insert_data
        "ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Required for insert. Non-empty list of record IDs. Constraint: documents/metadatas (if provided) must match ids in length and MUST in JSON array.",
        },

        "documents": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Required for insert; length must match ids when provided and MUST in JSON array.",
        },
        "metadatas": {
            "type": "array",
            "items": {"type": "object"},
            "description": "Optional for insert: per-document metadata; length must match ids when provided and MUST in JSON array",
        },

    },
    "additionalProperties": True,
    "description": "Input schema for collection management and vector search operations. Use 'op' to select the action; other fields are used depending on the chosen operation.",
    }

    from typing import Optional, List, Dict, Any

    def _compact_kwargs(self, **kw) -> Dict[str, Any]:
        """去掉值为 None 的参数，避免传给 chromadb 时触发校验问题。"""
        return {k: v for k, v in kw.items() if v is not None}

    def _validate_lengths(
        self,
        ids: List[str],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[dict]] = None,
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        """校验 ids 与 documents/metadatas/embeddings（若提供）的长度一致。"""
        if not isinstance(ids, list) or len(ids) == 0:
            raise ValueError("ids must be a non-empty list")

        n = len(ids)

        if documents is not None:
            if not isinstance(documents, list):
                raise ValueError("documents must be a list")
            if len(documents) != n:
                raise ValueError(f"documents length ({len(documents)}) != ids length ({n})")

        if metadatas is not None:
            if not isinstance(metadatas, list):
                raise ValueError("metadatas must be a list")
            if len(metadatas) != n:
                raise ValueError(f"metadatas length ({len(metadatas)}) != ids length ({n})")

        if embeddings is not None:
            if not isinstance(embeddings, list):
                raise ValueError("embeddings must be a list")
            if len(embeddings) != n:
                raise ValueError(f"embeddings length ({len(embeddings)}) != ids length ({n})")


    def __init__(self):
        in_mem = str(os.getenv("CHROMA_IN_MEMORY", "")).lower() in ("1", "true", "yes")
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

        if in_mem:
            self.client = chromadb.Client()
            self.persist_dir = None
        else:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
            self.persist_dir = persist_dir

    def _ok(self, data: Any) -> str:
        return json.dumps({"ok": True, "data": data}, ensure_ascii=False)

    def _err(self, msg: str, **extra) -> str:
        payload = {"ok": False, "error": msg}
        if extra:
            payload["extra"] = extra
        return json.dumps(payload, ensure_ascii=False)

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            if isinstance(params, str):
                params = json.loads(params)
            if not isinstance(params, dict):
                return self._err("params must be a dict or JSON string")

            op = params.get("op")
            if not op:
                return self._err("missing required param: op")

            # -------- create_collection --------
            if op == "create":
                name = params.get("collection_name")
                if not name:
                    return self._err("missing param: collection_name")

                metadata = params.get("metadata")
                # get_or_create 避免重复创建报错
                col = self.client.get_or_create_collection(name=name, metadata=metadata)
                return self._ok({"collection_name": col.name, "metadata": col.metadata})
                        
            # -------- insert--------
            if op == "insert":
                name = params.get("collection_name")
                if not name:
                    return self._err("missing param: collection_name")
                col = self.client.get_or_create_collection(name=name)

                ids = params.get("ids")
                documents = params.get("documents")
                metadatas = params.get("metadatas")

                if not ids:
                    return self._err("missing param: ids (non-empty list)")

                if documents is None:
                    return self._err("missing param: documents (list)")

                try:
                    self._validate_lengths(ids, documents=documents, metadatas=metadatas)
                except Exception as e:
                    return self._err("invalid lengths", message=str(e))

                kw = self._compact_kwargs(ids=ids, documents=documents, metadatas=metadatas)

                if hasattr(col, "upsert"):
                    col.upsert(**kw)
                else:
                    col.delete(ids=ids)
                    col.add(**kw)

                return self._ok({"collection_name": name, "upserted": len(ids)})

            return self._err(f"unsupported op: {op}")

        except Exception as e:
            return self._err("exception", message=str(e))
