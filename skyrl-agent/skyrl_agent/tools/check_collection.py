# get_collection_info_tool.py
from .base import register_tool
from typing import Union
import json

from .chroma import VectorDBTool


@register_tool("check_collection")
class GetCollectionInfoTool(VectorDBTool):
    """
    Get collection info tool.
    Returns: collection_name, metadata, count, persist_dir
    """

    name = "check_collection"
    description = "Get the detailed information of the specific collection."

    parameters = {
        "type": "object",
        "required": ["collection_name"],
        "properties": {
            "collection_name": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            if isinstance(params, str):
                params = json.loads(params)
            if not isinstance(params, dict):
                return self._err("params must be a dict or JSON string")

            name = params.get("collection_name")
            if not name:
                return self._err("missing param: collection_name")

            col = self.client.get_collection(name=name)
            return self._ok(
                {
                    "collection_name": col.name,
                    "metadata": col.metadata,
                    "count": col.count(),
                    "persist_dir": self.persist_dir,
                }
            )
        except Exception as e:
            return self._err("exception", message=str(e))
