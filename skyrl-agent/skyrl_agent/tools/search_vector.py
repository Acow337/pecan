# vector_search_tool.py

from .base import register_tool
from typing import Union
import json

from .chroma import VectorDBTool


@register_tool("search_vector")
class VectorSearchTool(VectorDBTool):
    """
    Vector search tool (reuse VectorDBTool's Chroma client/config).
    """

    name = "search_vector"
    description = __doc__.strip()

    parameters = {
        "type": "object",
        "required": ["collection_name","query_texts"],
        "properties": {
            "collection_name": {"type": "string"},
            "query_texts": {"type": "array", "items": {"type": "string"}},
            "n_results": {"type": "integer", "default": 5}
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

            query_texts = params.get("query_texts")
            if not query_texts:
                return self._err("missing param: query_texts (non-empty list)")

            n_results = int(params.get("n_results", 5))

            col = self.client.get_collection(name=name)
            res = col.query(
                query_texts=query_texts,
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )

            hits = []
            ids_list = res.get("ids", [[]])[0] if res.get("ids") else []
            dist_list = res.get("distances", [[]])[0] if res.get("distances") else []
            doc_list = res.get("documents", [[]])[0] if res.get("documents") else []
            meta_list = res.get("metadatas", [[]])[0] if res.get("metadatas") else []

            for i in range(len(ids_list)):
                hits.append(
                    {
                        "id": ids_list[i],
                        "distance": dist_list[i] if i < len(dist_list) else None,
                        "document": doc_list[i] if i < len(doc_list) else None,
                        "metadata": meta_list[i] if i < len(meta_list) else None,
                    }
                )

            return self._ok(
                {
                    "collection_name": name,
                    "n_results": n_results,
                    "hits": hits,
                }
            )

        except Exception as e:
            return self._err("exception", message=str(e))