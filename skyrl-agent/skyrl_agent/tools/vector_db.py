# file_editor_tool.py

from .base import BaseTool, register_tool
from typing import Union, Dict, Any, Optional, List
from pathlib import Path
import json
import os
from pymilvus import (
    MilvusClient,
    DataType,
    AnnSearchRequest,
    RRFRanker,
    exceptions as milvus_exceptions
)
from dotenv import load_dotenv

# 加载环境变量（如 MILVUS_URI, MILVUS_TOKEN, MILVUS_DB）
load_dotenv()

@register_tool("vector_db_old")
class VectorDBTool(BaseTool):
    """
    A powerful vector database tool that enables managing Milvus collections,
    inserting data, performing vector/text/hybrid search, and maintaining indexes.

    Supported operations:
    - list_collections
    - create_collection
    - insert_data
    - search (text, vector, hybrid)
    - delete_entities
    - load_collection
    - release_collection
    - get_collection_info
    - list_databases
    - use_database

    Configuration via environment variables:
      MILVUS_URI: Milvus server address (default: http://localhost:19530)
      MILVUS_TOKEN: Authentication token (if any)
      MILVUS_DB: Database name (default: 'default')
    """

    name = "vector_db_old"
    description = __doc__.strip()

    # JSON Schema for Claude/LLM-compatible parameter validation
    parameters = {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {
                "type": "string",
                "enum": [
                    "list_collections",
                    "create_collection",
                    "insert_data",
                    "search_text",
                    "search_vector",
                    "search_hybrid",
                    "delete_entities",
                    "load_collection",
                    "release_collection",
                    "get_collection_info",
                    "list_databases",
                    "use_database",
                    "create_index",
                    "get_index_info"
                ],
                "description": "The operation to perform on the vector database."
            },
            "collection_name": {
                "type": "string",
                "description": "Name of the target collection."
            },
            "schema": {
                "type": "object",
                "description": "Schema definition for create_collection. Keys: dimension, primary_field, id_type, vector_field, metric_type, auto_id, enable_dynamic_field, other_fields",
                "properties": {
                    "dimension": {"type": "integer"},
                    "primary_field": {"type": "string"},
                    "id_type": {"type": "string", "enum": ["INT64", "VARCHAR"]},
                    "vector_field": {"type": "string"},
                    "metric_type": {"type": "string", "enum": ["COSINE", "L2", "IP"]},
                    "auto_id": {"type": "boolean"},
                    "enable_dynamic_field": {"type": "boolean"},
                    "other_fields": {"type": "array"}
                },
                "required": ["dimension", "vector_field"]
            },
            "data": {
                "type": "array",
                "description": "List of records (dicts) to insert/upsert.",
                "items": {"type": "object"}
            },
            "query_text": {
                "type": "string",
                "description": "Text query for full-text or hybrid search."
            },
            "text_field": {
                "type": "string",
                "description": "Field name used for text-based search (e.g., 'sparse')."
            },
            "vector": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Dense vector for similarity search."
            },
            "vector_field": {
                "type": "string",
                "description": "Field name containing dense vectors (default: 'vector').",
                "default": "vector"
            },
            "filter_expr": {
                "type": "string",
                "description": "Boolean filter expression (e.g., 'status == \"active\"')."
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return.",
                "default": 5
            },
            "output_fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Fields to include in the search results."
            },
            "metric_type": {
                "type": "string",
                "enum": ["COSINE", "L2", "IP"],
                "description": "Distance metric for vector search.",
                "default": "COSINE"
            },
            "drop_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Proportion of low-frequency terms to ignore in text search.",
                "default": 0.2
            },
            "db_name": {
                "type": "string",
                "description": "Target database name for use_database."
            },
            "index_params": {
                "type": "object",
                "description": "Index parameters for create_index (e.g., index_type, params)."
            },
            "replica_number": {
                "type": "integer",
                "description": "Number of replicas when loading collection.",
                "default": 1
            }
        },
        "additionalProperties": False
    }

    def __init__(self):
        uri = os.getenv("MILVUS_URI", "http://localhost:19530")
        token = os.getenv("MILVUS_TOKEN", "root:Milvus")
        db_name = os.getenv("MILVUS_DB", "default")
        self.client = MilvusClient(uri=uri, token=token, db_name=db_name)
        # self.client = MilvusClient("./milvus_demo.db")
        self.current_db = db_name

    def _map_id_type(self, id_type_str: str) -> DataType:
        mapping = {"INT64": DataType.INT64, "VARCHAR": DataType.VARCHAR}
        if id_type_str not in mapping:
            raise EditorToolParameterInvalidError(f"Invalid id_type: {id_type_str}")
        return mapping[id_type_str]

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Execute vector DB operation based on command.
        params: Either a JSON string or a dict containing 'command' and arguments.
        Returns: JSON string of result or error message.
        """
        try:
            # Parse input
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except json.JSONDecodeError:
                    raise EditorToolParameterInvalidError("params must be valid JSON string or dict")

            if not isinstance(params, dict):
                raise EditorToolParameterInvalidError("params must be a dictionary or JSON string")

            command = params.get("command")
            if not command:
                raise EditorToolParameterMissingError("command")

            # Route to appropriate method
            if command == "list_collections":
                result = self.list_collections()
            elif command == "create_collection":
                schema = params.get("schema")
                collection_name = params.get("collection_name")
                index_params = params.get("index_params")
                if not collection_name or not schema:
                    raise EditorToolParameterMissingError("collection_name and schema are required")
                result = self.create_collection(collection_name, schema, index_params)
            elif command == "insert_data":
                collection_name = params.get("collection_name")
                data = params.get("data")
                if not collection_name or data is None:
                    raise EditorToolParameterMissingError("collection_name and data")
                result = self.insert_data(collection_name, data)
            elif command == "search_text":
                collection_name = params.get("collection_name")
                query_text = params.get("query_text")
                text_field = params.get("text_field", "sparse")
                limit = params.get("limit", 5)
                output_fields = params.get("output_fields")
                drop_ratio = params.get("drop_ratio", 0.2)
                filter_expr = params.get("filter_expr")
                if not collection_name or not query_text:
                    raise EditorToolParameterMissingError("collection_name and query_text")
                result = self.search_text(collection_name, query_text, text_field, limit, output_fields, drop_ratio, filter_expr)
            elif command == "search_vector":
                collection_name = params.get("collection_name")
                vector = params.get("vector")
                vector_field = params.get("vector_field", "vector")
                limit = params.get("limit", 5)
                output_fields = params.get("output_fields")
                metric_type = params.get("metric_type", "COSINE")
                filter_expr = params.get("filter_expr")
                if not collection_name or vector is None:
                    raise EditorToolParameterMissingError("collection_name and vector")
                result = self.search_vector(collection_name, vector, vector_field, limit, output_fields, metric_type, filter_expr)
            elif command == "search_hybrid":
                collection_name = params.get("collection_name")
                query_text = params.get("query_text")
                text_field = params.get("text_field")
                vector = params.get("vector")
                vector_field = params.get("vector_field", "vector")
                limit = params.get("limit", 5)
                output_fields = params.get("output_fields")
                filter_expr = params.get("filter_expr")
                if not all([collection_name, query_text, text_field, vector is not None]):
                    raise EditorToolParameterMissingError("collection_name, query_text, text_field, vector")
                result = self.search_hybrid(collection_name, query_text, text_field, vector, vector_field, limit, output_fields, filter_expr)
            elif command == "delete_entities":
                collection_name = params.get("collection_name")
                filter_expr = params.get("filter_expr")
                if not collection_name or not filter_expr:
                    raise EditorToolParameterMissingError("collection_name and filter_expr")
                result = self.delete_entities(collection_name, filter_expr)
            elif command == "load_collection":
                collection_name = params.get("collection_name")
                replica_number = params.get("replica_number", 1)
                if not collection_name:
                    raise EditorToolParameterMissingError("collection_name")
                result = self.load_collection(collection_name, replica_number)
            elif command == "release_collection":
                collection_name = params.get("collection_name")
                if not collection_name:
                    raise EditorToolParameterMissingError("collection_name")
                result = self.release_collection(collection_name)
            elif command == "get_collection_info":
                collection_name = params.get("collection_name")
                if not collection_name:
                    raise EditorToolParameterMissingError("collection_name")
                result = self.get_collection_info(collection_name)
            elif command == "list_databases":
                result = self.list_databases()
            elif command == "use_database":
                db_name = params.get("db_name")
                if not db_name:
                    raise EditorToolParameterMissingError("db_name")
                result = self.use_database(db_name)
            elif command == "create_index":
                collection_name = params.get("collection_name")
                field_name = params.get("field_name")
                index_type = params.get("index_type", "IVF_FLAT")
                metric_type = params.get("metric_type", "COSINE")
                index_params = params.get("index_params", {"nlist": 1024})
                if not all([collection_name, field_name]):
                    raise EditorToolParameterMissingError("collection_name and field_name")
                result = self.create_index(collection_name, field_name, index_type, metric_type, index_params)
            elif command == "get_index_info":
                collection_name = params.get("collection_name")
                field_name = params.get("field_name")
                if not collection_name:
                    raise EditorToolParameterMissingError("collection_name")
                result = self.get_index_info(collection_name, field_name)
            else:
                raise EditorToolParameterInvalidError(f"Unknown command: {command}")

            return json.dumps({"status": "success", "data": result}, ensure_ascii=False, indent=2)

        except (EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError):
            raise  # Re-raise custom errors
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)

    # --- Core Operations ---

    def list_collections(self) -> List[str]:
        try:
            return self.client.list_collections()
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Failed to list collections: {str(e)}")

    def create_collection(self, collection_name: str, schema: Dict, index_params: Optional[Dict] = None) -> bool:
        try:
            if collection_name in self.client.list_collections():
                raise ToolError(f"Collection '{collection_name}' already exists")

            # Map id_type string to DataType enum
            id_type = self._map_id_type(schema.get("id_type", "INT64"))

            self.client.create_collection(
                collection_name=collection_name,
                dimension=schema["dimension"],
                primary_field=schema.get("primary_field", "id"),
                id_type=id_type,
                vector_field=schema.get("vector_field", "vector"),
                metric_type=schema.get("metric_type", "COSINE"),
                auto_id=schema.get("auto_id", False),
                enable_dynamic_field=schema.get("enable_dynamic_field", True),
                other_fields=schema.get("other_fields", []),
            )

            if index_params:
                self.create_index(
                    collection_name=collection_name,
                    field_name=schema["vector_field"],
                    index_type=index_params.get("index_type", "IVF_FLAT"),
                    metric_type=index_params.get("metric_type", "COSINE"),
                    params=index_params.get("params", {"nlist": 1024})
                )

            return True
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Create collection failed: {str(e)}")

    def insert_data(self, collection_name: str, data: List[Dict]) -> Dict[str, Any]:
        try:
            result = self.client.insert(collection_name=collection_name, data=data)
            return result
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Insert failed: {str(e)}")

    def search_text(self, collection_name: str, query_text: str, anns_field: str, limit: int = 5,
                    output_fields: Optional[List[str]] = None, drop_ratio: float = 0.2,
                    filter_expr: Optional[str] = None) -> List[Dict]:
        try:
            search_params = {"params": {"drop_ratio_search": drop_ratio}}
            results = self.client.search(
                collection_name=collection_name,
                data=[query_text],
                anns_field=anns_field,
                limit=limit,
                output_fields=output_fields,
                search_params=search_params,
                filter=filter_expr
            )
            return results
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Text search failed: {str(e)}")

    def search_vector(self, collection_name: str, vector: List[float], vector_field: str = "vector",
                      limit: int = 5, output_fields: Optional[List[str]] = None,
                      metric_type: str = "COSINE", filter_expr: Optional[str] = None) -> List[Dict]:
        try:
            search_params = {"metric_type": metric_type, "params": {"nprobe": 10}}
            results = self.client.search(
                collection_name=collection_name,
                data=[vector],
                anns_field=vector_field,
                search_params=search_params,
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr
            )
            return results
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Vector search failed: {str(e)}")

    def search_hybrid(self, collection_name: str, query_text: str, text_field: str,
                      vector: List[float], vector_field: str, limit: int = 5,
                      output_fields: Optional[List[str]] = None, filter_expr: Optional[str] = None) -> List[Dict]:
        try:
            sparse_request = AnnSearchRequest(
                data=[query_text],
                anns_field=text_field,
                param={"params": {"nprobe": 10}},
                limit=limit
            )
            dense_request = AnnSearchRequest(
                data=[vector],
                anns_field=vector_field,
                param={"params": {"nprobe": 10}},  # Fixed: was drop_ratio_build (incorrect)
                limit=limit
            )
            results = self.client.hybrid_search(
                collection_name=collection_name,
                reqs=[sparse_request, dense_request],
                ranker=RRFRanker(60),
                limit=limit,
                output_fields=output_fields,
                filter=filter_expr
            )
            return results
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Hybrid search failed: {str(e)}")

    def delete_entities(self, collection_name: str, filter_expr: str) -> Dict[str, Any]:
        try:
            result = self.client.delete(collection_name=collection_name, expr=filter_expr)
            return result
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Delete failed: {str(e)}")

    def load_collection(self, collection_name: str, replica_number: int = 1) -> bool:
        try:
            self.client.load_collection(collection_name=collection_name, replica_number=replica_number)
            return True
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Load collection failed: {str(e)}")

    def release_collection(self, collection_name: str) -> bool:
        try:
            self.client.release_collection(collection_name=collection_name)
            return True
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Release collection failed: {str(e)}")

    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        try:
            info = self.client.describe_collection(collection_name)
            return info
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Get collection info failed: {str(e)}")

    def list_databases(self) -> List[str]:
        try:
            return self.client.list_databases()
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"List databases failed: {str(e)}")

    def use_database(self, db_name: str) -> bool:
        try:
            self.client = MilvusClient(
                uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
                token=os.getenv("MILVUS_TOKEN"),
                db_name=db_name
            )
            self.current_db = db_name
            return True
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Use database failed: {str(e)}")

    def create_index(self, collection_name: str, field_name: str, index_type: str = "IVF_FLAT",
                     metric_type: str = "COSINE", params: Optional[Dict] = None) -> bool:
        try:
            if params is None:
                params = {"nlist": 1024}
            index_params = {
                "index_type": index_type,
                "metric_type": metric_type,
                "params": params
            }
            self.client.create_index(collection_name, field_name, index_params)
            return True
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Create index failed: {str(e)}")

    def get_index_info(self, collection_name: str, field_name: Optional[str] = None) -> Dict[str, Any]:
        try:
            return self.client.describe_index(collection_name, index_name=field_name)
        except milvus_exceptions.MilvusException as e:
            raise ToolError(f"Get index info failed: {str(e)}")


# --- Exception Classes (assumed in .base or exceptions module) ---
# If not defined elsewhere, include minimal stubs for completeness

class EditorToolParameterMissingError(Exception):
    """Raised when a required parameter is missing."""
    pass

class EditorToolParameterInvalidError(Exception):
    """Raised when a parameter has an invalid value."""
    pass

class ToolError(Exception):
    """Generic tool execution error."""
    pass