# vector_db_tool_example.py

import json
from skyrl_agent.tools.vector_db import VectorDBTool

# 初始化工具
tool = VectorDBTool()

def run_all_examples():
    results = {}

    # 1. list_databases: 列出所有数据库
    print("1. 列出所有数据库...")
    res = tool.call({"command": "list_databases"})
    results["list_databases"] = json.loads(res)
    print(res)

    # 2. use_database: 切换到指定数据库（如 'default'）
    print("\n2. 切换到数据库 'default'...")
    res = tool.call({"command": "use_database", "db_name": "default"})
    results["use_database"] = json.loads(res)
    print(res)

    # 3. list_collections: 列出当前数据库中的集合
    print("\n3. 列出当前数据库中的集合...")
    res = tool.call({"command": "list_collections"})
    results["list_collections"] = json.loads(res)
    print(res)

    # 4. create_collection: 创建一个新集合（带 schema 和可选索引）
    print("\n4. 创建集合 'demo_collection'...")
    schema = {
        "dimension": 768,
        "primary_field": "id",
        "id_type": "INT64",
        "vector_field": "vector",
        "metric_type": "COSINE",
        "auto_id": True,
        "enable_dynamic_field": True,
        "other_fields": [
            {"name": "text", "type": "VARCHAR", "max_length": 1000},
            {"name": "metadata", "type": "JSON"}
        ]
    }
    index_params = {
        "index_type": "IVF_FLAT",
        "metric_type": "COSINE",
        "params": {"nlist": 128}
    }
    res = tool.call({
        "command": "create_collection",
        "collection_name": "demo_collection",
        "schema": schema,
        "index_params": index_params
    })
    results["create_collection"] = json.loads(res)
    print(res)

    # 5. insert_data: 插入几条示例数据
    print("\n5. 向 'demo_collection' 插入数据...")
    sample_data = [
        {"id": 1, "vector": [0.1] * 768, "text": "Hello world", "metadata": {"source": "web"}},
        {"id": 2, "vector": [0.2] * 768, "text": "AI is amazing", "metadata": {"source": "paper"}},
        {"id": 3, "vector": [0.15] * 768, "text": "Vector databases power search", "metadata": {"source": "blog"}}
    ]
    res = tool.call({
        "command": "insert_data",
        "collection_name": "demo_collection",
        "data": sample_data
    })
    results["insert_data"] = json.loads(res)
    print(res)

    # 6. load_collection: 加载集合到内存以支持搜索
    print("\n6. 加载集合 'demo_collection'...")
    res = tool.call({
        "command": "load_collection",
        "collection_name": "demo_collection",
        "replica_number": 1
    })
    results["load_collection"] = json.loads(res)
    print(res)

    # 7. search_vector: 使用稠密向量进行相似性搜索
    print("\n7. 执行向量搜索 (query vector = [0.12]*768)...")
    query_vector = [0.12] * 768
    res = tool.call({
        "command": "search_vector",
        "collection_name": "demo_collection",
        "vector": query_vector,
        "vector_field": "vector",
        "limit": 2,
        "output_fields": ["text", "metadata"],
        "metric_type": "COSINE",
        "filter_expr": None
    })
    results["search_vector"] = json.loads(res)
    print(res)

    # 8. search_text: 使用文本进行稀疏搜索（假设 text_field 已建稀疏索引）
    print("\n8. 执行文本搜索 (query_text='AI')...")
    res = tool.call({
        "command": "search_text",
        "collection_name": "demo_collection",
        "query_text": "AI",
        "text_field": "text",
        "limit": 2,
        "output_fields": ["id", "text"],
        "drop_ratio": 0.1,
        "filter_expr": None
    })
    results["search_text"] = json.loads(res)
    print(res)

    # 9. search_hybrid: 混合搜索（文本 + 向量）
    print("\n9. 执行混合搜索 (文本='AI', 向量=[0.12]*768)...")
    res = tool.call({
        "command": "search_hybrid",
        "collection_name": "demo_collection",
        "query_text": "AI",
        "text_field": "text",
        "vector": [0.12] * 768,
        "vector_field": "vector",
        "limit": 2,
        "output_fields": ["id", "text", "metadata"],
        "filter_expr": None
    })
    results["search_hybrid"] = json.loads(res)
    print(res)

    # 10. get_collection_info: 获取集合详细信息
    print("\n10. 获取集合 'demo_collection' 信息...")
    res = tool.call({
        "command": "get_collection_info",
        "collection_name": "demo_collection"
    })
    results["get_collection_info"] = json.loads(res)
    print(res)

    # 11. get_index_info: 获取向量字段索引信息
    print("\n11. 获取 'demo_collection' 的 vector 字段索引信息...")
    res = tool.call({
        "command": "get_index_info",
        "collection_name": "demo_collection",
        "field_name": "vector"
    })
    results["get_index_info"] = json.loads(res)
    print(res)

    # 12. delete_entities: 删除满足条件的实体
    print("\n12. 删除 metadata.source == 'web' 的实体...")
    res = tool.call({
        "command": "delete_entities",
        "collection_name": "demo_collection",
        "filter_expr": "metadata.source == 'web'"
    })
    results["delete_entities"] = json.loads(res)
    print(res)

    # 13. release_collection: 释放集合内存
    print("\n13. 释放集合 'demo_collection'...")
    res = tool.call({
        "command": "release_collection",
        "collection_name": "demo_collection"
    })
    results["release_collection"] = json.loads(res)
    print(res)

    # 最终汇总所有结果
    print("\n✅ 所有操作执行完毕。结果汇总：")
    for cmd, data in results.items():
        status = data.get("status", "unknown")
        print(f" - {cmd}: {status}")

if __name__ == "__main__":
    run_all_examples()