# test_vector_db_tool.py
import os
import json
import time
import traceback

# 强制使用内存，避免落盘
os.environ["CHROMA_IN_MEMORY"] = "true"

# 按你的实际模块路径修改这行 import
from skyrl_agent.tools.chroma import VectorDBTool

def assert_true(cond, msg="assert_true failed"):
    if not cond:
        raise AssertionError(msg)


def assert_eq(a, b, msg=None):
    if a != b:
        raise AssertionError(msg or f"assert_eq failed: {a!r} != {b!r}")


def assert_ok(resp: str):
    data = json.loads(resp)
    assert_true(isinstance(data, dict), "response is not a dict")
    assert_true(data.get("ok") is True, f"expected ok=True, got: {data}")
    return data["data"]


def assert_err(resp: str):
    data = json.loads(resp)
    assert_true(isinstance(data, dict), "response is not a dict")
    assert_true(data.get("ok") is False, f"expected ok=False, got: {data}")
    return data.get("error"), data.get("extra")


def run_test(name, fn):
    try:
        fn()
        print(f"[PASS] {name}")
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc()


def test_create_and_list_collections():
    tool = VectorDBTool()
    cname = "t_col_" + str(int(time.time() * 1000))

    # create_collection
    data = assert_ok(tool.call({
        "op": "create_collection",
        "collection_name": cname,
        "metadata": {"purpose": "test"}
    }))
    assert_eq(data["collection_name"], cname)
    assert_eq(data["metadata"]["purpose"], "test")

    # list_collections should contain cname
    cols = assert_ok(tool.call({"op": "list_collections"}))
    assert_true(cname in cols, f"{cname} not in list_collections")


def test_upsert_and_search_by_text():
    tool = VectorDBTool()
    cname = "t_search_" + str(int(time.time() * 1000))
    assert_ok(tool.call({"op": "create_collection", "collection_name": cname}))

    # upsert_data (documents only)
    up = assert_ok(tool.call({
        "op": "upsert_data",
        "collection_name": cname,
        "ids": ["a", "b", "c"],
        "documents": [
            "apple is a fruit",
            "banana is yellow",
            "car runs fast"
        ],
        "metadatas": [
            {"cat": "food"},
            {"cat": "food"},
            {"cat": "vehicle"}
        ]
    }))
    assert_eq(up["upserted"], 3)

    # search with query_texts
    res = assert_ok(tool.call({
        "op": "search",
        "collection_name": cname,
        "query_texts": ["apple fruit"],
        "n_results": 2
    }))
    assert_eq(res["collection_name"], cname)
    assert_eq(res["n_results"], 2)
    hits = res["hits"]
    assert_true(len(hits) == 2, "expected 2 hits")
    assert_true(all("id" in h for h in hits), "hit missing id")
    assert_true(all("distance" in h for h in hits), "hit missing distance")


def test_upsert_length_mismatch_should_error():
    tool = VectorDBTool()
    cname = "t_len_" + str(int(time.time() * 1000))
    assert_ok(tool.call({"op": "create_collection", "collection_name": cname}))

    # ids=2, documents=1 => error
    resp = tool.call({
        "op": "upsert_data",
        "collection_name": cname,
        "ids": ["1", "2"],
        "documents": ["only one doc"]
    })
    err, extra = assert_err(resp)
    assert_eq(err, "invalid lengths")
    assert_true(extra and "message" in extra, "expected extra.message for length error")


def test_missing_required_params_should_error():
    tool = VectorDBTool()

    # missing op
    resp = tool.call({})
    err, _ = assert_err(resp)
    assert_eq(err, "missing required param: op")

    # create_collection missing collection_name
    resp = tool.call({"op": "create_collection"})
    err, _ = assert_err(resp)
    assert_eq(err, "missing param: collection_name")

    # upsert_data missing ids
    # resp = tool.call({"op": "upsert_data", "collection_name": "x", "documents": ["d"]})
    # err, _ = assert_err(resp)
    # print(err)
    # assert_eq(err, "missing param: ids (non-empty list)")

    # search missing query_texts/query_embeddings
    # 注意：collection 不存在会先在 get_collection 报错，因此先创建
    assert_ok(tool.call({"op": "create_collection", "collection_name": "t_missing"}))
    resp = tool.call({"op": "search", "collection_name": "t_missing"})
    err, _ = assert_err(resp)
    assert_eq(err, "either query_texts or query_embeddings must be provided")


def test_search_with_where_filter():
    tool = VectorDBTool()
    cname = "t_where_" + str(int(time.time() * 1000))
    assert_ok(tool.call({"op": "create_collection", "collection_name": cname}))

    assert_ok(tool.call({
        "op": "upsert_data",
        "collection_name": cname,
        "ids": ["1", "2", "3"],
        "documents": ["red apple", "green apple", "blue car"],
        "metadatas": [{"color": "red"}, {"color": "green"}, {"color": "blue"}],
    }))

    # where filter: only green
    res = assert_ok(tool.call({
        "op": "search",
        "collection_name": cname,
        "query_texts": ["apple"],
        "n_results": 5,
        "where": {"color": "green"}
    }))
    hits = res["hits"]
    # 可能 1 个，也可能 0 个（取决于底层 embedding/相似度），但如果命中必须满足过滤
    for h in hits:
        if h["metadata"] is not None:
            assert_eq(h["metadata"].get("color"), "green")


if __name__ == "__main__":
    run_test("create_and_list_collections", test_create_and_list_collections)
    run_test("upsert_and_search_by_text", test_upsert_and_search_by_text)
    run_test("upsert_length_mismatch_should_error", test_upsert_length_mismatch_should_error)
    run_test("missing_required_params_should_error", test_missing_required_params_should_error)
    run_test("search_with_where_filter", test_search_with_where_filter)
