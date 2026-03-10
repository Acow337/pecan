import ast
import re
from typing import Any, Dict, List

from loguru import logger

logger.add("agent_oolong_clean.log", level="INFO",
           filter=lambda r: r["extra"].get("chan") == "result", format="{message}")

logger = logger.bind(chan="result")

import ast

def parse_clean_log_file(file_path: str):
    """
    从指定文件路径读取日志数据，每行应为一个用单引号表示的 Python 字典。
    返回一个 list，每个元素是一个 dict。

    参数:
        file_path (str): 日志文件的路径。

    返回:
        List[dict]: 解析后的日志条目列表。

    异常:
        ValueError: 当某一行无法被解析为合法字典时抛出。
        FileNotFoundError: 文件不存在时抛出。
    """
    entries = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                entry = ast.literal_eval(line)
                entries.append(entry)
            except (SyntaxError, ValueError) as e:
                raise ValueError(f"第 {line_num} 行解析失败: {line[:100]}...\n错误: {e}")
    return entries
import re
import ast
from typing import List, Dict, Any, Optional

def _extract_first_dict(s: str) -> Optional[str]:
    """从字符串中提取第一个完整的 {...}（考虑大括号嵌套）"""
    i = s.find("{")
    if i == -1:
        return None
    depth = 0
    in_str = None
    esc = False
    for j in range(i, len(s)):
        ch = s[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        else:
            if ch in ("'", '"'):
                in_str = ch
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[i:j+1]
    return None

def _sanitize_for_literal_eval(dict_str: str) -> str:
    """
    把 dict 中非字面量的值（例如 UsageSummary(...) / ModelUsageSummary(...)）替换成字符串，
    使其能被 ast.literal_eval 解析。
    """
    # 把 UsageSummary(...) 这种调用整体替换成一个字符串表示
    # 覆盖常见的 UsageSummary(...) 和 ModelUsageSummary(...)
    dict_str = re.sub(r"\bUsageSummary\((?:[^()']+|'[^']*'|\"[^\"]*\"|\([^()]*\))*\)",
                      lambda m: repr(m.group(0)), dict_str)
    dict_str = re.sub(r"\bModelUsageSummary\((?:[^()']+|'[^']*'|\"[^\"]*\"|\([^()]*\))*\)",
                      lambda m: repr(m.group(0)), dict_str)
    return dict_str

def parse_result_log(path: str = "result.log") -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    it_matches = list(re.finditer(r"Iteration:\s*(\d+)\s*", text))
    if not it_matches:
        return []

    blocks: List[Dict[str, Any]] = []
    for i, m in enumerate(it_matches):
        start = m.end()
        end = it_matches[i + 1].start() if i + 1 < len(it_matches) else len(text)
        block = text[start:end].strip()

        dict_str = _extract_first_dict(block)
        if not dict_str:
            continue

        dict_str = _sanitize_for_literal_eval(dict_str)

        try:
            obj = ast.literal_eval(dict_str)
        except Exception:
            continue

        ga = obj.get("golden_answer")
        if isinstance(ga, str):
            ga_s = ga.strip()
            if (ga_s.startswith("[") and ga_s.endswith("]")) or (ga_s.startswith("(") and ga_s.endswith(")")):
                try:
                    obj["golden_answer"] = ast.literal_eval(ga_s)
                except Exception:
                    pass

        blocks.append(obj)

    return blocks


import re
from typing import Any, Dict, List, Optional, Tuple


def _extract_first_number(x: Any) -> Optional[float]:
    """从 response / golden_answer 里尽量抽取第一个数字(支持整数/小数/科学计数法/负号)。"""
    if x is None:
        return None

    # golden_answer 可能是 ['123'] / ['more common than'] 之类
    if isinstance(x, list) and x:
        x = x[0]

    s = str(x).strip()
    # 常见输出如 "Answer: 3.14" / "Label: human being" / "['42']"
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else None


def _normalize_text(x: Any) -> str:
    if isinstance(x, list) and x:
        x = x[0]
    return str(x).strip().lower()


def score_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    遍历 records，比对 response vs golden_answer，并计算得分：
    - question_type == 'ANSWER_TYPE.NUMERIC'：用 numeric_score = 0.75*abs(y - y_hat)
    - 其他类型：默认 exact match（忽略大小写/首尾空格），给 match=True/False
    返回：每条记录增加字段：
      - match (非 numeric) / numeric_y / numeric_yhat / numeric_score / numeric_reward
    """
    out = []
    for r in records:
        rr = dict(r)  # copy
        qtype = rr.get("question_type", "")

        if qtype == "ANSWER_TYPE.NUMERIC":
            y = _extract_first_number(rr.get("golden_answer"))
            yhat = _extract_first_number(rr.get("response"))

            rr["numeric_y"] = y
            rr["numeric_yhat"] = yhat

            if y is None or yhat is None:
                rr["numeric_score"] = None
                rr["numeric_reward"] = None
                rr["error"] = "cannot_extract_number"
            else:
                numeric_score = 0.75 * abs(y - yhat)   # 你给的公式
                rr["numeric_score"] = numeric_score   # 越小越好（误差/惩罚）
                rr["numeric_reward"] = max(0.0, 1.0 - numeric_score)  # 可选：越大越好
        else:
            gt = _normalize_text(rr.get("golden_answer"))
            pred = _normalize_text(rr.get("response"))
            rr["match"] = (gt == pred)

        out.append(rr)

    return out


def summarize_numeric(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    nums = [x for x in scores if x.get("question_type") == "ANSWER_TYPE.NUMERIC"]
    valid = [x for x in nums if isinstance(x.get("numeric_score"), (int, float))]
    return {
        "numeric_total": len(nums),
        "numeric_valid": len(valid),
        "avg_numeric_score": (sum(x["numeric_score"] for x in valid) / len(valid)) if valid else None,
        "avg_numeric_reward": (sum(x["numeric_reward"] for x in valid) / len(valid)) if valid else None,
    }


def total_score(scored_records: List[Dict[str, Any]]) -> float:
    """
    汇总总分：
    - ANSWER_TYPE.NUMERIC：使用 numeric_reward（= max(0, 1 - 0.75*abs(y-yhat))），累加
    - 其他类型：match=True 记 1 分，否则 0 分
    - 解析失败（numeric_reward=None）记 0 分
    """
    total = 0.0
    for r in scored_records:
        if r.get("question_type") == "ANSWER_TYPE.NUMERIC":
            reward = r.get("numeric_reward")
            total += float(reward) if isinstance(reward, (int, float)) else 0.0
        else:
            total += 1.0 if r.get("match") is True else 0.0
    return total


def total_score_and_count(scored_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = total_score(scored_records)
    n = len(scored_records)
    return {
        "total_score": total,
        "count": n,
        "avg_score_per_item": (total / n) if n else 0.0,
    }

# /Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/result_rlm.log
# /Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result.log

# 示例：运行并查看



from typing import Union
import re
import json
from transformers import AutoTokenizer
from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.integrations.openai import OpenAIBackend, OpenAIBackendConfig
import os
import asyncio
from skyrl_agent.functional.utils import (
    record_transition
)
from openai import OpenAI
import json
import copy
from typing import Any, List, Dict, Tuple
from collections import defaultdict
from uuid import uuid4
from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.integrations.base import AsyncInferBackend
from skyrl_agent.tools.base import TOOL_REGISTRY
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages

import omegaconf


if __name__ == "__main__":

    """
    Initialize with conversation state to access workspace.
    """
    model_name = "qwen3-coder-plus"
    backend_config = OpenAIBackendConfig(
    model_name="qwen3-coder-plus",
    # change this to your desired url and port
    api_url="https://idealab.alibaba-inc.com/api/openai/v1",
    model_max_len=10000,
    )
    infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url="https://idealab.alibaba-inc.com/api/openai/v1")

    data = parse_result_log("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/agent_oolong_clean_3_9.log")

    print(len(data))
    records = score_records(data)
    res = total_score_and_count(data)
    print(res)
    count = 0

    stats = defaultdict(lambda: {"total": 0, "yes": 0})

    rows = []
    for i in range(0,len(data)):
        item = data[i]
        logger.info(item)

    print(len(data))






