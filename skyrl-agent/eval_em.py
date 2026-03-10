import ast
import re
from typing import Any, Dict, List
from collections import defaultdict

path = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result_oolong_PAE_3_9_V2.log"

"""
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/rlm_enhanced.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result_oolong_PAE_3_9.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result_oolong_test_qwen3.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/result_react.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/pure_llm_clean.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/mem_agent_clean.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/agent_clean.log
/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/rlm_clean.log
"""

import ast
from typing import List, Dict, Any

def _replace_usage_summary(line: str, replacement: str = "None") -> str:
    key = "'usage_summary'"
    kpos = line.find(key)
    if kpos == -1:
        return line

    # 找到冒号
    colon = line.find(":", kpos + len(key))
    if colon == -1:
        return line

    i = colon + 1
    n = len(line)

    # 跳过空白
    while i < n and line[i].isspace():
        i += 1

    # 必须以 UsageSummary( 开始才处理
    prefix = "UsageSummary("
    if not line.startswith(prefix, i):
        return line

    start = i  # UsageSummary( 的起点
    i += len("UsageSummary")  # 指向 '(' 前后都行，下面统一按括号计数

    # 从第一个 '(' 开始做括号计数
    first_paren = line.find("(", start)
    if first_paren == -1:
        return line
    i = first_paren

    depth = 0
    in_str = False
    str_ch = ""
    escape = False

    while i < n:
        ch = line[i]

        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == str_ch:
                in_str = False
        else:
            if ch in ("'", '"'):
                in_str = True
                str_ch = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1  # 包含这个 ')'
                    return line[:start] + replacement + line[end:]
        i += 1

    # 没找到配对括号就原样返回（让上层报错）
    return line


def parse_clean_log_file(file_path: str) -> List[Dict[str, Any]]:
    entries = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(ast.literal_eval(line))
            except (SyntaxError, ValueError):
                fixed = _replace_usage_summary(line, replacement="None")
                try:
                    entries.append(ast.literal_eval(fixed))
                except (SyntaxError, ValueError) as e:
                    raise ValueError(f"第 {line_num} 行解析失败: {line[:200]}...\n错误: {e}")
    return entries

def parse_result_log(path: str = "result.log") -> List[Dict[str, Any]]:
    """
    解析形如：
      Iteration: 0 {...}
      Iteration: 1 {...}
    的日志，返回每个 iteration 对应的 dict 列表。
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 找到每个 Iteration 块的起始位置
    it_matches = list(re.finditer(r"Iteration:\s*(\d+)\s*", text))
    if not it_matches:
        return []

    blocks = []
    for i, m in enumerate(it_matches):
        start = m.end()
        end = it_matches[i + 1].start() if i + 1 < len(it_matches) else len(text)
        block = text[start:end].strip()

        # 期望 block 以 "{...}" 开头（中间允许有空白/换行）
        # 提取第一个 dict 字面量
        dict_start = block.find("{")
        dict_end = block.rfind("}")
        if dict_start == -1 or dict_end == -1 or dict_end <= dict_start:
            continue

        dict_str = block[dict_start:dict_end + 1]

        # 用 ast.literal_eval 解析 Python 字面量 dict
        try:
            obj = ast.literal_eval(dict_str)
        except Exception:
            # 若出现单引号/换行等导致失败，可在这里扩展“修复”逻辑
            continue

        # 可选：把 golden_answer 从 "['xxx']" 转成 ['xxx']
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
from loguru import logger
import os
import aiohttp
from loguru import logger

PHRASES = [
    "more common than",
    "less common than",
    "same frequency as",
]

LABELS = [
 'numeric value', 'description and abstract concept', 'human being', 'location', 'entity', 'abbreviation',
]

_num_pat = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def extract_label(val):
    if val is None:
        return None

    s = str(val)

    # 提取 answer: 后面的内容；提不到就回退为原字符串
    m = re.search(r'answer:\s*(.*)', s, flags=re.IGNORECASE)
    t = (m.group(1) if m else s).strip().lower()

    # 如果 t 为空，回退用 s 的 lower（防止 in 判断报错/失效）
    if not t:
        t = s.strip().lower()
        if not t:
            return None

    # 1) phrase 优先
    for p in LABELS:
        if p in t:
            return p

    return None


def extract_phrase(val):
    if val is None:
        return None

    s = str(val)

    # 提取 answer: 后面的内容；提不到就回退为原字符串
    m = re.search(r'answer:\s*(.*)', s, flags=re.IGNORECASE)
    t = (m.group(1) if m else s).strip().lower()

    # 如果 t 为空，回退用 s 的 lower（防止 in 判断报错/失效）
    if not t:
        t = s.strip().lower()
        if not t:
            return None

    # 1) phrase 优先
    for p in PHRASES:
        if p in t:
            return p

    return None


_NUM_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

def extract_number(val, *, debug=False):
    if val is None:
        return None

    if isinstance(val, bool):  # 防止 True/False 被当成 1/0
        return None

    if isinstance(val, (int, float)):
        return float(val)

    s = str(val)

    # 如果有 "answer:"，优先截取其后的内容；否则用原字符串
    m = re.search(r"answer:\s*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    text = (m.group(1) if m else s).strip()

    if debug:
        print(text)

    # 1) 优先提取第一个 [] 里的数字
    m = re.search(rf"\[\s*({_NUM_RE})\s*\]", text)
    if m:
        return float(m.group(1))

    # 2) 否则提取文本中第一个数字
    m = re.search(_NUM_RE, text)
    if m:
        return float(m.group(0))

    return None

def score_item(item: dict) -> float:
    qtype = item.get("question_type")

    resp = item.get("response", "")
    gold = item.get("golden_answer", "")
    if isinstance(gold, (list, tuple)) and gold:
        gold = gold[0]
        
    if qtype == "ANSWER_TYPE.LABEL":
        r = extract_label(resp)
        g = extract_label(gold)
        print(f"NOT NUM res: {r} gold: {g}")
        return 1.0 if (r is not None and r == g) else 0.0

    if qtype == "ANSWER_TYPE.COMPARISON":
        r = extract_phrase(resp)
        g = extract_phrase(gold)
        print(f"NOT NUM res: {r} gold: {g}")
        return 1.0 if (r is not None and r == g) else 0.0
    
    rnum = extract_number(resp)
    gnum = extract_number(gold)
    print(f"NUM res: {rnum} gold: {gnum}")

    if rnum is None or gnum is None:
        return 0.0
    
    if qtype == "ANSWER_TYPE.NUMERIC":
        x = abs(rnum - gnum)
        return 0.75 ** x
    else:
        return rnum==gnum

def evaluate(items):
    # 按 context_len 分组平均
    sum_by_ctx = defaultdict(float)
    cnt_by_ctx = defaultdict(int)

    total_sum = 0.0
    total_cnt = 0

    for i,it in enumerate(items):
        print(i)
        s = score_item(it)
        ctx = it.get("context_len")
        sum_by_ctx[ctx] += s
        cnt_by_ctx[ctx] += 1

        total_sum += s
        total_cnt += 1

    avg_by_ctx = {
        ctx: (sum_by_ctx[ctx] / cnt_by_ctx[ctx]) if cnt_by_ctx[ctx] else 0.0
        for ctx in cnt_by_ctx
    }
    total_avg = (total_sum / total_cnt) if total_cnt else 0.0

    return {
        "avg_by_context_len": dict(sorted(avg_by_ctx.items(), key=lambda kv: (kv[0] is None, kv[0]))),
        "total_score_sum": total_sum,
        "total_score_avg": total_avg,
        "count": total_cnt,
    }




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

    #data = parse_clean_log_file(path)
    data = parse_clean_log_file(path)

    print(len(data))
    records = score_records(data)
    res = total_score_and_count(data)
    print(res)
    count = 0
    stats = defaultdict(lambda: {"total": 0, "yes": 0})
    print(evaluate(data))
