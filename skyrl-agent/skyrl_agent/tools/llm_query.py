from .base import BaseTool, register_tool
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
import traceback
from skyrl_agent.functional.utils import (
    Transition,
    record_transition,
    StepResult,
    StepException,
    ContextWindowExceeded,
    ParseError,
    NoToolCall,
    ToolExecutionFailed,
)
from skyrl_agent.functional.history import (
    MessageHistory,
    MessageEncoder,
    parse_tool_call,
    extract_tool_info,
    check_truncated_tool_call,
    format_output_preview,
)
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


#url = "https://antchat.alipay.com/v1"
url = "https://idealab.alibaba-inc.com/api/openai/v1"
#url = "https://antchat.alipay.com/v1"

model_name = "qwen3-coder-plus"
#model_name = "Qwen3.5-397B-A17B"

workspace = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"

@register_tool("llm_query")
class LLMTool(BaseTool):
    name = "llm_query"
    description = (
        "It is a llm call tool and you Use this tool when:\n"
        "- you want to query an LLM (that can handle around 50K chars) with the context file (or chunk)"
        "- the question should be easy to aggregate and directly relevant to the main question."
    )
    parameters = {
        "type": "object",
        "required": ["query", "output_file"],
        "properties": {
            "input_file": {
                "type": "string",
                "description": "Path to the context file you provide"
            },
            "query": {
                "type": "string",
                "description": "The question you ask to the llm"
            },
            "output_file": {
                "type": "string",
                "description": "Path to the file which store your llm response"
            }
        },
    }

    def __init__(self):
        """
        Initialize with conversation state to access workspace.
        """
        self.model_name = model_name
        backend_config = OpenAIBackendConfig(
        model_name=self.model_name,
        # change this to your desired url and port
        api_url=url,
        model_max_len=100000,
        )
        self.infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=url)


    def _ws_path(self, p: str) -> str:
        """
        input_file/output_file 都约定在 workspace 下面：
        - 传 'a/b.txt' => workspace/a/b.txt
        - 传 '/abs/path/x.txt' => workspace/x.txt (取 basename，避免越界)
        """
        p = p.strip()
        if os.path.isabs(p):
            p = os.path.basename(p)
        p = p.lstrip("/\\")
        return os.path.join(workspace, p)
    
    # "input_file", "query", "output_file"

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Execute the llm query
        """
        # 解析 params
        if isinstance(params, str):
            params = json.loads(params)

        missing_query = ("query" not in params) or (not params.get("query"))
        missing_input_file = ("input_file" not in params) or (not params.get("input_file"))
        missing_output_file = ("output_file" not in params) or (not params.get("output_file"))

        if missing_output_file  or  missing_query:
            return "the parameter 'query' or 'output_file' is missing"

        output_file = self._ws_path(params["output_file"])

        query = params["query"]
        if missing_input_file is True:
            messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Use the provided context to answer the user's question. "
                    "If the answer is not in the context, say you cannot find it in the context."
                ),
            },
            {"role": "user",  "content": query},
            ]
            res = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.7,
            timeout=3000,
            )
            result = res.choices[0].message.content
            print("==============")
            print(result)
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(result)
            return f"the result fo your query: {query} is stored in {params["output_file"]}"

        # 读取上下文
        input_file = self._ws_path(params["input_file"])
        with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
            context = f.read()

        # 构造 messages（OpenAI Chat Completions 风格）

        """
        Output format:
    - **Answer:** <your answer>
    - **Evidence:** <short quoted phrases from the chunk that support the answer>
        """

        messages = [
            {
                "role": "system",
                "content": (
                    """
    You are a helpful assistant that solves sub-questions for a scheduling agent.

    You will be given:
    - A **chunk** of content (the context)
    - A **question**

    Your task:
    - Answer the question **using only the information in the provided chunk**.
    - Produce an answer that is **easy to aggregate** with answers from other chunks: keep it **concise, factual, and structured**.

    Rules:
    - MUST consider the whole context/chunk carefully before answering.
                """
                ),
            },
            {"role": "user",  "content": f"Context(Chunk) :\n{context}\n\nQuestion:\n{query}"},
        ]
        print("before openai call", flush=True)
        #print(messages)
        try:
            res = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
                timeout=3000,
            )
        except Exception as e:
            # 简单输出
            print(f"OpenAI 调用失败: {type(e).__name__}: {e}")
            # 输出完整堆栈（推荐，便于定位）
            traceback.print_exc()
        print("after openai call", flush=True)

        result = res.choices[0].message.content

        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result)
        note = "NOTICE: After you finish using llm_query, you need to check whether there are any other context files that also need to be processed with llm_query. If there are, process them. If you confirm that you’ve processed all relevant context files with llm_query, then execute your aggregation strategy."
        respones = f"the result fo your query: \"{query}\" for context file: {params["input_file"]} is stored in {params["output_file"]}." + '\n' + note

        return respones
    

