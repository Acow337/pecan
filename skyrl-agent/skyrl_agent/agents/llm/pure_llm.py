import json
import copy
from typing import Any, List, Dict
from collections import defaultdict
from uuid import uuid4
import traceback
import pandas as pd
from datasets import load_dataset
from pathlib import Path
import shutil
from skyrl_agent.tools.llm_query import LLMTool

import time
import random
from openai import APITimeoutError, APIConnectionError, RateLimitError, APIStatusError

from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages
from skyrl_agent.agents.memory_act.memoryact_agent import MemoryReActAgent
from skyrl_agent.agents.memory_act.api_memoryact_agent import APIMemoryReActAgent
from skyrl_agent.agents.memory_act.mem_answer_agent import MemoryAnswerAgent
from skyrl_agent.tools.plan_prompt import *
from openai import OpenAI

from skyrl_agent.tasks.memory.utils import MemoryReactTask

from loguru import logger

logger.add("result_pure_llm.log", level="INFO",
           filter=lambda r: r["extra"].get("chan") == "result", format="{message}")
logger.add("answer_pure_llm.log", level="INFO",
           filter=lambda r: r["extra"].get("chan") == "answer", format="{message}")

result_logger = logger.bind(chan="result")
answer_logger = logger.bind(chan="answer")

from skyrl_agent.tools.plan_prompt import *

import os

IS_PLAN = True

# 例：指定输出目录（改成你自己的路径）
out_dir = r"/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"
# os.makedirs(out_dir, exist_ok=True)

rows = []

def chat_create_with_retry(
    client,
    *,
    model,
    messages,
    temperature=0.7,
    timeout=30,
    max_retries=100,
    base_delay=1.0,   # 初始等待秒数
    max_delay=20.0,   # 单次最大等待秒数
):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                timeout=timeout,
            )

        except (APITimeoutError, APIConnectionError, RateLimitError, APIStatusError) as e:
            # 只对“临时性”状态码重试；其他状态码直接抛出
            if isinstance(e, APIStatusError):
                if e.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise

            last_err = e
            if attempt == max_retries:
                break

            # 指数退避 + 抖动
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay = delay * (0.5 + random.random())  # jitter: 0.5x ~ 1.5x
            time.sleeps(delay)

    raise last_err

if __name__ == "__main__":
    # Example usage for testing
    from skyrl_agent.config.configuration_utils import TrajectoryConfig
    from skyrl_agent.integrations.openai import OpenAIBackend, OpenAIBackendConfig
    from transformers import AutoTokenizer
    import asyncio

    # tokenizer = None

    # ds = load_dataset("oolongbench/oolong-real", "toy_dnd")
    ds = load_dataset("oolongbench/oolong-synth")
    # ds = ds["test"]
    ds = ds["validation"]

    #ds = ds.filter(lambda x: x["dataset"] == "trec_coarse")
    #ds = ds.filter(lambda x: x["dataset"] == "trec_coarse" and x["context_len"] != 1024)
    # context length values: [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    # ds = ds.filter(lambda x: x["context_len"] == 1024)
    # ds = ds.filter(lambda x: x["context_len"] == 131072)
    #lens = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    # lens = [131072]
    # lens = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    lens = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    ds = ds.filter(lambda x: x["dataset"] == "trec_coarse" and x["context_len"] in lens)

    vals = sorted(set(ds["dataset"]))
    print("unique dataset values:", vals)
    print("count:", len(vals))

    dataset_name="oolong-real_toy_dnd"

    model_name = "qwen3-coder-plus"
    backend_config = OpenAIBackendConfig(
    model_name="qwen3-coder-plus",
    # change this to your desired url and port
    api_url="https://idealab.alibaba-inc.com/api/openai/v1",
    model_max_len=10000,
    )
    infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url="https://idealab.alibaba-inc.com/api/openai/v1")

    for i in range(352,len(ds)):
        data = ds[i]
        instance_id: str = data["id"]
        question_type = data["answer_type"]
        question =  data["question"]
        answer =  data["answer"]
        context = data["context_window_text"]
        context_len = data["context_len"]

        data["context"] = context
        instance = data
        query = question
    
        """
        if data["id"] not in [19000237, 20000242, 20000247]:
            continue
        """

        # TODO: model_name need not be in config
        messages = [
            {
                "role": "system",
                "content": (
    """
    You are a helpful assistant that answers the question based on the provided context.

    You will be given:
    - Context for the question
    - A question

    Your task:
    - Answer the question **using only the information in the provided context**.

    Output format:
    - Follow the requirement of the context
    """
                ),
            },
            {"role": "user",  "content": f"Context :\n{context}\n\nQuestion:\n{query}"},
        ]

        try:
            res = chat_create_with_retry(
                client,
                model=model_name,
                messages=messages,
                temperature=0.7,
                timeout=30,
                max_retries=100,
            )
            answer_result = res.choices[0].message.content
        except APIStatusError as e:
                # 只吞掉 prompt 超长；其余 400/500 你可以选择继续抛出
            msg = str(e)
            if e.status_code == 400 and ("Prompt exceed max tokens" in msg or "PromptExceedMaxTokens" in msg):
                answer_result = "[SKIPPED] Prompt exceed max tokens"
                res = None
            else:
                raise


        print("=============answer_result=============")
        print(answer_result)
        print("=============golden answer=============")
        print(answer)

        row = {"id": instance_id, "question": question, "response": answer_result, "golden_answer": answer, "question_type": question_type, "context_len": context_len}
        rows.append(row)
        result_logger.info(row)
