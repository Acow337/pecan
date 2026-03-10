import json
import copy
from typing import Any, List, Dict
from collections import defaultdict
from uuid import uuid4
import traceback
import pandas as pd
from pathlib import Path
import shutil
from datasets import load_dataset,concatenate_datasets

import time
import random

from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages
from skyrl_agent.agents.memory_act.memoryact_agent import MemoryReActAgent
from skyrl_agent.agents.memory_act.api_memoryact_agent import APIMemoryReActAgent
from skyrl_agent.agents.memory_act.mem_answer_agent import MemoryAnswerAgent
from skyrl_agent.tools.plan_prompt import *
from openai import APITimeoutError, APIConnectionError, RateLimitError, APIStatusError

from openai import OpenAI

from skyrl_agent.tasks.memory.utils import MemoryReactTask

from loguru import logger

logger.add("result_mem_bench_llm.log", level="INFO",
           filter=lambda r: r["extra"].get("chan") == "result", format="{message}")
logger.add("answer_mem_bench.log", level="INFO",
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

def clean():
    workspace = Path("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace")
    keep_name = "context.txt"

    for p in workspace.iterdir():
        if p.name == keep_name:
            continue

        if p.is_dir():
            shutil.rmtree(p)   # 删除文件夹及其内容
        else:
            p.unlink()         # 删除文件/软链接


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
            time.sleep(delay)

    raise last_err

if __name__ == "__main__":
    # Example usage for testing
    from skyrl_agent.config.configuration_utils import TrajectoryConfig
    from skyrl_agent.integrations.openai import OpenAIBackend, OpenAIBackendConfig
    from transformers import AutoTokenizer
    import asyncio
    ds = load_dataset("ai-hyz/MemoryAgentBench")

    splits = [
    "Accurate_Retrieval",
    "Test_Time_Learning",
    "Long_Range_Understanding",
    ]

    data1 = ds["Accurate_Retrieval"]
    data2 = ds["Test_Time_Learning"]
    data3 = ds["Long_Range_Understanding"]

    # Load tokenizer and model
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # tokenizer = None
    # ds = load_dataset("oolongbench/oolong-real", "toy_dnd")

    dataset_name="mem_agent_bench"

    datasets_with_domain = []
    for s in splits:
        d = ds[s].add_column("domain", [s] * len(ds[s]))
        datasets_with_domain.append(d)

    ds = concatenate_datasets(datasets_with_domain)

    count = 0
    res = 0

    model_name = "qwen3-coder-plus"
    backend_config = OpenAIBackendConfig(
    model_name="qwen3-coder-plus",
    # change this to your desired url and port
    api_url="https://idealab.alibaba-inc.com/api/openai/v1",
    model_max_len=10000,
    )
    infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url="https://idealab.alibaba-inc.com/api/openai/v1")


    for i in range(0,len(ds)):
        data = ds[i]
        # question_type = data["question_type"]
        question_type = data["domain"]
        questions =  data["questions"]
        answers =  data["answers"]
        context = data["context"]

        metadata = data["metadata"]
        qa_pair_ids = metadata["qa_pair_ids"]

        """
        if question_type != "Long_Range_Understanding":
            continue
        """

        for j, (q, a) in enumerate(zip(questions, answers)):
            count = count + 1
            question = q
            answer = a
            # 每 10 个挑一个（20, 40, 60, ...）
            if count % 10 != 0:
                continue
            print(f"[{j}] Q: {q}")
            print(f"    A: {a}")
            print(f"    id: {qa_pair_ids[j]}")
            
            
            if res<=21:
                res+=1
                continue
            
            
            instance_id: str = qa_pair_ids[j]
            instance = data

            backend_config = OpenAIBackendConfig(
                model_name="qwen3-coder-plus",
                # change this to your desired url and port
                api_url="https://idealab.alibaba-inc.com/api/openai",
                model_max_len=10000,
            )

            query = question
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
                response = chat_create_with_retry(
                    client,
                    model=model_name,
                    messages=messages,
                    temperature=0.7,
                    timeout=30,
                    max_retries=100,
                )
                response = response.choices[0].message.content
            except APIStatusError as e:
                    # 只吞掉 prompt 超长；其余 400/500 你可以选择继续抛出
                msg = str(e)
                if e.status_code == 400 and ("Prompt exceed max tokens" in msg or "PromptExceedMaxTokens" in msg):
                    response = "[SKIPPED] Prompt exceed max tokens"
                else:
                    raise

            print("=============answer_result=============")
            print(response)
            print("=============golden answer=============")
            print(answer)

            row = {"Interation":res,"id": instance_id, "question": question, "response": response, "golden_answer": answer, "question_type": question_type}
            rows.append(row)
            answer_logger.info(row)
            result_logger.info(f"{row}")    
            res += 1

    res_df = pd.DataFrame(rows, columns=["id", "question", "response", "golden_answer","question_type","plan_result"])
    res_df.to_csv(f"/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/eval_result/{dataset_name}_small.csv", index=False, encoding="utf-8-sig")
