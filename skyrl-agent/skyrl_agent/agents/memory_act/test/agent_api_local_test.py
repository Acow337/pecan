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


from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages
from skyrl_agent.agents.memory_act.memoryact_agent import MemoryReActAgent
from skyrl_agent.agents.memory_act.api_memoryact_agent import APIMemoryReActAgent
from skyrl_agent.agents.memory_act.mem_answer_agent import MemoryAnswerAgent
from skyrl_agent.tools.plan_prompt import *

from skyrl_agent.tasks.memory.utils import MemoryReactTask

from loguru import logger

#logger.add("result.log", level="INFO")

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



if __name__ == "__main__":
    # Example usage for testing
    from skyrl_agent.config.configuration_utils import TrajectoryConfig
    from skyrl_agent.integrations.openai import OpenAIBackend, OpenAIBackendConfig
    from transformers import AutoTokenizer
    import asyncio

    # Load tokenizer and model
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # tokenizer = None


    # ds = load_dataset("oolongbench/oolong-real", "toy_dnd")
    ds = load_dataset("oolongbench/oolong-synth")
    # ds = ds["test"]
    ds = ds["validation"]

    ds = ds.filter(lambda x: x["dataset"] == "trec_coarse")
    # context length values: [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    ds = ds.filter(lambda x: x["context_len"] == 2097152)

    vals = sorted(set(ds["dataset"]))
    print("unique dataset values:", vals)
    print("count:", len(vals))

    dataset_name= "oolong-real_toy_dnd"

    #for i in range(len(ds)):
    for i in range(10):
        data = ds[i]
        instance_id: str = data["id"]
        # question_type = data["question_type"]
        question_type = data["answer_type"]
        question =  data["question"]
        answer =  data["answer"]
        context = data["context_window_text"]
        context_len = data["context_len"]
        instance = data

        backend_config = OpenAIBackendConfig(
            model_name="qwen3-coder-plus",
            # change this to your desired url and port
            api_url="https://idealab.alibaba-inc.com/api/openai",
            model_max_len=10000,
        )

        # TODO: model_name need not be in config
        infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)

        path = Path("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4/context.txt")
        path.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
        path.write_text(context, encoding="utf-8")

        answer_traj_config = TrajectoryConfig(
            instance_id=instance_id,
            trajectory_id="answer_trajectory",
            sampling_params={
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 2048,
            },
            max_prompt_length=12048,
            qwen3_enable_thinking=True,
            tools=["execute_bash","llm_query","finish"],
            max_iterations=100,
            agent_cls="skyrl_agent.agents.memory_act.MemoryReActAgent",  # Use ReActAgent for testing
        )

        answer_agent = MemoryAnswerAgent(
            traj_config=answer_traj_config,
            infer_engine=infer_engine,
            tokenizer=tokenizer,
        )

        answer_instruction = [
            {"content": ANSWER, "role": "system"},
            {
                "content": f"please answer the question: {question}",
                "role": "user",
            },
        ]

        try:
            finish_reason, answer_result = asyncio.run(answer_agent.run(answer_instruction,instance=instance))
        except Exception as e:
            finish_reason = "ERROR HAPPENED"
            answer_error = traceback.format_exc()
            logger.exception(f"[answer error] id={instance_id}")
            answer_result = f"[ANSWER_ERROR in answer] {type(e).__name__}: {e}"

        clean()

        print("=============answer_result=============")
        print(answer_result)
        print("=============golden answer=============")
        print(answer)

        row = {"id": instance_id, "question": question, "response": answer_result, "golden_answer": answer, "question_type": question_type, "context_len": context_len}
        rows.append(row)
        logger.info("MyAnswer: "+ answer_result +", True Answer: "+ answer)
        logger.info(f"Iteration: {i} {row}")

    res_df = pd.DataFrame(rows, columns=["id", "question", "response","golden_answer","question_type","context_len"])
    res_df.to_csv(f"/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/eval_result/{dataset_name}_small.csv", index=False, encoding="utf-8-sig")
