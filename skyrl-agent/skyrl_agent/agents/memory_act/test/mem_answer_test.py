import json
import copy
from typing import Any, List, Dict
from collections import defaultdict
from uuid import uuid4
import traceback
import pandas as pd

from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages
from skyrl_agent.agents.memory_act.memoryact_agent import MemoryReActAgent
from skyrl_agent.agents.memory_act.api_memoryact_agent import APIMemoryReActAgent
from skyrl_agent.agents.memory_act.mem_answer_agent import MemoryAnswerAgent
from skyrl_agent.tools.prompt import *

from skyrl_agent.tasks.memory.utils import MemoryReactTask

import os

# 例：指定输出目录（改成你自己的路径）
out_dir = r"/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"
os.makedirs(out_dir, exist_ok=True)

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

    num = 44

    # read data 
    df = pd.read_parquet('/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/MEM_DATA_DIR/ruler_hotpotqa_train_32k_skyagent.parquet')
    data = {
            "instance": df.iloc[num],
            "instance_id": df.iloc[num]['id'],
            "data_source": df.iloc[num]['data_source'],
    }
    instance_id: str = data["instance_id"]


    """
    backend_config = OpenAIBackendConfig(
        model_name=model_name,
        # change this to your desired url and port
        api_url="http://localhost:8000",
        model_max_len=10000,
    )
    """
    
    backend_config = OpenAIBackendConfig(
        model_name="qwen3-coder-plus",
        # change this to your desired url and port
        api_url="https://idealab.alibaba-inc.com/api/openai",
        model_max_len=10000,
    )

    # TODO: model_name need not be in config
    infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)


    # Test the answer
    # Create the ReAct agent
    # Test for with tools


    # Define trajectory configuration
    answer_traj_config = TrajectoryConfig(
        instance_id=data['instance_id'],
        trajectory_id="answer_trajectory",
        sampling_params={
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": 2048,
        },
        max_prompt_length=12048,
        qwen3_enable_thinking=True,
        tools=["line_search_txt", "range_search_txt", "list_txt" ,"finish"],
        max_iterations=100,
        agent_cls="skyrl_agent.agents.memory_act.MemoryReActAgent",  # Use ReActAgent for testing
    )

    answer_agent = MemoryAnswerAgent(
        traj_config=answer_traj_config,
        infer_engine=infer_engine,
        tokenizer=tokenizer,
    )

    question ="What is the most common roll type in this episode? Return a comma separated list."
    
    answer_instruction = [
        {"content": ANSWER_MEMORY_SYSTEM_PROMPT_V3, "role": "system"},
        {
            "content": f"please answer the question: {question}",
            "role": "user",
        },
    ]

    instance = data['instance']
    print(instance)

    # with open(os.path.join(out_dir, "context.txt"), "w", encoding="utf-8") as f:
    #    f.write(instance["context"])
    

    finish_reason, result = asyncio.run(answer_agent.run(answer_instruction,instance=data['instance']))

    print(result)

    print("=========question==========")
    print(instance["question"])
    print("=========golden_answers==========")
    print(instance["golden_answers"])
    print("=========Reward Model==========")
    print(instance["reward_model"])
    print("=========Context==========")



