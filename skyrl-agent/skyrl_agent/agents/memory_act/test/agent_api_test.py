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

    # read data 
    df = pd.read_parquet('/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/MEM_DATA_DIR/ruler_hotpotqa_train_32k_skyagent.parquet')
    data = {
            "instance": df.iloc[1],
            "instance_id": df.iloc[1]['id'],
            "data_source": df.iloc[1]['data_source'],
    }
    instance_id: str = data["instance_id"]

    # Define trajectory configuration
    traj_config = TrajectoryConfig(
        instance_id=data['instance_id'],
        trajectory_id="test_trajectory",
        sampling_params={
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": 2048,
        },
        max_prompt_length=12048,
        qwen3_enable_thinking=True,
        tools=["line_search_txt", "list_txt", "edit_txt", "range_search_txt" ,"next_chunk" ,"finish", "edit_vector", "list_collection","search_vector","check_collection"],
        max_iterations=100,
        agent_cls="skyrl_agent.agents.memory_act.MemoryReActAgent",  # Use ReActAgent for testing
    )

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

    # Create the ReAct agent
    # Test for with tools
    agent = APIMemoryReActAgent(
        traj_config=traj_config,
        infer_engine=infer_engine,
        tokenizer=tokenizer,
    )

    # Define a sample instruction
    instruction = [
        {"content": "", "role": "system"},
        {
            "content": "please do the memory task",
            "role": "user",
        },
    ]

    # print('=========agent message=========')
    # print(agent.get_messages())
    # print('=========agent message end=========')

    # Run the agent
    finish_reason, result = asyncio.run(agent.run(instruction,instance=data['instance']))

    # evaluate the result
    # MemoryReactTask.evaluate_result(result)

    print(agent.get_messages())
    print(f"Finish Reason: {finish_reason}")
    print(f"Result: {result}")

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
        tools=["line_search_txt", "list_txt", "range_search_txt", "edit_txt" ,"finish", "list_collection","search_vector","check_collection"],
        max_iterations=100,
        agent_cls="skyrl_agent.agents.memory_act.MemoryReActAgent",  # Use ReActAgent for testing
    )

    answer_agent = MemoryAnswerAgent(
        traj_config=answer_traj_config,
        infer_engine=infer_engine,
        tokenizer=tokenizer,
    )
    
    answer_instruction = [
        {"content": ANSWER_MEMORY_SYSTEM_PROMPT_V3, "role": "system"},
        {
            "content": f"please answer the question: {data['instance']['question']}",
            "role": "user",
        },
    ]

    finish_reason, result = asyncio.run(answer_agent.run(answer_instruction,instance=data['instance']))

    print(result)



