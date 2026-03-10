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

if __name__ == "__main__":
    # Example usage for testing
    from skyrl_agent.config.configuration_utils import TrajectoryConfig
    from skyrl_agent.integrations.openai import OpenAIBackend, OpenAIBackendConfig
    from transformers import AutoTokenizer
    import asyncio

    # Load tokenizer and model
    model_name = "gpt-4o-2024-11-20"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # read data 
    df = pd.read_parquet('/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/MEM_DATA_DIR/ruler_hotpotqa_train_32k_skyagent.parquet')
    data = {
            "instance": df.iloc[0],
            "instance_id": df.iloc[0]['id'],
            "data_source": df.iloc[0]['data_source'],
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
        tools=["grep", "glob", "file_editor", "next_chunk"],
        max_iterations=20,
        agent_cls="skyrl_agent.agents.memory_act.MemoryReActAgent", 
    )

    backend_config = OpenAIBackendConfig(
        model_name=model_name,
        # change this to your desired url and port
        api_url="http://localhost:8000",
        model_max_len=10000,
    )

    # TODO: model_name need not be in config
    infer_engine = OpenAIBackend(infer_engine=None, cfg=backend_config)

    # Create the ReAct agent
    # Test for with tools
    agent = MemoryReActAgent(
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
    finish_reason, result = asyncio.run(agent.run(instruction,instance=data))

    print(agent.get_messages())
    print(f"Finish Reason: {finish_reason}")
    print(f"Result: {result}")
