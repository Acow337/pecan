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

logger.add("result.log", level="INFO")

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
    #ds = load_dataset("oolongbench/oolong-real", "toy_dnd")
    ds = load_dataset("oolongbench/oolong-synth")
    ds = ds["validation"]

    lens = [8192]
    ds = ds.filter(lambda x: x["dataset"] == "trec_coarse" and x["context_len"] in lens)

    vals = sorted(set(ds["dataset"]))
    print("unique dataset values:", vals)
    print("count:", len(vals))

    lens = sorted(set(ds["context_len"]))
    print("unique context length values:", lens)
    print("count:", len(lens))

    print("dataset size:", len(ds))

    print(ds[0]["context_window_text"])