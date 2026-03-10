import json
import copy
from typing import Any, List, Dict
from collections import defaultdict
from uuid import uuid4
import traceback
import pandas as pd

from loguru import logger

logger.add("context.log", level="INFO")

if __name__ == "__main__":
    # Example usage for testing
    from transformers import AutoTokenizer
    import asyncio

    # tokenizer = None

    # read data 
    df = pd.read_parquet('/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/MEM_DATA_DIR/ruler_hotpotqa_train_32k_skyagent.parquet')
    data = {
            "instance": df.iloc[1],
            "instance_id": df.iloc[1]['id'],
            "data_source": df.iloc[1]['data_source'],
    }
    instance_id: str = data["instance_id"]
    instance = data["instance"]

    print(instance)
    print("=========question==========")
    print(instance["question"])
    print("=========golden_answers==========")
    print(instance["golden_answers"])
    print("=========Reward Model==========")
    print(instance["reward_model"])
    print("=========Context==========")
    # logger.info(instance["context"])
    print(type(instance["context"]))
