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

from loguru import logger

logger.add("result.log", level="INFO")

import os

IS_PLAN = True

# 例：指定输出目录（改成你自己的路径）
out_dir = r"/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"
# os.makedirs(out_dir, exist_ok=True)

if __name__ == "__main__":
    from transformers import AutoTokenizer

    ds = load_dataset("oolongbench/oolong-synth")
    ds = ds["validation"]
    # ds = ds["test"]

    lens = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    #ds = ds.filter(lambda x: x["dataset"] == "trec_coarse" and x["context_len"] in lens)
    ds = ds.filter(lambda x: x["context_len"] in lens)

    vals = sorted(set(ds["dataset"]))
    print("unique dataset values:", vals)
    print("count:", len(vals))

    lens = sorted(set(ds["context_len"]))
    print("unique context length values:", lens)
    print("count:", len(lens))

    print("dataset size:", len(ds))

    #print(ds[0]["context_window_text"])