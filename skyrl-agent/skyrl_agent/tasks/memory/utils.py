import pandas as pd
import numpy as np
from typing import Dict, Any
import asyncio

from skyrl_agent.tasks.base import BaseTask
from skyrl_agent.dispatcher.async_utils import call_sync_from_async

from skyrl_agent.agents.memory_act.mem_answer_agent import MemoryAnswerAgent 

"""
instruction -> 写prompt
"""



def _get_memory_workspace_dir_name(instance: pd.Series, dataset: str) -> str:
    return "/workspace/" + f'{instance['data_source']}__{instance['instance_id']}'.replace("/", "__")

from typing import Dict, Any
import asyncio

from skyrl_agent.tasks.base import BaseTask
from skyrl_agent.dispatcher.async_utils import call_sync_from_async


class MemoryReactTask(BaseTask):
    @classmethod
    async def initialize_runtime(cls):
        pass

    @classmethod
    def get_instruction(cls, instance: Dict[str, Any], instance_id: str, trajectory_id) -> str:
        print(instance)
        # (TODO) Dacheng: A hack to make inference only compatible.
        # During inference, the key is "prompt"
        # During training, the key is "raw_prompt"

        system_prompt = {
                    "role": "system",
                    "content": "I will provide you with sequential information chunks. Please analyze each chunk and decide \
                    what memory operations to perform to store this \
                    information effectively. Use glob, grep, file_editor and next_chunk operations as needed.",
        }

        return system_prompt

    @classmethod
    def complete_runtime(cls):
        pass

    # TODO verify the list of results by ask the answer agent
    @classmethod
    async def evaluate_result(
        cls, result: any, instance: any, data_source: str, instance_id: int, trajectory_id: int
    ) -> float:
        print(f"Evaluating result: {result=} {instance=} {data_source=} {instance_id=} {trajectory_id=}")
        ground_truth = instance["reward_model"]["ground_truth"]
        extra_info = instance["extra_info"]
        print(f"Evaluating result: {result=}")
        if not result:
            return 0.0
        if data_source.startswith("ruler"):
            from skyrl_agent.tasks.verifiers import qa

            ground_truth = instance["reward_model"]["ground_truth"]
            print(f"Evaluating ruler task with data_source: {data_source}, got {result=}")
            if "raw_prompt" in instance:
                question = instance["raw_prompt"][0]["content"]
            else:
                question = instance["prompt"][0]["content"]
            print(f"Question: {question}")
            res = await call_sync_from_async(qa.compute_score_ruler, result, ground_truth, question)
            print(f"Evaluated ruler task with data_source: {data_source}, got {res=}")
            return res["score"]

            # TODO contruct the questions and answers, then evaluate



        else:
            raise NotImplementedError(f"Reward function is not implemented for {data_source=}")


class DummyReactTask(MemoryReactTask):
    # For Dummy ReAct Agent that does not use tools
    @classmethod
    def get_instruction(cls, instance: Dict[str, Any]) -> str:
        prompt = instance.get("prompt")
        return prompt


if __name__ == "__main__":
    # Simple test
    # ToRL
    solution_str = "\\boxed{1}"
    ground_truth = "1"
    instance = {"reward_model": {"ground_truth": ground_truth}, "extra_info": {}}
    print(asyncio.run(MemoryReactTask.evaluate_result(solution_str, instance, "math", 0, 0)))


