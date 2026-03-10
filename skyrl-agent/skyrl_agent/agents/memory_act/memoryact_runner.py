import pandas as pd
import shutil
import os
from typing import Any, Dict, Callable

from skyrl_agent.agents.react.react_agent import ReActAgent

from skyrl_agent.agents.base import BaseTrajectory
from skyrl_agent.agents.base import BaseTrajectory, TrajectoryResult, TrajectoryConfig, AsyncInferBackend, AutoTokenizer

from skyrl_agent.tasks.memory.utils import MemoryReactTask

def _get_memory_workspace_dir_name(instance: pd.Series, trajectory_id: str) -> str:
    return "./workspace/" + f'{instance['data_source']}_{instance['instance_id']}_{trajectory_id}'.replace("/", "__")

def create_directory(path):
    """
    创建指定路径的目录（支持多级目录）
    参数:
        path (str): 要创建的目录路径
    返回:
        bool: 创建成功返回 True，失败返回 False
    """
    try:
        os.makedirs(path, exist_ok=True)
        print(f"目录 '{path}' 创建成功")
        return True
    except Exception as e:
        print(f"创建目录 '{path}' 时出错: {e}")
        return False

def delete_directory(path, force=True):
    """
    删除指定路径的目录（支持非空目录）
    
    参数:
        path (str): 要删除的目录路径
        force (bool): 是否强制删除非空目录，默认为False
    
    返回:
        bool: 删除成功返回 True，失败返回 False
    """
    try:
        if not os.path.exists(path):
            print(f"目录 '{path}' 不存在")
            return False
            
        if not os.path.isdir(path):
            print(f"路径 '{path}' 不是目录")
            return False
            
        if force:
            shutil.rmtree(path)
            print(f"目录 '{path}' 已被强制删除")
        else:
            os.rmdir(path)
            print(f"空目录 '{path}' 删除成功")
            
        return True
        
    except OSError as e:
        if "目录不为空" in str(e) or "Directory not empty" in str(e):
            print(f"错误: 目录 '{path}' 不为空。请使用 force=True 参数强制删除")
        else:
            print(f"删除目录 '{path}' 时出错: {e}")
        return False
    except Exception as e:
        print(f"删除目录 '{path}' 时发生未知错误: {e}")
        return False

# should have a working directory
class MemoryReActTrajectory(BaseTrajectory):
    def __init__(
        self,
        cfg: TrajectoryConfig,
        data: Dict[str, Any],
        infer_engine: AsyncInferBackend,
        tokenizer: AutoTokenizer,
        task: MemoryReactTask,
        val_mode: bool
    ) -> None:
        super().__init__(cfg, data, infer_engine, tokenizer, task, val_mode)
        self.workspace_dir = _get_memory_workspace_dir_name(pd.Series(data["instance"]),self.cfg.instance_id) 
        create_directory(self.workspace_dir)
        assert isinstance(task, MemoryReactTask)

    async def initialize_trajectory(self):
        pass

    async def generate_trajectory(self) -> None:
        data = self.data
        instance_id = data["instance_id"] if data["instance_id"] else self.cfg.instance_id
        instance = pd.Series(data["instance"])
        # self.agent = ReActAgent(traj_config=self.cfg, infer_engine=self.infer_engine, tokenizer=self.tokenizer)
        self.agent: ReActAgent = self.agent_cls(
            traj_config=self.cfg,
            infer_engine=self.infer_engine,
            tokenizer=self.tokenizer,
        )
        # sys + user messages
        # TODO make sure the work directory, the work directory should be related to instance_id and trajectory_id.
        work_directory = _get_memory_workspace_dir_name(instance, self.cfg.trajectory_id)

        # get the start prompt
        instruction = self.task.get_instruction(instance)

        # run the agent
        finish_reason, result = await self.agent.run(instruction, instance)
        # Optional tool profile snapshot (env-gated inside agent)
        tool_profile = None
        try:
            tool_profile = self.agent.get_tool_profile()
        except Exception:
            tool_profile = None
        self.result = {
            "instance_id": instance_id,
            "trajectory_id": self.cfg.trajectory_id,
            "messages": self.agent.get_messages(),
            "transitions": self.agent.get_transitions(),
            "results": result,
            "finish_reason": finish_reason,
            "state": {"tool_profile": tool_profile} if tool_profile is not None else {},
        }

    async def evaluate_trajectory(self) -> None:
        instance_id = self.cfg.instance_id
        trajectory_id = self.cfg.trajectory_id
        data = self.data
        instance_id = data["instance_id"] if data["instance_id"] else self.cfg.instance_id
        instance = data["instance"]
        # print(f"[react_runner] instance_id={instance_id} original instance type: {type(instance).__name__}")
        # if isinstance(instance, dict):
        #     # print(f"[react_runner] instance keys: {list(instance.keys())}")
        # if not isinstance(instance, (dict, pd.Series)):
        #     # print(f"[react_runner] Converting to Series for instance_id={instance_id}")
        #     instance = pd.Series(instance)
        result = self.result.get("results")

        try:
            eval_result = await self.task.evaluate_result(
                result,
                instance,
                data["data_source"],
                instance_id,
                trajectory_id,
            )
            self.result["reward"] = eval_result
        except Exception as e:
            print(f"Error evaluating result: {e}")
            self.result["reward"] = 0
            self.result["eval_error"] = str(e)

        # TODO: Delete the work directory after your evaluation
        delete_directory(self.workspace_dir, force=True)