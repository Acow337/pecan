import pandas as pd
import shutil
import os

def _get_memory_workspace_dir_name(data_source: str,instance_id:str ,trajectory_id: str) -> str:
    return "./workspace/" + f'{data_source}_{instance_id}_{trajectory_id}'.replace("/", "__")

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
    
if __name__ == "__main__":
    name = _get_memory_workspace_dir_name("name","3",4)
    create_directory(name)
    # delete_directory(name)