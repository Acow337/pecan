from skyrl_agent.tools.glob import GlobTool

# 示例调用
if __name__ == "__main__":
    workspace = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/test_workspace/"

    tool = GlobTool()
    # 示例1：查找 /tmp/guest 下所有 .txt 文件
    result1 = tool.call({"pattern": "*.txt", "directory": workspace})
    print("Example 1 - All .txt files:", result1)
    # 示例2：递归查找子目录中的所有 .csv 文件
    result2 = tool.call({"pattern": "**/*.csv", "directory": workspace})
    print("Example 2 - All .csv files recursively:", result2)
    # 示例3：查找特定子目录下的 Python 文件
    result3 = tool.call({"pattern": "scripts/*.py", "directory": workspace})
    print("Example 3 - Python files in 'scripts':", result3)
    # 示例4：使用字符串参数（默认目录）
    result4 = tool.call("data_*.json")
    print("Example 4 - JSON files with prefix 'data_':", result4)
    # 示例5：目录不存在的情况
    result5 = tool.call({"pattern": "*.log", "directory": workspace})
    print("Example 5 - Nonexistent directory:", result5)