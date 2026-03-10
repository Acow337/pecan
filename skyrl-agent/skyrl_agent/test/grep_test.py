from skyrl_agent.tools.grep import GrepTool

# ===== 使用示例 =====
if __name__ == "__main__":
    # 1. 创建 GrepTool 实例
    grep_tool = GrepTool()
    # 2. 准备测试文件（示例）
    test_file = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/test_workspace/sample.txt"
    with open(test_file, 'w', encoding='utf-8') as f:
        f.write("Hello World\n")
        f.write("This is a test line\n")
        f.write("Another hello here\n")
        f.write("Goodbye world\n")
    # 3. 调用示例
    print("=== 示例1：基本搜索（区分大小写）===")
    result1 = grep_tool.call({
        "file_path": test_file,
        "pattern": "hello"
    })
    print(result1)
    # 输出: Hello World
    #       Another hello here
    print("\n=== 示例2：不区分大小写 + 显示行号 ===")
    result2 = grep_tool.call({
        "file_path": test_file,
        "pattern": "hello",
        "case_sensitive": False,
        "line_numbers": True
    })
    print(result2)
    # 输出: 1:Hello World
    #       3:Another hello here
    print("\n=== 示例3：仅统计匹配行数 ===")
    result3 = grep_tool.call({
        "file_path": test_file,
        "pattern": "world",
        "case_sensitive": False,
        "count_only": True
    })
    print(result3)
    # 输出: Found 2 matching lines
    print("\n=== 示例4：使用字符串参数调用 ===")
    result4 = grep_tool.call(f"{test_file} test")
    print(result4)
    # 输出: This is a test line
    print("\n=== 示例5：文件不存在的情况 ===")
    result5 = grep_tool.call({
        "file_path": "/tmp/guest/nonexistent.txt",
        "pattern": "test"
    })
    print(result5)
    # 输出: Error: File not found at path '/tmp/guest/nonexistent.txt'