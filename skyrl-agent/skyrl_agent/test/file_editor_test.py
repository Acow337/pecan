
from skyrl_agent.tools.file_editor import FileEditorTool

file_editor_tool = FileEditorTool()

workspace = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/test_workspace/"
# 1. 创建文件
print("# 1. 创建文件")
result=file_editor_tool.call({
    "command": "create",
    "path": f"{workspace}workflow_demo.py",
    "file_text": "def greet():\n    print('Hello')\n\n# End"
})
print("create result:")
print(result)

# 2. 查看文件
print("# 2. 查看文件")
print(file_editor_tool.call({
    "command": "view",
    "path": f"{workspace}workflow_demo.py",
}))

# 3. 替换 'Hello' 为 'Hi there'
print("# 3. 替换 'Hello' 为 'Hi there'")
print(file_editor_tool.call({
    "command": "str_replace",
    "path": f"{workspace}workflow_demo.py",
    "old_str": "Hello",
    "new_str": "Hi there"
}))

# 错误替换 多个匹配
print("# 错误替换 多个匹配")
print(file_editor_tool.call({
    "command": "str_replace",
    "path": f"{workspace}workflow_demo.py",
    "old_str": "(",
    "new_str": "Hi there"
}))

# 4. 在第3行插入新函数
print("# 4. 在第3行插入新函数")
print(file_editor_tool.call({
    "command": "insert",
    "path": f"{workspace}workflow_demo.py",
    "insert_line": 3,
    "new_str": "def farewell():\n    print('Goodbye!')"
}))

# 5. 撤销插入操作
print("# 5. 撤销插入操作")
print(file_editor_tool.call({
    "command": "undo_edit",
    "path": f"{workspace}workflow_demo.py",
}))

# 6. 最终查看
print("# 6. 最终查看")
print(file_editor_tool.call({
    "command": "view",
    "path": f"{workspace}workflow_demo.py",
}))