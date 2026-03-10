# test_file_editor_tool.py

import unittest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

# 导入要测试的类
from skyrl_agent.tools.file_editor import FileEditorTool
from openhands.tools.file_editor.exceptions import EditorToolParameterMissingError, EditorToolParameterInvalidError, ToolError

class TestFileEditorTool(unittest.TestCase):
    """测试FileEditorTool类的功能"""
    
    def setUp(self):
        """设置测试环境"""
        # 创建临时目录作为工作区
        self.temp_dir = tempfile.mkdtemp()
        self.tool = FileEditorTool(workspace_root=self.temp_dir, max_file_size_mb=1)
        
        # 创建测试文件
        self.test_file_path = os.path.join(self.temp_dir, "test.txt")
        with open(self.test_file_path, "w", encoding="utf-8") as f:
            f.write("Line 1\nLine 2\nLine 3\nLine 4\nLine 5")
        
        # 创建子目录和文件
        self.sub_dir = os.path.join(self.temp_dir, "subdir")
        os.mkdir(self.sub_dir)
        self.sub_file_path = os.path.join(self.sub_dir, "sub_test.txt")
        with open(self.sub_file_path, "w", encoding="utf-8") as f:
            f.write("Sub file content")
    
    def tearDown(self):
        """清理测试环境"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """测试初始化"""
        tool = FileEditorTool(workspace_root="/tmp/test", max_file_size_mb=5)
        self.assertEqual(tool.editor.workspace_root, Path("/tmp/test"))
        self.assertEqual(tool.editor.max_file_size_mb, 5)
    
    def test_view_command(self):
        """测试view命令"""
        # 测试查看整个文件
        params = {"command": "view", "path": self.test_file_path}
        result = self.tool.call(params)
        self.assertIn("Line 1", result)
        self.assertIn("Line 5", result)
        
        # 测试查看文件范围
        params = {"command": "view", "path": self.test_file_path, "view_range": [2, 4]}
        result = self.tool.call(params)
        self.assertIn("Line 2", result)
        self.assertIn("Line 4", result)
        self.assertNotIn("Line 1", result)
        self.assertNotIn("Line 5", result)
        
        # 测试查看目录
        params = {"command": "view", "path": self.temp_dir}
        result = self.tool.call(params)
        self.assertIn("test.txt", result)
        self.assertIn("subdir", result)
    
    def test_create_command(self):
        """测试create命令"""
        new_file_path = os.path.join(self.temp_dir, "new_file.txt")
        
        # 正常创建文件
        params = {
            "command": "create", 
            "path": new_file_path,
            "file_text": "This is a new file content"
        }
        result = self.tool.call(params)
        self.assertTrue(os.path.exists(new_file_path))
        self.assertIn("success", result.lower())
        
        # 测试缺少file_text参数
        params = {"command": "create", "path": new_file_path}
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'file_text'", result)
        
        # 测试在子目录中创建文件（目录不存在的情况）
        non_existent_path = os.path.join(self.temp_dir, "nonexistent", "file.txt")
        params = {
            "command": "create",
            "path": non_existent_path,
            "file_text": "Content"
        }
        # 这里取决于FileEditor的实现，可能成功或失败
        # 我们只验证不会抛出未处理的异常
        result = self.tool.call(params)
        self.assertIsInstance(result, str)
    
    def test_str_replace_command(self):
        """测试字符串替换命令"""
        # 正常替换
        params = {
            "command": "str_replace",
            "path": self.test_file_path,
            "old_str": "Line 2",
            "new_str": "Replaced Line 2"
        }
        result = self.tool.call(params)
        self.assertIn("success", result.lower())
        
        # 验证文件内容已更改
        with open(self.test_file_path, "r") as f:
            content = f.read()
            self.assertIn("Replaced Line 2", content)
            self.assertNotIn("Line 2", content)
        
        # 测试缺少old_str参数
        params = {
            "command": "str_replace",
            "path": self.test_file_path,
            "new_str": "test"
        }
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'old_str'", result)
        
        # 测试缺少new_str参数
        params = {
            "command": "str_replace",
            "path": self.test_file_path,
            "old_str": "test"
        }
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'new_str'", result)
        
        # 测试替换不存在的字符串
        params = {
            "command": "str_replace",
            "path": self.test_file_path,
            "old_str": "NonexistentString123",
            "new_str": "Replacement"
        }
        result = self.tool.call(params)
        # 根据实现，这可能返回错误或成功但无变化
        self.assertIsInstance(result, str)
    
    def test_insert_command(self):
        """测试插入命令"""
        # 在第2行后插入
        params = {
            "command": "insert",
            "path": self.test_file_path,
            "insert_line": 2,
            "new_str": "Inserted Line"
        }
        result = self.tool.call(params)
        self.assertIn("success", result.lower())
        
        # 验证插入结果
        with open(self.test_file_path, "r") as f:
            lines = f.readlines()
            self.assertEqual(lines[2].strip(), "Inserted Line")
        
        # 测试在开头插入 (line 0)
        params = {
            "command": "insert",
            "path": self.test_file_path,
            "insert_line": 0,
            "new_str": "First Line"
        }
        result = self.tool.call(params)
        self.assertIn("success", result.lower())
        
        # 验证开头插入
        with open(self.test_file_path, "r") as f:
            content = f.read()
            self.assertTrue(content.startswith("First Line"))
        
        # 测试缺少insert_line参数
        params = {
            "command": "insert",
            "path": self.test_file_path,
            "new_str": "test"
        }
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'insert_line'", result)
        
        # 测试缺少new_str参数
        params = {
            "command": "insert",
            "path": self.test_file_path,
            "insert_line": 3
        }
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'new_str'", result)
    
    def test_undo_edit_command(self):
        """测试撤销编辑命令"""
        # 先进行一次编辑操作
        create_params = {
            "command": "create",
            "path": os.path.join(self.temp_dir, "undo_test.txt"),
            "file_text": "Original content"
        }
        self.tool.call(create_params)
        
        # 修改文件内容
        replace_params = {
            "command": "str_replace",
            "path": os.path.join(self.temp_dir, "undo_test.txt"),
            "old_str": "Original",
            "new_str": "Modified"
        }
        self.tool.call(replace_params)
        
        # 撤销编辑
        undo_params = {
            "command": "undo_edit",
            "path": os.path.join(self.temp_dir, "undo_test.txt")
        }
        result = self.tool.call(undo_params)
        self.assertIn("success", result.lower())
        
        # 验证文件已恢复
        with open(os.path.join(self.temp_dir, "undo_test.txt"), "r") as f:
            content = f.read()
            self.assertIn("Original content", content)
    
    def test_invalid_command(self):
        """测试无效命令"""
        params = {"command": "invalid_cmd", "path": self.test_file_path}
        result = self.tool.call(params)
        self.assertIn("Unknown command", result)
    
    def test_missing_required_parameters(self):
        """测试缺少必需参数"""
        # 缺少command参数
        params = {"path": self.test_file_path}
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'command'", result)
        
        # 缺少path参数
        params = {"command": "view"}
        result = self.tool.call(params)
        self.assertIn("Missing required parameter 'path'", result)
    
    def test_json_string_input(self):
        """测试JSON字符串输入"""
        json_params = json.dumps({
            "command": "view",
            "path": self.test_file_path
        })
        result = self.tool.call(json_params)
        self.assertIn("Line 1", result)
    
    def test_invalid_json_input(self):
        """测试无效的JSON输入"""
        invalid_json = '{"command": "view", "path": "test.txt"'  # 缺少闭合括号
        result = self.tool.call(invalid_json)
        self.assertIn("Invalid JSON input", result)
    
    def test_non_dict_input(self):
        """测试非字典输入"""
        result = self.tool.call("not a dict")
        self.assertIn("Parameters must be a dictionary", result)
    
    def test_file_size_limit(self):
        """测试文件大小限制"""
        # 创建一个大于限制的文件
        large_file_path = os.path.join(self.temp_dir, "large_file.txt")
        with open(large_file_path, "w") as f:
            # 写入超过1MB的内容（1MB = 1024*1024字节）
            f.write("A" * (1024 * 1024 + 100))
        
        # 尝试查看大文件
        params = {"command": "view", "path": large_file_path}
        result = self.tool.call(params)
        # 根据实现，可能返回错误或截断内容
        self.assertIsInstance(result, str)
    
    def test_path_traversal_security(self):
        """测试路径遍历安全"""
        # 尝试使用相对路径或路径遍历攻击
        malicious_paths = [
            "../../etc/passwd",
            "../test.txt",
            "/etc/passwd"
        ]
        
        for path in malicious_paths:
            params = {"command": "view", "path": path}
            result = self.tool.call(params)
            # 应该被阻止或返回错误
            self.assertTrue("error" in result.lower() or "not found" in result.lower() or 
                          "permission" in result.lower() or "outside" in result.lower())
    
    def test_unicode_support(self):
        """测试Unicode支持"""
        unicode_file_path = os.path.join(self.temp_dir, "unicode_测试.txt")
        unicode_content = "中文内容 🚀 Unicode测试 ✓"
        
        # 创建包含Unicode的文件
        params = {
            "command": "create",
            "path": unicode_file_path,
            "file_text": unicode_content
        }
        result = self.tool.call(params)
        self.assertIn("success", result.lower())
        
        # 查看Unicode文件
        params = {"command": "view", "path": unicode_file_path}
        result = self.tool.call(params)
        self.assertIn("中文内容", result)
        self.assertIn("🚀", result)
    
    @patch('file_editor_tool.FileEditor')
    def test_editor_exceptions(self, mock_editor):
        """测试编辑器抛出的异常"""
        # 模拟FileEditor抛出异常
        mock_instance = mock_editor.return_value
        mock_instance.view.side_effect = ToolError("Mocked tool error")
        
        params = {"command": "view", "path": self.test_file_path}
        result = self.tool.call(params)
        self.assertIn("Tool Error: Mocked tool error", result)
        
        # 测试参数无效异常
        mock_instance.create.side_effect = EditorToolParameterInvalidError("create", "path", "Invalid path")
        params = {
            "command": "create",
            "path": "/invalid/path",
            "file_text": "content"
        }
        result = self.tool.call(params)
        self.assertIn("Tool Error", result)
    
    def test_output_truncation(self):
        """测试输出截断功能"""
        # 创建一个非常大的文件内容
        large_content = "A" * 10000  # 超过MAX_RESPONSE_LEN_CHAR
        
        # 模拟FileEditor返回大内容
        with patch.object(self.tool.editor, 'view') as mock_view:
            mock_result = MagicMock()
            mock_result.is_error = False
            mock_result.text = large_content
            mock_view.return_value = mock_result
            
            params = {"command": "view", "path": self.test_file_path}
            result = self.tool.call(params)
            self.assertIn("[Output truncated due to length]", result)
            self.assertLess(len(result), len(large_content) + 100)  # 确保被截断

if __name__ == "__main__":
    unittest.main(verbosity=2)