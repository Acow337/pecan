import time

# 按你的实际路径修改这个 import
# 例如：from skyrl_agent.tools.file_editor_tool import ExecuteBashTool
from skyrl_agent.tools.execute_bash import ExecuteBashTool


def run_test(name, fn):
    print(f"\n=== {name} ===")
    try:
        fn()
        print("[PASS]")
    except AssertionError as e:
        print("[FAIL]", e)
        raise
    except Exception as e:
        print("[ERROR]", type(e).__name__, e)
        raise


def test_echo():
    tool = ExecuteBashTool(conv_state=None)
    out = tool.call({"command": "echo hello"})
    print("OUTPUT:", repr(out))
    assert "hello" in out


def test_pwd_under_working_dir():
    tool = ExecuteBashTool(conv_state=None)
    out = tool.call({"command": "pwd"})
    print("OUTPUT:", out)
    # 你的工具里 working_dir 是固定变量 working_dir（或 conv_state.workspace）
    # 这里至少验证 pwd 有输出且像路径
    assert "/" in out.strip()
    assert len(out.strip()) > 1


def test_persistent_session_env_var():
    tool = ExecuteBashTool(conv_state=None)
    out1 = tool.call({"command": "export FOO=bar"})
    print("export OUTPUT:", repr(out1))

    out2 = tool.call({"command": "echo $FOO"})
    print("echo OUTPUT:", repr(out2))
    assert "bar" in out2


def test_reset_clears_session_env():
    tool = ExecuteBashTool(conv_state=None)

    tool.call({"command": "export FOO=bar"})
    out_before = tool.call({"command": "echo $FOO"})
    print("before reset:", repr(out_before))
    assert "bar" in out_before

    out_reset = tool.call({"command": "reset"})
    print("reset OUTPUT:", repr(out_reset))

    out_after = tool.call({"command": "echo $FOO"})
    print("after reset:", repr(out_after))
    # reset 后通常新 shell 环境变量会丢失，期望为空行或不含 bar
    assert "bar" not in out_after


def test_ctrl_c_interrupts_sleep():
    tool = ExecuteBashTool(conv_state=None)

    # 启动一个长任务。多数 TerminalExecutor 会等待命令结束后才返回；
    # 如果它是“可持续输出/可拉取”的实现，这个测试就能验证 Ctrl+C。
    # 为了兼容性，这里用后台 + 输出一个标记：
    out = tool.call({"command": "bash -lc 'echo START; sleep 30; echo END'"})
    print("initial OUTPUT:", repr(out))

    # 给点时间让 sleep 跑起来（如果 executor 是异步/可拉取输出）
    time.sleep(1)

    out_cc = tool.call({"command": "ctrl+c"})
    print("ctrl+c OUTPUT:", repr(out_cc))

    # 再拉一次输出/或跑个简单命令确认终端还活着
    out2 = tool.call({"command": "echo AFTER"})
    print("after OUTPUT:", repr(out2))
    assert "AFTER" in out2
    # 可能出现 "START"、也可能出现中断信息（因实现而异）
    # 这里只做弱断言：不要卡死，且能继续执行命令。


def test_reset_and_run_command():
    tool = ExecuteBashTool(conv_state=None)
    # 你的实现支持 "reset <cmd>"
    out = tool.call({"command": "reset echo HI"})
    print("OUTPUT:", repr(out))
    assert "HI" in out

def test_write_plan_md_with_heredoc():
    tool = ExecuteBashTool(conv_state=None)

    cmd = r"""
cat > plan.md <<'EOF'
# Plan

## Goal
- Restate the user query here.

## Context inventory
- Files/dirs seen:
  - (fill in after running ls/find)

## Hypotheses / key terms
- keyword1
- keyword2
- (add query-specific terms, synonyms, IDs, dates, names)

## Step-by-step plan
1) Inventory files and identify likely sources (README, docs, logs, JSON/CSV).
2) Search globally with rg/grep for key terms and variants.
3) Open only the most relevant sections with sed/head/tail.
4) Extract evidence into notes.txt with file paths + line numbers.
5) Synthesize the final response strictly from evidence; note any gaps.

## Evidence targets
- Exact lines/fields that directly answer the question, e.g.:
  - Definitions/requirements in docs
  - Output/results in logs
  - Specific JSON keys/values, table rows, or config settings
  - Dates/IDs/names tied to the query

## TODO LIST
- [ ] Run inventory commands (ls/find/du/file) and record key files
- [ ] Skim likely entry files (README/context/index)
- [ ] Populate Context inventory
EOF

"""
    out = tool.call({"command": cmd})
    print("write OUTPUT:", repr(out))

    out2 = tool.call({"command": "ls -la plan.md && wc -l plan.md && head -n 5 plan.md"})
    print("verify OUTPUT:", out2)
    assert "plan.md" in out2
    assert "# Plan" in out2

    out3 = tool.call({"command": "python - <<'PY'\np=open('plan.md','r',encoding='utf-8').read()\nprint('HAS_TODO_LIST', '## TODO LIST' in p)\nprint('LEN', len(p))\nPY"})
    print("content-check OUTPUT:", out3)
    assert "HAS_TODO_LIST True" in out3


if __name__ == "__main__":
    run_test("echo", test_echo)
    run_test("pwd under working dir", test_pwd_under_working_dir)
    run_test("persistent session env var", test_persistent_session_env_var)
    run_test("reset clears session env", test_reset_clears_session_env)
    run_test("reset and run command", test_reset_and_run_command)
    # run_test("ctrl+c interrupts sleep", test_ctrl_c_interrupts_sleep)
    run_test("write plan.md with heredoc", test_write_plan_md_with_heredoc)

    print("\nALL TESTS PASSED")

    tool = ExecuteBashTool(conv_state=None)

    # tool.call({"command": "bash -lc \"cat > plan.md <<'EOF'\n# Plan\n\n## Goal\n- Restate the user query here.\n\n## Context inventory\n- Files/dirs seen:\n  - (fill in after running ls/find)\n\n## Hypotheses / key terms\n- keyword1\n- keyword2\n- (add query-specific terms, synonyms, IDs, dates, names)\n\n## Step-by-step plan\n1) Inventory files and identify likely sources (README, docs, logs, JSON/CSV).\n2) Search globally with rg/grep for key terms and variants.\n3) Open only the most relevant sections with sed/head/tail.\n4) Extract evidence into notes.txt with file paths + line numbers.\n5) Synthesize the final response strictly from evidence; note any gaps.\n\n## Evidence targets\n- Exact lines/fields that directly answer the question, e.g.:\n  - Definitions/requirements in docs\n  - Output/results in logs\n  - Specific JSON keys/values, table rows, or config settings\n  - Dates/IDs/names tied to the query\n\n## TODO LIST\n- [ ] Run inventory commands (ls/find/du/file) and record key files\n- [ ] Skim likely entry files (README/context/index)\n- [ ] Populate Context inventory\nEOF\""})
    
    # tool.call({"command": "python - <<'PY'\ncontent = r'''# Plan\n\n## Goal\n- Restate the user query here.\n\n## Context inventory\n- Files/dirs seen:\n  - (fill in after running ls/find)\n\n## Hypotheses / key terms\n- keyword1\n- keyword2\n- (add query-specific terms, synonyms, IDs, dates, names)\n\n## Step-by-step plan\n1) Inventory files and identify likely sources (README, docs, logs, JSON/CSV).\n2) Search globally with rg/grep for key terms and variants.\n3) Open only the most relevant sections with sed/head/tail.\n4) Extract evidence into notes.txt with file paths + line numbers.\n5) Synthesize the final response strictly from evidence; note any gaps.\n\n## Evidence targets\n- Exact lines/fields that directly answer the question, e.g.:\n  - Definitions/requirements in docs\n  - Output/results in logs\n  - Specific JSON keys/values, table rows, or config settings\n  - Dates/IDs/names tied to the query\n\n## TODO LIST\n- [ ] Run inventory commands (ls/find/du/file) and record key files\n- [ ] Skim likely entry files (README/context/index)\n- [ ] Populate Context inventory\n'''\nopen('plan.md','w',encoding='utf-8').write(content)\nPY"})



'''
    tool.call({"command":
"""
cat > plan.md <<'EOF'
# Plan

## Goal
- Restate the user query here.

## Context inventory
- Files/dirs seen:
  - (fill in after running ls/find)

## Hypotheses / key terms
- keyword1
- keyword2
- (add query-specific terms, synonyms, IDs, dates, names)

## Step-by-step plan
1) Inventory files and identify likely sources (README, docs, logs, JSON/CSV).
2) Search globally with rg/grep for key terms and variants.
3) Open only the most relevant sections with sed/head/tail.
4) Extract evidence into notes.txt with file paths + line numbers.
5) Synthesize the final response strictly from evidence; note any gaps.

## Evidence targets
- Exact lines/fields that directly answer the question, e.g.:
  - Definitions/requirements in docs
  - Output/results in logs
  - Specific JSON keys/values, table rows, or config settings
  - Dates/IDs/names tied to the query

## TODO LIST
- [ ] Run inventory commands (ls/find/du/file) and record key files
- [ ] Skim likely entry files (README/context/index)
- [ ] Populate Context inventory
EOF
"""
})
'''





