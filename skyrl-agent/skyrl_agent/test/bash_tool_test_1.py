import os
import time

# 假设你的 BashTool 在 skyrl_agent/tools/bash.py
# 按你的实际模块路径改
from skyrl_agent.tools.bash import BashTool, workspace


def main():
    tool = BashTool(timeout=10)

    # 关键修正：cwd 必须是目录
    if os.path.isfile(tool.working_dir):
        tool.working_dir = os.path.dirname(tool.working_dir)

    print("working_dir =", tool.working_dir)

    # 1) 基本命令
    print("== echo test ==")
    print(tool.call({"command": "echo hello"}))

    # 2) 持久会话：设置变量后下一条能拿到
    '''
    print("== persistent session ==")
    print(tool.call({"command": "FOO=bar"}))
    print(tool.call({"command": "echo $FOO"}))  # 期望输出 bar
    '''

    # 3) 多行输出
    print("== multiline ==")
    print(tool.call({"command": "printf 'a\\nb\\nc\\n'"}))

    # 5) multiple lines
    print("== multiple lines write in ==")
    print(tool.call({"command": """cat > plan.md <<'EOF'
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
"""}))
    
    # 6) cat
    print("== cat command ==")
    print(tool.call({"command": "cat plan.md"}))

    # 6) 失败命令（确认不会把哨兵行输出出来）
    print("== failing command ==")
    print(tool.call({"command": "ls /path/that/does/not/exist"}))

    # 6) ls
    print("== ls command ==")
    print(tool.call({"command": "ls"}))

    # 6) grep
    print("== grep command ==")
    print(tool.call({"command": "grep -i \"question\" context.txt"}))

    # 6) split
    print("== split command ==")
    print(tool.call({"command": "split -l 500 context.txt part_"}))

    # 6) cat >
    print("== cat > command ==")
    print(tool.call({"command": "cat > just_questions.txt"}))

    print("== sed -n command ==")
    print(tool.call({"command": "sed -n '5,20p' context.txt"}))

    print("== wc command ==")
    print(tool.call({"command": "wc -l context.txt"}))


if __name__ == "__main__":
    main()
