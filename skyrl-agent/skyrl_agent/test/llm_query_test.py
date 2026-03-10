import os
import asyncio

"""
[Agent Step 2] LLM response: <function=llm_query>
<parameter=input_file>chunk_aa
</parameter>
<parameter=query>
For each question in this chunk, categorize the answer into one of these 6 labels: 'numeric value', 'description and abstract concept', 'human being', 'location', 'entity', 'abbreviation'. Count the frequency of each label in this chunk and output the counts.
</parameter>
<parameter=output_file>chunk_aa_result.txt
</parameter>
</function>.
"""


# 假设你的 GrepTool 在 tools/llm_query.py 里
from skyrl_agent.tools.llm_query import LLMTool

def main():
    input_rel = "chunk_aa"
    output_rel = "answer.txt"

    # 2) 调用工具
    tool = LLMTool()
    params = {
        "input_file": input_rel,          # 相对路径 => workspace/context.txt
        "query": "For each question in this chunk, categorize the answer into one of these 6 labels: 'numeric value', 'description and abstract concept', 'human being', 'location', 'entity', 'abbreviation'. Count the frequency of each label in this chunk and output the counts.?",     # 你的问题
        "output_file": output_rel,        # 相对路径 => workspace/answer.txt
    }
    result = tool.call(params)

    # 3) 打印结果 & 验证输出文件
    print("LLM result:\n", result)

    output_path = "output.txt"
    print("\nWrote output to:", output_path)

    print("=========pure query===========")
    params = {        # 相对路径 => workspace/context.txt
        "query": "hello",     # 你的问题
        "output_file": output_rel,        # 相对路径 => workspace/answer.txt
    }
    result = tool.call(params)
    print(result)


if __name__ == "__main__":
    main()
