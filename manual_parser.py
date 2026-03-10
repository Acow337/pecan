#!/usr/bin/env python3
"""
手动解析器 - 逐行处理日志文件
"""

import re
import json

def parse_log_manual():
    """手动解析日志文件"""
    
    entries = []
    
    with open("skyrl-agent/result.log", 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"总行数: {len(lines)}")
    
    for line_num, line in enumerate(lines, 1):
        if "'id'" in line and "'question'" in line:
            print(f"\n处理第 {line_num} 行...")
            
            # 提取id
            id_match = re.search(r"'id':\s*(\d+)", line)
            if not id_match:
                continue
            entry_id = int(id_match.group(1))
            
            # 提取question
            question_start = line.find("'question': '") + 13
            question_end = line.find("',", question_start)
            if question_end == -1:
                question_end = line.find("'}", question_start)
            question = line[question_start:question_end]
            
            # 提取response
            response = None
            response_start = line.find("'response': ")
            if response_start != -1:
                response_start += 12
                if line[response_start:response_start+4] == 'None':
                    response = None
                else:
                    if line[response_start] == "'":
                        response_start += 1
                        response_end = line.find("',", response_start)
                        if response_end == -1:
                            response_end = line.find("'}", response_start)
                        response = line[response_start:response_end]
            
            # 提取golden_answer
            golden_answer = None
            golden_start = line.find("'golden_answer': ")
            if golden_start != -1:
                golden_start += 17
                if line[golden_start:golden_start+4] == 'None':
                    golden_answer = None
                elif line[golden_start] == "[":
                    # 处理列表
                    golden_end = line.find("],", golden_start)
                    if golden_end == -1:
                        golden_end = line.find("]}", golden_start)
                    if golden_end != -1:
                        golden_str = line[golden_start:golden_end+1]
                        try:
                            golden_answer = json.loads(golden_str.replace("'", '"'))
                        except:
                            inner = golden_str[1:-1].strip()
                            golden_answer = [item.strip().strip("'\"") for item in inner.split(",")]
                elif line[golden_start] == "'":
                    golden_start += 1
                    golden_end = line.find("',", golden_start)
                    if golden_end == -1:
                        golden_end = line.find("'}", golden_start)
                    golden_answer = line[golden_start:golden_end]
            
            # 提取question_type
            type_match = re.search(r"'question_type':\s*'([^']*)'", line)
            if not type_match:
                continue
            q_type = type_match.group(1)
            
            entry = {
                'id': entry_id,
                'question': question,
                'response': response,
                'golden_answer': golden_answer,
                'question_type': q_type
            }
            
            entries.append(entry)
            print(f"成功解析条目: ID={entry_id}, Type={q_type}")
            print(f"  问题: {question[:50]}...")
            print(f"  回答: {response}")
            print(f"  标准: {golden_answer}")

    
    return entries

if __name__ == "__main__":
    entries = parse_log_manual()
    print(f"\n总共解析了 {len(entries)} 个条目")
    
    # 按类型统计
    type_counts = {}
    for entry in entries:
        q_type = entry['question_type']
        type_counts[q_type] = type_counts.get(q_type, 0) + 1
    
    print("问题类型统计:")
    for q_type, count in type_counts.items():
        print(f"  {q_type}: {count}")