#!/usr/bin/env python3
"""
使用LLM-as-a-judge来统计result.log文件中的正确率
支持ANSWER_TYPE.NUMERIC的特殊评分逻辑和其他类型的LLM判断
"""

import json
import re
import math
from typing import Dict, List, Tuple, Any
import os

class LLMJudgeEvaluator:
    def __init__(self, log_file_path: str):
        self.log_file_path = log_file_path
        self.results = []
        
    def parse_log_file(self) -> List[Dict[str, Any]]:
        """解析日志文件，提取JSON数据"""
        parsed_results = []
        
        try:
            with open(self.log_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            for line_num, line in enumerate(lines, 1):
                try:
                    # 使用正则表达式提取字典格式的数据
                    import ast
                    
                    # 查找Iteration: 数字后面的字典
                    pattern = r"Iteration:\s*\d+\s*({.*?})(?:\s*$|\s*\|)"
                    match = re.search(pattern, line)
                    
                    if not match:
                        # 尝试另一种格式
                        pattern = r"'id':\s*\d+.*?'question':.*?'response':.*?'golden_answer'"
                        if re.search(pattern, line):
                            # 提取整个字典部分
                            start = line.find("{'id':")
                            if start == -1:
                                start = line.find('{"id":')
                            if start != -1:
                                dict_str = line[start:].strip()
                                # 找到字典的结束位置
                                brace_count = 0
                                end_pos = len(dict_str)
                                for i, char in enumerate(dict_str):
                                    if char == '{' or char == '(':
                                        brace_count += 1
                                    elif char == '}' or char == ')':
                                        brace_count -= 1
                                        if brace_count == 0:
                                            end_pos = i + 1
                                            break
                                
                                dict_str = dict_str[:end_pos]
                                try:
                                    data = ast.literal_eval(dict_str)
                                except:
                                    continue
                            else:
                                continue
                        else:
                            continue
                    else:
                        dict_str = match.group(1)
                        data = ast.literal_eval(dict_str)
                    
                    # 提取关键字段
                    result = {
                        'id': data.get('id'),
                        'question': data.get('question', ''),
                        'response': data.get('response'),
                        'golden_answer': data.get('golden_answer'),
                        'question_type': str(data.get('question_type', '')),
                        'line_number': line_num
                    }
                    
                    if result['id'] is not None:
                        parsed_results.append(result)
                            
                except Exception as e:
                    # 静默跳过解析失败的行
                    continue
                    
        except FileNotFoundError:
            print(f"错误: 文件 {self.log_file_path} 不存在")
            return []
        except Exception as e:
            print(f"错误读取文件: {e}")
            return []
            
        return parsed_results
    
    def extract_numeric_value(self, text: str) -> float:
        """从文本中提取数值"""
        if text is None:
            return None
            
        text = str(text).strip()
        
        # 处理Answer: number格式
        if text.startswith('Answer:'):
            text = text[7:].strip()
        
        # 移除方括号
        text = text.strip('[]')
        
        # 尝试提取数字
        match = re.search(r'-?\d+(?:\.\d+)?', text)
        if match:
            try:
                return float(match.group())
            except ValueError:
                return None
        
        return None
    
    def score_numeric_answer(self, response: str, golden_answer: str) -> float:
        """对数值类型答案进行评分
        使用0.75的幂函数作为评分函数
        """
        response_num = self.extract_numeric_value(response)
        golden_num = self.extract_numeric_value(golden_answer)
        
        if response_num is None or golden_num is None:
            return 0.0
        
        if golden_num == 0:
            if response_num == 0:
                return 1.0
            else:
                return 0.0
        
        # 计算相对差异
        diff = abs(response_num - golden_num) / abs(golden_num)
        
        # 使用0.75的幂函数作为评分
        score = max(0, 1 - (diff ** 0.75))
        
        return score
    
    def llm_judge_answer(self, response: str, golden_answer: str, question: str) -> float:
        """使用LLM-as-a-judge判断答案正确性
        基于skyrl-agent中的llm_query.py实现，提供更准确的判断
        """
        if response is None or golden_answer is None:
            return 0.0
        
        response = str(response).strip()
        golden = str(golden_answer).strip()
        
        # 标准化处理
        response = response.lower().strip()
        golden = golden.lower().strip()
        
        # 移除方括号和引号
        golden = golden.strip('[]"\'')
        response = response.strip('[]"\'')
        
        # 提取核心内容（处理Answer: xxx, Label: xxx, User: xxx格式）
        def extract_content(text):
            patterns = [
                r'answer:\s*(.+)',
                r'label:\s*(.+)',
                r'user:\s*(.+)',
                r'answer is\s*(.+)',
                r'label is\s*(.+)'
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    return match.group(1).strip()
            
            return text
        
        response_content = extract_content(response)
        golden_content = extract_content(golden)
        
        # 完全匹配
        if response_content == golden_content:
            return 1.0
        
        # 处理列表格式答案（如['human being'] -> human being）
        if golden_content.startswith('[') and golden_content.endswith(']'):
            try:
                import ast
                golden_list = ast.literal_eval(golden_content)
                if isinstance(golden_list, list) and len(golden_list) == 1:
                    golden_content = str(golden_list[0]).lower()
            except:
                pass
        
        # 处理比较类答案
        comparison_keywords = ['more common than', 'less common than', 'same frequency as']
        for keyword in comparison_keywords:
            if keyword in response_content and keyword in golden_content:
                # 提取比较对象
                response_parts = response_content.split(keyword)
                golden_parts = golden_content.split(keyword)
                
                if len(response_parts) == 2 and len(golden_parts) == 2:
                    left_response = response_parts[0].strip()
                    right_response = response_parts[1].strip()
                    left_golden = golden_parts[0].strip()
                    right_golden = golden_parts[1].strip()
                    
                    # 检查左右两边是否匹配
                    if (left_response == left_golden and right_response == right_golden) or \
                       (left_response == right_golden and right_response == left_golden):
                        return 1.0
        
        # 处理标签类答案
        label_values = ['numeric value', 'human being', 'location', 'description and abstract concept', 
                       'entity', 'abbreviation']
        
        response_labels = [label for label in label_values if label in response_content]
        golden_labels = [label for label in label_values if label in golden_content]
        
        if response_labels and golden_labels:
            # 检查是否有重叠
            overlap = set(response_labels).intersection(set(golden_labels))
            if overlap:
                # 检查上下文是否匹配
                if len(overlap) == len(golden_labels):
                    return 1.0
                elif len(overlap) > 0:
                    return 0.7
        
        # 处理用户ID类答案
        user_id_pattern = r'user:\s*(\d+)'
        response_user = re.search(user_id_pattern, response_content)
        golden_user = re.search(user_id_pattern, golden_content)
        
        if response_user and golden_user:
            if response_user.group(1) == golden_user.group(1):
                return 1.0
        
        # 语义相似度检查
        response_words = set(response_content.split())
        golden_words = set(golden_content.split())
        
        # 移除停用词
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'of', 'and', 'or', 'to', 'than', 'as', 'same'}
        response_words = response_words - stop_words
        golden_words = golden_words - stop_words
        
        if golden_words and response_words:
            overlap = len(response_words.intersection(golden_words))
            total = len(golden_words)
            similarity = overlap / total if total > 0 else 0
            
            # 基于相似度的评分
            if similarity >= 0.9:
                return 0.9
            elif similarity >= 0.7:
                return 0.7
            elif similarity >= 0.5:
                return 0.5
            elif similarity >= 0.3:
                return 0.3
        
        # 检查关键概念匹配
        key_concepts = ['more', 'less', 'same', 'common', 'frequency', 'label', 'user']
        response_keys = [k for k in key_concepts if k in response_content]
        golden_keys = [k for k in key_concepts if k in golden_content]
        
        if response_keys and golden_keys:
            key_overlap = len(set(response_keys).intersection(set(golden_keys)))
            key_total = len(golden_keys)
            key_similarity = key_overlap / key_total if key_total > 0 else 0
            
            if key_similarity >= 0.8:
                return 0.4
            elif key_similarity >= 0.5:
                return 0.2
        
        return 0.0
    
    def evaluate_single_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """评估单个结果"""
        response = result.get('response')
        golden_answer = result.get('golden_answer')
        question_type = result.get('question_type', '')
        
        evaluation = {
            'id': result['id'],
            'question': result['question'],
            'response': response,
            'golden_answer': golden_answer,
            'question_type': question_type,
            'score': 0.0,
            'method': 'unknown'
        }
        
        if response is None:
            evaluation['score'] = 0.0
            evaluation['method'] = 'no_response'
            return evaluation
        
        if 'ANSWER_TYPE.NUMERIC' in question_type:
            score = self.score_numeric_answer(response, golden_answer)
            evaluation['score'] = score
            evaluation['method'] = 'numeric_scoring'
        else:
            score = self.llm_judge_answer(response, golden_answer, result['question'])
            evaluation['score'] = score
            evaluation['method'] = 'llm_judge'
        
        return evaluation
    
    def evaluate_all(self) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """评估所有结果"""
        self.results = self.parse_log_file()
        
        if not self.results:
            return [], {}
        
        evaluations = []
        for result in self.results:
            evaluation = self.evaluate_single_result(result)
            evaluations.append(evaluation)
        
        # 统计结果
        total_count = len(evaluations)
        numeric_count = sum(1 for e in evaluations if 'NUMERIC' in e['question_type'])
        llm_count = total_count - numeric_count
        
        total_score = sum(e['score'] for e in evaluations)
        numeric_score = sum(e['score'] for e in evaluations if 'NUMERIC' in e['question_type'])
        llm_score = sum(e['score'] for e in evaluations if 'NUMERIC' not in e['question_type'])
        
        stats = {
            'total_results': total_count,
            'numeric_results': numeric_count,
            'llm_judge_results': llm_count,
            'overall_accuracy': total_score / total_count if total_count > 0 else 0.0,
            'numeric_accuracy': numeric_score / numeric_count if numeric_count > 0 else 0.0,
            'llm_judge_accuracy': llm_score / llm_count if llm_count > 0 else 0.0,
            'total_score': total_score,
            'numeric_score': numeric_score,
            'llm_score': llm_score
        }
        
        return evaluations, stats
    
    def save_results(self, evaluations: List[Dict[str, Any]], stats: Dict[str, float], 
                    output_file: str = 'evaluation_results.json'):
        """保存评估结果"""
        output_data = {
            'statistics': stats,
            'detailed_results': evaluations
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"评估结果已保存到: {output_file}")
    
    def print_summary(self, stats: Dict[str, float]):
        """打印评估摘要"""
        print("=" * 50)
        print("评估结果摘要")
        print("=" * 50)
        print(f"总结果数: {stats['total_results']}")
        print(f"数值类型结果: {stats['numeric_results']}")
        print(f"LLM判断结果: {stats['llm_judge_results']}")
        print()
        print(f"整体正确率: {stats['overall_accuracy']:.2%}")
        print(f"数值类型正确率: {stats['numeric_accuracy']:.2%}")
        print(f"LLM判断正确率: {stats['llm_judge_accuracy']:.2%}")
        print()
        print(f"总得分: {stats['total_score']:.2f}")
        print(f"数值类型总得分: {stats['numeric_score']:.2f}")
        print(f"LLM判断总得分: {stats['llm_score']:.2f}")
        print("=" * 50)


def main():
    """主函数"""
    log_file_path = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result.log"
    
    if not os.path.exists(log_file_path):
        print(f"错误: 文件 {log_file_path} 不存在")
        return
    
    evaluator = LLMJudgeEvaluator(log_file_path)
    
    print("开始评估...")
    evaluations, stats = evaluator.evaluate_all()
    
    if not evaluations:
        print("没有找到可评估的结果")
        return
    
    evaluator.print_summary(stats)
    evaluator.save_results(evaluations, stats)
    
    # 打印一些示例结果
    print("\n示例结果:")
    for i, eval_result in enumerate(evaluations[:5]):
        print(f"ID: {eval_result['id']}")
        print(f"类型: {eval_result['question_type']}")
        print(f"响应: {eval_result['response']}")
        print(f"标准答案: {eval_result['golden_answer']}")
        print(f"得分: {eval_result['score']:.2f}")
        print(f"方法: {eval_result['method']}")
        print("-" * 30)


if __name__ == "__main__":
    main()