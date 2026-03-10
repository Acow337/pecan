#!/usr/bin/env python3
"""
使用实际的LLM作为评判器的评估脚本
基于skyrl-agent的llm_query.py实现
"""

import json
import re
import os
import sys
from typing import Dict, List, Tuple, Any
import ast
from openai import OpenAI

class LLMJudgeEvaluatorEnhanced:
    def __init__(self, log_file_path: str):
        self.log_file_path = log_file_path
        self.results = []
        
        # 初始化OpenAI客户端（基于skyrl-agent配置）
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "dummy_key"),
            base_url="https://idealab.alibaba-inc.com/api/openai/v1"
        )
        self.model_name = "qwen3-coder-plus"
        
    def parse_log_file(self) -> List[Dict[str, Any]]:
        """解析日志文件，提取JSON数据"""
        parsed_results = []
        
        try:
            with open(self.log_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            for line_num, line in enumerate(lines, 1):
                try:
                    # 使用正则表达式提取字典格式的数据
                    pattern = r"Iteration:\s*\d+\s*({.*?})"
                    match = re.search(pattern, line)
                    
                    if not match:
                        # 尝试直接提取关键字段
                        id_match = re.search(r"'id':\s*(\d+)", line)
                        if id_match:
                            id_val = int(id_match.group(1))
                            
                            # 提取其他字段
                            question_match = re.search(r"'question':\s*'([^']*)'", line)
                            response_match = re.search(r"'response':\s*([^,}]+)", line)
                            golden_match = re.search(r"'golden_answer':\s*([^,}]+)", line)
                            type_match = re.search(r"'question_type':\s*'([^']*)'", line)
                            
                            result = {
                                'id': id_val,
                                'question': question_match.group(1) if question_match else '',
                                'response': response_match.group(1).strip("'\"") if response_match else None,
                                'golden_answer': golden_match.group(1).strip("'\"") if golden_match else None,
                                'question_type': type_match.group(1) if type_match else '',
                                'line_number': line_num
                            }
                            
                            if result['response'] and result['response'] != 'None':
                                parsed_results.append(result)
                        continue
                    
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
        if text.lower().startswith('answer:'):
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
        """对数值类型答案进行评分"""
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
    
    def llm_judge_answer(self, response: str, golden_answer: str, question: str, 
                        question_type: str) -> float:
        """使用实际的LLM作为评判器"""
        if response is None or golden_answer is None:
            return 0.0
        
        # 构建评判提示
        prompt = f"""
        你是一个专业的答案评估专家。请评估以下答案与标准答案的匹配程度。
        
        问题类型: {question_type}
        原始问题: {question}
        
        待评估答案: {response}
        标准答案: {golden_answer}
        
        请根据以下标准评估答案的准确性，并只返回一个0到1之间的分数：
        - 1.0: 完全正确，答案与标准答案完全一致
        - 0.8-0.9: 基本正确，核心内容匹配但有轻微差异
        - 0.5-0.7: 部分正确，包含部分正确信息
        - 0.1-0.4: 基本错误，只有少量相关信息
        - 0.0: 完全错误或无意义答案
        
        请只返回一个数字，不要添加任何解释。
        """
        
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert evaluator for assessing answer correctness. Return only a score between 0 and 1."
                },
                {"role": "user", "content": prompt}
            ]
            
            res = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=10,
                timeout=30
            )
            
            result = res.choices[0].message.content.strip()
            
            # 提取分数
            score_match = re.search(r'([0-9]\.?[0-9]*)', result)
            if score_match:
                score = float(score_match.group(1))
                return max(0, min(1, score))
            else:
                return 0.0
                
        except Exception as e:
            print(f"LLM判断失败: {e}")
            # 回退到规则判断
            return self.rule_based_judge(response, golden_answer, question_type)
    
    def rule_based_judge(self, response: str, golden_answer: str, question_type: str) -> float:
        """基于规则的回退判断"""
        if response is None or golden_answer is None:
            return 0.0
        
        response = str(response).strip().lower()
        golden = str(golden_answer).strip().lower()
        
        # 移除方括号和引号
        golden = golden.strip('[]"\'')
        response = response.strip('[]"\'')
        
        # 提取核心内容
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
        
        # 处理列表格式答案
        if golden_content.startswith('[') and golden_content.endswith(']'):
            try:
                golden_list = ast.literal_eval(golden_content)
                if isinstance(golden_list, list) and len(golden_list) == 1:
                    golden_content = str(golden_list[0]).lower()
            except:
                pass
        
        # 关键词匹配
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
            
            if similarity >= 0.9:
                return 0.9
            elif similarity >= 0.7:
                return 0.7
            elif similarity >= 0.5:
                return 0.5
            elif similarity >= 0.3:
                return 0.3
        
        return 0.0
    
    def evaluate_single_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """评估单个结果"""
        response = result.get('response')
        golden_answer = result.get('golden_answer')
        question_type = result.get('question_type', '')
        question = result.get('question', '')
        
        evaluation = {
            'id': result['id'],
            'question': question,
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
            score = self.llm_judge_answer(response, golden_answer, question, question_type)
            evaluation['score'] = score
            evaluation['method'] = 'llm_judge'
        
        return evaluation
    
    def evaluate_all(self) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """评估所有结果"""
        self.results = self.parse_log_file()
        
        if not self.results:
            return [], {}
        
        evaluations = []
        for i, result in enumerate(self.results):
            print(f"评估进度: {i+1}/{len(self.results)}")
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
                    output_file: str = 'llm_evaluation_results.json'):
        """保存评估结果"""
        output_data = {
            'statistics': stats,
            'detailed_results': evaluations
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"LLM评估结果已保存到: {output_file}")
    
    def print_summary(self, stats: Dict[str, float]):
        """打印评估摘要"""
        print("=" * 50)
        print("LLM-as-a-Judge 评估结果摘要")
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
    
    evaluator = LLMJudgeEvaluatorEnhanced(log_file_path)
    
    print("开始LLM-as-a-Judge评估...")
    evaluations, stats = evaluator.evaluate_all()
    
    if not evaluations:
        print("没有找到可评估的结果")
        return
    
    evaluator.print_summary(stats)
    evaluator.save_results(evaluations, stats)
    
    # 打印一些示例结果
    print("\n示例结果:")
    for i, eval_result in enumerate(evaluations[:3]):
        print(f"ID: {eval_result['id']}")
        print(f"类型: {eval_result['question_type']}")
        print(f"响应: {eval_result['response']}")
        print(f"标准答案: {eval_result['golden_answer']}")
        print(f"得分: {eval_result['score']:.3f}")
        print(f"方法: {eval_result['method']}")
        print("-" * 30)


if __name__ == "__main__":
    main()