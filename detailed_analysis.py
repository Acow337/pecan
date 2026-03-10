#!/usr/bin/env python3
"""
详细分析报告 - 分析数值类型答案的评分情况
"""

import json
import os
from evaluate_accuracy import LLMJudgeEvaluator

def analyze_numeric_results():
    """分析数值类型结果的详细情况"""
    log_file_path = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result.log"
    
    evaluator = LLMJudgeEvaluator(log_file_path)
    evaluations, stats = evaluator.evaluate_all()
    
    # 筛选数值类型结果
    numeric_results = [e for e in evaluations if 'NUMERIC' in e['question_type']]
    
    print("=" * 60)
    print("数值类型答案详细分析")
    print("=" * 60)
    print(f"数值类型总数: {len(numeric_results)}")
    print()
    
    # 按问题类型分类
    numeric_by_type = {}
    for result in numeric_results:
        q_type = result['question_type']
        if q_type not in numeric_by_type:
            numeric_by_type[q_type] = []
        numeric_by_type[q_type].append(result)
    
    for q_type, results in numeric_by_type.items():
        print(f"{q_type}: {len(results)} 个结果")
        
    print()
    
    # 显示数值类型的高分和低分案例
    numeric_results.sort(key=lambda x: x['score'], reverse=True)
    
    print("高分数值答案案例 (得分 >= 0.8):")
    high_scores = [r for r in numeric_results if r['score'] >= 0.8]
    for i, result in enumerate(high_scores[:5]):
        print(f"{i+1}. ID: {result['id']}")
        print(f"   响应: {result['response']}")
        print(f"   标准答案: {result['golden_answer']}")
        print(f"   得分: {result['score']:.3f}")
        print()
    
    print("低分数值答案案例 (得分 < 0.3):")
    low_scores = [r for r in numeric_results if r['score'] < 0.3]
    for i, result in enumerate(low_scores[:5]):
        print(f"{i+1}. ID: {result['id']}")
        print(f"   响应: {result['response']}")
        print(f"   标准答案: {result['golden_answer']}")
        print(f"   得分: {result['score']:.3f}")
        print()
    
    # 计算数值差异统计
    differences = []
    for result in numeric_results:
        if result['response'] and result['golden_answer']:
            response_num = evaluator.extract_numeric_value(result['response'])
            golden_num = evaluator.extract_numeric_value(result['golden_answer'])
            
            if response_num is not None and golden_num is not None and golden_num != 0:
                diff = abs(response_num - golden_num) / abs(golden_num)
                differences.append(diff)
    
    if differences:
        avg_diff = sum(differences) / len(differences)
        max_diff = max(differences)
        min_diff = min(differences)
        
        print("数值差异统计:")
        print(f"平均相对差异: {avg_diff:.3f}")
        print(f"最大相对差异: {max_diff:.3f}")
        print(f"最小相对差异: {min_diff:.3f}")
        print()
    
    return numeric_results

def analyze_llm_judge_results():
    """分析LLM判断类型结果的详细情况"""
    log_file_path = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result.log"
    
    evaluator = LLMJudgeEvaluator(log_file_path)
    evaluations, stats = evaluator.evaluate_all()
    
    # 筛选LLM判断类型结果
    llm_results = [e for e in evaluations if 'NUMERIC' not in e['question_type']]
    
    print("=" * 60)
    print("LLM判断类型答案详细分析")
    print("=" * 60)
    print(f"LLM判断类型总数: {len(llm_results)}")
    print()
    
    # 按问题类型分类
    llm_by_type = {}
    for result in llm_results:
        q_type = result['question_type']
        if q_type not in llm_by_type:
            llm_by_type[q_type] = []
        llm_by_type[q_type].append(result)
    
    for q_type, results in llm_by_type.items():
        accuracy = sum(r['score'] for r in results) / len(results) if results else 0
        print(f"{q_type}: {len(results)} 个结果, 准确率: {accuracy:.2%}")
    
    print()
    
    # 显示LLM判断的高分和低分案例
    llm_results.sort(key=lambda x: x['score'], reverse=True)
    
    print("高分LLM判断案例 (得分 = 1.0):")
    perfect_scores = [r for r in llm_results if r['score'] == 1.0]
    for i, result in enumerate(perfect_scores[:3]):
        print(f"{i+1}. ID: {result['id']}")
        print(f"   类型: {result['question_type']}")
        print(f"   响应: {result['response']}")
        print(f"   标准答案: {result['golden_answer']}")
        print()
    
    print("零分LLM判断案例 (得分 = 0.0):")
    zero_scores = [r for r in llm_results if r['score'] == 0.0 and r['response'] is not None]
    for i, result in enumerate(zero_scores[:3]):
        print(f"{i+1}. ID: {result['id']}")
        print(f"   类型: {result['question_type']}")
        print(f"   响应: {result['response']}")
        print(f"   标准答案: {result['golden_answer']}")
        print()
    
    return llm_results

def generate_summary_report():
    """生成总结报告"""
    log_file_path = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/result.log"
    
    evaluator = LLMJudgeEvaluator(log_file_path)
    evaluations, stats = evaluator.evaluate_all()
    
    report = {
        "summary": stats,
        "analysis": {
            "total_questions": stats["total_results"],
            "numeric_questions": stats["numeric_results"],
            "non_numeric_questions": stats["llm_judge_results"],
            "overall_performance": {
                "accuracy": f"{stats['overall_accuracy']:.2%}",
                "numeric_accuracy": f"{stats['numeric_accuracy']:.2%}",
                "llm_accuracy": f"{stats['llm_judge_accuracy']:.2%}"
            }
        },
        "recommendations": [
            "数值类型答案的准确率较低，建议优化数值提取算法",
            "LLM判断类型的准确率有提升空间，可以考虑更精确的匹配规则",
            "部分答案为None，需要检查响应生成逻辑",
            "建议增加更多的训练数据来提高模型性能"
        ]
    }
    
    # 保存报告
    with open('analysis_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print("=" * 60)
    print("总结报告已生成: analysis_report.json")
    print("=" * 60)
    
    return report

if __name__ == "__main__":
    print("开始详细分析...")
    
    # 分析数值类型
    numeric_results = analyze_numeric_results()
    print()
    
    # 分析LLM判断类型
    llm_results = analyze_llm_judge_results()
    print()
    
    # 生成总结报告
    report = generate_summary_report()
    
    print("分析完成！")