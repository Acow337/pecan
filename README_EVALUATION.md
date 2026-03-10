# SkyRL 评估工具使用指南

## 概述

本项目提供了两个评估脚本来分析SkyRL系统的性能，使用LLM-as-a-judge方法来评估答案的正确性。

## 文件说明

### 1. evaluate_accuracy.py - 基础评估工具
- **功能**: 基础的评估框架，使用规则判断和简单LLM判断
- **特点**: 
  - 支持ANSWER_TYPE.NUMERIC的特殊评分逻辑（0.75幂函数）
  - 基于规则的LLM判断回退机制
  - 详细的统计报告

### 2. llm_judge_evaluator.py - 高级LLM评估工具
- **功能**: 使用实际的LLM作为评判器
- **特点**:
  - 基于skyrl-agent的llm_query.py实现
  - 使用qwen3-coder-plus模型
  - 更准确的语义理解
  - 规则判断作为回退机制

### 3. detailed_analysis.py - 详细分析工具
- **功能**: 提供深入的数据分析
- **特点**:
  - 数值类型详细分析
  - LLM判断类型分析
  - 生成总结报告

## 使用方法

### 基础使用

#### 运行基础评估
```bash
python3 evaluate_accuracy.py
```

#### 运行LLM评估
```bash
python3 llm_judge_evaluator.py
```

#### 运行详细分析
```bash
python3 detailed_analysis.py
```

## 评分机制

### 数值类型评分 (ANSWER_TYPE.NUMERIC)
使用公式：`score = max(0, 1 - (diff^0.75))`
- diff = |response - golden| / |golden|
- 0.75的幂函数提供平滑的评分曲线

### LLM判断类型评分
- **实际LLM评估**: 使用qwen3-coder-plus模型进行语义判断
- **规则回退**: 当LLM调用失败时使用基于规则的评分

## 输出文件

### 评估结果文件
- `evaluation_results.json`: 基础评估结果
- `llm_evaluation_results.json`: LLM评估结果
- `analysis_report.json`: 详细分析报告

### 示例输出格式
```json
{
  "statistics": {
    "total_results": 272,
    "numeric_results": 69,
    "llm_judge_results": 203,
    "overall_accuracy": 0.353,
    "numeric_accuracy": 0.318,
    "llm_judge_accuracy": 0.365
  }
}
```

## 环境要求

### 依赖包
```bash
pip install openai
pip install transformers
pip install loguru
```

### 环境变量
```bash
export OPENAI_API_KEY=your_api_key_here
```

## 配置说明

### LLM配置
- **模型**: qwen3-coder-plus
- **API端点**: https://idealab.alibaba-inc.com/api/openai/v1
- **超时**: 30秒
- **温度**: 0.1（低随机性）

## 使用场景

### 何时使用哪个工具

1. **快速评估**: 使用 `evaluate_accuracy.py`
   - 不需要API调用
   - 快速获得基础评估结果

2. **精确评估**: 使用 `llm_judge_evaluator.py`
   - 需要API访问
   - 更准确的语义理解

3. **深度分析**: 使用 `detailed_analysis.py`
   - 需要详细的性能报告
   - 分析具体的问题类型

## 常见问题

### 1. API调用失败
- 检查网络连接
- 确认API密钥设置
- 检查API端点配置

### 2. 文件解析错误
- 确认文件路径正确
- 检查文件格式
- 查看错误日志

### 3. 评分异常
- 检查数值提取逻辑
- 验证标准答案格式
- 查看详细结果文件

## 扩展建议

### 1. 添加新的问题类型
在 `evaluate_accuracy.py` 中添加新的评分逻辑：

```python
elif 'NEW_TYPE' in question_type:
    score = self.score_new_type(response, golden_answer)
```

### 2. 自定义LLM模型
修改 `llm_judge_evaluator.py` 中的模型配置：

```python
self.model_name = "your-preferred-model"
self.client = OpenAI(
    api_key="your-key",
    base_url="your-endpoint"
)
```

### 3. 调整评分阈值
在评分函数中调整阈值参数：

```python
# 修改幂函数指数
score = max(0, 1 - (diff ** 0.8))  # 改为0.8
```

## 性能指标

基于当前评估结果：
- **整体准确率**: 35.31%
- **数值类型准确率**: 31.82%
- **LLM判断准确率**: 36.50%

## 改进建议

1. **数值类型**: 优化数值提取算法
2. **LLM判断**: 改进语义匹配规则
3. **响应生成**: 减少None响应
4. **训练数据**: 增加更多样本

## 联系支持

如有问题，请检查日志文件或联系开发团队。