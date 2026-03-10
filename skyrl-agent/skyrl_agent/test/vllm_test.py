from vllm import LLM, SamplingParams

# 指定模型名称（首次运行会自动下载）
model_name = "Qwen/Qwen2.5-3B-Instruct"

# 初始化 LLM 实例
llm = LLM(model=model_name, gpu_memory_utilization=0.9)

# 定义采样参数
sampling_params = SamplingParams(temperature=0.7, max_tokens=512)

# 测试推理
prompts = ["你好，介绍一下你自己。"]
outputs = llm.generate(prompts, sampling_params)

# 打印输出
for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated text: {output.outputs[0].text}")