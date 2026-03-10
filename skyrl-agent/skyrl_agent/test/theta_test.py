import os
from openai import OpenAI

print("=====begin====")

try:
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"), # 若没有配置环境变量，请用API Key将下行替换为：api_key="xxx",
        base_url="https://antchat.alipay.com/v1",
    )

    completion = client.chat.completions.create(
        model="Qwen3.5-397B-A17B",  # 模型列表：https://yuque.antfin.com/hegpb4/tmyamb/cnn84ym10za3ql3e
        messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': '你是谁？'}
        ]
    )
    print(completion.choices[0].message.content)
except Exception as e:
    print(f"错误信息：{e}")
    print("请参考文档：https://yuque.antfin.com/hegpb4/tmyamb/ts8yic1n5i04af37")