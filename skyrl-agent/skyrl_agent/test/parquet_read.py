import pandas as pd
# 读取 Parquet 文件
df = pd.read_parquet('/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/MEM_DATA_DIR/ruler_hotpotqa_train_32k_skyagent.parquet')
# 获取第一行数据
first_row = df.iloc[0]
second_row = df.iloc[1]
# 设置 pandas 显示选项，确保输出完整数据
# 输出第一行数据
print(first_row.to_string())
print(first_row['id'])
print(second_row.to_string())