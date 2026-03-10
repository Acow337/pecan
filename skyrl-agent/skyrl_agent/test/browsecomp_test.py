from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("Tevatron/browsecomp-plus")

# 1) 直接打印整体结构（包含各 split、行数、features）
print(ds)

# 2) 查看有哪些 split
print(ds.keys())

# 3) 查看某个 split 的基本信息
print(ds["test"])          # 如果没有 train，把 "train" 换成实际 split 名

# 4) 查看列名（字段）
print(ds["test"].column_names)

# 5) 查看特征类型（schema）
print(ds["test"].features)

# 6) 查看数据集大小
print(ds["test"].num_rows)

# 7) 查看前几条样本
# print(ds["train"][0])       # 第 1 条
# print(ds["train"][:3])      # 前 3 条

# 8) 以 pandas 表格形式查看（方便快速扫一眼）
df = ds["test"].to_pandas()
print(df.head())