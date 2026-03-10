import matplotlib.pyplot as plt

# 数据（来自你贴的 log）
data = [
    {"name": "mem_agent", "total_score_avg": 0.3974130804468288},
    {"name": "rlm",       "total_score_avg": 0.374974530796537},
    {"name": "pure_llm",  "total_score_avg": 0.33769559489467454},
    {"name": "ours",      "total_score_avg": 0.4871925544545348},
]

methods = [d["name"] for d in data]
avg_scores = [d["total_score_avg"] for d in data]

plt.figure(figsize=(8, 4.5))
bars = plt.bar(methods, avg_scores, color=["#4C78A8", "#F58518", "#54A24B", "#E45756"])

plt.xlabel("Method")
plt.ylabel("Score")
#plt.title("不同方法平均分对比")
plt.grid(axis="y", linestyle="--", alpha=0.3)

for b, v in zip(bars, avg_scores):
    plt.text(b.get_x() + b.get_width()/2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

plt.ylim(0, max(avg_scores) * 1.15)  # 留一点上边距
plt.tight_layout()
plt.show()
