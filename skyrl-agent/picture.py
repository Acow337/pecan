import matplotlib.pyplot as plt



data = {
    "mem_agent": {8192: 0.6374680126676948, 16384: 0.5198851759248364, 32768: 0.3015871480231692,
                  65536: 0.32009702641221016, 131072: 0.3002672805467004, 262144: 0.4600000000000194,
                  524288: 0.4, 1048576: 0.24},
    "rlm": {8192: 0.5228989157840419, 16384: 0.3988154830584657, 32768: 0.4026779191356588, 65536: 0.300403928191675, 
            131072: 0.39500000000064, 262144: 0.28000000020181376, 524288: 0.32, 1048576: 0.38},
    "pure_llm": {8192: 0.560840121849517, 16384: 0.37800707311312026, 32768: 0.45125982757093097,
                 65536: 0.3912571518239614, 131072: 0.500200584497146, 262144: 0.42000000030272067,
                 524288: 0.0, 1048576: 0.0},
    "ours": {8192: 0.6335567534535986, 16384: 0.5891320967271578, 32768: 0.5127811947029843,
             65536: 0.4600785008585922, 131072: 0.5004751452839571, 262144: 0.4615167446099024,
             524288: 0.3600000000000854, 1048576: 0.38},
}

x = sorted(next(iter(data.values())).keys())
x_labels = [f"{v//1024}k" for v in x]

# 更易区分的一组高对比配色（Okabe-Ito + 补充）
colors = {
    "mem_agent": "#0072B2",  # 蓝
    "rlm": "#D55E00",        # 朱红
    "pure_llm": "#009E73",   # 绿
    "ours": "#CC79A7",       # 紫
}
markers = {"mem_agent": "o", "rlm": "s", "pure_llm": "^", "ours": "D"}
linestyles = {"mem_agent": "-", "rlm": "--", "pure_llm": "-.", "ours": "-"}

plt.figure(figsize=(9, 5))

for name, ymap in data.items():
    y = [ymap[k] for k in x]
    plt.plot(
        x, y,
        color=colors.get(name, None),
        marker=markers.get(name, "o"),
        linestyle=linestyles.get(name, "-"),
        linewidth=2.4,
        markersize=7,
        label=name
    )

plt.xscale("log", base=2)
plt.xticks(x, x_labels)

plt.xlabel("Context length")
plt.ylabel("Score")
# plt.title("Score vs Context length")
plt.grid(True, linestyle="--", alpha=0.35)
plt.legend()
plt.tight_layout()
plt.show()
