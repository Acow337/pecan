# 押注可训练计划，重建 PECAN 的证据链

PECAN 的方向成立，时机也对。但到 2026 年 12 月，它的新意已被同期工作压缩到一个窄组合上，现有实验也撑不起任何对外主张。"用显式计划约束执行，优于 RLM 的开放式 REPL"这一核心论点，2026 年 3 月已由 λ-RLM（36 组对比赢 29 组）和 SRLM 先行提出。"上下文落盘、用 shell 导航"也早已是 Codex、Claude Code 和 mini-swe-agent 的标配，前沿模型配这类 harness 在 OOLONG-synth 上已做到 72%–90%。PECAN 真正未见发表的，只是这样一个组合：只许 shell 侦察的规划器，加上由 `bash`/`llm_query` 两类步骤组成的成文计划，再加上带检查点和校验的独立执行器。

证据层面，README 的 0.487 有四个问题：它来自单一验证集任务（trec_coarse 只存在于 OOLONG 的 validation 划分），few-shot 计划是为该任务量身写的，只用了一个骨干、只跑了一次，每个长度只有 50 题。本报告从 git 历史恢复出 README 中 RLM 列的原始日志，并逐长度精确复现了这一列；PECAN 列的原始输出却找不到。另一轮可恢复的 PECAN 运行八长度平均只有 0.454，对 RLM 的配对优势约 +0.08，而且只在合并 400 题时显著。

按"方向 8、新颖性 4、证据 2、工程 5"加权，当前约 4/10。把评测补到 2026 年规范，可到 6–6.5。如果再拿出一个在小型开源模型上经 RL 训练的规划器，以更低且更可预测的成本逼近前沿 harness，有望到 7.5。建议继续，但要转向：押注"可训练、可静态校验、可跨问题复用的侦察计划"。前两周只修证据、不改方法；六到八周后按预设门槛决定是否进入训练。

*阅读说明：带链接的文献结论，均来自研究笔记中已打开核对的原始页面。〔本地〕指来自项目代码/README，或本报告对仓库 git 历史的复算。〔推断〕指基于证据的判断，未经独立验证。各节与问题的对应关系：第一节回答问题（1）；第二、三节回答（2）；第四节回答（4）；第五节回答（3）；第六节回答（5）；第七节汇总核实状态与笔记冲突。*

## 一、PECAN 的新意只剩"先侦察、再成文、后校验"这一窄组合

### 设计要点：把"往哪看"和"读懂什么"拆开，并在花钱之前冻结成文件

PECAN 的核心想法可以浓缩成一句话：**"往哪看、怎么切"交给几乎免费的词法侦察，"读懂什么"交给子模型；在发出任何昂贵调用之前，把这些决定冻结成一份可存档的文件计划**。〔本地〕具体实现如下。

- 长上下文先写入 `context.txt`。
- 规划代理只有 `bash` 和 `finish` 两个工具，只能用 `wc`、`grep`、`head`、`tail` 侦察，不能调用子模型。它必须输出严格格式的计划，每一步要么是 `bash: <命令>`，要么是 `llm_query: <输入文件> "<问题>" <输出文件>`。
- 执行代理有 `bash`、`llm_query`（每次约 50K 字符，结果写回文件）和 `finish`。它按计划执行，保留中间文件，检查中间文件非空并做反证检索，最后汇总作答。
- 提示词改编自 RLM，所有方法都以 qwen3-coder 为基座。代理已在 SkyRL 中注册为 `PecanReActAgent` 与 `PecanReActTrajectory`（[README](/Users/yuzhoujin/Desktop/dev/pecan/README.md)）。

它的直接母体是 RLM。RLM 把整段提示放进 Python REPL 的 `context` 变量，根模型一边 peek、正则、切块，一边用 `llm_query` 调子模型，默认递归深度为 1。以 GPT-5 为根、GPT-5-mini 为子模型时，RLM 的表现是（[RLM v1](https://arxiv.org/html/2512.24601v1)）：

- OOLONG trec_coarse（131K）：从 44.0 提到 **56.5**；
- OOLONG-Pairs：从 0.04 提到 **58.0 F1**；
- BrowseComp-Plus（1K 文档、6–11M token）：**91.3%**。

该论文已作为 NeurIPS 2026 poster 发表（[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154541)）。换成 PECAN 所用的 Qwen3-Coder-480B 后，增益缩到 OOLONG 48.0、OOLONG-Pairs 23.11。模型还会"每行调用一次子模型"：在简单 OOLONG 任务上发出数千次子调用（GPT-5 约 10 次），必须在提示里额外警告才收敛（[RLM v1](https://arxiv.org/html/2512.24601v1)）。PECAN 的规划阶段正好对准这个失败模式：子调用的数量和输入，在执行前就由计划固定。

### "约束优于开放"已被 2026 年 3 月的同期工作占据

问题在于，"用结构化控制流取代 RLM 的开放式循环"这一论点，已被 2026 年 3 月的几篇同期预印本抢先。

- **λ-RLM**：先 peek 前 500 个位置和总长度，用一次模型调用判断任务类型，再查表生成类型化组合子程序（由 Split、Map、Filter、Reduce 等组成），只执行一次。它在 9 个开源模型 × 4 个任务上 **36 组对比赢 29 组**，平均准确率最多 +21.9 点，延迟最多降 4.1 倍。消融显示，让 Qwen3-8B 自由写代码会把 OOLONG 从 48.3 拉低到 24.1（[λ-RLM](https://arxiv.org/html/2603.20105)）。
- **SRLM**：采样 8 个候选程序，再按自洽性、推理长度和口头置信度择优，比 RLM 高出最多 22%。它还指出"递归本身不是主要驱动力"，窗口内的 RLM 常常不如基座模型（[SRLM](https://arxiv.org/abs/2603.15653)）。
- **独立复现**：深度 2 在所有报告的单元格里都更差；DeepSeek 的 S-NIAH 运行时间从 3.6 s 涨到 344.5 s（[Wang 复现](https://arxiv.org/html/2603.02615v1)）。

这条"约束派"证据也有边界。λ-RLM 在弱模型上 12/12 全胜，在强模型上只有 6/12（[λ-RLM](https://arxiv.org/html/2603.20105)）。RLM 作者明确反对强加 MapReduce 一类的固定分解，但也报告"先说出分解方案"的轻推有效；分解提示还把 RLM(GPT-5.2) 在 LongCoT-mini 上从 50.6 提到 65.6（[harness 博客](https://alexzhang13.github.io/blog/2026/harness/)；[RLM v3](https://arxiv.org/html/2512.24601v3)）。

"上下文落盘、用 shell 导航"也已不是卖点。

- Duke 团队把文本存成文件，让现成的 Codex（GPT-5）用 grep、sed 和 Python 导航。在平均 536K token 的 Oolong-Syn 上拿到 **71.75**，高于分窗全文的 59.22，每题只要 $0.194（[Cao et al.](https://arxiv.org/html/2603.20432)）。
- LongHarness 在 128K OOLONG-synth 上测得：最简 bash 代理 mini-swe-agent **86%、每例 $0.217**；RLM 78%、$3.70（[LongHarness](https://arxiv.org/html/2609.38137v1)）。
- Laude Institute 的 headlong/shellm 直接自称"用 Bash 实现的 RLM"（[headlong](https://github.com/laude-institute/headlong)）。
- Anthropic、Cursor 等都把文件系统加 grep/head/tail 当作默认的上下文工程手段（[Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)；[Cursor](https://cursor.com/blog/dynamic-context-discovery)）。

不过有一个对 PECAN 有利的细节：只落盘、不做语义子调用的编码代理，在聚合密集的 OOLONG-Pairs 上几乎全军覆没（2.1–6.5 F1）。这说明真正起作用的是对块的语义子调用（[RLM v3](https://arxiv.org/html/2512.24601v3)），而 PECAN 保留了这一点。

| 系统（时间，状态） | 计划由谁写 | 计划前侦察 | 执行环境 | 语义子调用 | 与 PECAN 的关键差异 |
|---|---|---|---|---|---|
| [RLM](https://arxiv.org/abs/2512.24601)（2025-12，NeurIPS 2026） | 无独立计划，边看边写 | 循环内 peek | Python REPL | 模型自选 `llm_query` | 开放式循环，无检查点与校验 |
| [λ-RLM](https://arxiv.org/abs/2603.20105)（2026-03，预印本） | 规则查表，外加 1 次任务类型判断 | 前 500 位置 + 长度 | Python 运行时 | 仅叶子调用 | 计划不是模型写的；无 shell，无执行代理；有闭式成本界 |
| [SRLM](https://arxiv.org/abs/2603.15653)（2026-03，预印本） | 无计划对象，8 个候选程序择优 | 循环内 | Python REPL | 有 | 用"选择"代替"计划" |
| [Codex/Claude Code + 落盘](https://arxiv.org/html/2603.20432)（2026-03，预印本） | 代理自己的待办 | grep/sed | shell + 文件 | 无 | 无语义子调用，无成文计划 |
| [RAH](https://arxiv.org/abs/2606.13643)（2026-06，预印本） | 父 harness 写代码扇出 | 有 | 文件 + 代码执行 | 子 harness | 递归 harness，计划不冻结 |
| [headlong/shellm](https://github.com/laude-institute/headlong)（2026，alpha） | 无 | 隐式 | Bash | 递归 shellm | 无计划阶段，无基准结果 |
| [D&C 规划-工作-管理](https://arxiv.org/abs/2506.16411)（ICLR 2026） | LLM 规划器 | 未说明 | 提示内分块 | 并行 worker | 无文件、无 shell、无步骤级计划 |
| [DisCIPL](https://arxiv.org/abs/2504.07081)（COLM 2025） | 规划 LM 写推理程序 | 无 | 程序 + 小模型群 | follower LM | 面向受约束生成，不是长文档 |
| [AgentFlow](https://arxiv.org/abs/2510.05592)（ICLR 2026 Oral） | 经 Flow-GRPO 训练的规划器 | 无 | 工具 + 共享记忆 | 有 | 不做长上下文导航，但提供了规划器 RL 配方 |

### 站得住的是组合及其可度量属性，站不住的是"首创"与"可解释"

把这些放在一起看，**站得住的新意只有一个窄组合**：规划阶段只能做 shell 侦察、不能调子模型；它产出由 `bash` 和 `llm_query` 两类步骤组成、人可读且可存档的文件计划；计划交给独立执行代理，带检查点和校验执行。研究笔记的检索没有找到同时具备这三点的已发表系统。〔推断：检索未覆盖 GitHub、X 和未被索引的 workshop 论文，"没找到"不等于"不存在"。〕

这个组合真正的价值在于，计划成了一个**小而离散、可检查、可缓存的对象**。这带来四个可能：

- 在执行前给出子调用次数和成本的上界（RLM 的成本标准差常常大于均值，[RLM v3](https://arxiv.org/html/2512.24601v3)）；
- 静态检查覆盖率；
- 同一文档上的多个问题复用侦察与计划；
- 为 RL 提供一个很小的动作空间。

站不住的主张有三类。

- **"首个约束 RLM"**：λ-RLM 已经占先。
- **"可解释、可审计"**：在 2025–2026 年的文献里，这只有被量化时才算贡献。量化方式包括计划遵循率（通用 Plan+ReAct 轨迹只有 22%–45% 保持了声明的结构，[Planning-as-Routing](https://arxiv.org/abs/2609.38108)）、形式化性质，或用户研究（[CHI 2025](https://arxiv.org/abs/2502.01390)）。
- **"天然安全"**：Plan-Then-Execute 的控制流完整性，要求计划在看到不可信数据之前就固定（[设计模式论文](https://arxiv.org/html/2506.08837v3)）。PECAN 的规划器恰恰是通过 grep/head 读取文档内容来写计划的，文档中的注入文本可以左右计划。

还有一个更隐蔽的问题〔推断〕：OOLONG-synth 恰恰是最不需要"侦察"的任务。它的上下文是成百上千条同构短文本，相关性是语义的而不是词法的，每道题都要求逐条分类再聚合。于是计划几乎必然退化成固定的 map-reduce："切 N 块 → 每块分类计数 → 汇总"。PECAN 自己的 few-shot 示例写的就是这个流程。Prime Intellect 甚至发现，带标签的 synth 变体只用正则就能全对（[Prime Intellect](https://primeintellect.ai/blog/rlm)）。换言之，当前评测几乎没有考到 PECAN 最有区分度的部件。

〔本地〕仓库里可恢复的最早一轮 PECAN 运行，日志时间戳是 2026-03-09，与 SRLM、λ-RLM 和 Cao et al. 基本同期。但〔推断〕九个月后仍未发表，审稿人只会把这些工作当作已有工作。

## 二、本地复算：RLM 列能逐长度复现，PECAN 列找不到原始输出

### 最大风险：评测集与提示词泄漏

最严重的问题是数据划分与提示词泄漏。OOLONG-synth 的 trec_coarse 只存在于官方 validation 划分（650 行），test 划分里是 0 行（[HF 查询：validation](https://datasets-server.huggingface.co/filter?dataset=oolongbench/oolong-synth&config=default&split=validation&where=%22dataset%22%3D%27trec_coarse%27&length=1)；[HF 查询：test](https://datasets-server.huggingface.co/filter?dataset=oolongbench/oolong-synth&config=default&split=test&where=%22dataset%22%3D%27trec_coarse%27&length=1)）。官方还特意把验证任务选成不与测试任务共享底层数据（[OOLONG v2](https://arxiv.org/html/2511.02817v2)）。

〔本地〕规划提示与这个任务高度同构：

- `X_PLAN_WITHOUT_LLM` 的两个 few-shot 计划写的正是 trec_coarse 的标签计数（'human being'、'entity' 等），最后一步还照搬了"更常见、更少见还是同样频繁"的比较题模板。
- OOLONG 流程脚本 `agent_api_plan_test.py` 实际使用的是 `X_PLAN_WITHOUT_LLM_REACT_REASON`，它同样带有这些标签和比较模板。
- 复算发现，被评测的 400 道题里 **233 道（58%）正是比较题**；其余为数值题 99、标签题 51、用户题 17。

也就是说，提示词是照着开发集上占比最大的题型写的。这是最可能直接导致拒稿的单一问题。

### 平均口径与基线校准

其次是平均口径。README 说 PECAN 比 Pure LLM 高约 44%，但 Pure LLM 在 512K 和 1M 上记为 0。Qwen3-Coder-480B 原生窗口为 262,144 token，可用 YaRN 扩到 1M（[HF 模型卡](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct)），所以这两个零分是配置造成的，不是能力上限。同口径比较的结果是：

- 八长度平均：0.487 对 0.338；
- 窗口内六个长度（8K–256K）：**0.526 对 0.450**，绝对差 +0.076，相对约 17%；
- 128K 上：两者都是 0.500；
- 窗口外两个长度：PECAN（0.360、0.380）与 MemAgent（0.400、0.240）、RLM（0.320、0.380）互有胜负。

因此，"超长上下文更稳定"的说法没有数据支持。

第三是基线校准。

**很可能是同一批题。** RLM 论文的 OOLONG 设定是 trec_coarse 的 50 道 131K 题（[RLM v3](https://arxiv.org/html/2512.24601v3)）。validation 在 131,072 长度上恰好只有 50 道 trec_coarse 题（每个长度 2 个上下文窗口 × 25 题，[OOLONG v2](https://arxiv.org/html/2511.02817v2)）。因此 README 的 128K 列与论文很可能是同一批题〔推断〕。

**同一批题上的已发表数字：**

- Qwen3-Coder-480B 的基座 36.0，RLM 48.0，摘要代理 44.06（[RLM v1](https://arxiv.org/html/2512.24601v1)）；
- SRLM 重跑 RLM 得 45.7，SRLM 自己得 51.8（[SRLM](https://arxiv.org/html/2603.15653v1)）。

**README 的数字：** Pure LLM 0.500，比论文基座高 14 点；RLM 0.395，比论文 RLM 低约 8.5 点；PECAN 0.500，与论文 RLM 和 SRLM 相当。

**怎么看这些差距：**

- 单看任一差距，都在 n=50 的噪声范围内。但两个方向相反的偏差同时出现，足以让审稿人要求校准〔推断〕。
- 〔本地〕代码调用的是 API 模型名 `qwen3-coder-plus`，没有固定开源权重的版本，这也可能造成差异。
- SRLM 附录里约 650 题的长度扫描，用的正是同一套 trec_coarse 验证题（13 个长度 × 50 题），可作为外部校准〔推断：具体数值需从原文读取〕。

**子调用粒度不同。** PECAN 每次 `llm_query` 约 50K 字符；RLM 论文给 Qwen3-Coder 的子调用预算约 200K 字符/批，给 GPT-5 约 500K（[RLM v3](https://arxiv.org/html/2512.24601v3)）。按每 token 约 4 字符估算，1M 上下文需要约 80 次子调用〔推断〕。不报 token 和成本，就无法判断优势是否来自多花钱。

**MemAgent 列不是官方模型。** 它是在 qwen3-coder 上跑的 MemAgent 工作流，不是 RL 训练的官方权重。何况官方 RL-MemAgent-14B 在 MemoryAgentBench 上平均只有 0.198（[Mem-α](https://arxiv.org/html/2509.25911)），赢它本身说明不了多少。

### 从 git 历史恢复的原始日志

第四点是本次核查的新发现〔本地〕。提交 e9d36ed 删除的文件里有 `rlm_2_clean.log` 和 `agent_oolong_clean.log`，各 400 行，恰好是 8 个长度 × 50 题的逐题记录。复算使用仓库 `eval_em.py` 中与官方一致的 `score_item` 规则：标签、比较、用户题精确匹配，数值题按 0.75^|误差| 计分。

- **`rlm_2_clean.log` 在 8 个长度上逐一精确复现了 README 的 RLM 列。** 这说明 README 至少这一列用的是官方计分、每长度 50 题、单次运行。
- **PECAN 列在仓库和 git 历史里都找不到对应的原始文件。** 历史中的 `context.log` 只是 Oolong-real 的上下文转储。
- `agent_oolong_clean.log`（与 `token_test.log` 内容相同，时间戳 2026-03-09）是另一轮 PECAN 运行：八长度平均 **0.454**，窗口内平均 0.462。
- `eval_em.py` 里写死的输入路径，指向另一台机器上的 `result_oolong_PAE_3_9_V2.log`。这是寻找 README PECAN 列原始数据的首要线索〔推断〕。

| 长度 | README PECAN | 恢复的 PECAN 运行（2026-03-09） | README RLM（= 恢复日志复算） | README Pure LLM | README MemAgent |
|---|---:|---:|---:|---:|---:|
| 8K | 0.634 | 0.595 | 0.523 | 0.561 | 0.637 |
| 16K | 0.589 | 0.544 | 0.399 | 0.378 | 0.520 |
| 32K | 0.513 | 0.427 | 0.403 | 0.451 | 0.302 |
| 64K | 0.460 | 0.486 | 0.300 | 0.391 | 0.320 |
| 128K | 0.500 | 0.400 | 0.395 | 0.500 | 0.300 |
| 256K | 0.462 | 0.320 | 0.280 | 0.420 | 0.460 |
| 512K | 0.360 | 0.440 | 0.320 | 0.000 | 0.400 |
| 1M | 0.380 | 0.420 | 0.380 | 0.000 | 0.240 |
| 八长度平均 | 0.487 | 0.454 | 0.375 | 0.338 | 0.397 |
| 窗口内六长度平均 | **0.526** | 0.462 | 0.383 | **0.450** | 0.423 |

### 统计分辨率

两份恢复日志覆盖完全相同的 400 道题，可以做配对比较〔本地〕。

- 合并 8 个长度，恢复的 PECAN 运行减去 RLM 的均差为 **+0.079**，朴素配对 bootstrap 95% CI 为 **+0.022 至 +0.137**。
- 窗口内 300 题：+0.079（+0.011 至 +0.146）。
- 用 16 个近似上下文窗口做聚类重采样，得到 +0.029 至 +0.128。但 16 个簇太少，不宜过度解读。
- 逐长度看，CI 半宽约 ±0.16–0.18，**只有 64K 一个长度的差值显著不为零**。
- 同一方法的两轮 PECAN 运行，在 256K 上相差 0.142，在 128K 上相差 0.100。

Miller 的统计建议有两条：同组题目要用聚类标准误（可达朴素值的 1.1–3.05 倍）；要在 80% 功效下检出 3 个点的差距，需要约 969 道独立题（[Miller](https://arxiv.org/html/2411.00640v1)）。

所以，现有数据能支持的最强说法是："在 trec_coarse 验证集上，某一轮 PECAN 合并起来比本仓库的 RLM 实现高约 8 个点"。逐长度的优劣和"1M 上更稳"都无法成立。复算脚本暂存于 /private/tmp/claude-501/s/144107286506/scratchpad/rescore_logs.py 和 /private/tmp/claude-501/s/144107286506/scratchpad/paired_stats.py。这是临时目录，可能被清理，建议按第六节 C2、C5 并入仓库。

### 计分脚本与评测入口

最后是计分与入口的卫生问题〔本地〕。

- `eval_em.py` 的主程序同时跑三套数值计分：`score_records` 用 0.75×|误差|（误差越大分越高）；`total_score_and_count` 用 max(0, 1−0.75×|误差|)；只有 `score_item` 的 0.75^|误差| 与官方一致（[OOLONG v2](https://arxiv.org/html/2511.02817v2)）。
- 被删除的两个评估脚本，对数值题都用相对误差公式 max(0, 1−diff^0.75)。对非数值题，`evaluate_accuracy.py` 按字符串相似度给 0.9、0.7、0.5 等部分分（方法名虽叫 llm_judge，实际没有调用模型）；`llm_judge_evaluator.py` 则用 qwen3-coder-plus 当评审。
- 仓库根目录的 `evaluation_results.json`（272 题，0.535）是前者的输出，属于非官方计分，不能引用。
- 顺带一提：SRLM 对非数值答案也用 GPT-5-mini 判断等价，与官方精确匹配有出入（[SRLM](https://arxiv.org/html/2603.15653)）。
- README 写的评测入口 `pecan_agent_bench_test.py`，实际加载的是 MemoryAgentBench 并每 10 题抽 1 题；OOLONG 流程在 `agent_api_plan_test.py` 等其他脚本里。

## 三、当前约 4 分：方向 8、新颖性 4、证据 2、工程 5

以下分数是本报告的判断〔推断〕。证据是能否被接收的闸门，因此加权为：方向 20%、新颖性 30%、证据 35%、工程 15%。四项的简单平均为 4.75。

| 维度（权重） | 现在 | 主要理由 | 完成 P0–P1 后 | 再完成 P2 后 |
|---|---:|---|---:|---:|
| 方向的重要性与时效性（20%） | **8** | 聚合型长上下文远未解决；RLM 进 NeurIPS、被 DSPy 采纳。扣分在于赛道拥挤，以及原生 1M 窗口在检索类任务上进步很快 | 8 | 8.5 |
| idea 新颖性（30%） | **4** | "约束优于开放"已被 λ-RLM/SRLM 占据，文件 + shell 已是标配；只有"侦察规划器 + 两类步骤成文计划 + 校验执行器"的组合未见发表 | 5 | 6.5–7 |
| 实验证据与严谨性（35%） | **2** | 单一验证集任务 + 同构 few-shot；单骨干、单次运行、每长度 50 题，无 CI，无成本；RLM 基线偏低；MemAgent 不是官方权重；PECAN 列不可复现；计分脚本混乱 | 6–7 | 7.5 |
| 工程基础（15%） | **5** | 已接入 SkyRL 训练接口，有多套数据脚本，但从未训练过；导入错误、写死路径与端点、三套计分并存 | 7 | 8 |
| **加权总分** | **≈4.3** | 简单平均 4.75 | **≈6.2–6.6** | **≈7.5–7.6** |

**方向给 8 分**，是因为聚合型长上下文远未解决。

- OOLONG v2 中最强的直接提示模型 Gemini-3-Pro，在 128K 上只有 62.42；GPT-5 只有 46.36（[OOLONG v2](https://arxiv.org/html/2511.02817v2)）。
- GPT-5.5 和 Claude Opus 4.6 的 Graphwalks BFS 在 1M 上分别只有 45.4 和 41.2 F1（[OpenAI GPT-5.5](https://openai.com/index/introducing-gpt-5-5/)）。
- RLM 进了 NeurIPS 2026；DSPy 3.5 用 RLM 取代了 CodeAct（[DSPy](https://dspy.ai/current/api/modules/RLM/)）。

扣掉的两分来自两点：赛道拥挤，以及原生 1M 窗口在检索类任务上进步极快。GPT-5.5 的 MRCR v2 8-needle 在 512K–1M 上已到 74.0%，前代只有 36.6%（[OpenAI GPT-5.5](https://openai.com/index/introducing-gpt-5-5/)）。

**新颖性 4 分、证据 2 分**的理由见前两节。

**工程 5 分**〔本地〕。加分项：

- SkyRL 里已注册 token 级代理，会记录 transition 与 logprob，并有计算奖励的轨迹类；
- 有 MemAgent、Mem-α、Search-R1、BrowseComp-Plus 的数据脚本，以及 Tinker/verl 样例配置；
- 训练接口这一步，比多数提示工程原型走得远。

扣分项：

- 从未真正训练过；
- 最新提交有导入错误；
- 四处写死工作区路径，一处写死内部端点；
- 三套计分并存；
- README 写的入口与实际流程不符。

**升级后的分数有一个前提：结果站得住。**

- **完成第六节 P0–P1 后：** P0–P1 包括测试划分、去泄漏提示、多基准、双骨干、官方基线、成本与聚类 CI、计划层指标。做完后证据可到 6–7，工程到 7，新颖性因可度量的成本可预测性与跨问题复用升到 5，总分约 6.2–6.6。这个水平够投 workshop，在主会处于边缘。
- **再完成 P2 后：** P2 指在 8B–35B 开源模型上用 SFT+RL 训练规划器，并证明它以明显更低、更稳定的成本逼近前沿 harness。做到这一步，新颖性可到 6.5–7，证据 7.5，工程 8，总分约 7.5，在主会有竞争力。
- **反过来：** 如果严谨评测显示 PECAN 在同成本下不优于官方 RLM 或编码代理，证据分会升高，但新颖性和影响力仍停在 4–5，总分约 5。

## 四、2025–2026 文献主线：从"提示一个 REPL"走向"训练整个 harness"

截至 2026-12-18，这一领域沿五条线推进。下表按时间列出与 PECAN 最相关的工作，随后逐线解读。

| 时间 | 工作（状态） | 关键结果 | 对 PECAN 的含义 |
|---|---|---|---|
| 2025-07 | [MemAgent](https://arxiv.org/abs/2507.02259)（ICLR 2026 Oral） | 8K 窗口 RL，3.5M RULER-HQA 约 71% | 基线应换官方权重；它在分布外很弱 |
| 2025-07 | [Chroma Context Rot](https://www.trychroma.com/research/context-rot)（技术报告） | 18 个模型随输入变长而退化 | 常被引用的动机，但没测聚合 |
| 2025-08 | [BrowseComp-Plus](https://arxiv.org/abs/2508.06600)（ACL 2026 Main） | 固定语料，检索器质量决定上限 | 1M+ 场景的主要测试床 |
| 2025-09 | [Mem-α](https://arxiv.org/abs/2509.25911)（预印本） | MemoryAgentBench 0.592 | 记忆构建也已 RL 化 |
| 2025-10 | [AgentFlow](https://arxiv.org/abs/2510.05592)（ICLR 2026 Oral） | 只训练规划器的 Flow-GRPO | 规划器 RL 的现成配方 |
| 2025-10 | [Context-Folding](https://context-folding.github.io/)（ICML 2026） | 32K 活动上下文下 62.0 | 训练式折叠的最强证据 |
| 2025-11 | [OOLONG](https://arxiv.org/abs/2511.02817)（COLM 2026） | 三款前沿模型在 128K 两个划分上都低于 50% | 主基准；trec_coarse 只在验证集 |
| 2025-12 | [RLM](https://arxiv.org/abs/2512.24601)（NeurIPS 2026） | GPT-5：OOLONG 56.5、Pairs 58.0 | 直接母体与必比基线 |
| 2025-12 | [QwenLong-L1.5](https://arxiv.org/abs/2512.12967)（预印本） | 256K 单遍 + 记忆模式到 4M | 原生 + 记忆的混合路线 |
| 2026-01 | [Prime Intellect RLMEnv](https://primeintellect.ai/blog/rlm)（博客） | 可训练环境；提示版在 synth 上反而更差 | 训练基础设施成形 |
| 2026-03 | [SRLM](https://arxiv.org/abs/2603.15653)、[λ-RLM](https://arxiv.org/abs/2603.20105)、[Wang 复现](https://arxiv.org/abs/2603.02615) | 递归不是关键；类型化计划 29/36 胜 | "约束优于开放"被抢先 |
| 2026-03 | [Cao et al.](https://arxiv.org/html/2603.20432)（预印本） | Codex 71.75，每题 $0.194 | 最接近的文件 + shell 基线 |
| 2026-05 | [RLM v3](https://arxiv.org/html/2512.24601v3)、[RAO](https://arxiv.org/html/2605.06639v2)、[alphaXiv RL](https://alphaxiv.org/blog/reinforcement-learning-for-rlms) | 落盘编码代理基线；递归代理 RL | 审稿人会拿训练过的 RLM 来比 |
| 2026-06 | [RAH](https://arxiv.org/abs/2606.13643)（预印本） | OOLONG-synth 1K–4M：81.36% / 89.77% | 前沿 harness 的天花板 |
| 2026-07 | [harness 博客](https://alexzhang13.github.io/blog/2026/harness/) | RL 后长度外推 8–32 倍 | RLM 作者转向训练 |
| 2026-09 | [LongHarness](https://arxiv.org/html/2609.38137)（预印本） | mini-swe-agent 86%、每例 $0.217 | 准确率与成本必须同时报告 |
| 2026-09 | [DAGent](https://arxiv.org/abs/2609.39154)（NeurIPS 2026） | "评估后再生长"优于"先定计划再修补" | 静态计划需要重规划 |
| 2026-10 | [Trained ACM](https://arxiv.org/html/2610.02404)（在审） | 8K/代理的 SFT 小模型 ≈ 读全文的 GPT-5.4 | 小模型训练路线可行 |
| 2026-10 | [OOLONG v2](https://arxiv.org/html/2511.02817v2)（COLM 2026） | Gemini-3-Pro 在 128K 仅 62.42 | 聚合退化仍在 |
| 2026-11 | [RLM-27B](https://arxiv.org/abs/2611.28298)（预印本） | +26.9%，推理 token 约少一半 | 训练 harness 的最新标杆 |
| 2026-11 | [Folio](https://arxiv.org/abs/2611.16627)、[CompAct-Bench](https://arxiv.org/abs/2611.25673)（预印本） | 可恢复折叠胜出；压缩高度有损 | "保留原文件"是对的 |

### RLM 用一年从博客走到 NeurIPS，又从提示走向训练

RLM 一年内的主要节点如下。

- **2025 年 10 月 15 日：** 想法以博客发布（[Zhang 博客](https://alexzhang13.github.io/blog/2025/rlm/)），年底上 arXiv。
- **2026 年 1 月，v2：** 加入经 SFT 的 RLM-Qwen3-8B。教师是作为 RLM 运行的 Qwen3-Coder-480B，用了约 1,000 条过滤后的轨迹、约 48 H100 小时，比 Qwen3-8B 中位提升约 28%（[RLM v2](https://arxiv.org/html/2512.24601v2)）。
- **2026 年 5 月，v3：** 加入深度 0–3、Claude Code/OpenCode 的上下文落盘基线、LongCoT 和小规模 RL（[RLM v3](https://arxiv.org/html/2512.24601v3)）。

生态随之成形。Prime Intellect 元旦发布了可用于训练的 RLMEnv，但其提示版结果好坏参半：Oolong-real 上明显更好，Oolong-synth 上反而更差（[Prime Intellect](https://primeintellect.ai/blog/rlm)）。DSPy 在 3.4 废弃、3.5 移除了 CodeAct 与 ProgramOfThought，改以 RLM 为标准模块（[DSPy](https://dspy.ai/current/api/modules/RLM/)）。

下半年的重心转向训练。

- **4 月：** "Mismanaged Geniuses"博客报告，RL 后 Qwen3-4B 的 RLM 在 1M、8-needle 的 MRCRv2 上从约 0% 升到 100%（[MGH 博客](https://alexzhang13.github.io/blog/2026/mgh/)）。
- **7 月：** harness 博客用 RL 训练 Qwen3-30B-A3B，在比训练长 8–32 倍的划分上仍有提升，评测增益约为直接训练 Transformer 的 10 倍（[harness 博客](https://alexzhang13.github.io/blog/2026/harness/)）。
- **11 月：** 论文版报告 RLM-27B 比同基座平均 +26.9%，推理 token 约少一半（[arXiv 2611.28298](https://arxiv.org/abs/2611.28298)）。

延迟问题仍未解决：投机式程序化工具调用只带来 1–1.2 倍加速（[spec-ptc](https://alexzhang13.github.io/blog/2026/spec-ptc/)）。

### 编码代理与递归 harness 成了最强、也最便宜的基线

继 Cao et al. 之后（见第一节），递归 harness 和"模型 × harness"评测相继出现。

- **RAH：** 让每一层递归都是完整的 harness。在 OOLONG-synth 验证集的 199 个样本（1K–4M）上，做到 **GPT-5 81.36%（95% CI 76.0–86.5）、Sonnet 4.5 89.77%**。但它的基线是从别处照抄的，没有报告成本；GPT-5 在 1M 分桶上只有 53.3（CI 26.7–80.0）（[RAH](https://arxiv.org/html/2606.13643)）。
- **LongHarness（9 月）：** 把评测单位改成"模型 × harness"，并同时报告成本（[LongHarness](https://arxiv.org/html/2609.38137)）：
  - 在它自己的四个套件上，GPT-5.6-sol 配 mini-swe-agent 宏平均 68.0%、每例 $0.816；直接提示 60.0%、$0.822；RLM 只有 53.5%，却要 $4.30。
  - 弱模型受益最大：GLM-5.3 从 9.5 升到 42.5，Qwen3.8-27B 从 0 升到 38.5。
  - LongBench v2 几乎分不出 harness 的好坏（60%–68%）。
- **工业界：** 证据方向一致，但多为内部数据。Claude Code 团队称 agentic search"遥遥领先"，同时承认主要凭"感觉"（[Latent Space](https://www.latent.space/p/claude-code)）。Cursor 的对照实验显示，grep 加语义检索比只用 grep 平均高 12.5%（[Cursor](https://cursor.com/blog/semsearch)）。

### 训练派全面接管：记忆代理、递归代理和规划器都在做 RL

**记忆代理。** 这条线以 MemAgent 为代表（ICLR 2026 Oral）。

- MemAgent 用 8K 窗口逐块读取，配覆盖式记忆，以多对话 DAPO 训练。RULER-HotpotQA 在 3.5M token 上，14B 为 71.09，7B 为 71.88（[MemAgent](https://arxiv.org/html/2507.02259v2)）。
- 但它在分布外的 MemoryAgentBench 上只有 0.198，而 Mem-α 为 0.592（[Mem-α](https://arxiv.org/html/2509.25911)）。
- QwenLong-L1.5 以 256K 单遍推理加记忆模式，处理 1M–4M 的输入（[QwenLong-L1.5](https://arxiv.org/abs/2512.12967)）。
- 2026 年的后继者几乎都在改信用分配，而不是架构：UMA（EMNLP 2026）、InfoMem 的信息增益奖励、AiO-Mem 的过程奖励等（[UMA](https://arxiv.org/abs/2602.18493)；[InfoMem](https://arxiv.org/abs/2606.03329)；[AiO-Mem](https://arxiv.org/abs/2610.21147)）。
- CAMG 用异步 PPO 训练"以文件为记忆、带 shell"的代理（[CAMG](https://arxiv.org/abs/2609.34422)），是与 PECAN 文件 + shell 设计最接近的训练工作。

**递归代理。**

- **RAO：** 用一个共享策略在执行树的每个节点上训练。它把 Qwen3-VL-30B-A3B 在 OOLONG-real 上从单代理 RL 的 0.203 提到 0.320，前沿模型参考值为 0.35–0.37。它也警告，按成功次数给奖励会导致子代理失控扩张（[RAO](https://arxiv.org/html/2605.06639v2)）。
- **alphaXiv：** 在 SkyRL 上给出了 RLM 的 RL 配方。冷启动只用几十条轨迹，再多就会熵坍缩（[alphaXiv](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)）。
- **Trained Agentic Context Management：** 每个代理只有 8K 上下文和两个工具，经 SFT 后，在 80K 与 320K 上与读全文的 GPT-5.4 大致相当；RL 阶段因不稳定被放弃（[Sandlund](https://arxiv.org/html/2610.02404)）。

**规划器。**

- **AgentFlow（ICLR 2026 Oral）：** 只训练规划器，用 Flow-GRPO 把整条轨迹的结果奖励广播给每一轮。7B 骨干在搜索、智能体和数学任务上，分别比最强基线高 14.9%、14.0%、14.5%（[AgentFlow](https://arxiv.org/abs/2510.05592)）。
- **CoDA（WSDM'26 Oral）：** 让同一骨干分饰规划器与执行器，并联合训练（[CoDA](https://arxiv.org/abs/2512.12716)）。
- **DAGent（NeurIPS 2026）：** "评估后再生长"比"先定计划再修补"更准也更省；它为结构合规的计划加了正则奖励，在 BrowseComp-Plus 上比最佳免训练基线高 5.3 点（[DAGent](https://arxiv.org/abs/2609.39154)）。

2026 年顶会的模式很清楚：提出代理"模型"的论文几乎都带 RL。免训练方法仍然能中（ACE 进了 ICLR 2026，ACON 进了 ICML 2026），前提是有前沿骨干、强基线和成本核算（[ACE](https://arxiv.org/abs/2510.04618)；[ACON](https://arxiv.org/abs/2510.00615)）。基础设施也已经够用：SkyRL 在 2026 年 2 月实现了 Tinker API 并接入 Harbor，7 月发布 v0.3.0（[SkyRL](https://github.com/NovaSky-AI/SkyRL)）；Polar 能在不改动 harness 的情况下做 GRPO（[Polar](https://arxiv.org/abs/2605.24220)）。

### 折叠与压缩让"可恢复上下文"成为默认做法

- **Context-Folding（ICML 2026）：** 在 32K 活动上下文下，把 BrowseComp-Plus 做到 62.0；摘要式为 52.7，ReAct 为 44.6。但读 327K 的 GPT-5 ReAct 仍有 79.3（[Context-Folding](https://context-folding.github.io/)）。
- **DeepSeek-V3.2：** 最粗暴的"全部丢弃"反而把 BrowseComp 从 51.4 提到 67.6（[DeepSeek-V3.2](https://arxiv.org/html/2512.02556v1)）。
- **CompAct-Bench：** 即使是顶尖模型，压缩也高度有损，还会把未解决的问题写成结论（[CompAct-Bench](https://arxiv.org/abs/2611.25673)）。
- **Folio：** 用三层可恢复折叠，在 LOCA-bench 上解出 75 题中的 66 题，高于 Claude Code、Codex 等的 49–59 题（[Folio](https://arxiv.org/abs/2611.16627)）。
- **供应商：** Anthropic 与 OpenAI 都已提供服务端压缩和上下文编辑（[Anthropic](https://claude.com/blog/context-management)；[OpenAI](https://developers.openai.com/docs/guides/compaction)）。

对 PECAN 的含义是：保留原文件、把中间结果写成文件，与"原始数据留在窗口外、按需重读"的主流做法一致。方向正确，但不构成新意。

### 原生 1M 窗口解决了检索，没有解决聚合

到 2026 年底，三大前沿厂商都提供 1M 窗口。Anthropic 从 3 月起对 Opus 4.6 和 Sonnet 4.6 全面开放 1M，且不收长上下文溢价（[Claude](https://claude.com/blog/1m-context-ga)）。当前价格（每百万 token，输入/输出）：

- Sonnet 5.5：$2/$10（[Claude 文档](https://platform.claude.com/docs/en/models/opus-5/overview.md)）；
- Gemini 4 Hydrogen：$1.50/$7.50（[Google](https://aistudio.google.com/docs/pricing)）；
- GPT-5.5：$5/$30（[OpenAI](https://openai.com/index/introducing-gpt-5-5/)）。

检索类长上下文进步惊人，但聚合类退化依旧。OOLONG v2 中，Gemini-3-Pro 的 synth 准确率从 8K 的 90.94 掉到 128K 的 62.42，real 最好也只有 57.93（[OOLONG v2](https://arxiv.org/html/2511.02817v2)）。读全文的 GPT-5.4 在 OOLONG 式问题上，从 10K 的 0.718 降到 320K 的 0.479（[Sandlund](https://arxiv.org/html/2610.02404)）。

外部上下文方法稳定获胜的场景有四类：输入超出窗口、语料级检索、≥128K 的稠密聚合、弱或开源骨干。在短输入、LongBench v2 式多选题，以及强前沿骨干上的 harness 压力测试中，它们打平甚至落败，而且成本高出数倍（[Cao et al.](https://arxiv.org/html/2603.20432)；[LongHarness](https://arxiv.org/html/2609.38137)）。一份 11 月的技术报告甚至认为，反复压缩就能让准确率"几乎不变"，进而质疑长上下文模型的必要性（[arXiv 2611.05306](https://arxiv.org/abs/2611.05306)）。

### 2026 年的评测规范：多基准、双骨干、同题重跑、成本与误差棒

RLM 事实上定下了标准：4 个任务加 S-NIAH，3 个骨干，每种方法都报告每题成本（均值 ± 标准差），并有无子调用消融和多类基线。但它同样没有准确率误差棒，每个任务只有 20–150 题（[RLM v2](https://arxiv.org/html/2512.24601v2)）。正式规范要求更多：

- **NeurIPS 2026 清单：** 主结论要有误差棒或显著性检验，并说明变异来源；还要披露算力和失败的运行（[NeurIPS 清单](https://neurips.cc/public/guides/PaperChecklist)）。
- **ABC：** 要求防污染、说明评的是模型还是框架，并加入平凡代理基线（[ABC](https://arxiv.org/abs/2507.02825)）。
- **"AI Agents That Matter"：** 要求联合优化成本与准确率，并使用真正的留出集（[Kapoor et al.](https://arxiv.org/abs/2407.01502)）。
- **HAL：** 花约 4 万美元跑了 21,730 条轨迹，发现代理会去 Hugging Face 上搜基准的答案（[HAL](https://arxiv.org/abs/2510.11977)）。
- **2026 年的一项披露审计：** 代理基准论文的成本披露得分为 0（[审计](https://arxiv.org/html/2605.21404)）。

实际做法参差不齐：RLM、SRLM 和 Cao et al. 都没有准确率误差棒；RAH 有 CI，却照抄基线、不报成本。所以，严谨的统计和成本披露，是新论文最便宜的差异化手段〔推断〕。

## 五、方向成立，主押"小开源模型上可训练、可校验的侦察规划器"

方向本身成立。聚合退化在前沿模型上依然存在（见第四节）；外部上下文方法在超窗、语料级、稠密聚合和弱骨干四类场景中稳定获胜。尤其值得注意的是，约束控制流对弱模型和开源模型帮助最大：

- Qwen3-Coder 在开放式 RLM 中过度调用子模型（[RLM v1](https://arxiv.org/html/2512.24601v1)）；
- λ-RLM 在弱模型上 12/12 全胜（[λ-RLM](https://arxiv.org/html/2603.20105)）；
- LongHarness 中，弱模型从 harness 获益最多（[LongHarness](https://arxiv.org/html/2609.38137)）。

这正是 PECAN"先冻结计划"设计的用武之地。

但以现在的形态继续堆结果不值得。免训练、前沿骨干的 harness 赛道已经很挤，天花板在 81%–90%（[RAH](https://arxiv.org/html/2606.13643)）。RLM 作者自己已转向训练，审稿人会拿 RLM-Qwen3-8B、RL 训练的 30B RLM 和 RLM-27B 来比。一个只在 Qwen3-Coder 和 trec_coarse 上评测的提示工程系统，会显得落后一年〔推断〕。各个可选角度的评估如下〔推断〕：

| 角度 | 证据与空白 | 拥挤程度 | 主要风险 | 建议 |
|---|---|---|---|---|
| A 免训练、前沿骨干上的更强 harness | RAH 81%–90%、mini-swe-agent 86% 已经很高 | 很挤 | 同成本下难以胜出 | 只作为基线贡献 |
| B RL 训练显式侦察规划器（小开源模型） | 未见对显式"两阶段规划→执行"做 RL 的长上下文文件问答；[AgentFlow](https://arxiv.org/abs/2510.05592)、[DAGent](https://arxiv.org/abs/2609.39154) 提供配方；弱模型从 harness 获益最大 | 中等（RAO、RLM-27B 训练的是开放式递归） | RL 不稳定，子代理失控扩张，小模型冷启动难 | **主线** |
| C 同文档多问题的计划与结果复用 | 计划缓存降本 50.31%（[APC](https://arxiv.org/abs/2506.14852)）；DeFT-RAG 有 23.1% 子问题命中缓存（[DeFT-RAG](https://arxiv.org/abs/2610.37826)）；未见长文档场景的度量 | 低 | 被视为利用基准结构 | **第二贡献**，同时在 Oolong-real 上验证 |
| D 成本可预测性 + 静态计划校验 | RLM 成本标准差常大于均值；λ-RLM 已有闭式成本界 | 中 | 与 λ-RLM 重叠 | 作为必报指标 |
| E 计划作为其他执行器的分解提示 | 分解提示把 LongCoT-mini 从 50.6 提到 65.6（[RLM v3](https://arxiv.org/html/2512.24601v3)） | 低 | 单独成文贡献偏小 | 作为证明互补性的消融 |
| F 注入鲁棒与安全 | 规划器读取不可信内容，不具备控制流完整性；所有被测防御都未能同时兼顾效用与安全（[MetaPI](https://arxiv.org/abs/2611.10026)） | 中 | 主张容易被驳倒 | 只做附带的鲁棒性测试 |
| G "可解释/可审计" | 只有量化后才算贡献 | — | 不量化就会被当成次要卖点 | 用遵循率、覆盖率、溯源、错误定位来量化 |

推荐的押注〔推断〕是：B 为主线，C 和 D 作为可度量的差异化，E 作为证明互补性的消融。核心主张可以写成：**在 8B–35B 开源模型上，经 SFT+RL 训练的侦察规划器配冻结的执行器，在 OOLONG 测试划分、Oolong-real、OOLONG-Pairs 和 BrowseComp-Plus 上，以显著更低、方差更小的成本逼近前沿模型 harness；在同一文档多问题的场景下，还能进一步摊薄成本**。

这个主张同时对准了三处空白：

- 研究笔记没有找到对显式两阶段"规划→执行"做 RL 的长上下文文件问答工作；最接近的是 AgentFlow、Kimi PARL 和递归代理 RAO。
- 没有找到在同一长文档上度量多问题计划复用的工作。
- 没有同一子集、带成本的"RL 小模型 vs 前沿免训练 harness"对比。

它也有现成的支撑：

- 规划 DSL 只有两类步骤，动作空间小，合法性可以静态检查，正适合 AgentFlow 式"只训练规划器"的配方，以及 DAGent 式的结构合规奖励。
- 小模型路线有先例：8K 上下文的 SFT 小模型已在部分长度上追平读全文的 GPT-5.4（[Sandlund](https://arxiv.org/html/2610.02404)）。

押注这一方向，需要同时修正四处设计〔推断〕。

1. **加入有界重规划。** 纯静态计划在需要边做边看的任务上吃亏（[ReflAct](https://aclanthology.org/2025.emnlp-main.1697/)），而 2026 年的做法是增量生长或局部重规划（[DAGent](https://arxiv.org/abs/2609.39154)）。
2. **计数类聚合改为确定性归约。** 〔本地〕当前 few-shot 让 `llm_query` 汇总各块的计数。应改为：子模型只输出逐条结构化标签，再用 awk 或 Python 归约。这对应 LLM Map-Reduce 模式中"归约由非 LLM 函数完成"的建议（[设计模式论文](https://arxiv.org/html/2506.08837v3)），也能消除分治框架里的聚合噪声（[D&C](https://arxiv.org/abs/2506.16411)）。
3. **加一个窗口内路由。** 因为 RLM 类方法在窗口内常常不如基座（[SRLM](https://arxiv.org/abs/2603.15653)）。
4. **在 OOLONG 上直接检验多问题复用。** OOLONG 每个上下文窗口配 25 道题，这天然就是检验 C 的测试床：一次逐条分类，可以通过确定性归约回答同一窗口上的全部问题。

最后，建议设一个明确的止损门槛〔推断〕。完成第六节的 P0–P1 后（约 6–8 周），在 OOLONG-synth 测试划分与 Oolong-real 上，用任务无关提示、同一骨干和同一预算上限做对比。如果同时出现以下两种情况，就不要再把"方法优于 RLM"当主线：

- PECAN 相对官方 RLM 和 mini-swe-agent 的配对 95% CI，都不能排除 0；
- 每题成本优势不到 2 倍。

届时可以转为以多问题复用和成本可预测性为核心的效率论文，或者止步于技术报告。

## 六、行动清单：两周修证据，六到八周补基线，然后再训练

两类事项相互依赖：C4 需要 U1、U2 先定；C8–C11 的实际运行，需要 U3–U5 定下 API 与模型；C12–C13 需要 U6 的 GPU。优先级的含义：P0 为两周内，P1 为六到八周内，P2 为之后。

### 需要你本人决策或提供资源的事项

| 编号 · 优先级 | 事项 | 建议 | 资源/成本估计 |
|---|---|---|---|
| U1 · P0 | 定位与主张 | 主线定为"可训练侦察规划器 + 成本可预测 + 跨问题复用"；不再以"首个约束 RLM""可解释"作头条 | 无 |
| U2 · P0 | README 表格怎么处理 | 到另一台机器（代码中写死的 `/Users/jinyuzhou/...` 路径）上找 PECAN 原始输出，首要线索是 `eval_em.py` 指向的 `result_oolong_PAE_3_9_V2.log`；找不到就把表标为"初步、不可复现"，并撤下"高 44%" | 无 |
| U3 · P0 | 合规与可复现 | `llm_query` 写死了内部 API 端点。需要确认：用内部端点产出的结果能否公开发表；改用公开可复现的提供方，并固定模型 ID 与版本日期 | 无 |
| U4 · P1 | 骨干模型 | 一个前沿 API（如 Sonnet 5.5 $2/$10、Gemini 4 Hydrogen $1.50/$7.50、GPT-5.5 $5/$30，[Claude 文档](https://platform.claude.com/docs/en/models/opus-5/overview.md)、[Google](https://aistudio.google.com/docs/pricing)、[OpenAI](https://openai.com/index/introducing-gpt-5-5/)），加一个开源训练骨干（如 Qwen3.6-35B-A3B 或 Qwen3.8-27B）；Qwen3-Coder 保留作连续性对照 | 决定预算量级 |
| U5 · P1 | API 预算 | 约 1,000 道评测题 × 约 7 个"方法 × 种子"运行 ≈ 7,000 次查询。按每题 $0.5–1.0 计约 $3.5k–7k，加 30%–50% 调试开销，**单个前沿骨干约 $5k–10k**〔推断〕。参照：RLM 每题 $0.11–0.99（[RLM v1](https://arxiv.org/html/2512.24601v1)），LongHarness 每例 $0.217–3.70（[LongHarness](https://arxiv.org/html/2609.38137v1)） | $5k–10k |
| U6 · P2 | GPU | SFT 冷启动参考 RLM-Qwen3-8B 的约 48 H100 小时（[RLM v2](https://arxiv.org/html/2512.24601v2)）；RL 参考 alphaXiv 的单机 8×H200（[alphaXiv](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)），以及 Mem-α 的 32×H100 约 3 天（[Mem-α](https://arxiv.org/html/2509.25911)）。建议二选一：一台 8×H100/H200 节点用 2–4 周（约 2,700–5,400 GPU 小时），或等值的 [Tinker](https://thinkingmachines.ai/tinker/) LoRA 预算〔推断〕 | 一台 8 卡节点 2–4 周 |
| U7 · P1 | 投稿目标 | 〔推断；日期未核实，以官方 CFP 为准〕ICML 2027（往年约 1 月底）太近；免训练 + 严谨评测版可投 COLM 2027（往年约 3 月）或 workshop；含 RL 的完整版瞄准 NeurIPS 2027（往年约 5 月） | 决定时间表 |
| U8 · P1 | 止损门槛 | 是否采纳第五节的 go/no-go 规则 | 无 |
| U9 · P2 | 用户研究 | 只在保留"可审计"主张时才做：测审计时间与审计准确率，参考 [CHI 2025](https://arxiv.org/abs/2502.01390) 的 N=248 研究 | 受试者与伦理审批 |

### 可以直接交给 Claude 在代码库里实现的事项

| 编号 · 优先级 | 任务 | 具体做法 | 完成标准 |
|---|---|---|---|
| C1 · P0 | 恢复可运行性 | 修复 49d4aba（memory act → pecan 重命名）引入的导入错误；把 `skyrl_agent/tools/bash.py:26`、`create_plan.py:8`、`execute_bash.py:26`、`llm_query.py:58` 写死的工作区改为配置项，并为每题创建独立临时目录；把 `llm_query.py:51–56` 的端点与模型名改为环境变量；加一个导入冒烟测试 | 在新机器上 clone、设好环境变量后，一条命令跑通 5 道 OOLONG 题；能并行 ≥8 个实例 |
| C2 · P0 | 统一计分，加回归测试 | 把 `eval_em.py` 的 `score_item` 抽成唯一的官方计分器；删除或隔离 `score_records` 和 `total_score_and_count`；把根目录 `evaluation_results.json` 标为废弃；从 `e9d36ed^` 恢复 `rlm_2_clean.log` 到 `results/legacy/`，写测试断言逐长度复现 README 的 RLM 列 | 测试得到 0.523/0.399/0.403/0.300/0.395/0.280/0.320/0.380 |
| C3 · P0 | 逐题留痕与运行清单 | 每题写一行 JSONL：ID、数据集、长度、上下文窗口 ID、题型、回答、金标、得分、计划文本、bash 步数、`llm_query` 次数、输入/输出 token、按注明单价折算的美元成本、墙钟时间。每次运行写一份 manifest：模型 ID 与调用日期、提示词哈希、数据集 revision、种子、代码 commit | README 中任一数字都能从 `results/` 一键重算 |
| C4 · P0 | 统一入口并修正 README（待 U1、U2 决定后做） | 新建 `scripts/run_oolong.py` 作为 OOLONG 的唯一入口，取代 `pecan_agent_bench_test.py`（后者实际是 MemoryAgentBench 每 10 题抽 1）；README 补上样本数、运行次数、窗口内平均，删去"高 44%" | README 的描述与脚本行为一致 |
| C5 · P0 | 统计工具 | 新建 `eval/stats.py`：按上下文窗口聚类的配对 bootstrap、逐长度 CI、窗口内/外分开汇总、成本分布（中位数/p90/最大值），以及成本–准确率 Pareto 图 | 对两份恢复日志复现 +0.079 [+0.022, +0.137] |
| C6 · P1 | 去泄漏的规划提示 | 在 `skyrl_agent/tools/plan_prompt.py` 新增零样本版和跨任务 few-shot 版（示例换成与 OOLONG 无关的任务）；`X_PLAN_WITHOUT_LLM` 与 `X_PLAN_WITHOUT_LLM_REACT_REASON` 只留作消融；用配置开关切换 | 三种提示能在同一批题上一键对比 |
| C7 · P1 | 扩展评测集 | OOLONG-synth test 划分（8 个数据集，按窗口分层抽样，8K–1M，固定 2026-06-20 修正后的 revision，[HF 数据卡](https://huggingface.co/datasets/oolongbench/oolong-synth)）；Oolong-real；OOLONG-Pairs（按 RLM 论文构造或取其公开版本，来源待核实）；改造已有的 `data/browsecomp-plus.py`，支持 1K 文档设定；LongBench v2 CodeQA；S-NIAH 健全性检查 | 每个基准都有加载器、计分器和 10 题冒烟测试 |
| C8 · P1 | 接入并校准基线 | 官方 RLM（`rlms`，深度 0/1，用其 Qwen3-Coder 提示变体），先在 131K 的 50 道 trec_coarse 上校准到论文 48.0 附近；mini-swe-agent 式编码代理 + 落盘；直接提示 + 分窗合并（200K 窗口、50K 重叠）与 YaRN-1M；摘要/压缩代理；MemAgent 官方 RL 权重，并把现有实现改名为"MemAgent 工作流（提示版）"；λ-RLM（代码已开源）；SRLM 若无代码，按论文复现并注明 | 所有方法同题、同骨干、同预算上限，输出同一 JSONL 格式 |
| C9 · P1 | 计划层指标与静态校验 | 写计划解析器。执行前检查：格式、文件依赖 DAG、覆盖率（`llm_query` 块覆盖的字节比例）、先验调用与 token 预算。执行后统计：计划遵循率、偏离类型、首个出错步骤、先验预算与实际成本之差 | 每题输出这些字段；覆盖率 <100% 时触发一次有界重规划 |
| C10 · P1 | 免训练的方法改进 | 计数类聚合改为确定性归约（`llm_query` 只输出逐条结构化标签，再用 awk/Python 汇总）；校验失败时最多重规划 1–2 次；并行 `llm_query`；窗口内路由；同文档多问题缓存（侦察结果、按题型的计划模板、按"块哈希 + 规范化子问题"缓存的子调用结果） | 每项都有开关，可以逐项消融 |
| C11 · P1 | 消融与鲁棒性脚本 | 去掉规划器；去掉子调用；用自由 ReAct 代替计划；有无重规划；有无 few-shot；跨任务迁移；把计划作为 RLM 的分解提示；在 `context.txt` 中植入指令，测试计划被劫持的比例 | 一键生成消融表 |
| C12 · P2 | SFT 数据管线 | 以前沿模型当规划器，在与评测不重叠的分布（LongBench Pro、MRCR、GraphWalks、自合成的分类聚合任务）上采样；按得分与计划合法性做拒绝采样，产出约 1K 条（RLM-Qwen3-8B 用了 1,072 条；冷启动可先用几十条，以免熵坍缩） | 数据卡注明与评测集无重叠 |
| C13 · P2 | SkyRL 训练配置 | 基于已注册的 `PecanReActAgent`/`PecanReActTrajectory`，以 `examples/run_tinker/tinker_memagent.yaml` 和 `examples/run_verl/skyrl_memory.yaml` 为模板，写"只训练规划器"的配置：最终答案奖励广播到计划，执行器冻结，另加计划合法性与覆盖率奖励和成本惩罚；长度课程 32K→128K→256K，评测到 1M；监控熵、计划长度和 `llm_query` 次数；单机 8 卡与 Tinker LoRA 各一套 | 50 步的小规模训练能跑通，且奖励上升 |

这些做法的依据如下：

- 分窗合并的参数取自 [Cao et al.](https://arxiv.org/html/2603.20432)；官方 RLM 的实现与后端见 [rlm README](https://raw.githubusercontent.com/alexzhang13/rlm/main/README.md)。
- SFT 数据规模参考 [RLM v2](https://arxiv.org/html/2512.24601v2)；冷启动规模参考 [alphaXiv](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)。
- "只训练规划器、奖励广播"参考 [AgentFlow](https://arxiv.org/abs/2510.05592)；结构合规奖励参考 [DAGent](https://arxiv.org/abs/2609.39154)。
- 子代理失控扩张的风险见 [RAO](https://arxiv.org/html/2605.06639v2)；RL 失稳的风险见 [Sandlund](https://arxiv.org/html/2610.02404)。

Claude 可以写代码、跑本地单测和小样本冒烟测试。但大规模评测与训练需要你提供 API 密钥、预算和 GPU。凡涉及对外表述的修改（README 措辞、论文主张），应在 U1、U2 定下来之后再做。

## 七、核实状态与笔记之间的冲突

本报告的结论分三类。

- **带链接的文献结论：** 均来自研究笔记中已打开核对的论文、官方博客或文档页面。只在搜索摘要里出现过的内容一律未采用。
- **〔本地〕结论：** 包括两部分。一是用户提供的代码与 README 核查：规划提示里的 trec_coarse few-shot、评测入口不符、原始结果缺失、RL 接口未训练、导入错误与写死的路径/端点。二是本报告对 git 历史日志的复算：RLM 列精确复现、另一轮 PECAN 的 0.454、配对 CI、比较题占 58%、三套计分公式，以及 `X_PLAN_WITHOUT_LLM_REACT_REASON` 同样带 trec_coarse 示例。
- **〔推断〕：** 新颖性判断（"没找到"不等于"不存在"）、128K 列与 RLM 论文为同一批题、各维度分数、预算与 GPU 估算、投稿时间、推荐的押注和止损门槛。

笔记之间、笔记与 README 之间的冲突如下。

| 项目 | 冲突或问题 | 本报告的处理 |
|---|---|---|
| RLM 是否经过同行评审 | 两份笔记打开过 NeurIPS 2026 poster 页面；另两份按 arXiv 记为预印本 | 采信 NeurIPS 2026 poster（[NeurIPS](https://neurips.cc/virtual/2026/poster/154541)） |
| RLM 的 GPT-5 OOLONG 分数 | v1 为 56.50，v3 抽取为 56.0；v3 称比基座高 28.4%，但按 44.0→56.0 算实为约 27% | 引用 v1 的 56.5 |
| RLM-Qwen3-8B 的"28.3%" | 摘要称平均、正文称中位数；按 v2 表 1 重算，中位数约 28%，均值约 170%（BrowseComp+ 从 2.0 到 14.0） | 只作"中位约 28%"引用 |
| Cao et al. 与 RAH 引用的 RLM"64.38" | 与 RLM 表 1 中 131K 上的 56.5 对不上，来源不明（Cao 的 200 题平均 536K） | 不与 RLM 论文的数字混用 |
| RAH 中的 59.22/64.38 | 一份笔记称只在搜索摘要里见过、未核实；另一份读了 RAH 原文，确认是从 Cao et al. 照抄的基线 | 采信后者 |
| MemAgent"<5% 损失" | 表中 14B 从 80.47（7K）到 71.09（3.5M），相对下降约 11.7%；其 GitHub README 写 14B <5.5%、7B 下降 11% | 引用表格原值 |
| MRCRv2 训练设定 | MGH 博客写 32K/1-needle，RLM v3 写 64K/2-needle | 两者并列 |
| harness 的训练骨干与外推倍数 | 7 月博客为 Qwen3-30B-A3B、8–32 倍；11 月论文为"Qwen3.8-27B"、2–64 倍 | 按版本分别引用 |
| λ-RLM 内部不一致 | k* = 2 与 k* = 5 并存；摘要说"最多 4.1 倍"，OOLONG-Pairs 上却是 6.2 倍 | 只引用摘要级结论 |
| Wang 复现的逐模型数字 | 一份笔记读了 arXiv HTML 表格；另两份称只在搜索摘要或聚合站见过 | 采信 HTML 表格；Kimi K2 在 S-NIAH 上的深度标注不清 |
| RAO 的数字 | 一份笔记读 HTML v2 得到 OOLONG-real 0.203→0.320；另一份称摘要无数字、未能核实 | 采信 HTML v2 |
| λ-RLM/SRLM 的表格 | 一份笔记称摘要页没有逐任务数字；另一份读了全文 HTML 表格 | 采信读过全文的笔记 |
| 厂商的 MRCR 数字 | Anthropic 报 Opus 4.6 在 1M 上为 76%/78.3%；OpenAI 表中 Opus 4.7 在 512K–1M 仅 32.2% | 视为不可比的厂商自测 |
| OOLONG 附录 | 正文称"GPT-5 表现最好"，表 3 中却是 Gemini-3-Pro 最高 | 以表格为准 |
| RLM 输入长度的口径 | arXiv v3 为约 100 倍，NeurIPS 页面为 >10 倍 | 两者并列 |
| 编号与日期不符 | 2602.23368 显示 v1 为 2025-12-19；RECAP 2611.31258 的元数据日期为 2026-10-19 | 照录，不作依据 |
| 只见于搜索摘要、未核实 | MemoryAgentBench 与 AgentFold 的 ICLR 2026、Learning When to Plan 的 NeurIPS 2026、Memory-R1 的 ACL 2026、Gemini 的 MRCR 数字（二手） | 不作为结论使用 |
| SRLM 的计分 | 非数值答案用 GPT-5-mini 判断等价，偏离官方的精确匹配 | 与官方计分的数字比较时注明 |
| benchmarks 笔记的平均口径 | 把 Pure LLM 的六长度均值（约 0.451）与 PECAN 的八长度均值（0.487）对比，口径错位 | 改为同口径：0.450 对 0.526 |
| README 自身 | "高 44%"混入了窗口外的零分；评测入口实际跑 MemoryAgentBench；PECAN 列无原始文件；根目录 `evaluation_results.json` 是按字符串相似度给部分分的非官方计分 | 见第二节 |

## 结论

2026 年这条研究线的核心问题，已经从"模型能不能用长上下文"变成两个新问题：哪种 harness 能以最低、最可预测的成本完成聚合？它能不能被训练？在这个框架下，PECAN 的计划值得做，不是因为"有计划"，而是因为计划是一个**小而离散、可静态检查、可缓存、可当作 RL 动作的对象**。这正是开放式 REPL 天生缺少的东西；RLM 一系转向训练后，最难处理的是信用分配问题，而这样的计划恰好是现成的抓手。OOLONG 每个上下文窗口配 25 道题的结构，还暗示了一个被忽视的收益：一次逐条分类，就能通过确定性归约回答同一窗口上的全部问题。在"同一份长文档被反复提问"的真实场景里，映射阶段的成本因此最多可能降低一个数量级以上〔推断〕。

最紧迫的工作并不在方法本身。团队的 git 历史里已经有一份日志，能逐长度精确复现 README 中的一列。接下来要做三件事：把每个数字都做成这样可复现，去掉 trec_coarse 专用的 few-shot，让官方 RLM 跑到它公开的校准值。几周之内就能知道，那约 8 个点的合并优势还剩多少。剩下的越多，"训练侦察规划器"就越值得押注；剩下的越少，就越应该及早转向复用与成本这条更窄、但竞争更少的路。
