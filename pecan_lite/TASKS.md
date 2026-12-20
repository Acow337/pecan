# pecan_lite 任务清单：单卡版"计划即动作"RL

> 最后更新：2026-12-20。方向已于 2026-12-20 确认：用一张 A100，训练开源小模型写带预算的计划。
> 后续工作以本文件为准：每完成一项就勾掉，并在第十节"进展记录"里补一行。

## 一、目标与核心问题

**核心问题**：做长上下文 RL 时，策略该输出什么？一种是开放式 agent 那样逐步调用工具，另一种是一次写出一整份计划，也就是"计划即动作"。

**做法**：
- 规划器读一段固定的侦察结果，一次写出 JSON 计划；
- 解释器执行计划，冻结的子模型负责读文本块；
- 奖励：没超预算时取官方得分，否则记 0。

**核心对照**：同一底座、同一份训练数据、同等算力，比较两臂：
- 开放臂：现有的 `solo`，多轮调用 bash、llm_query、llm_map、finish；
- 计划臂：新写的单轮计划，执行方式沿用 `pecan_interp`。

**要量化的主张**：
1. 准确率不输开放臂，最好更高；
2. 成本更低、方差更小，并且硬性不超预算；
3. 延迟更低，用关键路径上串行的 LLM 轮数和墙钟时间衡量；
4. 短训长测：在 4K–32K 上训练，评测到 1M；
5. 训练更稳：看奖励曲线、熵，以及子调用数随训练的变化。

## 二、约束

- **算力**：按一张 **A100 40GB** 规划（已于 2026-12-20 确认），可用时长不连续、随时可能中断。不训练 27B 以上的模型；默认主选 **`Qwen/Qwen3-4B-Instruct-2507`**（BF16 约 8 GB、原生 256K、默认非思考、纯文本 Dense 架构稳），轻量备选 **`Qwen/Qwen3-1.7B`**。所有采样与训练步骤都要求断点续跑、高频 checkpoint，并优先走短轮次迭代 RFT（T10）再上 GRPO（T11）。
- **花钱**：付费 API、租卡、Tinker 都要先估价，征得同意后再跑。本机只用模拟模型测试。
- **下载**：OOLONG-synth 已有本地缓存。Oolong-real、MRCR v2、GraphWalks、BrowseComp-Plus 等其他数据集，下载前先征得同意。
- **数据隔离**：训练只用 OOLONG 的 **validation** 划分（trec_coarse、spam）。**test** 划分的 8 个数据集全部留作评测，不参与任何调参。
- **安全**：模型生成的 bash 必须在沙箱里跑。macOS 用 sandbox-exec，Linux 用 bubblewrap（T3）。没有可用的沙箱时默认报错；`PECAN_SANDBOX=off` 只能在一次性容器里用。
- **代码范围**：原 SkyRL 代码不动，新代码都写在 `pecan_lite/` 里。

## 三、已核实的数据事实（2026-12-20，本地缓存）

**规模与字段**
- validation 共 1,300 题、52 个上下文窗口：2 个数据集 × 13 个长度 × 每个长度 2 个窗口，每个窗口 25 题。
- 每行有两份上下文：给模型看的 `context_window_text`，和带金标的 `context_window_text_with_labels`。

**记录格式**
- 每条记录一行：`Date: Mon DD, YYYY || User: <5 位数字> || Instance: <文本> || Label: <标签>`。
- 无标签版逐行相同，只少了 ` || Label: …`。
- 32K 及以下的 24 个窗口已逐一核对：
  - 两个版本的行数一致；
  - 记录数等于表头里写的 N；
  - 实例文本里没有多余的 ` || `。
- 128K 及以下的 32 个窗口：由解析出的记录重建的文本与原文逐字一致（`synth.load_oolong` 每次加载都会检查）。

各长度的记录数（1K / 2K / 4K / 8K / 16K / 32K）：

| 数据集 | 1K | 2K | 4K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|---:|---:|
| spam | 10 | 27 | 61 | 129 | 266 | 539 |
| trec_coarse | 14 | 39 | 89 | 188 | 388 | 787 |

**validation 题型**（按 task_group 分，括号里是题数）
- counting：
  - MOST_FREQ·LABEL（36）、LEAST_FREQ·LABEL（52）
  - NUMERIC_ONE_CLASS·NUMERIC（208）
  - RELATIVE_FREQ·COMPARISON（354）
- user：
  - MOST_FREQ·USER（76）、SECOND_MOST_FREQ·USER（17）
  - RELATIVE_FREQ·USER（47），问的是"User A 和 User B 谁的某标签更多"
  - 限定用户子集的题：MOST·LABEL（47）、LEAST·LABEL（47）、NUMERIC（50）、COMPARISON（68）
- timeline：
  - 限定时间子集（某个月份或某个日期区间）的题：MOST·LABEL（47）、LEAST·LABEL（48）、NUMERIC（69）、COMPARISON（41）
  - 某日期前后对比的 COMPARISON（35）
  - MOST_FREQ·DATE（11）、SECOND_MOST_FREQ·DATE（3）
  - REPRESENTED_N_TIMES·NUMERIC（26）
  - 按月统计的 NUMERIC（13），其中 MOST_FREQ 4 题、RELATIVE_FREQ 9 题
  - MONTH_YEAR（5）

**现有代码中与后续相关的事实**
- 子调用的模板把文本放在前、问题放在后（`prompts.SUB_USER`），对 vLLM 的前缀缓存友好。
- `methods.interpret` 原先把每一步的异常都写成 `ERROR:` 文本，分不出是超预算还是其他错误。T2 已拆出 `run_steps`，返回结构化结果。
- `sandbox.py` 原先在 Linux 上不加沙箱，直接执行命令。T3 已改为 bubblewrap。

## 四、阶段 0：本机就能做，不花钱（第 1–2 周）

- [x] **T1 训练任务生成器** `pecan_lite/synth.py`（2026-12-20 完成，结果见本项末尾）
  - 从 validation 的带标签上下文解析出记录（日期、用户、实例、标签），按数据集建立记录池，实例去重。
  - 准备上下文，两种来源：
    - 直接用现有的 24 个 32K 及以下窗口，在上面出新题；
    - 按目标长度重新拼窗口：随机抽实例，用户 ID 按 Zipf 分布分配（让"哪个用户最多"这类题有意义），日期在区间内随机。表头、表尾沿用原数据集的模板，只把 N 换成新的记录数。
  - 出题：金标由记录精确算出；题面和答案格式照搬 OOLONG，这样可以直接用官方计分。
    - 照搬的题型：MOST/LEAST/SECOND_MOST·LABEL、NUMERIC_ONE_CLASS、RELATIVE_FREQ·COMPARISON、MOST_FREQ·USER、RELATIVE_FREQ·USER，以及按用户子集、月份、日期区间过滤的版本；
    - 新增题型，用来练"用代码汇总"：同时有标签 A 和 B 的用户数（OOLONG-Pairs 式）、某用户某标签的条数、某年某标签的条数。
  - 有并列答案的题不出，保证金标唯一。
  - **验收**：
    - 在 32K 及以下的窗口上，用解析出的记录重算 OOLONG 原题，支持的题型与官方金标 100% 一致；不一致的逐条列出原因。
    - 同一种子生成的结果完全可复现。
  - **结果**：
    - **验收通过**：
      - 32K 及以下共 600 题（128K 及以下共 800 题），用记录重算，除 2 题外与官方金标完全一致，并列答案的顺序也一致。
      - `render` 能逐字复现每道原题的题面。
      - 同一种子两次生成完全相同；增加长度或数据集，已有窗口不变。
    - **2 道数据错误**：
      - 都在 spam 4K 窗口上，问"恰好出现 1 次的日期有几个"。
      - 窗口里实际是 59 和 55，金标写的是 49 和 47。
      - 换成"月-日"或"年-月"口径也对不上，已记入 `KNOWN_GOLD_ERRORS`。
    - **重算时确认的口径**：
      - 前后对比题比的是该标签在前后两段里的**占比**，不是条数。
      - 不带子集的 LABEL 题列出全部标签，没出现的标签算 0 条；带子集的只列子集里出现的标签。
      - "月"指具体某年的某个月。
    - **与原计划的出入：用户分布不是 Zipf**：
      - 实测约 20% 的记录属于只有 1 条记录的用户，其余属于每人约 8 条（近似泊松）的用户。最多的用户有 12–19 条，与窗口长度无关。
      - 标签、日期都与用户无关，记录顺序随机。
      - 生成器按实测分布分配用户；标签占比用浓度 4–20 的对称 Dirichlet；同一标签的实例用完一轮才重复。
      - 生成窗口的这几项统计都落在 OOLONG 的范围内；spam 的标签占比略宽，是有意的。
    - **新增题型**：
      - 同时有标签 A 和 B 的用户数，记为 `SYNTH.PAIRS`。
      - "某用户某标签的条数"就是 OOLONG 自己的用户子集 NUMERIC 题。
      - "某年某标签的条数"用整年的日期区间子集出题，沿用 OOLONG 原话。
      - 另加了 SECOND_MOST_FREQ·LABEL（只在 trec_coarse 上出）。
    - **用法**：
      - `python -m pecan_lite.synth verify|show|make`。
      - `make` 输出 `windows.jsonl`、`questions.jsonl`、`manifest.json`，用 `synth.load_saved` 读回。
      - 试跑：4K–32K 各 10 个新窗口，加 24 个原窗口，每窗 10 题，共 1,040 题，用时 2.6 秒。
      - 答案类型：NUMERIC 40%、COMPARISON 27%、LABEL 19%、USER 11%、MONTH_YEAR 2%、DATE 不到 1%。DATE 少，是因为 32K 以内"出现最多的日期"大多并列，按规则跳过。
    - **`format_answer`**：
      - 按题目要求的格式写答案；官方计分对原题和生成题的金标都给满分。
      - T5 的模拟模型和 T9 的冷启动数据会用到。
    - **测试**：`tests/test_synth.py` 新增 23 个，其中 17 个不依赖数据缓存；全部 69 个测试通过。

- [x] **T2 单轮计划环境** `pecan_lite/env.py`（2026-12-20 完成，结果见本项末尾）
  - **固定侦察**：确定性地生成一段不超过 3,000 字符的摘要，包括：
    - 字符数、行数；
    - 开头若干行、中间均匀抽样的若干行、末尾几行；
    - 最常见的行形状，以及这类行所在的行号范围。
  - **规划提示**：新增 `PLAN1_SYSTEM` 和 `PLAN1_USER`，与具体任务无关。内容包括三类步骤、JSON 格式和预算。预算写进输入，并说明"超预算的计划会被叫停、记 0 分"。
  - **提取计划**：先去掉 `<think>…</think>` 和代码围栏，再取最后一个完整的 JSON 对象，交给 `plan.parse_plan`。
  - **执行**：
    - 每次 rollout 新建一个工作区；
    - 用 `CallBudget(budget)` 硬性限额；
    - 执行完后，沿用 finalizer，由冻结的子模型根据日志作答；
    - 从 `methods.interpret` 拆出 `run_steps`，返回每一步的观察、异常类型、是否调用了 LLM；`interpret` 的日志格式保持不变。
  - **奖励**：计划合法且没超预算时取官方得分，否则记 0。
  - **每次 rollout 记录**：
    - status：ok / no_json / invalid_plan / budget_exceeded / exec_error / no_answer；
    - 官方得分和宽松得分；
    - 子调用数，分两种：逻辑次数计入预算，实际次数只算缓存未命中；
    - token、关键路径上的 LLM 轮数、墙钟秒数、计划统计。
  - **子调用缓存** `CachedChat`：
    - 键为（模型、消息、max_tokens），只在 temperature=0 时启用；
    - 同一时刻的相同请求只发一次；
    - 命中缓存不计实际 token，但照样计入预算。
  - **验收**：在模拟模型下，
    - 正确的计划得 1.0；
    - 坏 JSON、非法步骤、超预算三种情况都得 0，且 status 正确；
    - 同组重复 rollout 能看到缓存命中；
    - 轮数计算有单元测试。
  - **结果**：
    - **验收通过**（模拟模型，合成文档）：
      - 正确的计划得 1.0。
      - 坏 JSON、非法步骤、超预算分别得到 no_json、invalid_plan、budget_exceeded，奖励都是 0，且都不调用 finalizer。
      - 同一题重复 rollout：第二次实际子调用为 0，缓存命中 4 次（3 次子调用加 1 次 finalizer）。
      - 同一文档换一道题：3 次子调用全部命中缓存。
      - 8 个 rollout 并行：一共只发出 3 次实际子调用。
      - 轮数：`llm_rounds` 有单元测试；标准计划是 3 轮（规划器、一次 llm_map、finalizer）。
    - **真实窗口冒烟测试**（4K、32K 生成窗口）：
      - 9 道"哪个用户最多"，一个 bash 步骤就全部答对：0 次子调用，2 轮。
      - 32K 的打标计划需要 3 次调用：预算 1、2 时被叫停，预算 3 时正常跑完。
    - **规划器看到的输入**：
      - 系统提示 2,463 字符，与预算和题目都无关，每次 rollout 完全相同。
      - 用户消息依次是侦察摘要、题目、预算。同一文档的不同题目共享前缀，便于 vLLM 前缀缓存。
      - 侦察摘要包括：字符数、行数；最常见的三种行开头及其行号范围、平均和最大长度；首、中、尾的非空行。行号与 `grep -n`、`sed -n` 一致。
      - 表头行最多显示 400 字符，所以标签集合能完整显示。spam 32K 窗口连题目在内是 3,132 字符。
    - **用法**：
      - 训练时由训练框架自己生成规划器的回复，交给 `PlanEnv.evaluate(item, budget, completion)` 执行并打分。
      - `PlanEnv.rollout(item, budget, planner)` 会顺带调用规划器，用于评测和测试。
      - `PlanEnv.messages(item, budget)` 给出规划器的提示。
    - **与原计划的出入**：
      - 多一个 status `error`：子模型或 finalizer 的接口出错时使用。这与计划好坏无关，训练时应丢弃或重试，不能按 0 分训练。
      - exec_error 除了异常，也包括 bash 超时和非零退出码。后面的步骤照常执行，奖励仍取得分。
      - 计划超过 20 步算 invalid_plan，可用 `plan_max_steps` 调整。
      - finalizer 也走缓存。
      - 轮数按结构计算：一次 llm_map 不管多少个文件都只算 1 轮，不考虑 `map_workers` 造成的分批。墙钟秒数另外记录。
    - **代码改动**：
      - `methods.py` 拆出 `StepResult`、`run_steps`、`render_log`、`finalize`；`interpret` 和 `pecan_interp` 的行为不变。
      - `tools.py` 加了 `Toolbox.run_bash`，返回退出码。
      - `prompts.py` 加了 `PLAN1_SYSTEM` 和 `PLAN1_USER`。
    - **测试**：`tests/test_env.py` 新增 25 个；全部 94 个测试通过。
    - **注意**：T2 完成时 Linux 上还没有沙箱，T3 已补上。

- [x] **T3 Linux 沙箱**（2026-12-20 完成，结果见本项末尾；训练机上的复核放在 T7 开头）
  - `sandbox.py` 在 Linux 上改用 bubblewrap：根目录只读、工作区可写、私有 /tmp、断网、独立的 PID 命名空间，父进程退出时一并结束。
  - 首次使用先自检。bwrap 不可用时明确报警，并建议放进容器里跑。
  - **验收**：
    - 本机测试命令拼装是否正确；
    - 在你的 Linux 机器上跑 `test_sandbox`，确认写工作区以外的位置会失败、联网会失败。
  - **结果**：
    - **做法**：
      - Linux 上用 bubblewrap。命令能看到三类目录：
        - 系统目录（/usr、/etc 等），只读；
        - 运行本程序的 Python，只读；
        - 工作区，可写。
      - 另有私有的 /tmp、/proc、/dev。家目录、数据集缓存（里面有金标）、项目目录都看不到。
      - 网络只剩沙箱自己的回环接口，等于断网。
      - 独立的 PID 命名空间，看不到别的进程，也看不到它们的环境变量。
      - 清空全部 capabilities，并设 no_new_privs。
      - 启动它的进程退出时，沙箱一并结束。
    - **比原计划"根目录只读"更严**：
      - 只读挂载整个根目录的话，模型能读到 HF 缓存里的金标，RL 有可能学会去读答案。
      - 还能连上 /run 下的 Unix socket，例如 docker.sock。只读挂载挡不住连接 socket。
      - 以 root 运行时，bwrap 默认保留 root 的全部 capabilities，所以显式加了 `--cap-drop ALL`。
    - **自检**：每个进程第一次用沙箱时，在沙箱里跑一个探针，逐项检查：
      - 能写工作区；
      - 不能写 /usr；
      - 看不到工作区以外的文件；
      - net、pid、mnt 三个命名空间都与本进程不同；
      - CapPrm、CapEff 为 0，NoNewPrivs 为 1。
      - 任何一项不满足，都算沙箱不可用。
    - **没有沙箱时默认报错**（与原计划"报警"不同）：
      - `Workspace`、`PlanEnv`、`run.py` 都会抛出 `SandboxUnavailable`，写明原因和修法。
      - `PlanEnv` 在构造时就检查，不会等到每个 rollout 都记成 error。
      - 只有确认是在一次性容器里，才设 `PECAN_SANDBOX=off` 不加沙箱运行。这时每个进程会警告一次。
    - **在 colima 虚拟机上实测**：虚拟机是 Ubuntu 24.04、内核 6.8、bubblewrap 0.9.0；容器是 Debian 13、bubblewrap 0.12.0。

      | 环境 | 结果 |
      |---|---|
      | 普通用户，默认设置 | bwrap 失败（AppArmor 不让普通用户建命名空间）；自检报错，并给出修法 |
      | 普通用户，给 bwrap 加 AppArmor 配置 | 24 个沙箱测试全过 |
      | 普通用户，用 sysctl 放开限制 | 自检通过 |
      | root | 24 个沙箱测试全过。跑全部测试时只有 4 个没过，原因是虚拟机的系统 Python 没装 openai 和 python-dateutil，与沙箱无关 |
      | 默认 Docker 容器 | bwrap 失败，自检报错；设 `PECAN_SANDBOX=off` 后测试全过 |
      | 容器加三个 `--security-opt` | 宿主机的限制开着时仍然失败；宿主机放开后，root 和普通用户都全过 |
      | `--privileged` 容器 | 全过 |

      验证后已全部恢复：AppArmor 配置已删，sysctl 已改回 1，测试镜像已删，虚拟机已停。虚拟机里留着 bubblewrap（约 50 KB）。
    - **训练机上怎么开**：
      - Ubuntu 22.04 及更早、Debian、RHEL，不论普通用户还是 root：装上 bubblewrap 就行。
      - root：直接可用。
      - Ubuntu 23.10 及以后的普通用户：需要 sudo 二选一。
        - 加下面这个 AppArmor 配置，只放开 bwrap，范围最窄。写入 `/etc/apparmor.d/bwrap`，然后运行 `sudo apparmor_parser -r /etc/apparmor.d/bwrap`：
          ```
          abi <abi/4.0>,
          include <tunables/global>
          profile bwrap /usr/bin/bwrap flags=(unconfined) {
            userns,
            include if exists <local/bwrap>
          }
          ```
        - 或者运行 `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`。
      - 租来的 Docker 容器：
        - 需要 `--privileged`，或者三个 `--security-opt`，同时宿主机允许普通用户建命名空间。
        - 平台不让改启动参数的话，只能设 `PECAN_SANDBOX=off`。这样模型能读到容器里的一切（包括 HF 缓存里的金标），能联网，也能直接调 vLLM 绕过预算。
        - 真遇到这种情况，再考虑用 Landlock 做一个不需要命名空间的后备方案。
    - **开销**：每条命令多花约 1.3 ms（2.1 ms 对 0.8 ms），可以忽略。
    - **其他改动**：
      - Linux 上命令的语言环境改为 C.UTF-8。服务器上常常没有 en_US.UTF-8，缺了它 bash 会在每条输出前加一行警告。
      - Linux 上 PATH 末尾加上运行本程序的 Python 所在的目录。这样系统没有 python3 时，计划里的 python3 也能用。
      - 命令超时被杀后，最多再等 5 秒收集输出，防止脱离进程组的进程卡住整个 rollout。
      - 修了 `oolong.score_official`：以前缺 python-dateutil 时，日期题会悄悄记 0 分；现在直接报错。训练机上要装 python-dateutil。
      - 新增 `python -m pecan_lite.sandbox`，查看本机的沙箱状态。
    - **测试**：`tests/test_sandbox.py` 从 8 个增加到 24 个，其中 6 个只在 Linux 上跑；本机全部 110 个测试通过。

- [x] **T4 上限测试脚本** `pecan_lite/headroom.py`（2026-12-20 完成，结果见本项末尾）
  - 对每个（题目，预算）组合，用同一提示采样 N 份计划（默认 16 份，temperature 1.0），逐份执行并打分。
  - 汇总以下指标，并按长度、预算、题型分表：
    - pass@1，即平均得分；
    - k = 1/2/4/8/16 时的期望最高分，用全部 N 个样本精确计算；
    - 计划合法率、超预算率；
    - 子调用数、LLM 轮数、token。
  - 可选 `--arms plan,solo`：开放臂用 `solo` 在同样的温度和预算下采样 N 次，与计划臂对比。
  - 输出 `samples.jsonl` 和汇总表。沿用 `run.py` 的确认机制（真实调用需要加 `--yes`），并支持 `--mock`。
  - **验收**：期望最高分的公式与暴力枚举结果一致；`--mock` 能跑通。
  - **结果**：
    - **用法**：
      ```bash
      # 不调任何模型
      python -m pecan_lite.headroom --mock --synthetic 3 --budgets 2,4 --samples 8 --arms plan,solo
      # T7：本机 vLLM，MODEL 换成它提供的模型名
      python -m pecan_lite.headroom --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k \
          --budgets 4,16 --samples 16 --model MODEL --base-url http://localhost:8000/v1 --api-key-env none \
          --out runs/headroom1
      ```
    - **采样方式**：
      - 只有被采样的模型用 `--temperature`（默认 1.0）。计划臂里它是规划器，`solo` 臂里它是 agent。
      - 子模型和 finalizer 固定用 temperature 0，并共用缓存。
      - 因此同一题的 N 个样本只在计划上不同；同一块文本，子模型每次的回答都一样。best@k 衡量的正是规划器这一层的提升空间。
      - 规划器和冻结模型可以分开指定：`--planner-model`、`--sub-model`、`--finalizer-model`；`--planner-extra-body` 只加在规划器的请求上。
    - **指标**：
      - best@k 是从 N 个样本里不放回抽 k 个时最高分的期望，按排序后的组合数公式精确计算。
      - 奖励只有 0 和 1 时，best@k 就是 Chen et al. (2021) 的无偏 pass@k。
      - NUMERIC 题有部分分，这时 best@k 是 k 个样本中最高分的期望。
      - 汇总表先按（题目，预算）对求平均，再分别按预算、长度和题型分表，最后附各状态的占比。
      - 每个样本记下子调用数、关键路径上的 LLM 轮数、token 和耗时。token 只算实际花掉的，命中缓存不计；被采样模型自己写的 token 单独列一列。
    - **输出**（都在 `--out` 下）：
      - `manifest.json`；
      - `invocations.jsonl`；
      - `samples.jsonl`：每个样本一行，含规划器原文、计划、状态和奖励；
      - `errors.jsonl`：接口故障的样本，下次运行时重跑；
      - `summary.md`。
    - **续跑**：
      - 对同一个 `--out` 再跑一次，只补缺少的样本，包括失败的那些；也可以加大 `--samples`。
      - 模型、温度、提示词或环境设置变了，就拒绝续跑，要求换一个 `--out`。
      - `--summary-only` 只重新生成汇总。
    - **模拟规划器**（属于 T5）：见 T5 的结果。
    - **顺带改动**：
      - `run.py` 拆出 `add_question_args` 和 `add_config_args`，两个脚本共用。
      - 新增 `--generated DIR`，读取 `synth make` 的输出。`--datasets trec_coarse` 也能选中名为 `synth/trec_coarse` 的生成题。
    - **模拟跑的数字**（3 篇合成文档，预算 2 和 4，每题 8 个样本）：
      - 计划臂：pass@1 0.65，best@8 1.00。
      - `solo`：0.50，没有方差，因为模拟 agent 不随温度变化。
      - 这些数字只说明管线跑通了，与真实模型无关。
    - **测试**：
      - 新增 `tests/test_headroom.py`，共 15 个，覆盖：
        - 期望最高分分别对照暴力枚举和无偏 pass@k 公式；
        - 汇总表；
        - 模拟规划器的四种错误；
        - 命令行：分几次续跑与一次跑完结果逐条一致；设置变了会被拒绝；temperature 0 时没有提升空间；
        - 从生成器到环境再到上限测试的端到端测试。
      - 本机全部 125 个测试通过，其中 6 个 Linux 专用测试跳过。

- [x] **T5 模拟模型与测试**（2026-12-20 随 T4 完成）
  - `HeuristicChat` 支持 `PLAN1`：根据侦察结果里的行数和预算算出块大小，输出 JSON 计划。
  - 新增 `test_synth`、`test_env`、`test_headroom`。依赖本地 OOLONG 缓存的测试，在缓存缺失时跳过。（`test_synth`、`test_env` 已随 T1、T2 完成。）
  - **验收**：全部测试通过；在 `--mock` 下，从生成器到环境再到上限测试，端到端跑通。
  - **结果**：
    - **`HeuristicChat` 的 PLAN1 支持**：
      - 从侦察结果读记录行数，从用户消息读预算，按预算切块，块大小不超过提示里的上限。
      - 预算覆盖不了全部记录时，改用 awk 按关键词计数，不调子模型。
      - temperature 为 0 时，每个预算都给出得满分的计划。
      - temperature 大于 0 时，调用次数随机取。另以 0.4 × 温度（最高 0.8）的概率犯四种错之一：块切得太小导致超预算、写散文不写 JSON、用了未知的步骤类型、漏掉五分之一的记录。
      - 每个样本按自己的标签播种，所以分几次跑和一次跑完，得到的样本完全相同。
    - **端到端**：`test_headroom.FromGeneratedQuestions` 先用 `synth make` 生成 2 个 4K 窗口、8 道题，再在 `--mock` 下跑上限测试。缺 OOLONG 缓存时跳过。

- [x] **T6 文档与上卡前工程准备**（2026-12-20 完成，结果见本项末尾）
  - 在 `pecan_lite/README.md` 里加一节"单卡 RL 准备（按 A100 40GB）"，补全底座选择与显存核算、依赖安装、跨发行版 Linux 沙箱配置、起 vLLM 命令、跑上限测试命令、输出解读和面向中断场景的 RFT→GRPO 节奏；文件表补上 `synth.py`、`env.py`、`headroom.py`、`rl.py`、`preflight.py`。
  - **结果**：
    - 补齐 `headroom.py` 的 `Throughput and caching` 汇总表（每臂 mean/median/p90 秒数、逻辑/物理子调用数、本地 `ChatCache` 命中率、总前缀缓存命中率，以及按角色拆分的 `planner`/`sub`/`finalizer`/`solo` 前缀缓存命中率）和 `invocations.jsonl` 墙钟耗时记录，直接服务 T7 吞吐估算。
    - 新增 `pecan_lite/rl.py` 与 `tests/test_rl.py`：包含 40GB/80GB 显存核算（`estimate`）、不泄漏窗口的 `split_by_window`、TRL 兼容提示构建器 `build_plan_rows` 与奖励函数适配器 `PlanReward`（并行执行、共享 `ChatCache`、接口错误返回 `None` 掩码、逐条 JSONL 留痕），以及从 `samples.jsonl` 去重择优导出 SFT 数据的 `export-rft`（直接服务 T8–T11）。
    - 新增 `pecan_lite/preflight.py` 与 `tests/test_preflight.py`：跨发行版（Ubuntu/Debian/RHEL/Fedora/Arch/容器）一键环境自检（系统、依赖、GPU、沙箱与对应修法、shell 工具、离线 OOLONG 缓存、可选 vLLM 端点探测）。
    - 新增 `pecan_lite/requirements.txt` 与 `pecan_lite/requirements-train.txt`。

## 五、阶段 0.5：在你的 A100 40GB 上跑（不花 API 钱）

- [ ] **T7 上限测试，同时实测吞吐**
  - 开跑前先在训练机上运行 `python -m pecan_lite.preflight` 和 `python -m unittest pecan_lite.tests.test_sandbox`，两者都通过才能继续。这也是 T3 在训练机上的验收。
  - 用 **`Qwen/Qwen3-4B-Instruct-2507`** 起 vLLM（备选 `Qwen/Qwen3-1.7B`），开启前缀缓存（`--enable-prefix-caching --max-model-len 32768 --gpu-memory-utilization 0.85`）。
  - 跑 T4 的配置（命令见 `pecan_lite/README.md`）：
    - 数据：validation 的 trec_coarse 和 spam，8K–32K；
    - 每题 16 个样本，预算取 4 和 16；同一 `--out` 支持随时中断续跑。
    - 先用 `--per-cell 2` 冒烟确认吞吐，再放开全量。
  - 从 `summary.md` 的 `Throughput and caching` 表与 `invocations.jsonl` 读取：每份计划的执行耗时（median/p90）、物理子调用吞吐、本地缓存与 vLLM 前缀缓存命中率，重新估算 GRPO 每一步耗时。
  - **门槛 1**：
    - pass@16 要明显高于 pass@1，才说明 RL 有提升空间。暂定至少高出 15 个百分点，看到数据后再定。
    - 读 `summary.md` 中的 `best@16 - pass@1` 一列。NUMERIC 题有部分分，这一列是期望最高分的提升，不完全等于 pass@k。
    - 如果连 pass@16 都很低，先改计划语言和执行器，不进入训练。

## 六、阶段 1：训练（第 3–6 周，A100 40GB）

- [ ] **T8 选训练框架与接入（框架调研与计划臂奖励适配已于 2026-12-20 离线完成，待上卡跑通训练脚本）**
  - **调研结论（单卡 A100 40GB）**：
    - **主选 TRL `GRPOTrainer`（`vllm_mode="colocate"` + `vllm_enable_sleep_mode=True` + PEFT LoRA）**：支持单卡显存共享（反向传播时 vLLM sleep 卸载，4B LoRA 峰值约 13–16 GB）、原生支持 `reward_funcs`（已封装为 `pecan_lite.rl.PlanReward`）、支持 `None` 掩码跳过接口故障样本、支持 `rollout_func` 对接开放臂多轮交互，且 `save_steps` 断点续训对不连续卡时长友好。
    - **可选加速 Unsloth**：若 40GB 上想进一步压显存或提速，可直接用 Unsloth 包装同一 `PlanReward` 与 TRL `GRPOTrainer`/`SFTTrainer`。
    - **排除 SkyRL**：面向多卡/多机 Ray+FSDP 集群，单卡 40GB 开销和复杂度不划算。
  - 上卡后待做：补一个轻量训练入口脚本（分别跑 T10 `SFTTrainer` 和 T11 `GRPOTrainer`），并在单卡上核实当前安装的 `trl`/`vllm`/`transformers` 版本组合的 LoRA 权重同步无报错。
- [ ] **T9 冷启动数据**
  - 用 `python -m pecan_lite.rl export-rft` 从 T7 的 `samples.jsonl` 筛选合法、没超预算且答对的计划（优先少子调用/少轮数、去重并按题型分层抽样）。
  - 不够的话，用更强的模型生成，比如 DeepSeek。**这一步花钱，先估价并征得同意。**
  - 几十到几百条就够；条数太多容易导致熵坍缩。
- [ ] **T10 拒绝采样微调（优先推进，适配不连续卡时长）**
  - 用 `pecan_lite.rl.split_by_window` 先划出不泄漏窗口的内部留出验证集。
  - 每一轮：vLLM（挂载上轮 LoRA）采样 → 执行 → `rl.py export-rft` 筛选 → 关 vLLM 单独做 LoRA SFT（4B 峰值约 13–16 GB，短轮次天然落盘、不怕中断）。
  - 迭代 3–5 轮，每轮在留出的 validation 窗口子集上打分。
- [ ] **T11 计划臂 GRPO**
  - 用 `pecan_lite.rl.build_plan_rows` 为每道题随机采样预算（4K–32K），以 `pecan_lite.rl.PlanReward` 对接 TRL `GRPOTrainer`（`vllm_mode="colocate"` + `vllm_enable_sleep_mode=True` + LoRA，`save_steps=25` + `resume_from_checkpoint=True` 应对中断）。
  - 监控：奖励、熵、计划长度、子调用数、超预算率、缓存命中率。
  - 先跑 1 个种子，有余力再加 1 个。
- [ ] **T12 开放臂用同一配方训练**
  - `solo` 是多轮的，需要支持多轮 rollout 的训练器。
  - 算力不够时，至少做与 T10 同等的拒绝采样微调，保证对照公平。
- [ ] **T13 留出评测（门槛 2，约在第 6 周）**
  - 评测集：OOLONG test 划分，128K–1M。
  - 如果计划臂准确率不输开放臂、成本至少低 3 倍、延迟也更低，就进入阶段 2。
  - 如果准确率明显更差，成本优势又不到 2 倍，就改写成效率方向的论文，或者只出技术报告。

## 七、阶段 2：补全论文（通过门槛 2 之后）

- [ ] **T14 完整评测**
  - OOLONG test 的 8 个数据集，8K–1M；
  - Oolong-real、OOLONG-Pairs（**下载需要征得同意**）；
  - 可选：MRCR v2、GraphWalks、BrowseComp-Plus 的子集。
- [ ] **T15 基线**
  - 同底座下：直接读全文、官方 RLM、mini-swe-agent 式的 bash 代理、λ-RLM。
  - 前沿模型只引用已发表的数字，或者在小子集上跑。
- [ ] **T16 统计与图表**
  - 按窗口聚类的配对 bootstrap 置信区间（`stats.py` 已支持）；
  - 成本分布（中位数、p90、最大值）、预算遵守率、关键路径轮数；
  - 成本–准确率的 Pareto 图、长度外推曲线、训练曲线。
- [ ] **T17 有界重规划**：最多 2–3 轮"计划 → 看结果 → 再计划"。
- [ ] **T18 同一文档多题复用**：同一窗口的多道题共享逐条标签，报告摊薄后的单题成本。
- [ ] **T19 换用更强的子模型评测**：训练时用 4B 子模型，评测时换成 DeepSeek，检验计划能否迁移。**这一步花钱，先估价并征得同意。**
- [ ] **T20 放大实验（可选）**：结果站住之后，租几天多卡，训练一个更大的规划器。**需要你决定预算。**
- [ ] **T21 写论文**：先以 workshop 或 ACL 系列会议为目标；做了放大实验，再考虑 NeurIPS 2027。

## 八、需要你决定或提供的事项

| 编号 | 事项 | 状态 / 影响 |
|---|---|---|
| Q1 | A100 显存 | **已定：先按 40GB 算**；主选 `Qwen/Qwen3-4B-Instruct-2507`，备选 `Qwen/Qwen3-1.7B` |
| Q2 | 卡的可用时长 | **已定：不连续、不确定**；全程支持断点续跑，优先走短轮次迭代 RFT（T10），GRPO 高频存盘 |
| Q3 | 训练机系统与容器权限 | **待上机确认**；已准备好跨发行版 `preflight.py` 与各发行版 `bwrap` 配置文档；若遇受限容器再评估 Landlock 后备方案 |
| Q4 | API 预算（冷启动数据、强子模型评测） | 待定（进入 T9 / T19 前确认） |
| Q5 | 以后是否愿意花钱租卡做放大实验 | 待定（通过门槛 2 后确认 T20 和投稿目标） |

## 九、明确不做的事

- 不再追查 README 里 0.487 的来源。旧结果只当试点，不在论文里引用。
- 不把免训练的前沿 API 对比当作主结果。
- 不再以"首个约束 RLM""可解释""安全"作为卖点。
- 不改原 SkyRL 代码。

## 十、进展记录

- 2026-12-20：方向确认为单卡版"计划即动作 + 预算条件化 RL"；核实了 OOLONG validation 的数据结构（见第三节）；建立本清单。
- 2026-12-20：完成 T1。重算 OOLONG 原题，除 2 道数据错误外全部对上；用户分配改为按实测分布；生成器和 23 个测试就位。
- 2026-12-20：完成 T2。单轮计划环境、固定侦察、子调用缓存和 25 个测试就位；在真实窗口上做了冒烟测试；新增 status `error`，用于标记接口故障。
- 2026-12-20：完成 T3。Linux 改用 bubblewrap，在 colima 的 Ubuntu 24.04 上实测了普通用户、root 和三种容器配置；没有可用的沙箱时默认报错；顺手修了缺 dateutil 时日期题悄悄记 0 分的问题。
- 2026-12-20：完成 T4 和 T5。上限测试脚本 `headroom.py` 就位，包括精确的 best@k、续跑和计划臂与开放臂的对比；模拟规划器支持 PLAN1，并会犯四种典型错误；`run.py` 新增 `--generated`；测试共 125 个。
- 2026-12-20：完成 T6 及上卡前全部本机工程准备。确认按 A100 40GB + 不确定可用时长规划，主选 `Qwen/Qwen3-4B-Instruct-2507`（备选 `Qwen/Qwen3-1.7B`），单卡训练框架主选 TRL `GRPOTrainer`（colocate + sleep mode + LoRA）；`headroom.py` 补齐吞吐与本地/前缀缓存命中率汇总；新增 `rl.py`（窗口划分、TRL 奖励适配器 `PlanReward`、RFT 导出、显存核算）、`preflight.py`（跨发行版自检）、`requirements.txt` / `requirements-train.txt`；更新 `pecan_lite/README.md`；本机全部 137 个测试通过（6 个 Linux 专用跳过）。
