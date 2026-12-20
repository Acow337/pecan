# pecan_lite

一个不依赖 SkyRL 的 PECAN 原型框架。长文档写进工作区里的 `context.txt`；规划 agent 只用 bash 侦察，再提交一份结构化计划；执行 agent 按计划调用 bash 和子模型，最后作答。也可以不用执行 agent，改由确定性解释器逐步执行计划。

只依赖 `openai` SDK；读 OOLONG 时额外需要 `datasets`，数据从本地 Hugging Face 缓存离线读取。

## 和原实现（skyrl-agent）的区别

| | 原实现 | pecan_lite |
|---|---|---|
| 依赖 | SkyRL 全套 | openai SDK（读 OOLONG 时加 datasets） |
| 计划 | 自由文本的 `bash:` / `llm_query:` 行 | 用 `submit_plan` 提交 JSON，执行前先做格式检查，逐题记录，以后可以直接当训练的动作空间 |
| 提示词 | 含 trec_coarse 专用 few-shot（会泄漏答案格式和标签） | 与任务无关，见 `prompts.py` |
| 子模型 | 单次 `llm_query` | `llm_query`，外加并行的 `llm_map`；每题有调用次数预算 |
| 汇总 | 交给 LLM | 默认交给代码：子模型逐条输出结构化标签，再用 awk、sort 计数（`--reduce llm` 可切回） |
| 执行环境 | 写死的本机路径 | 每题一个独立工作区；命令跑在沙箱里：macOS 用 sandbox-exec（禁网、禁止写工作区以外的位置），Linux 用 bubblewrap（只看得到系统目录和工作区，断网，独立的进程空间）；环境变量清空，看不到 API key；没有可用的沙箱时直接报错 |
| 计分 | 三套口径，互相矛盾 | 官方计分器的移植，外加旧口径（可复现旧 README 的 RLM 列） |
| 记录 | 文本日志 | 逐题 JSONL（分角色 token、子调用次数、耗时、成本、计划）、完整对话，以及记录设置的 manifest |

## 四种方法

- `direct`：整篇文档放进一个 prompt，超长时从中间截断，并在记录里标出截断。
- `solo`：单个 agent，工具是 bash、llm_query、llm_map 和 finish，不单独做规划。用来检验"先规划"到底有没有用。
- `pecan`：规划 agent（bash、submit_plan）先出计划，执行 agent 再按计划做。计划失败时默认退化为无计划执行，可用 `--no-plan-fallback` 关闭。
- `pecan_interp`：规划 agent 出计划；计划由解释器逐步执行，中间不调用模型；最后一次调用根据执行日志作答。用来衡量"计划本身"值多少。

## 快速开始

在仓库根目录运行。

跑测试（不联网、不花钱）：

```bash
python3 -m unittest discover -s pecan_lite/tests -t .
```

用规则模拟模型在合成文档上跑通四种方法（应全部得 1.0）：

```bash
python3 -m pecan_lite.run --mock --synthetic 3 --methods direct,solo,pecan,pecan_interp --out runs/mock
```

只看某个选题会抽到哪些 OOLONG 题，不调用模型：

```bash
python3 -m pecan_lite.run --split validation --datasets trec_coarse --lengths 8k,32k --per-cell 4 --list
```

真实运行会花钱，开跑前会先让你确认；加 `--yes` 可以跳过确认。`--model` 和 `--base-url` 默认取 `PECAN_MODEL` / `PECAN_BASE_URL`，没有时回退到 `OPENAI_MODEL` / `OPENAI_BASE_URL`。API key 默认读 `PECAN_API_KEY`，其次是 `OPENAI_API_KEY`；要读别的变量，用 `--api-key-env` 指定变量名：

```bash
python3 -m pecan_lite.run --split validation --datasets trec_coarse --lengths 8k,32k --per-cell 4 \
  --methods direct,solo,pecan --api-key-env DEEPSEEK_API_KEY --price 0.5,2 --out runs/try1
```

`--price IN,OUT[,CACHED_IN]` 是每百万 token 的美元价格，只用于计算成本，请按服务商的实际价格填写。子模型可以换成更便宜的模型（`--sub-model`，配合 `--sub-price`）。如果用的是思考型模型，子模型的 `--sub-max-tokens` 也会被思考 token 占用。

汇总与配对比较：

```bash
python3 -m pecan_lite.stats runs/try1/results.jsonl --compare pecan,solo --compare pecan,direct
python3 -m pecan_lite.stats runs/try1/results.jsonl --by answer_type
```

配对比较按上下文窗口做聚类 bootstrap，因为同一篇文档上的题目彼此相关。

## 输出（`--out` 目录）

- `manifest.json`：结果所依赖的设置，包括模型、端点、方法参数和提示词哈希，另有代码哈希与 git 状态。用同一个 `--out` 重跑时会跳过已完成的题；如果设置不同，则拒绝混入。
- `invocations.jsonl`：每次启动的命令行参数。
- `results.jsonl`：每行对应一个（题目，方法），字段有：
  - `score`（官方计分）、`score_lenient`（宽松计分）；
  - `response`、`gold`、`status`（ok / no_answer / error）；
  - `stops`（各 agent 停止的原因）、`turns`；
  - `plan`、`plan_stats`、`tool_counts`、`sub_calls`；
  - `usage`（按 planner / executor / solo / sub / finalizer / direct 分）、`tokens`、`cost`、`seconds`、`truncated`。
- `transcripts/<method>/<id>.json`：每个 agent 的完整对话。不保存文档正文。

## 计分

- `score`：移植自 OOLONG 官方计分器（abertsch72/oolong 的 `src/eval/eval_helpers.py`）。取答案里最后一个冒号之后的文本，做精确匹配，区分大小写；同分并列时只认第一个标准答案；NUMERIC 题按 0.75^|误差| 给分。和已发表的数字比较时用这个。
- `score_lenient`：本仓库旧口径（`skyrl-agent/eval_em.py` 的 `score_item`）推广到所有标签集和题型，不区分大小写，在回答里查找标签或短语。用旧的 `rlm_2_clean.log`（git 历史，`e9d36ed^`）检验：它逐题复现旧 README 的 RLM 列（0.523 / 0.399 / 0.403 / 0.300 / 0.395 / 0.280 / 0.320 / 0.380）；同一份日志用官方计分是 0.522 / 0.364 / 0.403 / 0.300 / 0.415 / 0.280 / 0.300 / 0.360。

## 代码结构

| 文件 | 内容 |
|---|---|
| `llm.py` | OpenAI 兼容客户端：原生工具调用；兼容 Qwen 风格的文本工具调用；按角色统计 token；价格 |
| `sandbox.py` | 工作区与沙箱化的 bash：首次使用先自检，超时时杀掉命令起的所有进程，输出上限 1 MB；`python -m pecan_lite.sandbox` 查看本机的沙箱状态 |
| `tools.py` | bash、llm_query、llm_map 三个工具，submit_plan 和 finish 的工具定义，子模型调用预算 |
| `agent.py` | 通用工具调用循环：步数上限、没调工具时提醒、可拒绝终止调用 |
| `plan.py` | 计划的解析、检查和渲染 |
| `prompts.py` | 全部提示词 |
| `methods.py` | 四种方法和 `Config` |
| `oolong.py` | 离线加载、按（数据集，长度）分层抽样（每格的题轮流取自各窗口）、两种计分 |
| `synth.py` | 仅从 OOLONG validation 解析记录、合成训练窗口和出题（含 `SYNTH.PAIRS`） |
| `env.py` | 单轮计划环境 `PlanEnv`、固定侦察 `recon`、子调用共享缓存 `ChatCache` |
| `headroom.py` | 上限测试：多样本 `best@k`、断点续跑、吞吐与前后缀/本地缓存命中率统计 |
| `rl.py` | 单卡 RL/RFT 工具：按窗口划分、TRL `GRPOTrainer` 奖励封装 `PlanReward`、RFT 数据导出、40GB 显存估算 |
| `preflight.py` | 跨发行版部署自检（系统/容器/GPU/依赖/沙箱/离线缓存/vLLM 端点） |
| `run.py` / `stats.py` | 命令行入口与聚类 bootstrap 统计 |
| `mock.py` | 脚本化模型、规则模拟模型、合成数据 |

## 单卡 RL 准备（按 A100 40GB）

### 1. 底座选择与显存核算

默认主选 **`Qwen/Qwen3-4B-Instruct-2507`**，轻量备选 **`Qwen/Qwen3-1.7B`**。运行 `python3 -m pecan_lite.rl estimate --vram 40` 可随时查看核算表。

选 `Qwen/Qwen3-4B-Instruct-2507` 的原因：
- **40GB 显存充裕**：4B 稠密纯文本模型，BF16 权重约 **8.0 GB**，KV 缓存约 **144 MiB / 1K token**（36 层、8 KV 头）。独立跑 vLLM（`--gpu-memory-utilization 0.85`）还剩约 **24 GB KV 缓存**，可同时承接十余个 16K 子调用并开启前缀缓存。
- **原生 256K 上下文 + 默认非思考**：`direct` 基线在 8K–256K 无需扩窗技巧；子模型分块打标默认不吐长段 `<think>`，不浪费 `sub_max_tokens` 和墙钟时间。
- **生态最稳**：标准 `Qwen3ForCausalLM` 架构，vLLM / TRL / PEFT / Unsloth 支持成熟（比混合多模态架构如 Qwen3.5 在 GRPO 权重同步上风险更低）。
- 若显存或吞吐吃紧，再切到 `Qwen/Qwen3-1.7B`（BF16 权重约 3.4 GB；注意它是混合思考模型，子调用需加 `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`）。

### 2. 依赖安装、离线数据与训练机自检

基础运行与数据准备：

```bash
pip install -r pecan_lite/requirements.txt
```

在 A100 训练机上安装推理与微调栈（先按本机 CUDA 装好 `torch`）：

```bash
pip install -r pecan_lite/requirements-train.txt
```

`oolong.py` 默认离线读取本地 Hugging Face 缓存（`HF_DATASETS_OFFLINE=1`），请把本机 `~/.cache/huggingface/datasets/oolongbench___oolong-synth` 和 `hub/datasets--oolongbench--oolong-synth` 同步到训练机，或在训练机上预先拉取同一版本缓存。

上卡后先跑一键自检（无需启动模型，兼容 Ubuntu / Debian / RHEL / Fedora / Arch 及容器）：

```bash
python3 -m pecan_lite.preflight
python3 -m unittest pecan_lite.tests.test_sandbox
```

### 3. Linux 沙箱配置（跨发行版）

训练时模型生成的 bash 命令必须跑在 `bubblewrap` 沙箱里，防止读取 HF 缓存里的金标或直连本机 vLLM 绕过预算。

- **安装 `bubblewrap`**：
  - Ubuntu / Debian：`sudo apt-get update && sudo apt-get install -y bubblewrap`
  - RHEL / Rocky / Alma / Fedora：`sudo dnf install -y bubblewrap`
  - Arch：`sudo pacman -S bubblewrap`
  - openSUSE：`sudo zypper install -y bubblewrap`
- **Ubuntu 22.04 及更早、Debian、RHEL，或以 `root` 运行**：装完通常直接可用。
- **Ubuntu 23.10+ 普通用户**（AppArmor 默认禁止普通用户建命名空间），二选一：
  - 推荐（范围最窄）：写入 `/etc/apparmor.d/bwrap` 并执行 `sudo apparmor_parser -r /etc/apparmor.d/bwrap`：
    ```text
    abi <abi/4.0>,
    include <tunables/global>
    profile bwrap /usr/bin/bwrap flags=(unconfined) {
      userns,
      include if exists <local/bwrap>
    }
    ```
  - 或临时放开：`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`。
- **老版本 Debian 普通用户**：`sudo sysctl -w kernel.unprivileged_userns_clone=1`。
- **Docker / 租用容器**：启动参数需要 `--privileged`，或同时加 `--security-opt seccomp=unconfined --security-opt apparmor=unconfined --security-opt systempaths=unconfined`（且宿主机允许 userns）。实在无法改启动参数时，只能在不含金标缓存与密钥的一次性隔离容器里用 `PECAN_SANDBOX=off`（不推荐用于带金标缓存的 RL）。

### 4. 在 A100 40GB 上起 vLLM

规划器与冻结子模型共用同一个 vLLM 实例（后续挂上 LoRA 后，规划器请求 LoRA 名称、子模型继续请求底座名称，不增加底座显存）：

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enable-lora --max-lora-rank 32 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

启动后可验证端点连通：

```bash
python3 -m pecan_lite.preflight --base-url http://127.0.0.1:8000/v1
```

### 5. 跑上限测试（T7）与解读输出

先用每格 2 题小规模冒烟并实测吞吐，再放开全量（同一 `--out` 支持随时 Ctrl-C 或卡中断后续跑）：

```bash
# 冒烟（2 数据集 x 3 长度 x 每格 2 题 = 12 题）
python3 -m pecan_lite.headroom \
  --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k --per-cell 2 \
  --budgets 4,16 --samples 16 --arms plan \
  --model Qwen/Qwen3-4B-Instruct-2507 --base-url http://127.0.0.1:8000/v1 --api-key-env none \
  --out runs/headroom_smoke --yes

# 吞吐正常后放开全量（同时可选加 --arms plan,solo 测开放臂基线）
python3 -m pecan_lite.headroom \
  --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k \
  --budgets 4,16 --samples 16 --arms plan \
  --model Qwen/Qwen3-4B-Instruct-2507 --base-url http://127.0.0.1:8000/v1 --api-key-env none \
  --out runs/headroom1 --yes
```

看 `runs/headroom1/summary.md` 重点读四处：
1. **`best@16 - pass@1`（门槛 1）**：暂定至少高出 **+0.15** 才进入 RL；若 `best@16` 本身都很低，先改 `PLAN1` 提示或执行器。
2. **`valid` / `over budget` 与 `Status of the samples`**：确认失败主要是不合法 JSON、超预算还是执行出错。
3. **`Throughput and caching`**：看每份计划的 `median s / p90 s`、本地 `ChatCache` 命中率（`local cache hit`，反映组内复用）和按角色拆分的 vLLM 前缀缓存命中率（`prefix hit`，重点看 `planner` 和 `sub`），结合 `invocations.jsonl` 里的 `wall_seconds` 重算 GRPO 单步耗时。
4. **分表（`By budget` / `By context length` / `By answer type`）**：定位哪类题型（如 `COMPARISON` / `NUMERIC`）最缺高质量计划。

### 6. 应对不确定可用时长的训练节奏（RFT 优先 → GRPO）

卡随时可能中断时，按“短轮次 + 频繁落盘 + 断点续跑”推进：

1. **导出冷启动 / RFT 数据（T9–T10）**：从已跑完的 `samples.jsonl` 中筛选“合法、没超预算、高分、优先少子调用”的计划，去重并按题型分层抽样：
   ```bash
   python3 -m pecan_lite.rl export-rft \
     --samples runs/headroom1/samples.jsonl \
     --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k \
     --max-per-pair 1 --canonical --out runs/rft_round1.jsonl
   ```
2. **迭代拒绝采样 LoRA SFT（T10）**：关掉 vLLM 单独跑 LoRA SFT（4B 在 bf16 + gradient checkpointing 下峰值约 13–16 GB），每轮只需几十分钟，天然在轮次间落盘；下一轮把新 LoRA 挂进 vLLM（`--lora-modules planner=runs/rft_r1`）重采即可。
3. **单卡 GRPO（T11）**：选 **TRL `GRPOTrainer`**（`vllm_mode="colocate"` + `vllm_enable_sleep_mode=True` + LoRA，`save_steps=25` 配合 `resume_from_checkpoint=True`；可选配 Unsloth 降显存）。使用 `pecan_lite.rl.build_plan_rows` 构建提示、`pecan_lite.rl.PlanReward` 作为 `reward_funcs`。本机可用 `--mock` 随时冒烟奖励管线：
   ```bash
   python3 -m pecan_lite.rl smoke-reward --mock --synthetic 2 --budgets 1,4 --samples 4
   ```

## 已知限制与下一步

- 沙箱支持 macOS 和 Linux。macOS 的沙箱只禁写和断网，不挡读，训练请在 Linux 上跑。Linux 上要装 bubblewrap，并允许普通用户创建命名空间，开启方法见 `python -m pecan_lite.sandbox` 的提示和 TASKS.md 的 T3。实在开不了，只能在一次性容器里设 `PECAN_SANDBOX=off` 不加沙箱运行。
- 规则模拟模型只能验证流程，不能分类真实的 OOLONG 记录。真实效果需要用真模型跑。
- 还没有：同一文档多个问题之间复用侦察和中间结果；有界重规划；执行前的成本预估；OOLONG 以外的基准，例如 BrowseComp-Plus。
