# Memory agents, context folding/compaction, and RL training for long-input & long-horizon LLM agents (Jan 2025 – Dec 2026)

Conventions used below: **[PR]** = peer-reviewed / accepted at a venue, as stated in the arXiv comment or journal-ref field or the official repo. **[PP]** = preprint, tech report, blog or docs. Authors, dates and venue fields for arXiv papers were checked against the arXiv API record. Numbers are as the authors report them unless marked "(my arithmetic)". Numbers from different papers are usually **not** directly comparable, because subsets, metrics, sample sizes and backbones differ. "Target system" means the unpublished prototype in this repo: a two-stage planner→executor over a file, with bash and `llm_query`, prompting-only, built on SkyRL. Its own numbers come from the local [README](/Users/yuzhoujin/Desktop/dev/pecan/README.md).

## 1. MemAgent, Mem-α, MEM1, Memory-R1, QwenLong-L1/L1.5, LoongRL and their successors: method, training recipe, benchmark results, max input length

### Takeaway
- **Dominant trained-memory paradigm.** Read the input in chunks, overwrite a bounded memory, and run RL on the final answer. The line runs MemAgent → Mem-α, ReMemR1, MemReread, InfoMem, UMA, Mem-T, AiO-Mem and Memory-R2.
- **MemAgent is still the headline result.** It is an ICLR 2026 Oral: about 71–72% on RULER-HotpotQA at 3.5M tokens with a 7B/14B model.
- **MemAgent generalizes poorly outside its training distribution.** It averages 0.198 on MemoryAgentBench in a third-party evaluation.
- **2026 successors mostly change credit assignment.** They add dense/process rewards, information-gain rewards, local re-rollouts and rereading, not new architectures.
- **The parallel "native long-context RL" line** (QwenLong-L1 → L1.5, LoongRL) trains single-pass reasoning and adds a memory-agent mode only beyond the context window. QwenLong-L1.5 uses a 256K single pass and memory mode for 1M–4M+ tokens.

### Cited Findings

**MemAgent**
- *Paper:* "MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent".
- *Authors:* Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, Hao Zhou. GitHub org: BytedTsinghua-SIA.
- *arXiv / dates / venue:* arXiv 2507.02259, v1 2025-07-03, v2 2026-07-29. **[PR] ICLR 2026, Oral.** — [arXiv](https://arxiv.org/abs/2507.02259); [GitHub](https://github.com/BytedTsinghua-SIA/MemAgent)
- **Method.** Reads chunk by chunk and overwrites a fixed-size memory after each chunk; a final conversation answers from memory alone.
  - Chunk 5,000 tokens; memory 1,024 tokens.
  - 8K window split as 1,024 query + 5,000 chunk + 1,024 memory + 1,024 output.
  - — [arXiv HTML v2](https://arxiv.org/html/2507.02259v2)
- **Training recipe ("Multi-conv DAPO").**
  - Each sample yields several context-independent conversations: one per memory update, plus the answer conversation.
  - The reward is computed only on the final answer. The same advantage is assigned to every conversation of the sample.
  - Advantage = reward − group mean, with no std normalization (Dr. GRPO-style).
  - Binary rule-based exact-match reward.
  - Hyperparameters: group size 16, rollout batch 256, KL 1e-3, LR 1e-6.
  - Base models: Qwen2.5-7B/14B-Instruct.
  - Data: Stage I uses 32,768 synthetic HotpotQA-based items of about 32K tokens. Stage II uses 2,560 items up to 60K tokens.
  - Built on verl.
  - — [arXiv HTML v2](https://arxiv.org/html/2507.02259v2); [GitHub](https://github.com/BytedTsinghua-SIA/MemAgent)
- **RULER-HotpotQA (RULER-HQA) accuracy, 7K → 3.5M tokens.** — [arXiv HTML v2](https://arxiv.org/html/2507.02259v2)

  | Model | 7K | 14K | 28K | 56K | 112K | 224K | 448K | 896K | 1.75M | 3.5M |
  |---|---|---|---|---|---|---|---|---|---|---|
  | RL-MemAgent-14B | 80.47 | 82.03 | 82.03 | 83.59 | 81.25 | 77.34 | 79.69 | 75.78 | 78.91 | **71.09** |
  | RL-MemAgent-7B | 81.25 | 81.25 | 82.03 | 80.47 | 79.69 | 75.78 | 76.56 | 74.22 | 77.34 | **71.88** |
  | QwenLong-L1-32B | 72.66 | 75.00 | 72.66 | 60.94 | 31.25 | 17.19 | 13.28 | 11.72 | N/A | N/A |
  | Qwen2.5-14B-Instruct-1M | 60.16 | 60.94 | 50.00 | 57.03 | 50.00 | 37.50 | 8.59 | 0.00 | N/A | N/A |

- **Headline claim vs. table.**
  - The paper claims: trained with an 8K window on 32K texts, it extrapolates to 3.5M-token QA with "<5%" loss and scores 95%+ on the 512K RULER test. — [arXiv](https://arxiv.org/abs/2507.02259)
  - The README gives "<5.5%" for 14B and an "11% decline" for 7B. — [GitHub](https://github.com/BytedTsinghua-SIA/MemAgent)
  - In the table, 14B falls from 80.47 (7K) to 71.09 (3.5M), about 11.7% relative (my arithmetic). The "<5%" figure therefore seems to use a different reference point.
- **Weak outside its training distribution.**
  - In Mem-α's evaluation on MemoryAgentBench, MemAgent's 14B RL checkpoint averages **0.198**. That compares with 0.461 for long-context Qwen3-32B, 0.502 for BM25 RAG-top2 and 0.592 for Mem-α. — [Mem-α HTML](https://arxiv.org/html/2509.25911)
  - A 2026 paper criticizes MemAgent for testing mainly on its own training distribution and only against small models. — [Trained Agentic Context Management](https://arxiv.org/html/2610.02404v1)

**Mem-α**
- *Paper:* "Mem-α: Learning Memory Construction via Reinforcement Learning".
- *Authors:* Yu Wang, Ryuichi Takanobu, Zhiqi Liang, Yuzhen Mao, Yuanzhe Hu, Julian McAuley, Xiaojian Wu.
- *arXiv / dates / venue:* arXiv 2509.25911, 2025-09-30. **[PP].** — [arXiv](https://arxiv.org/abs/2509.25911)
- **Method.**
  - RL teaches the agent what to store, how to organize it and when to update.
  - Memory has three parts: core (≤512 tokens), episodic and semantic, all edited through tools.
  - Trained on inputs of at most 30K tokens; generalizes to more than 400K.
  - — [arXiv](https://arxiv.org/abs/2509.25911); [HTML](https://arxiv.org/html/2509.25911)
- **Training recipe.**
  - Qwen3-4B on verl; GRPO without KL; 8 rollouts per group; LR 1e-6; batch 32; 205 steps on 32 H100s (about 3 days).
  - Reward r = r1 + r2 + 0.05·r3 + 0.1·r4:
    - r1: QA correctness when Qwen3-32B answers through a frozen BM25 RAG over the final memory.
    - r2: tool-call success, per action.
    - r3: compression.
    - r4: memory-operation validity, judged by Qwen3-32B.
  - RL set: 562 balanced instances.
  - — [HTML](https://arxiv.org/html/2509.25911)
- **Results.** — [HTML](https://arxiv.org/html/2509.25911)
  - MemoryAgentBench (out of distribution): average **0.592** for Mem-α, vs. 0.502 for RAG-top2, 0.461 for long-context Qwen3-32B at 32K, 0.198 for MemAgent and 0.071 for MEM1.
  - Longest evaluated input: about 474K tokens (RULER-QA2 / Multi-Doc).
  - Same-framework ablation on validation: base Qwen3-4B 0.389, gpt-4.1-mini 0.517, Mem-α 0.642.
  - Table caveats: Mem-α is best on only 5 of 9 MemoryAgentBench datasets, and some printed averages do not match their row means.

**MemoryAgentBench (benchmark)**
- *Paper:* "Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions".
- *Authors:* Yuanzhe Hu, Yu Wang, Julian McAuley.
- *arXiv / dates / venue:* arXiv 2507.05257, v1 2025-07-07, v4 2026-06-28. **[PP].**
- Defines four competencies: accurate retrieval, test-time learning, long-range understanding and selective forgetting. The authors find no current method masters all four. — [arXiv](https://arxiv.org/abs/2507.05257)

**MEM1**
- *Paper:* "MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents".
- *Authors:* Zijian Zhou, Ao Qu, Zhaoxuan Wu, Sunghwan Kim, Alok Prakash, Daniela Rus, Jinhua Zhao, Bryan Kian Hsiang Low, Paul Pu Liang.
- *arXiv / dates / venue:* arXiv 2506.15841, v1 2025-06-18, v2 2025-07-17. **[PP]** per arXiv metadata.
- **Method and recipe.**
  - End-to-end RL.
  - Each turn rewrites one compact internal state that combines memory consolidation and reasoning and drops irrelevant content, so memory stays constant.
  - Training environments are built by chaining existing datasets into multi-objective tasks.
- **Results.**
  - MEM1-7B gets 3.5× the performance with 3.7× less memory than Qwen2.5-14B-Instruct on 16-objective multi-hop QA.
  - Domains: retrieval QA, open-web QA and web shopping.
  - Generalizes beyond the training horizon.
  - — [arXiv](https://arxiv.org/abs/2506.15841)
- **Outside its training distribution:** 0.071 average on MemoryAgentBench in Mem-α's evaluation. — [Mem-α HTML](https://arxiv.org/html/2509.25911)

**Memory-R1 → Memory-R2**
- **Memory-R1**
  - *Paper:* "Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning".
  - *Authors:* Sikuan Yan, …, Hinrich Schütze, Volker Tresp, Yunpu Ma.
  - *arXiv / dates / venue:* arXiv 2508.19828, v1 2025-08-27, v5 2026-01-14. **[PP]** per arXiv metadata.
  - *Method:* a Memory Manager (ADD / UPDATE / DELETE / NOOP) plus an Answer Agent that distills memories. Each is trained with outcome-based PPO and GRPO from only **152 QA pairs**.
  - *Results:* generalizes across LoCoMo, MSC and LongMemEval, and across 3B–14B backbones. — [arXiv](https://arxiv.org/abs/2508.19828)
- **Memory-R2**
  - *Paper:* "Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents".
  - *Authors:* Sikuan Yan, Ahmed Bahloul, Ercong Nie, Susanna Schwarzmann, Riccardo Trivisonno.
  - *arXiv / dates / venue:* arXiv 2605.21768, 2026-05-20. **[PP].**
  - *Method:* LoGo-GRPO combines local re-rollouts (comparing alternative memory operations from the same intermediate state) with a global, group-relative trajectory objective. One backbone plays both fact extractor and memory manager. A horizon curriculum goes 8 → 16 → 32 sessions.
  - The abstract gives no numbers. — [arXiv](https://arxiv.org/abs/2605.21768)

**QwenLong-L1 → QwenLong-L1.5**
- **QwenLong-L1**
  - *Paper:* "QwenLong-L1: Towards Long-Context Large Reasoning Models with Reinforcement Learning".
  - *Authors:* Fanqi Wan, Weizhou Shen, …, Ming Yan.
  - *arXiv / dates / venue:* arXiv 2505.17667, 2025-05-23. **[PP], technical report.**
  - *Recipe:* progressive context scaling — warm-up SFT, then curriculum-phased RL, then difficulty-aware retrospective sampling.
  - *Results:* on seven long-document QA benchmarks, QwenLong-L1-32B beats o3-mini and Qwen3-235B-A22B and roughly matches Claude-3.7-Sonnet-Thinking. — [arXiv](https://arxiv.org/abs/2505.17667)
  - *Beyond its trained range:* on RULER-HQA it falls from 60.94 (56K) to 31.25 (112K) to 11.72 (896K). — [MemAgent HTML](https://arxiv.org/html/2507.02259v2)
- **QwenLong-L1.5**
  - *Paper:* "QwenLong-L1.5: Post-Training Recipe for Long-Context Reasoning and Memory Management".
  - *Authors:* Weizhou Shen, Ziyi Yang, Chenliang Li, Zhiyuan Lu, Miao Peng, +9. HF org: Tongyi-Zhiwen.
  - *arXiv / dates / venue:* arXiv 2512.12967, 2025-12-15. **[PP].**
  - *Recipe:*
    - Base: Qwen3-30B-A3B-Thinking.
    - Data: a pipeline that composes verifiable multi-hop questions from atomic facts spread across documents.
    - RL stabilization: task-balanced sampling, task-specific advantage estimation and AEPO entropy control.
    - Memory management: single-pass reasoning in a 256K window, combined with memory-based iteration for inputs over 4M tokens. Multi-stage RL fuses the two modes.
    - The setup section lists verl v0.4.
    - — [arXiv](https://arxiv.org/abs/2512.12967); [HF model card](https://huggingface.co/Tongyi-Zhiwen/QwenLong-L1.5-30B-A3B)
  - *Results:* +9.90 points average over the base on long-context reasoning, comparable to GPT-5 and Gemini-2.5-Pro. The memory-agent mode adds +9.48 over the agent baseline on 1M–4M-token tasks. — [arXiv](https://arxiv.org/abs/2512.12967)

**LoongRL**
- *Paper:* "LoongRL: Reinforcement Learning for Advanced Reasoning over Long Contexts".
- *Authors:* Siyuan Wang, Gaokai Zhang, Li Lyna Zhang, Ning Shang, Fan Yang, Dongyao Chen, Mao Yang.
- *arXiv / dates / venue:* arXiv 2510.19363, 2025-10-22, v2 2025-10-27. **[PP].**
- **Method.** KeyChain data synthesis hides the real question behind UUID chains among distractor documents. Training induces a plan → retrieve → reason → recheck pattern.
- **Results.**
  - RL at 16K generalizes to 128K.
  - Long-context multi-hop QA: +23.5 absolute for Qwen2.5-7B, +21.1 for 14B.
  - LoongRL-14B scores 74.2, vs. 74.5 for o3-mini and 74.9 for DeepSeek-R1.
  - Passes all 128K needle-in-a-haystack tests; short-context reasoning is preserved.
  - — [arXiv](https://arxiv.org/abs/2510.19363)

**2026 successors and late-2025 relatives (all RL-trained except where noted)**
- **UMA** — "Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning". Kehao Zhang, Shangtong Gui, Sheng Yang, Wei Chen, Yang Feng. arXiv 2602.18493, 2026-02-13, v2 2026-09-01. **[PR] EMNLP 2026 Main.**
  - Builds query-agnostic memory once from a stream and reuses it across later QA sessions.
  - Task-Stratified GRPO trains memory edits from QA rollout rewards.
  - At a 16K budget, UMA-Generalist has the best average among the compared methods on test-time-learning and accurate-retrieval tasks, and it transfers to the Ledger-QA diagnostic. — [arXiv](https://arxiv.org/abs/2602.18493)
- **MemReread** — Baibei Ji, Xiaoyang Weng, Juntao Li, Zecheng Tang, Yihang Lou. arXiv 2605.10268, 2026-05-11, v2 2026-10-09. **[PP].**
  - Streams the input into memory. If the final memory is insufficient, it decomposes the question and rereads targeted passages.
  - RL improves length extrapolation and adapts the number of rereading passes.
  - MemReread-4B is +1.6pp over DeepSeek-V4-Pro on 2WikiMultiHopQA; cost stays linear in context length. — [arXiv](https://arxiv.org/abs/2605.10268)
- **InfoMem** — Tiancheng Han, Yong Li, Wuzhou Yu, Qiaosheng Zhang, Wenqi Shao. arXiv 2606.03329, 2026-06-02. **[PP].**
  - Reward is the answer-conditioned information gain of the final memory: how much it raises the per-token log-likelihood of the gold answer.
  - The reward applies only to successful trajectories and is normalized.
  - Beats comparable RL memory-agent baselines with GRPO and budget held fixed. — [arXiv](https://arxiv.org/abs/2606.03329)
- **Mem-T** — Yanwei Yue, Boci Peng, Xuanbo Fan, Jiaxin Guo, Qiankun Li. arXiv 2601.23014, 2026-01-30, v2 2026-03-09. **[PP].**
  - MoT-GRPO turns sparse terminal rewards into dense step rewards, using hindsight credit assignment over a memory-operation tree.
  - Up to +14.92% vs. A-Mem/Mem0, and about 24.45% fewer inference tokens per query than GAM. — [arXiv](https://arxiv.org/abs/2601.23014)
- **AiO-Mem** — "All-in-One Memory: Process-Rewarded Reinforcement Learning for Memory Agents". Bingbing Wang, Jingjie Lin, Weiming Qiao, Jing Li, Ruifeng Xu. arXiv 2610.21147, 2026-10-15. **[PP].**
  - Treats search, write and stop as transitions over one shared evidence state.
  - A process reward model (evidence-grounded SFT plus trajectory-level DPO) scores trajectories; PA-DAPO updates the policy.
  - Beats static memory systems and RL-trained memory agents. — [arXiv](https://arxiv.org/abs/2610.21147)
- **ReMemR1** — "Look Back to Reason Forward: Revisitable Memory for Long-Context LLM Agents". arXiv 2509.23040, 2025-09-27, v5 2026-03-02. **[PP].**
  - Adds retrieval over past memories into each memory update.
  - Uses a multi-level reward: final answer plus step-level feedback. — [arXiv](https://arxiv.org/abs/2509.23040)
- **GAM** — "General Agentic Memory Via Deep Research". B. Y. Yan, Chaofan Li, Hongjin Qian, Shuqi Lu, Zheng Liu. arXiv 2511.18423, 2025-11-23. **[PP].**
  - "Just-in-time" memory: a Memorizer keeps a light memory plus the full history in a page store; a Researcher retrieves pages at query time.
  - Can be optimized end-to-end with RL. — [arXiv](https://arxiv.org/abs/2511.18423)
- **MemSearcher** — arXiv 2511.02805, 2025-11-04, v2 2026-05-08. **[PR] ACL 2026.**
  - Keeps a compact memory across search turns.
  - Multi-context GRPO propagates trajectory-level advantages to every turn's distinct context. — [arXiv](https://arxiv.org/abs/2511.02805)
- **MemAct** — "Memory as Action: Autonomous Context Curation for Long-Horizon Agentic Tasks". arXiv 2510.12635, 2025-10-14, v3 2026-05-07. **[PP].**
  - Context deletions and insertions are RL actions, trained with Dynamic Context Policy Optimization.
  - Its 14B model rivals a 16× larger one while using 51% less context on average. — [arXiv](https://arxiv.org/abs/2510.12635)
- **CAMG** — "Coding Agent Memory Post-training…". Lirui Luo, Kelong Mao, Heming Xia, Rongqing Li, Xinwei Yang. arXiv 2609.34422, 2026-09-28. **[PP].**
  - Four long-horizon environments (Shop, Coding, DeepResearch, AutoResearch), each with shell access and a persistent workspace where **files serve as memory**.
  - One policy is trained with fully asynchronous PPO.
  - CAMG-RL-4B and 9B (Qwen3.5) are on par with Qwen3.5-35B-A3B and Qwen3.5-122B-A10B on SWE-bench Verified and MLE-bench Lite. — [arXiv](https://arxiv.org/abs/2609.34422)

**Max input lengths (as reported; sources above)**

| System | Training length / budget | Max evaluated input |
|---|---|---|
| MemAgent | 8K window; 32K docs (Stage I), 60K (Stage II) | 3.5M tokens (RULER-HQA) |
| Mem-α | ≤30K tokens | ≈474K tokens (MemoryAgentBench Multi-Doc) |
| MEM1 | constant-size internal state | 16-objective tasks (token count not given in abstract) |
| Memory-R1 | 152 QA pairs | multi-session dialogue (LoCoMo / MSC / LongMemEval) |
| QwenLong-L1.5 | 256K single pass | memory mode on 1M–4M tasks; ">4M" claimed |
| LoongRL | 16K | 128K |
| UMA | 16K memory budget | not given in abstract |

### Inferences
- **What a new paper in this line needs.** The 2025→2026 progress is almost entirely in credit assignment: broadcasting the outcome to every conversation, then tree, process and information-gain rewards, and local re-rollouts. A new memory-agent paper will likely be expected to include RL and a credit-assignment contribution.
- **Beating MemAgent on OOLONG is weak evidence.**
  - MemAgent's RULER-HQA strength is in-distribution, since its training data is HotpotQA-derived.
  - Its MemoryAgentBench average (0.198) makes it a weak general baseline.
  - Its overwrite-style memory also fits OOLONG's "classify every chunk, then aggregate" tasks poorly (my inference from both designs).
- **Closest trained analogue to a bash/file scaffold:** RL-trained file-as-memory agents with shell access (CAMG, Sept 2026).

### Gaps
- QwenLong-L1.5 per-benchmark tables (LongBench v2, MRCR, CorpusQA, Frames, DocMath, etc.) were not readable in the pages I opened. Only the abstract-level deltas are verified.
- MemAgent's no-RL ablation numbers appear only in figures.
- No verified numbers for UMA or most 2026 successors on shared benchmarks. No official MemoryAgentBench leaderboard was found.
- Venues for Memory-R1 and MEM1 are not verified, so they are treated as preprints. One citing paper reportedly lists Memory-R1 as ACL 2026; unverified.
- Token lengths for MEM1 and Memory-R1 inputs are not stated in the verified text.

## 2. Which context folding / compaction / summarization approaches for long-horizon agents work, with what evidence, and what 2026 follow-ups exist?

### Takeaway
- **Controlled evidence on open models** puts RL-trained branch-and-return folding first. On BrowseComp-Plus with Seed-OSS-36B and a 32K active budget, Context-Folding scores 62.0, vs. 52.7 for summarization and 44.6 for plain ReAct.
- **At frontier scale, simple strategies win.**
  - DeepSeek-V3.2's "Discard-all" raises BrowseComp from 51.4 to 67.6.
  - RLM-style offloading never summarizes at all.
- **Summarization/compaction is useful but lossy.**
  - CompAct-Bench (Nov 2026) finds compaction very lossy even for top models.
  - A GPT-5 compaction agent scores 0.1 F1 on the aggregation-heavy OOLONG-Pairs.
- **2026 follow-ups split three ways:**
  - Trained: RECAP; Kimi K2.5's PARL for sub-agents.
  - Training-free and recoverable or reversible: Folio, ReFold, CliffCompaction.
  - Provider APIs: Anthropic and OpenAI now ship server-side compaction and context editing.

### Cited Findings

**Trained folding / summarization (2025 methods; some accepted in 2026)**
- **Context-Folding (FoldGRPO)** — "Scaling Long-Horizon LLM Agent via Context-Folding". Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, Jiecao Chen. arXiv 2510.11967, 2025-10-13. **[PR] ICML 2026**, per the official code repo's "ICML'26" tag; the project page still cites the arXiv preprint.
  - *Method:* the agent branches into a sub-trajectory, then folds it on return and keeps only a summary. FoldGRPO adds dense token-level process rewards. — [arXiv](https://arxiv.org/abs/2510.11967); [FoldAgent GitHub](https://github.com/sunnweiwei/FoldAgent)
  - *Results (Seed-OSS-36B; BrowseComp-Plus N=150 / SWE-Bench Verified N=500).* — [project page](https://context-folding.github.io/)

    | Setup | Active context | BrowseComp-Plus | SWE-Bench Verified |
    |---|---|---|---|
    | Folding + FoldGRPO | 32K (max "32K×10") | **62.0** | **58.0** |
    | Folding + GRPO | 32K | 56.7 | 56.4 |
    | Folding, no RL | 32K | 42.0 | 49.2 |
    | Summary + GRPO | 32K | 52.7 | 55.0 |
    | Summary, no RL | 32K | 38.6 | 48.8 |
    | ReAct + GRPO | 32K | 44.6 | 48.0 |
    | ReAct, no RL | 32K | 28.6 | 43.6 |
    | ReAct + GRPO | 327K | 54.0 | 57.4 |
    | ReAct, no RL | 327K | 47.8 | 55.2 |
    | GPT-5 ReAct (reference) | 327K | 79.3 | 71.8 |
    | DeepSeek-V3.1 ReAct (reference) | 327K | 61.3 | 61.0 |

  - *Code:* the public code is a re-implementation on verl's agent_loop, with FoldGRPO in verl/trainer/ppo. The authors note it "may differ from the code we used to train the model in our paper". — [FoldAgent GitHub](https://github.com/sunnweiwei/FoldAgent)
- **SUPO** — "Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management". Miao Lu, Weiwei Sun, Weihua Du, Zhan Ling, Xuesong Yao, Kang Liu, +1. arXiv 2510.06727, 2025-10-08. **[PP].**
  - Periodically replaces tool history with LLM-written summaries. A policy-gradient derivation lets standard RL optimize tool use and summarization together.
  - Improves function-calling and search success with the same or a smaller working context.
  - On hard search tasks, gains continue when test-time summarization rounds exceed the training maximum. — [arXiv](https://arxiv.org/abs/2510.06727)
- **ReSum** — Xixi Wu, Kuan Li, …, Jingren Zhou. arXiv 2509.13313, 2025-09-16, v3 2026-03-26. **[PP].**
  - Periodic-summarization plug-in: +4.5% over ReAct without training.
  - ReSum-GRPO, which broadcasts the advantage to all segments, adds +8.2%.
  - 1K training samples are enough for a competitive 30B agent. — [arXiv](https://arxiv.org/abs/2509.13313)
- **AgentFold** — Rui Ye, …, Jingren Zhou, Yong Jiang. arXiv 2510.24699, 2025-10-28. **[PP].**
  - Proactive folding: either fine-grained condensation of history or deep consolidation of whole multi-step sub-tasks.
  - Trained with **SFT only**, no RL.
  - AgentFold-30B-A3B scores 36.2% on BrowseComp and 47.3% on BrowseComp-ZH. That is at least as good as DeepSeek-V3.1-671B-A37B and better than o4-mini. — [arXiv](https://arxiv.org/abs/2510.24699)
- **IterResearch** — arXiv 2511.07327, 2025-11-10, v2 2026-01-31. **[PR] ICLR 2026.**
  - Rebuilds a Markovian workspace each round, with an evolving report as memory. Trained with EAPO (efficiency-aware policy optimization).
  - +14.5pp average over open-source agents across six benchmarks.
  - Scaling to 2,048 interactions raises performance from 3.5% to 42.5%.
  - Used as a prompting strategy, it lifts frontier models by up to +19.2pp over ReAct. — [arXiv](https://arxiv.org/abs/2511.07327)
- MemAct and MEM1 (see Q1) are the "context edits as RL actions" and "constant internal state" variants of the same idea.

**Training-free context engineering (2025 preprints, accepted in 2026)**
- **ACE** — "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models". Qizheng Zhang, Changran Hu, …, James Zou, Kunle Olukotun. arXiv 2510.04618, v3 2026-03-29. **[PR] ICLR 2026.**
  - Generator / reflector / curator loop that makes incremental "playbook" edits, to avoid brevity bias and gradual context collapse.
  - +10.6% on agent tasks and +8.6% on finance.
  - Matches the top production agent on AppWorld overall, and beats it on test-challenge, with a smaller open model. — [arXiv](https://arxiv.org/abs/2510.04618)
- **ACON** — "ACON: Optimizing Context Compression for Long-horizon LLM Agents". Minki Kang, Wei-Ning Chen, Dongge Han, Huseyin A. Inan, Lukas Wutschitz, Yanzhi Chen, +2. arXiv 2510.00615, v3 2026-06-01. **[PR] ICML 2026.**
  - Gradient-free optimization of natural-language compression guidelines from failure analysis, then distilled into small compressors.
  - On AppWorld, OfficeBench and multi-objective QA: peak tokens −26–54% with higher success, and up to 46% gains for smaller models. — [arXiv](https://arxiv.org/abs/2510.00615)

**Frontier-lab evidence**
- **DeepSeek-V3.2** tech report — DeepSeek-AI. arXiv 2512.02556, 2025-12-02. **[PP].** Section 4.4: — [arXiv HTML](https://arxiv.org/html/2512.02556v1)
  - Trigger: when token use exceeds 80% of the 128K window, apply Summary, Discard-75% or Discard-all.
  - BrowseComp: **51.4** without context management; Summary up to 60.2 (averaging 364 steps, less efficient); **Discard-all 67.6**.
  - Discard-all is "comparable" to parallel fewest-step sampling while using far fewer steps.
  - Over roughly 20% of test cases exceed 128K.
- **Kimi K2.5** — "Kimi K2.5: Visual Agentic Intelligence". Kimi Team. arXiv 2602.02276, 2026-02-02, v2 2026-08-07. **[PP] tech report.** — [arXiv](https://arxiv.org/abs/2602.02276); [Kimi blog](https://www.kimi.com/blogs/kimi-k2-5.html)
  - **Agent Swarm:** up to 100 dynamically spawned sub-agents and up to 1,500 tool calls.
  - **PARL (Parallel-Agent RL):** a *trainable orchestrator* with *frozen* sub-agents.
  - Reward = λ1·r_parallel + λ2·r_finish + r_perf, with λ annealed to 0. The terms counter "serial collapse" (falling back to one agent) and "spurious parallelism" (spawning without real decomposition).
  - A "critical steps" latency metric; up to **4.5×** lower latency than a single agent.
  - K2.5 also used a "discard-all" strategy on BrowseComp.

**Provider-side context management**
- **Anthropic, 2025-09-29** ("Managing context on the Claude Developer Platform"). — [Claude blog](https://claude.com/blog/context-management)
  - Context editing automatically clears stale tool calls and results. A client-side, file-based **memory tool** stores information outside the context window.
  - Internal agentic-search eval: memory tool + context editing **+39%** over baseline; context editing alone **+29%**.
  - **−84%** tokens in a 100-turn web-search eval.
  - Public beta, with Sonnet 4.5.
- **Anthropic docs (current).** — [Claude docs: Compaction](https://platform.claude.com/docs/en/build-with-claude/compaction)
  - Server-side compaction in two beta modes:
    - On-demand: beta header `compact-2026-09-04` and a top-level `compaction` parameter; can keep recent turns verbatim or compact in the background.
    - Threshold-triggered.
  - Alternatives: rule-based context editing (clearing tool results or thinking), or your own summarizer.
- **OpenAI Responses API.** — [OpenAI docs](https://developers.openai.com/docs/guides/compaction)
  - Server-side compaction via `context_management: [{type: "compaction", compact_threshold: …}]`, which compacts mid-stream once the threshold is exceeded.
  - A standalone `/responses/compact` endpoint.
  - Compaction items are encrypted and opaque.
  - ZDR-compatible with `store=false`.
  - No benchmark claims.

**Sub-agent delegation**
- Covered elsewhere: Context-Folding's branch/return (above), Kimi K2.5 PARL (above), RLM sub-calls, RAH harness recursion and RAO RL-trained delegation (Q3 and Q5).

**2026 follow-ups**
- **RECAP** — "RECAP: Training Long-horizon LLM Agents with Context Compaction". Yulun Jiang, Maria Brbic, Michael Moor. arXiv 2611.31258; the metadata publish date is 2026-10-19, which does not match the 2611 ID prefix. **[PP].**
  - RL with a distortion objective: how far behavior after compaction drifts from behavior with the full history.
  - Two training signals: a distortion reward for the summaries, and self-distillation for actions after compaction.
  - Qwen3.5-4B: **+4.6** absolute on BrowseComp-Plus and **+4.3** on SWE-bench Verified over task-reward-only RL. — [arXiv](https://arxiv.org/abs/2611.31258)
- **Folio** — "Folio: Recoverable Multi-Resolution Context Folding for Long-Horizon Language Agents". Yubo Ruan, Tao Peng, Jiao Zhang, Chuanguo Ma, Lei Xu, +9. arXiv 2611.16627, 2026-11-12. **[PP], training-free.**
  - Three tiers: L1 model-written turn notes, L2 a runtime event manifest, L3 raw source records with recovery handles.
  - 75 LOCA-bench tasks on DeepSeek-V4-Pro: **66 solved**, vs. 54 for the same runtime with model-generated compaction and 49–59 for Claude Code, Codex and SoL-Pi.
  - About half the working time, 2.4× cheaper. — [arXiv](https://arxiv.org/abs/2611.16627)
- **ReFold** — Yupeng Su, Jiayi Tian, Zheng Zhang, Souvik Kundu. arXiv 2610.07863, 2026-10-06. **[PP], training-free.**
  - Reversible folding between turns: stub content already shown, and collapse turns the agent declares finished.
  - Up to 2.5× fewer tokens, half the KV-cache memory, and up to 92% of forced compactions avoided, with no loss in success. Tested on 2 frontier LLMs × 5 benchmarks.
  - Up to 1.7× faster and 3.4× cheaper. — [arXiv](https://arxiv.org/abs/2610.07863)
- **CliffCompaction** — Trang Nguyen, Eulrang Cho, Bingqing Chen, Tim Dettmers. arXiv 2609.26779, 2026-09-22. **[PP].**
  - Only truncates or drops content; never re-summarizes.
  - Up to 50% cost savings with Terminal-Bench performance preserved; more than +10pp on Terminal-Bench at under two full-context runs' cost.
  - KernelBench speedups of 2.23× at step 200 and 3.58× at step 400, in sessions over 1M tokens. — [arXiv](https://arxiv.org/abs/2609.26779)
- **CompAct-Bench** — Jiayi Chen, Lizhe Chen, Yujia Chen, Shihan Dou, Ming Zhang, +6. arXiv 2611.25673, 2026-11-19. **[PP].**
  - Method: cut a trajectory, compact it with the model under test, then resume. Covers BrowseComp, SWE-bench and an internal CompanyBench.
  - Compaction is very lossy even for top models. The Claude and GPT families lead.
  - Failures include distorted task state, such as treating unresolved issues as conclusions, not only omissions. — [arXiv](https://arxiv.org/abs/2611.25673)
- **Prime Intellect, 2026-01-01** — calls RLM "the best method for context folding" because it "never actually summarizes context" and delegates to code and sub-LLMs instead. — [Prime Intellect blog](https://www.primeintellect.ai/blog/rlm)

### Inferences
- **What works depends on the regime.**
  - Open mid-size models: RL-trained folding or summarization gives the largest gains at a fixed active context.
  - Frontier models: simple discard, reversible or offload strategies are competitive and cheaper than LLM summarization.
  - Lossy summarization is consistently weakest on aggregation-type tasks.
- **2026 trend: recoverable context.** Raw data stays outside the window and can be re-read on demand (RLM offloading, Folio's L3 tier, ReFold's reversible stubs).
  - The target system's design (context kept in a file, intermediate files kept, no summarization of the source) matches this trend.
  - That alignment is not novel by itself. The system has to beat these recoverable-context baselines.

### Gaps
- **Kimi K2.5:** single-agent vs. swarm scores on BrowseComp and WideSearch appear only in charts and third-party write-ups, which I did not verify.
- **Provider docs:**
  - For Anthropic's threshold-triggered compaction, search excerpts named `compact_20260112`, but I only opened the overview page, which lists the on-demand header `compact-2026-09-04`.
  - OpenAI's compaction page gives no release date.
- **No controlled comparison found** of provider-side compaction against RL-trained folding on the same model and benchmark.
- **Not opened:** a July 2026 survey on context compression (preprints.org) that surfaced in search.

## 3. What new memory or context-management methods appeared in 2026, and which are currently state of the art on shared benchmarks?

### Takeaway
- **The biggest 2026 development** is recursive and harness-based handling of long inputs: the RLM paper, released 2025-12-31, and its descendants (SRLM, RAH, RAO, Trained Agentic Context Management, RLM-RL on SkyRL).
- **OOLONG-synth, prompting only:** harnesses on frontier models now reach **81–90%**. RAH gets 81.36% with GPT-5 and 89.77% with Claude Sonnet 4.5 on 1K–4M inputs; mini-swe-agent gets 86% at 128K. Direct reading is far lower.
- **Trained small-model counterparts** (8K-per-agent SFT, RAO, RLM-Qwen3-8B) reach roughly frontier *full-context* level, but not frontier *harness* level.
- **There is no single authoritative leaderboard.** Each paper uses different subsets, so any "SOTA" claim only holds for one setting.

### Cited Findings

**The RLM line**
- **RLM** — "Recursive Language Models". Alex L. Zhang, Tim Kraska, Omar Khattab. arXiv 2512.24601, 2025-12-31, v3 2026-05-11. **[PP]**; arXiv names no venue.
  - *Method:* the prompt is stored as a REPL variable. The model writes code to inspect and split it, and calls itself recursively on the pieces. Inputs up to two orders of magnitude beyond the context window can be processed.
  - *Headline (GPT-5):* median gains of +26% over compaction, +130% over CodeAct with sub-calls and +13% over Claude Code, across four tasks at comparable cost. — [arXiv](https://arxiv.org/abs/2512.24601)
- **RLM Table 1.** Scores; average cost in USD in parentheses where useful. Depth 0 = no sub-calls, depth 1 = sub-LLM calls, depth ≥2 = sub-RLM calls. — [arXiv HTML v3](https://arxiv.org/html/2512.24601v3)

  | Backbone / method | OOLONG (131K) | OOLONG-Pairs (32K, F1) | BrowseComp-Plus 1K docs (6M–11M tok) | CodeQA (23K–4.2M) |
  |---|---|---|---|---|
  | GPT-5 base | 44.0 | 0.1 | 0.0* | 24.0* |
  | GPT-5 compaction agent | 46.0 | 0.1 | 70.5 | 58.0 |
  | GPT-5 OpenCode + offloading | 52.0 | 4.8 | 94.0 | 64.0 |
  | GPT-5 RLM depth-1 | 56.0 | 58.0 | 91.3 ($0.99) | 62.0 |
  | GPT-5 RLM depth-3 | 58.0 | 76.0 | 92.0 | 58.0 |
  | **Qwen3-Coder-480B-A35B base** | **36.0** | 0.1 | 0.0* | 20.0* |
  | Qwen3-Coder compaction agent | 44.1 | 0.31 | 38.0 | 50.0 |
  | Qwen3-Coder OpenCode + offloading | 24.0 | 2.1 | 58.0 | 40.0 |
  | Qwen3-Coder RLM depth-0 | 43.5 | 17.3 | 46.0 | 66.0 |
  | **Qwen3-Coder RLM depth-1** | **48.0** | 23.1 | 44.7 | 56.0 |
  | Qwen3-Coder RLM depth-2 | 26.0 | 19.0 | 68.0 | 54.0 |
  | Claude Code (Opus 4.1) + offloading | 48.0 | 6.5 | 84.0 | 62.0 |

  \* = some runs hit the context limit.
- **RLM brittleness** (same source):
  - A prompt tuned for GPT-5 needed an extra sentence to stop Qwen3-Coder from over-calling sub-LLMs.
  - Syntax errors degraded Qwen3-Coder's deep-recursion results.
  - Sub-calls were blocking and sequential.
  - Outlier runs inflate average cost.
- **Prime Intellect** — "Recursive Language Models: the paradigm of 2026". Sebastian Müller, 2026-01-01. **[PP] blog.** — [blog](https://www.primeintellect.ai/blog/rlm)
  - Built **RLMEnv** in the `verifiers` library, plus Environments Hub RLM versions: oolong-rlm, deepdive-rlm, math-env-rlm and verbatim-copy-rlm.
  - Prompt-only results with GPT-5-mini:
    - The RLM beats the plain LLM by a large margin on OOLONG-real, up to about 1.5M characters (about 300–400K tokens).
    - The RLM is worse on OOLONG-synth.
    - On the synth-with-labels variant, the RLM "used regexes" and reportedly scored perfectly at any length.
    - Worse on math-python.
  - No RL-trained RLM had been reported yet.
- **SRLM** — "Recursive Language Models Meet Uncertainty: The Surprising Effectiveness of Self-Reflective Program Search for Long Context". Keivan Alizadeh, Parshin Shojaee, Minsik Cho, Mehrdad Farajtabar. arXiv 2603.15653, 2026-03-07. **[PP].** — [arXiv](https://arxiv.org/abs/2603.15653)
  - Selects among candidate programs using uncertainty: answer agreement, reasoning length and self-reported confidence.
  - Up to **+22% over RLM** at matched time.
  - Recursion is not required.
  - Within the context window, RLMs often trail their base model, and RLM lags on semantically intensive tasks.
- **RAH** — "Recursive Agent Harnesses". Elias Lumer, Sahil Sen, Kevin Paul, Vamse Kumar Subbiah. arXiv 2606.13643, 2026-06-11. **[PP].** — [arXiv](https://arxiv.org/abs/2606.13643)
  - Each recursion step is a full agent harness (files, code execution, planning). The parent writes code that fans out parallel sub-harnesses.
  - OOLONG-synth 199-sample set, 13 length bins up to **4M** tokens: Codex coding agent 71.75% → **RAH 81.36%** with GPT-5; **89.77%** with Claude Sonnet 4.5.
- **LongHarness Bench** — "LongHarness Bench: Stress-Testing Language Model Harnesses for Long-Context Reasoning". Quang Hieu Pham, Thuy Duong Nguyen, Jocelyn Qiaochu Chen, Xi Ye. arXiv 2609.38137, 2026-09-29. **[PP].** — [arXiv HTML](https://arxiv.org/html/2609.38137v1)
  - *OOLONG-synth* (50 examples, 128K, GPT-5.6-sol), accuracy with cost per instance:

    | Harness | Accuracy | Cost per instance |
    |---|---|---|
    | Direct reading | 64% | $0.686 |
    | RLM | 78% | $3.70 |
    | OpenCode | 74% | $2.08 |
    | **mini-swe-agent** | **86%** | **$0.217** |
    | ReAct | 70% | $0.751 |

  - *Its own four suites:* the best macro-average is 68.0% (GPT-5.6-sol + mini-swe-agent).
  - No harness wins everywhere. RLM scores 2% on Equivalent Pairs at $7.86, while direct reading scores 44%.
  - Weaker models gain the most: GLM-5.3 goes 9.5 → 42.5, Qwen3.8-27B goes 0 → 38.5.
  - LongBench-v2 separates harnesses poorly: every GPT-5.6-sol configuration lands between 60% and 68%.
- **Trained Agentic Context Management** — Bryce Sandlund. arXiv 2610.02404, 2026-10-01, "under review". **[PP].** — [arXiv HTML](https://arxiv.org/html/2610.02404v1)
  - *Method:* two tools, `read_chunk` (reads a token range) and `spawn_subagent` (recursive self-call), with **8K tokens per agent**. Learned decomposition patterns: tree reduce, sequential fold and agentic delegation.
  - *Training:* SFT only, with LoRA rank 32 on Tinker. Base model Qwen3.6-35B-A3B. Data: 4,618 synthetic problems across 31 tasks, with frontier-model oracle demonstrations.
  - *OOLONG-synth* (mean of the counting, user and temporal families; about 30 problems per length):

    | Document length | 10K | 20K | 40K | 80K | 160K | 320K |
    |---|---|---|---|---|---|---|
    | Fine-tuned, 8K per agent | 0.606 | 0.540 | 0.535 | 0.561 | 0.464 | 0.470 |
    | GPT-5.4, full document | 0.718 | 0.666 | 0.600 | 0.539 | 0.556 | 0.479 |

  - RULER: 0.949 → 0.858 across lengths, vs. about 0.95 for GPT-5.4.
  - An RL stage after SFT had high variance and collapsed to easier strategies.
- **RAO** — "Recursive Agent Optimization". Apurva Gandhi, Satyaki Chakraborty, Xiangjun Wang, Aviral Kumar, Graham Neubig. arXiv 2605.06639, v1 2026-05-07, v2 2026-10-02. **[PP].** — [arXiv HTML](https://arxiv.org/html/2605.06639v2)
  - *OOLONG-real* (650-task sample, 55K–175K tokens), Qwen3-VL-30B-A3B trained at 32K and run at 256K: single-agent RL **0.203** vs. RAO **0.320**.
  - Frontier references cited from the OOLONG paper: Claude-Sonnet-4 0.37, o3 0.37, GPT-5-mini 0.35.
  - DeepDive success rate: 0.24 → 0.40.

**Benchmarks**
- **OOLONG** — "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities". Amanda Bertsch, Adithya Pratapa, Teruko Mitamura, Graham Neubig, Matthew R. Gormley. arXiv 2511.02817, v2 2026-10-05. **[PR] COLM 2026.**
  - Two splits: synth and real (real conversation logs). Each passage must be analyzed individually and the results aggregated.
  - GPT-5, Claude-Sonnet-4 and Gemini-2.5-Pro all score below 50% on both splits at 128K. — [arXiv](https://arxiv.org/abs/2511.02817)
  - Official leaderboard: synth averaged over 8K–128K, real over 55K / 118K / 175K. Unsupported lengths count as zero. Results exported 2026-10-05, 20 models. — [oolongbench GitHub](https://github.com/oolongbench/oolongbench.github.io)
- **BrowseComp-Plus** — Zijian Chen, Xueguang Ma, Shengyao Zhuang, Ping Nie, Kai Zou, Andrew Liu, +14. arXiv 2508.06600, 2025-08-08. **[PP].**
  - Fixed, curated corpus with human-verified evidence.
  - Search-R1 + BM25 3.86%; GPT-5 55.9%; GPT-5 + Qwen3-Embedding-8B 70.1%. — [arXiv](https://arxiv.org/abs/2508.06600)

**Shared-benchmark scoreboard** (as reported; settings differ, so values are not comparable across rows)

| Benchmark / setting | Best prompting-only (backbone) | Best trained open model | Sources |
|---|---|---|---|
| OOLONG-synth, 199 samples, 1K–4M | RAH 89.77% (Sonnet 4.5); 81.36% (GPT-5); Codex 71.75% (GPT-5) | none reported on this subset | [RAH](https://arxiv.org/abs/2606.13643) |
| OOLONG-synth, 128K, 50 samples | mini-swe-agent 86% at $0.22 (GPT-5.6-sol) | — | [LongHarness](https://arxiv.org/html/2609.38137v1) |
| OOLONG (RLM paper, 131K) | RLM depth-3 58.0 (GPT-5); RLM depth-1 48.0 (Qwen3-Coder-480B) | RLM-Qwen3-8B: per-task values only in a figure | [RLM](https://arxiv.org/html/2512.24601v3) |
| OOLONG-synth, 10K–320K | GPT-5.4 full document 0.48–0.72 | 8K-per-agent SFT Qwen3.6-35B-A3B 0.46–0.61 | [Trained ACM](https://arxiv.org/html/2610.02404v1) |
| OOLONG-real, 55K–175K | frontier direct 0.35–0.37 (cited) | RAO 0.320 (Qwen3-VL-30B-A3B) | [RAO](https://arxiv.org/html/2605.06639v2) |
| OOLONG-Pairs (32K) | RLM depth-3 76.0 F1 (GPT-5) | — | [RLM](https://arxiv.org/html/2512.24601v3) |
| BrowseComp-Plus, standard (N=150) | GPT-5 ReAct 79.3 | Context-Folding 62.0 (Seed-OSS-36B) | [Context-Folding](https://context-folding.github.io/) |
| BrowseComp-Plus, 1K-doc long input (6M–11M) | OpenCode + offloading 94.0; RLM 91.3–92.0 (GPT-5) | — | [RLM](https://arxiv.org/html/2512.24601v3) |
| RULER-HQA, up to 3.5M | — | RL-MemAgent-14B 71.09 at 3.5M | [MemAgent](https://arxiv.org/html/2507.02259v2) |
| MemoryAgentBench | RAG-top2 0.502; long-context 0.461 (Qwen3-32B) | Mem-α 0.592 (Qwen3-4B) | [Mem-α](https://arxiv.org/html/2509.25911) |
| BrowseComp (live web) | DeepSeek-V3.2 67.6 with Discard-all | AgentFold-30B-A3B 36.2 (SFT) | [DeepSeek](https://arxiv.org/html/2512.02556v1); [AgentFold](https://arxiv.org/abs/2510.24699) |
| LongBench-v2 | all five GPT-5.6-sol configurations 60–68% | QwenLong-L1.5: not verified | [LongHarness](https://arxiv.org/html/2609.38137v1) |

### Inferences
- **OOLONG-synth no longer discriminates much.**
  - Frontier harnesses reach 86–90% on it.
  - Prime Intellect reports perfect regex-based scores on its labeled variant.
  - 2026 reviewers will likely discount evaluations that use only OOLONG-synth, especially a single task type such as `trec_coarse`.
- **More discriminating shared benchmarks now:** OOLONG-real, OOLONG-Pairs, BrowseComp-Plus (1K-doc long input), the LongHarness Bench suites and MemoryAgentBench.
- **Baselines expected for a bash/file-based scaffold in 2026,** all with the same backbone and with cost reported:
  - RLM at depth 1 and depth 2
  - a coding agent with the context offloaded to a file (Codex, OpenCode, Claude Code or mini-swe-agent)
  - a compaction agent
  - RAH-style harness recursion
- **Where the target system stands** (README: `trec_coarse` only, qwen-3-coder, average 0.487 vs. RLM 0.375, MemAgent 0.397, plain LLM 0.338) — [README](/Users/yuzhoujin/Desktop/dev/pecan/README.md)
  - (i) **Its RLM baseline looks under-tuned.** At 128K it scores 0.395, below the RLM paper's own Qwen3-Coder-480B RLM depth-1 result of 48.0 at 131K. Subsets and metrics may differ, but reviewers will ask whether the baselines were tuned.
  - (ii) **"MemAgent" is not MemAgent's trained model.** The README uses one unified model (qwen-3-coder) for all baselines, so this is the MemAgent *workflow* without its RL-trained weights, not RL-MemAgent-14B.
  - (iii) **The 2026 bar is much higher.** Prompting-only harness papers on OOLONG-synth report about 80–90% with frontier backbones (RAH, LongHarness), well above 0.49. A frontier-backbone run plus cost reporting is needed for credibility.

### Gaps
- **RAH baselines unverified.** A search-engine excerpt credited the RAH paper with a full-context baseline of 59.22% and an RLM setup of 64.38% on its 199-sample subset. I did not verify either number in the paper.
- **OOLONG leaderboard:** the per-model CSV numbers were not opened.
- **Trained memory agents on OOLONG:** no verified 2026 numbers for MemAgent-style trained memory agents.
- **RLM venue:** a third-party page mentions NeurIPS 2026; not verified.
- **Exact RLM-Qwen3-8B per-task scores** appear only in a figure.

## 4. How do RL-trained approaches compare with prompting-only scaffolds on the same benchmarks and models? Is RL training of such agents now expected in competitive papers?

### Takeaway
- **Same backbone, same scaffold:** RL, or SFT then RL, consistently adds large gains for open small and mid-size models.
  - Context-Folding: 42.0 → 62.0 on BrowseComp-Plus.
  - Mem-α: 0.389 → 0.642.
  - RAO: 0.203 → 0.320 on OOLONG-real.
  - RLM-Qwen3-8B: +28.3%.
- **Trained open models still trail prompting-only frontier systems.**
  - BrowseComp-Plus: GPT-5 ReAct 79.3 vs. Context-Folding 62.0.
  - OOLONG-synth: frontier harnesses 81–90% vs. about 0.47–0.61 for the 8K-per-agent SFT model (different subsets).
- **2026 top-venue pattern:**
  - Papers that propose an agent *model* nearly all include RL.
  - Training-free context-engineering papers are still accepted (ACE at ICLR 2026, ACON at ICML 2026) when they use frontier backbones, strong baselines and cost or efficiency accounting.
  - The most common recipe is "training-free method + RL-trained variant" in one paper.

### Cited Findings

**Same-model deltas from training**
- **Context-Folding (Seed-OSS-36B):** — [project page](https://context-folding.github.io/)
  - BrowseComp-Plus: Folding 42.0 (no RL) → 56.7 (GRPO) → 62.0 (FoldGRPO).
  - SWE-Bench Verified: 49.2 → 56.4 → 58.0.
  - Summary agent: 38.6 → 52.7. ReAct at 32K: 28.6 → 44.6.
- **ReSum:** +4.5% over ReAct without training; ReSum-GRPO adds +8.2%. — [arXiv](https://arxiv.org/abs/2509.13313)
- **IterResearch:** as a prompting strategy, up to +19.2pp over ReAct for frontier models; the EAPO-trained agent is +14.5pp over open-source agents. — [arXiv](https://arxiv.org/abs/2511.07327)
- **Mem-α ablation (same framework):** base Qwen3-4B 0.389, gpt-4.1-mini 0.517, Mem-α 0.642. — [HTML](https://arxiv.org/html/2509.25911)
- **RLM-Qwen3-8B** (SFT / rejection fine-tuning, not RL):
  - +28.3% over Qwen3-8B in the same RLM scaffold; approaches vanilla GPT-5 on three tasks.
  - The abstract calls it an average; the body calls it a median.
  - — [arXiv](https://arxiv.org/abs/2512.24601); [HTML](https://arxiv.org/html/2512.24601v3)
- **RAO:** on OOLONG-real, single-agent RL 0.203 → recursive RL 0.320, vs. frontier models at 0.35–0.37. — [HTML](https://arxiv.org/html/2605.06639v2)
- **alphaXiv post "Reinforcing Recursive Language Models"** (Daniel Kim, Rehaan Ahmad, 2026-05-13, **[PP] blog**; Qwen3.5-4B, evidence selection over arXiv papers). — [alphaXiv blog](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)
  - Untrained model: pass@16 = 0.
  - Single-paper task: about 0.6 after SFT, about 0.8 after RL.
  - Multi-paper task: training rubric score 0.3 → 0.6.
  - A Sonnet 4.6-based RLM scores 0.607, at 60+ s per query vs. about 7 s for the 4B model. The post's claim of parity with Sonnet is not supported by its own numbers.
- **RECAP:** +4.6 on BrowseComp-Plus and +4.3 on SWE-bench Verified over task-reward-only RL (Qwen3.5-4B). — [arXiv](https://arxiv.org/abs/2611.31258)
- **Polar:** GRPO inside *unmodified* harnesses lifts Qwen3.5-4B on SWE-Bench Verified by +22.6 (Codex), +4.8 (Claude Code), +0.6 (Qwen Code) and +6.2 (Pi). — [arXiv](https://arxiv.org/abs/2605.24220)
- **Trained Agentic Context Management:** an SFT-only small model with 8K per agent roughly matches full-document GPT-5.4 on OOLONG-synth at 80K and beyond. Its RL stage was unstable. — [HTML](https://arxiv.org/html/2610.02404v1)

**Evidence for prompting-only scaffolds**
- **LongHarness:** harnesses help weaker models most (GLM-5.3 9.5 → 42.5; Qwen3.8-27B 0 → 38.5). The best overall harness is a minimal bash agent (mini-swe-agent). — [HTML](https://arxiv.org/html/2609.38137v1)
- **RAH:** training-free, 81.36% (GPT-5) and 89.77% (Sonnet 4.5) on OOLONG-synth up to 4M tokens. — [arXiv](https://arxiv.org/abs/2606.13643)
- **Prime Intellect:** prompt-only RLM gains are mixed and depend on the model. Open models often struggle without strategy tips. — [blog](https://www.primeintellect.ai/blog/rlm)
- **Small models without training:** RLM-style tasks are "outside the edge of competence" for most small models until cold-start SFT. — [alphaXiv blog](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)

**2026 venue pattern** (venue fields verified above)

| | Papers |
|---|---|
| RL-trained, accepted | MemAgent (ICLR'26 Oral); IterResearch (ICLR'26); AgentFlow (ICLR'26 Oral); Context-Folding (ICML'26); MemSearcher (ACL'26); UMA (EMNLP'26) |
| Training-free, accepted | ACE (ICLR'26); ACON (ICML'26) |
| Benchmark, accepted | OOLONG (COLM'26) |

### Inferences
- **Is RL "expected"?** For a paper claiming a new agent method for long-context QA that is built on an RL framework, reviewers will likely expect one of two things:
  - (a) SFT/RL results on an open model, showing the scaffold is trainable and improves with training; or
  - (b) a training-free paper with frontier backbones, broad harness baselines and cost accounting.
  - The current README evidence (one open-weight backbone, one OOLONG-synth task type, prompting only) satisfies neither.
- **Most defensible structure for the target system** (mirrors the "no-RL vs. RL" tables of ReSum, IterResearch and Context-Folding):
  1. Keep the prompting-only scaffold as the training-free contribution, evaluated on both frontier and open backbones.
  2. Add a trained variant: SFT distillation, then step-wise RL in SkyRL, of the planner (and possibly the executor) on a mid-size open model.
- **Strongest likely story:** harness benefits are largest for weaker models (LongHarness), and trained small models approach frontier full-context performance (Trained ACM, RLM-Qwen3-8B). So "small open model + explicit plan + RL ≈ frontier, at lower cost and latency" is the most promising angle.

### Gaps
- **No paper found that RL-trains an explicit two-stage planner→executor for long-context QA over files.** Closest: AgentFlow (planner trained in-the-flow), Kimi PARL (orchestrator), RAO and alphaXiv (recursive agents).
- **No same-subset, cost-reported comparison** of RL-trained small models against frontier prompting-only harnesses on OOLONG.

## 5. What open-source infrastructure exists for RL training of multi-turn, tool-using, long-context agents, and are there published recipes for training planner/executor or recursive (RLM-style) agents?

### Takeaway
- **Multi-turn agent RL is well supported in open source by late 2026:**
  - **SkyRL:** skyrl-train and skyrl-tx unified, plus skyrl-agent and skyrl-gym; Tinker API since Feb 2026; Harbor terminal-agent integration; v0.3.0 in Jul 2026.
  - **verl:** used by MemAgent, Mem-α, QwenLong-L1.5 and the FoldAgent re-implementation; VerlTool builds on it.
  - **Tinker:** a managed LoRA training API, used by RAO and Trained ACM.
  - **Prime Intellect** `verifiers` / Environments Hub / prime-rl: RLMEnv; prime-rl was used to train RLM-Qwen3-8B.
  - **AReaL:** used by RAO.
  - **Polar:** harness-agnostic RL, listed in NeMo Gym.
- **Published recipes now exist:**
  - Recursive agents: RLM-Qwen3-8B SFT, RAO, the alphaXiv RLM-RL recipe on SkyRL, Trained ACM SFT on Tinker.
  - Planner/orchestrator training: AgentFlow's Flow-GRPO, Kimi's PARL.
- **The shared credit-assignment trick:** broadcast the root or final-answer advantage to every turn and sub-call, and normalize for fan-out.

### Cited Findings

**Frameworks**
- **SkyRL** (NovaSky-AI GitHub README). — [GitHub](https://github.com/NovaSky-AI/SkyRL)
  - Components: `skyrl` (skyrl-train + skyrl-tx, a Tinker-API backend), `skyrl-agent` (long-horizon multi-turn agents) and `skyrl-gym` (Gymnasium-style tool environments for math, code, search and SQL).
  - Timeline:

    | Date | Release |
    |---|---|
    | 2025-05-06 | SkyRL-v0 |
    | 2025-05-20 | SkyRL-SQL |
    | 2025-06-26 | SkyRL-v0.1 and SkyRL-Gym |
    | 2025-10-06 | skyrl-tx |
    | 2025-11-26 | SkyRL-Agent |
    | **2026-02-13** | **Tinker API implemented** (Tinker scripts run on local GPUs) |
    | **2026-02-17** | **Harbor integration** for terminal-use agents |
    | 2026-07-16 | v0.3.0 |
    | 2026-09-01 | APEX-Agents long-horizon recipe |
    | 2026-10-16 | Beam 501B-A23B support |

  - A tutorial covers "Fully Async RL with In-Flight Weight Updates".
  - The README lists the external "Reinforcing Recursive Language Models" project as built on SkyRL.
  - No explicit memory or long-context recipe.
- **SkyRL-Agent paper** — "SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent". Shiyi Cao, Dacheng Li, Fangzhou Zhao, Shuo Yuan, Sumanth R. Hegde, Connor Chen, +9. arXiv 2511.16108, 2025-11-20. **[PP].** — [arXiv](https://arxiv.org/abs/2511.16108)
  - Asynchronous dispatcher, 1.55× faster than naive batching.
  - SA-SWE-32B is trained from Qwen3-32B purely with RL. The abstract cites 24.4% and 39.4% Pass@1 (the latter on SWE-Bench Verified, after further optimizations).
  - Works with SkyRL-train, VeRL and Tinker. Transfers to Terminal-Bench, BrowseComp-Plus and WebArena.
- **verl**
  - MemAgent: multi-conv DAPO; async mode builds on verl PR #1138. — [GitHub](https://github.com/BytedTsinghua-SIA/MemAgent)
  - Mem-α. — [HTML](https://arxiv.org/html/2509.25911)
  - QwenLong-L1.5: verl v0.4. — [HF](https://huggingface.co/Tongyi-Zhiwen/QwenLong-L1.5-30B-A3B)
  - FoldAgent re-implementation on verl's agent_loop. — [GitHub](https://github.com/sunnweiwei/FoldAgent)
- **VerlTool** — Dongfu Jiang, Yi Lu, Zhuofeng Li, Zhiheng Lyu, Ping Nie, +. arXiv 2509.01055, v3 2025-10-17. **[PP].** — [arXiv](https://arxiv.org/abs/2509.01055)
  - Unified framework for agentic RL with tools, kept upstream-aligned with verl.
  - Asynchronous rollouts give about a 2× speedup; tested across 6 domains.
- **Tinker (Thinking Machines).** — [Tinker](https://thinkingmachines.ai/tinker/)
  - Managed training API (`sample`, `forward_backward`, `optim_step`, `save_state`) using LoRA.
  - Models include Qwen3.6-35B-A3B, Qwen3.5-4B/9B, Qwen3.8-27B, Kimi-K2.6, GLM-5.3, DeepSeek-V4.1-Flash and GPT-OSS-120B.
  - Cookbook recipes include terminal agents, async RL and a Search-R1 replication.
  - Per-token pricing. The page makes no explicit "multi-turn" feature claim.
- **Prime Intellect:** `verifiers` with RLMEnv, the Environments Hub and prime-rl. — [blog](https://www.primeintellect.ai/blog/rlm)
  - prime-rl trained RLM-Qwen3-8B: batch 64, 300 steps, 48 H100-hours. — [RLM HTML](https://arxiv.org/html/2512.24601v3)
- **AReaL** trained RAO on TextCraft-Synth and DeepDive; Tinker (LoRA rank 32) trained it on Oolong-Real. — [RAO HTML](https://arxiv.org/html/2605.06639v2)
- **Polar** — "Polar: Agentic RL on Any Harness at Scale". Binfeng Xu, Hao Zhang, Shaokun Zhang, Songyang Han, Mingjie Liu, +. arXiv 2605.24220, 2026-05-22. **[PP].** — [arXiv](https://arxiv.org/abs/2605.24220)
  - Asynchronous rollout system for *any* harness: intercepts LLM API calls and rebuilds token-level trajectories.
  - Listed in NeMo Gym; a rewrite of its predecessor, ProRL Agent.

**Recipes: multi-conversation / step-wise credit assignment**
- **MemAgent:** the final-answer advantage is broadcast to every memory-update conversation. — [HTML](https://arxiv.org/html/2507.02259v2)
- **MemSearcher:** multi-context GRPO. — [arXiv](https://arxiv.org/abs/2511.02805)
- **ReSum-GRPO:** advantage broadcast across summary segments. — [arXiv](https://arxiv.org/abs/2509.13313)
- **AgentFlow's Flow-GRPO:** splits multi-turn learning into single-turn updates, gives every turn the same final outcome, and normalizes within groups. — [arXiv](https://arxiv.org/abs/2510.05592)
- **alphaXiv RLM-RL:** each turn is its own sample; children inherit the root's advantage; child loss is divided by the number of children. — [alphaXiv blog](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)

**Recipes: planner / orchestrator training**
- **AgentFlow** — "In-the-Flow Agentic System Optimization for Effective Planning and Tool Use". Zhuofeng Li, Haoxiang Zhang, Seungju Han, Sheng Liu, Jianwen Xie, Yu Zhang, +3. arXiv 2510.05592, v2 2026-07-22. **[PR] ICLR 2026 Oral.** — [arXiv](https://arxiv.org/abs/2510.05592)
  - Four modules (planner, executor, verifier, generator) share an evolving memory. Only the planner is trained, in-the-flow, with Flow-GRPO.
  - 7B backbone gains over top baselines: +14.9% search, +14.0% agentic, +14.5% math, +4.1% science. Beats GPT-4o.
- **Kimi K2.5 PARL:** trainable orchestrator, frozen sub-agents, staged reward shaping (r_parallel, r_finish, r_perf). — [Kimi blog](https://www.kimi.com/blogs/kimi-k2-5.html)

**Recipes: recursive (RLM-style) agents**
- **RLM-Qwen3-8B** (SFT). — [RLM HTML](https://arxiv.org/html/2512.24601v3)
  - Data: Qwen3-Coder-480B RLM runs on 750 LongBench Pro tasks produced 2,250 trajectories; 1,072 were kept after filtering out zero scores and single-turn runs; each root turn becomes one SFT example.
  - Training: prime-rl, 48 H100-hours.
  - A separate RLVR run trained Qwen3-4B-Instruct on MRCRv2 for 150 steps.
- **RAO.** — [RAO HTML](https://arxiv.org/html/2605.06639v2)
  - One shared policy acts at every node of the execution tree.
  - Leave-one-out advantage with a CISPO-style objective.
  - Node reward = the node's own success + λ × the mean success rate of its children (λ = 0.4 on Oolong-Real).
  - Inverse-frequency weighting by depth.
  - G = 8 trees per task; asynchronous with staleness ≤3.
  - A success-*count* bonus caused runaway sub-agent spawning.
- **alphaXiv RLM-RL on SkyRL.** — [alphaXiv blog](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)
  - Qwen3.5-4B; cold-start SFT on only dozens of traces (larger SFT sets caused entropy collapse).
  - GRPO with KL; 1 node of 8×H200; batch 16, group 8, up to 4 children per parent.
  - REPL-timeout race conditions appeared at about 512 concurrent rollouts.
- **Trained ACM:** SFT on Tinker with LoRA rank 32; an RL stage was tried and abandoned as unstable. — [HTML](https://arxiv.org/html/2610.02404v1)
- **CAMG-RL:** RL for file and shell memory with fully asynchronous PPO. — [arXiv](https://arxiv.org/abs/2609.34422)

### Inferences
- **A concrete path for the target system on SkyRL** (synthesized from the recipes above, not a published recipe):
  1. **Instrument the rollout.** Treat plan and executor turns as step-wise samples, via a skyrl-agent / skyrl-gym environment, or use Polar-style call interception to keep the existing harness unchanged.
  2. **Cold-start SFT.** Rejection-sample from a strong teacher: about 1K trajectories as for RLM-Qwen3-8B, or dozens to hundreds per the alphaXiv post.
  3. **RL.** GRPO or DAPO, with the final-answer reward broadcast to the plan, every executor step and every `llm_query` sub-call, normalized by fan-out.
     - Optional process terms: plan executability or validity, a cost penalty in the spirit of FoldGRPO and Kimi's staged shaping, or an information-gain reward (InfoMem).
  4. **Length curriculum.** As in QwenLong-L1's progressive scaling, MemAgent's 32K → 60K stages, or RAO's 32K training / 256K inference.
- **Compute in published small-scale runs:** from 48 H100-hours (SFT) to 32 H100s for about 3 days (Mem-α) to one 8×H200 node (alphaXiv).
- **Documented risks:**

  | Risk | Source |
  |---|---|
  | RL instability; collapse to easy strategies | Trained ACM |
  | Runaway sub-agent spawning under count-based bonuses | RAO |
  | "Serial collapse" (orchestrator stops parallelizing) | Kimi |
  | Small models unable to use the scaffold before SFT | alphaXiv |
  | Sandbox / REPL concurrency bugs | alphaXiv |
  | Released code that differs from the paper's training code | FoldAgent |

### Gaps
- **prime-rl:** official documentation not opened.
- **Framework comparison:** no head-to-head benchmark of the frameworks was found.
- **SkyRL step-wise training:** the README does not document it (only the fully-async tutorial title). The claim that SkyRL supports step-wise multi-turn RL comes from the assignment brief and is consistent with the alphaXiv recipe built on SkyRL, but I did not verify it in SkyRL's docs.
- **verl add-ons not opened:** search excerpts mentioned VeRL-Tinker (Aug 2026), "uni-agent" on verl (May 2026) and a verl RFC to make agentic RL first-class. None were verified.
- **Training compute** for Context-Folding and QwenLong-L1.5 was not found in the pages I opened.
