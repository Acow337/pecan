# Plan-then-Execute (Planner–Executor) Agent Architectures: Evidence, 2025–2026 Advances, and Long-Context Applications

Conventions:
- **[PR]** = peer-reviewed (venue as stated on the arXiv comments/journal-ref field, the ACL Anthology, or the conference site).
- **[Preprint]** = arXiv only, no venue listed on the page I opened.
- **[Under review]** = OpenReview submission.
- **[Blog]** = lab or company engineering post.

Every item was opened in this session, mostly the arXiv abstract page and the full text where noted. Numbers come from what I could read, usually the abstract, so baselines and absolute scores are often missing. Wording is paraphrased. Quotation marks appear only around coined terms or method names, plus one short sentence. All searches used generic topic terms only.

## Q1. Foundations and key results: when does a separate planner help, and when does it hurt, compared with ReAct-style interleaving?

### Takeaway
Plan-first designs have a strong 2023–2024 record on **efficiency**: fewer tokens, lower latency and parallel tool calls. Their **accuracy** record is mixed. Controlled 2025–2026 evidence shows:
- Static up-front plans tie ReAct or lose to it in environments that need adaptation.
- Declared plans are often not followed: only 22–45% of generic Plan+ReAct trajectories keep their declared structure.
- A weak plan hurts more than having no plan.
- Execution errors still compound even when a correct plan is handed to the model.

The 2026 consensus is **hybrid**: plan explicitly, but scope each sub-task's context, replan locally or incrementally, and learn *when* and *what* to plan.

### Cited Findings
**2023–2024 foundations**
- **ReWOO.**
  - Separates reasoning (the plan) from tool observations.
  - Reports 5x token efficiency and about a 4% accuracy gain on HotpotQA, plus robustness when tools fail.
  - Illustrates offloading reasoning from a 175B GPT-3.5 to a 7B LLaMA.
  - The abstract gives no absolute numbers.

  Binfeng Xu et al., 23 May 2023, arXiv:2305.18323 [Preprint; no venue on the arXiv page] — [arXiv](https://arxiv.org/abs/2305.18323)
- **Plan-and-Solve prompting.**
  - The model first drafts a plan that splits the task into subtasks, then carries them out.
  - Aimed at missing-step errors; PS+ also targets calculation errors.
  - On GPT-3 it beats Zero-shot-CoT on all ten datasets, roughly matches or beats Zero-shot Program-of-Thought, and is comparable to 8-shot CoT on math.

  Lei Wang et al., May 2023, arXiv:2305.04091, ACL 2023 [PR] — [arXiv](https://arxiv.org/abs/2305.04091)
- **LLMCompiler.**
  - The planner emits a dependency graph of function calls; a task-fetching unit and an executor run them in parallel.
  - Versus ReAct (all maxima): up to 3.7x faster, up to 6.7x cheaper, and up to about 9% more accurate.

  Sehoon Kim, Suhong Moon, Ryan Tabrizi, Nicholas Lee, Michael W. Mahoney, Kurt Keutzer, Amir Gholami; Dec 2023 (v3 Jun 2024); arXiv:2312.04511; ICML 2024 [PR] — [arXiv](https://arxiv.org/abs/2312.04511)
- **LangChain "Plan-and-Execute Agents" (13 Feb 2024).** Describes three variants:
  - Basic plan-and-execute: replans after execution.
  - ReWOO: steps reference earlier outputs through variables; no replanning loop.
  - LLMCompiler: a DAG plus a "joiner" that decides whether to answer or replan.

  Claims speed, cost and quality gains over ReAct, but its only number is LLMCompiler's speedup (3.6x), cited from that paper rather than measured. Stated drawback: execution in basic plan-and-execute and ReWOO stays serial. [Blog] — [LangChain blog](https://www.langchain.com/blog/planning-agents)

**2025–2026: evidence that a separate planner helps**
- **Plan-and-Act.**
  - Planner plus executor for web agents.
  - Trains the planner with synthetic data: ground-truth trajectories are annotated with feasible plans.
  - Reports 57.58% success on WebArena-Lite and 81.36% on text-only WebVoyager, both labeled state of the art.

  Erdogan, Lee, Kim, Moon, Furuta, Anumanchipalli, Keutzer, Gholami; Mar–Apr 2025; arXiv:2503.09572; ICML 2025 [PR] — [arXiv](https://arxiv.org/abs/2503.09572)
- **Task-Decoupled Planning (TDP).**
  - Argues that step-wise (ReAct-like) and one-shot planning both suffer from "entangled contexts": one long history spanning sub-tasks lets errors spread into unrelated decisions and makes recovery costly.
  - Training-free. A Supervisor builds a DAG of sub-goals; a Planner and an Executor each work in a scoped per-sub-task context, so replanning stays local.
  - Beats unnamed strong baselines on TravelPlanner, ScienceWorld and HotpotQA, and cuts tokens by up to 82%.
  - The abstract has no accuracy numbers and names no baselines.

  Yunfan Li, Bingbing Xu, Xueyun Tian, Xiucheng Xu, Huawei Shen; 12 Jan 2026; arXiv:2601.07577 [Preprint] — [arXiv](https://arxiv.org/abs/2601.07577)
- **Planning-as-Routing.**
  - The model declares one of four planning modes; a deterministic dispatcher sends the task to a dedicated executor for that mode.
  - Versus generic Plan+ReAct: ALFWorld success 0.48→0.92; SWE-bench Verified 0.36→0.44.
  - The best mode varies by benchmark (Search on ALFWorld, Hierarchical on SWE-bench) and sometimes by model.

  Oota, Herrera, Cabot, López de Prado, Khan; 29 Sep 2026; arXiv:2609.38108 [Preprint] — [arXiv](https://arxiv.org/abs/2609.38108)
- **Anthropic multi-agent research system.**
  - The lead agent saves its plan to memory so it survives truncation beyond 200K tokens.
  - It splits work into subagent tasks with explicit objectives, output formats and boundaries, then re-evaluates after each round, because research is path-dependent.
  - Multi-agent (Opus 4 lead with Sonnet 4 subagents) beat single-agent Opus 4 by 90.2% on an internal research eval.
  - On BrowseComp, token usage alone explained 80% of performance variance; three factors explained 95%.
  - Multi-agent runs use about 15x the tokens of chat.

  13 Jun 2025 [Blog] — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)

**2025–2026: evidence that a separate or static planner hurts, or that the gain is fragile**
- **ReflAct (EMNLP 2025 main) [PR].**
  - Includes a home-made "Plan-and-Act" baseline built on Plan-and-Solve: it plans at step 1, then acts without further reasoning. This is not Erdogan et al.'s system.
  - The authors attribute its shortfalls to weaker models failing to keep and follow the initial plan.
  - ReflAct itself, at 93.3% on ALFWorld with GPT-4o, beat both baselines.

  Success rates (%), Plan-and-Act vs ReAct:

  | Backbone | ALFWorld | ScienceWorld | Jericho |
  |---|---|---|---|
  | GPT-4o | 85.8 vs 85.1 | 55.0 vs 55.9 | 20 vs 20 |
  | GPT-4o-mini | 59.0 vs 53.0 | 35.5 vs 37.0 | 15 vs 15 |
  | Llama-3.1-8B | 30.6 vs 29.1 | 14.7 vs 27.5 | 0 vs 0 |
  | Llama-3.1-70B | 81.3 vs 81.3 | 52.6 vs 53.1 | 10 vs 10 |

  So the static plan is about equal or better on ALFWorld, worse on ScienceWorld, and tied on Jericho. Kim et al., EMNLP 2025, pp. 33433–33465 — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1697/); table read from [arXiv HTML 2505.15182](https://arxiv.org/html/2505.15182)
- **Learning When to Plan.**
  - Planning before every step (as in ReAct-style setups) is computationally expensive and degrades long-horizon performance; never planning caps performance.
  - A dynamic-planning agent trained with SFT then RL in Crafter is more sample-efficient and reaches complex goals more reliably.
  - Human-written plans steer it beyond its unaided ability, but only after RL.
  - The abstract has no numbers.

  Paglieri, Cupiał, Cook, Piterbarg, Tuyls, Grefenstette, Foerster, Parker-Holder, Rocktäschel; v1 Sep 2025, v3 17 Feb 2026; arXiv:2509.03581 [Preprint on the arXiv page; a NeurIPS 2026 listing appeared in search results but I did not open it] — [arXiv](https://arxiv.org/abs/2509.03581)
- **From Plan to Action: How Well Do Agents Follow the Plan?**
  - 21,120 SWE-agent trajectories, 4 LLMs, 8 plan variants, SWE-bench Verified and Pro.
  - Plan violations occur, and periodic reminders reduce them.
  - Supplying the standard plan improves issue resolution.
  - A weak plan hurts more than no plan.
  - Adding task-relevant steps early can hurt when they clash with the model's own strategy.

  Shuyang Liu, Saman Dehghan, Jatin Ganhotra, Martin Hirzel, Reyhaneh Jabbarvand; Apr 2026 (v3 Aug 2026); arXiv:2604.12147; ACM DOI 10.1145/3832783.3834400 listed, venue not named. A same-titled IBM Research publication page appeared in search results. — [arXiv](https://arxiv.org/abs/2604.12147)
- **Plan Declaration–Execution Gap.**
  - In the Planning-as-Routing paper (arXiv:2609.38108), only **22–45%** of generic Plan+ReAct trajectories kept their declared structure; longer plans degraded most.
  - Models also do not reliably choose the best planning mode for a task.

  [Preprint] — [arXiv](https://arxiv.org/abs/2609.38108)
- **The Illusion of Diminishing Returns.**
  - Isolates *execution* by giving the model the needed knowledge and the plan up front.
  - Per-step accuracy still falls as tasks lengthen. The cause is a "self-conditioning" effect: models make more errors once their own earlier mistakes are in context.
  - Scale alone does not fix this; thinking (sequential test-time compute) mitigates it.

  Sinha, Arun, Goel, Staab, Geiping; Sep 2025 (v3 Mar 2026); arXiv:2509.09677; ICLR 2026 [PR] — [arXiv](https://arxiv.org/abs/2509.09677)
- **Testing the Planning Claims of LLM-Based Agents against Formal Semantics.**
  - Tasks are phrased in natural language but checked against a hidden PDDL model: 5 domains, 4 models, 6 prompting strategies, 3 agent architectures.
  - Best configuration: 78% solved offline vs 40% online, where agents mostly act without checking state.
  - Fewer than 10% of episodes recognize an unsolvable task.
  - Elaborate prompting costs about 5–22x the tokens of direct prompting, with no visible payoff.
  - Results varied more by model than by prompting strategy or architecture.
  - Conclusion: "Claims that agents can plan require evidence from validated action traces."

  Miro-Lopez-Feliu et al., 15 Oct 2026, arXiv:2610.22469 [Preprint] — [arXiv](https://arxiv.org/abs/2610.22469)
- **Comparisons in the wild are often confounded.**
  - In an ICLR 2027 submission (FORAGE, an agentic-retrieval benchmark), an author reply reports Recall@10 of 31.59 for Gemma-4-31B under ReAct and 36.88 for GPT-OSS-120B under plan-then-execute.
  - Model and architecture both differ, so the gap cannot be attributed to planning.

  [Under review], OpenReview forum hQZTQjkkhH, read via the [OpenReview search API](https://api2.openreview.net/notes/search?term=plan-then-execute&type=terms&content=all&group=all&source=all&limit=25)

### Inferences
- The best-supported benefit of plan-first is **efficiency and predictability** (ReWOO; LLMCompiler; TDP with up to 82% fewer tokens), not accuracy. Accuracy gains appear mainly when one of these holds:
  - the plan is trained or of high quality (Plan-and-Act);
  - execution goes to a dedicated executor that enforces the plan (Planning-as-Routing);
  - contexts are scoped per sub-task (TDP).
- "Plan constrains execution and reduces error accumulation" is plausible, but 2026 evidence says it must be **measured, not asserted**:
  - Sinha et al. show execution errors compound even with a given plan.
  - The 22–45% structure-preservation figure shows plans are often not executed as declared when an LLM executor can deviate.
  - The IBM study shows bad plans are worse than none.
- For the target system, the claim calls for three direct measurements:
  - plan adherence (executor deviations from the written plan);
  - per-step error rate by position in the plan;
  - error localization.

  Final-accuracy comparisons against RLM alone are not enough.
- ReflAct's results suggest a fully static plan is risky when information needed for later steps only appears during execution, as in ScienceWorld. In long documents, the analogue is not knowing where the evidence sits until chunks are read.
  - A bash-probing planner partly mitigates this by observing file structure before it plans.
  - Replanning or incremental plan growth (see Q4) is still the 2026 norm.
- The finding that model choice outweighs architecture (formal-semantics study; Anthropic's token-variance result) means comparisons must hold the model and token budget fixed. Otherwise plan-vs-ReAct differences cannot be interpreted, as the confounded FORAGE comparison shows.

### Gaps
- I found no large, controlled 2025–2026 head-to-head of plan-then-execute vs ReAct on long-context QA with model and budget held fixed. Most quantitative plan-vs-ReAct numbers come from 2023–2024 papers or from embodied and web tasks.
- Several 2026 abstracts (TDP, Planning-as-Routing, IBM) omit absolute baselines or effect sizes, and I did not read their full tables.
- I could not confirm from the abstract whether Plan-and-Act's 57.58% depends on dynamic per-step replanning.
- A search result pointed to a LegalAgentBench comparison of Plan-and-Execute vs ReAct (arXiv:2504.16563, GoalAct). I did not open it, so it is not used.

## Q2. Which 2025–2026 works train planners, or planner and executor jointly, with RL or other learning, and what gains did they report?

### Takeaway
2025–2026 moved decisively from prompted planners to **trained** ones:
- **AgentFlow** (ICLR 2026 oral) trains *only the planner*, inside the live multi-turn loop, with Flow-GRPO. It reports roughly +14–15% average gains on search, agentic and math tasks.
- **CoDA** (WSDM'26 oral), **HiMAC**, **DAGent** (NeurIPS 2026) and **ConPAct** co-train or co-evolve planner and executor.
- **Learning When to Plan** learns *when* to plan.
- For long context specifically, the decomposition policy itself is now being trained: RLM-Qwen3-8B, MemAgent (ICLR 2026 oral), recursive models (ICML 2026), and RL for RLMs.

### Cited Findings
- **AgentFlow ("In-the-Flow Agentic System Optimization for Effective Planning and Tool Use").**
  - Four modules (planner, executor, verifier, generator) coordinate through an evolving memory.
  - Only the **planner** is optimized, on-policy inside the multi-turn loop, using **Flow-GRPO**.
  - One verifiable outcome reward for the whole trajectory is applied to every turn, with group-normalized advantages.
  - Across ten benchmarks with a 7B backbone, it beats top baselines by +14.9% (search), +14.0% (agentic), +14.5% (math) and +4.1% (science).
  - Reportedly surpasses larger proprietary models such as GPT-4o.
  - The abstract does not say whether gains are absolute or relative.

  Zhuofeng Li, Haoxiang Zhang, Seungju Han, Sheng Liu, Jianwen Xie, Yu Zhang, Yejin Choi, James Zou, Pan Lu (project site on a stanford.edu subdomain); Oct 2025, v2 Jul 2026; arXiv:2510.05592; ICLR 2026 Oral [PR] — [arXiv](https://arxiv.org/abs/2510.05592)
- **CoDA.**
  - Addresses "Context Explosion" in RL-trained agents.
  - One LLM backbone plays two isolated roles: a Planner working in a short strategic context, and an Executor using tools in a temporary, separate workspace.
  - Both roles are trained end-to-end with **PECO** (Planner-Executor Co-Optimization) using a trajectory-level reward.
  - Reports significant gains on complex multi-hop QA and stable performance in long-context settings where baselines degrade badly.
  - No numbers in the abstract.

  Xuanzhang Liu et al., 14 Dec 2025, arXiv:2512.12716, WSDM '26 Oral [PR] — [arXiv](https://arxiv.org/abs/2512.12716)
- **HiMAC.**
  - Splits macro-level planning (a structured blueprint) from micro-level execution.
  - Uses critic-free hierarchical policy optimization with hierarchical relative advantage estimation.
  - Alternates planner exploration and executor adaptation to reduce non-stationarity.
  - Claims state of the art on ALFWorld, WebShop and Sokoban, better sample efficiency, and that adding structure matters more than scaling the model.
  - No numbers in the abstract.

  Hongbo Jin et al., Mar 2026 (v2 May 2026), arXiv:2603.00977 [Preprint] — [arXiv](https://arxiv.org/abs/2603.00977)
- **DAGent ("Evaluate-then-Grow Planning for Deep Research Agents").**
  - A DAG multi-agent system. The Orchestrator grows the plan in batches, each conditioned on confidence and uncertainty signals from completed nodes.
  - **DAGRPO** adapts GRPO with topology-aware credit for Executor rollouts, plus a regularizer that rewards structurally compliant Orchestrator plans.
  - With Qwen3-235B-A22B: +5.3, +5.8 and +2.0 points over the best training-free baseline on BrowseComp-Plus, GAIA and xbench-DeepSearch.
  - On Qwen3-8B: DAGRPO gains +3.0 average Pass@1 over outcome-only GRPO at the same budget.

  Hanwen Liu, Yuanfu Sun, Qiaoyu Tan; Sep–Dec 2026; arXiv:2609.39154; NeurIPS 2026 [PR] — [arXiv](https://arxiv.org/abs/2609.39154)
- **Consistent Plan-Act (ConPAct).**
  - Has planner and actor make structured state assertions, and finds a systematic "planner-actor state mismatch".
  - Fix: relay detected contradictions to both agents, and fine-tune both on curated consistent behavior. RL is not mentioned.
  - MiniGrid success rose from 38.6% to 54.4%; the model is named as "GPT-5.6-sol/terra".

  Heng-Zhuang Li et al., 30 Sep 2026, arXiv:2609.38891 [Preprint] — [arXiv](https://arxiv.org/abs/2609.38891)
- **Learning When to Plan.**
  - SFT on synthetic data primes dynamic planning; RL in long-horizon environments (Crafter) refines it.
  - The result is more sample-efficient and more reliable on complex goals.
  - Human plans help only after RL.

  arXiv:2509.03581 [Preprint] — [arXiv](https://arxiv.org/abs/2509.03581)
- **Plan-and-Act.** Planner trained on synthetic plan annotations of ground-truth trajectories; this is data generation for supervised training, not RL. 57.58% on WebArena-Lite. ICML 2025 [PR] — [arXiv](https://arxiv.org/abs/2503.09572)
- **RLM-Qwen3-8B.**
  - Post-trains an 8B model to work as an RLM natively.
  - +28.3% average over Qwen3-8B run as an RLM; approaches vanilla GPT-5 on three long-context tasks. The paper calls this initial evidence.
  - Cheaper and over 3x faster than base Qwen3-8B as an RLM, which the authors attribute to fewer errors and better decisions.

  Zhang, Kraska, Khattab, arXiv:2512.24601 v3 (11 May 2026) [Preprint] — [arXiv](https://arxiv.org/abs/2512.24601), [HTML v3](https://arxiv.org/html/2512.24601v3)
- **"Reinforcing Recursive Language Models" (alphaXiv blog; Daniel Kim and Rehaan Ahmad; 13 May 2026) [Blog].**
  - RL on Qwen3.5-4B as an RLM. Parent and child calls share one policy, and children inherit the parent's GRPO advantage.
  - The untrained model scored pass@16 = 0 even with a strong prompt.
  - Training used an SFT warm-start on a few dozen filtered teacher traces (more SFT caused entropy collapse), then RL with rubric-based judge rewards.
  - Single-paper judge score went from about 0.6 to 0.8; multi-paper training rubric from 0.3 to 0.6.
  - On eval the 4B model falls somewhat below Sonnet's 0.607 average rubric score; no exact figure is given.
  - About 7 s per query, versus over 60 s for Sonnet-based RLMs.

  — [alphaXiv blog](https://alphaxiv.org/blog/reinforcement-learning-for-rlms)
- **Prime Intellect, "Recursive Language Models: the paradigm of 2026" (Sebastian Müller; 1 Jan 2026) [Blog].**
  - Implements an RL training environment for RLMs (RLMEnv, with parallel sub-LLM batching and a revisable answer variable).
  - Argues the key next step is learning context management end-to-end with RL.
  - Its untrained GPT-5-mini results are mixed (see Q3).

  — [Prime Intellect](https://www.primeintellect.ai/blog/rlm)
- **Recursive Models for Long-Horizon Reasoning.**
  - Claims a proof that recursive decomposition needs exponentially less active context than single-sequence methods such as summarization.
  - A 3B model trained to use recursion reportedly clearly beats frontier LLMs on Boolean satisfiability.
  - No numbers on the page.

  Chenxiao Yang, Nati Srebro, Zhiyuan Li; ICML 2026 poster [PR] — [ICML 2026](https://icml.cc/virtual/2026/poster/61752)
- **MemAgent.**
  - An RL-trained reader that processes a document segment by segment with an overwrite memory. Training uses extended DAPO over multiple conversations with independent contexts.
  - Trained with an 8K context on 32K text.
  - Extrapolates to a 3.5M-token QA task with under 5% loss, and scores 95%+ on RULER at 512K.

  Hongli Yu et al., Jul 2025 (v2 Jul 2026), arXiv:2507.02259, ICLR 2026 Oral [PR] — [arXiv](https://arxiv.org/abs/2507.02259)
- **SmartChunk Retrieval.**
  - A planner predicts the best chunk abstraction level for each query in long-document QA; it is trained with an RL scheme called STITCH.
  - Claims to beat state-of-the-art RAG baselines at lower cost on 5 QA benchmarks plus 1 out-of-domain set.
  - No numbers in the abstract.

  Xuechen Zhang et al., v1 17 Dec 2025, arXiv:2602.22225 [Preprint] — [arXiv](https://arxiv.org/abs/2602.22225)
- **Multi-orchestration RL (ICLR 2027 submission).**
  - Trains agents across a pool of orchestrations, including Plan-then-Execute (ALFWorld) and Plan-then-Shop (WebShop), rather than one fixed orchestration such as ReAct.
  - An author reply says ReAct starts with the highest reward, but its search use atrophies within about 30 RL steps.

  "Breaking the Orchestration Monoculture…", OpenReview forum 4kWaRylmcv [Under review] — [OpenReview search API](https://api2.openreview.net/notes/search?term=plan-then-execute&type=terms&content=all&group=all&source=all&limit=25)

### Inferences
- The most transferable recipe for a system whose planner emits a discrete, verifiable plan is **AgentFlow-style planner-only RL**: keep the executor fixed and broadcast the final-answer reward to the plan.
  - The target's strict two-step-type DSL (bash / llm_query) is a small, checkable action space, which suits this well.
  - DAGent's structural-compliance regularizer suggests adding a reward term for well-formed, executable plans.
- Joint training (CoDA's PECO, HiMAC's co-evolution) is stronger but costlier. HiMAC explicitly warns about planner/executor non-stationarity.
- The long-context competitor (RLM) is itself now being *trained*: RLM-Qwen3-8B, RL for RLMs, Prime Intellect's environment. A prompted, untrained planner will likely be compared against trained RLM-style policies by late-2026 reviewers.
  - The cheapest upgrade is SFT on synthetic or teacher plans (Plan-and-Act; the alphaXiv warm-start), followed by RL.
- Learning When to Plan and DAGent both argue *against* one up-front commitment. A trained policy that decides when to plan or replan is the state of the art for long horizons.

### Gaps
- I found no verified 2025–2026 paper that RL-trains a *bash-probe-only planner* emitting a static plan for long-context QA. This looks like an open niche, though absence is not proven.
- Most RL-planner abstracts (CoDA, HiMAC, SmartChunk) give no numbers. AgentFlow's abstract page does not say whether its gains are absolute or relative.
- A 2026 survey surfaced in search ("Towards Long-Horizon Agents", preprints.org) reportedly contrasts M-GRPO and MATPO for planner/sub-agent credit assignment. I did not open it, so this is unverified.

## Q3. Planning specifically for long documents, long-context QA and multi-document aggregation, and how it compares with RLM-style open exploration

### Takeaway
Plan-based long-document methods predate RLM: PEARL (2023), Chain of Agents (2024), ToM (EMNLP 2025), and DisCIPL's planner-written inference programs (COLM 2025). Since RLM appeared (Dec 2025), follow-up work has moved toward **constraining** its open-ended REPL:
- **λ-RLM** (Mar 2026) replaces model-written recursive code with typed, pre-verified combinators. It wins 29 of 36 model-task comparisons against standard RLM, reports up to +21.9 accuracy points and up to 4.1x lower latency, and claims formal termination and cost bounds.
- **SRLM** (Mar 2026) finds that *program selection*, not recursion, drives RLM's results, and that RLMs often *hurt* within the native context window.

"Structured plan vs open REPL" is therefore an active, contested axis in 2026. λ-RLM is the closest prior art to "plan constrains execution vs RLM".

### Cited Findings
**Pre-RLM plan / decomposition methods for long documents**
- **PEARL.**
  - Three prompting stages over long documents: action mining, plan formulation, plan execution.
  - Questions become action sequences (e.g., SUMMARIZE, FIND_EVENT, FIND_RELATION) executed over the text with GPT-4.
  - Beats zero-shot and CoT prompting on a hard QuALITY subset; ablations show each stage matters.
  - No numbers in the abstract.

  Simeng Sun, Yang Liu, Shuohang Wang, Chenguang Zhu, Mohit Iyyer; 23 May 2023; arXiv:2305.14564 [Preprint; no venue on the arXiv page] — [arXiv](https://arxiv.org/abs/2305.14564)
- **Chain of Agents.**
  - Worker agents read sequential segments and pass messages along; a manager agent aggregates.
  - Up to 10% better than RAG, full-context and multi-agent baselines.

  Yusen Zhang, Ruoxi Sun, Yanfei Chen, Tomas Pfister, Rui Zhang, Sercan Ö. Arik; Jun 2024; arXiv:2406.02818 [Preprint; no venue on the arXiv page] — [arXiv](https://arxiv.org/abs/2406.02818)
- **ToM (Tree-oriented MapReduce).**
  - Builds a DocTree from the document's heading hierarchy.
  - Map produces per-node rationales; Reduce resolves conflicts among sibling nodes, bottom-up.
  - Claims to significantly beat divide-and-conquer frameworks and RAG on 70B+ LLMs. No numbers in the abstract.

  Jiani Guo et al.; 1 Nov 2025; arXiv:2511.00489; EMNLP 2025 Main [PR] — [arXiv](https://arxiv.org/abs/2511.00489)
- **DisCIPL ("Self-Steering Language Models").**
  - A Planner LM writes a task-specific inference program that populations of small Follower LMs execute.
  - With Followers such as Llama-3.2-1B and Qwen3-1.7B, it matches and sometimes beats GPT-4o and o1 on constrained-generation tasks.
  - The authors present it as making reasoning checkable and efficient.

  Gabriel Grand, Joshua B. Tenenbaum, Vikash K. Mansinghka, Alexander K. Lew, Jacob Andreas; Apr 2025; arXiv:2504.07081; COLM 2025 [PR] — [arXiv](https://arxiv.org/abs/2504.07081)
- **"LLM Map-Reduce" design pattern.**
  - Each untrusted item is processed by an isolated LLM with constrained output.
  - Reduce is either a non-LLM function or an LLM that sees only strictly formatted outputs.
  - Stated limitation: it only works when the task splits into independent per-item operations, and the controller may struggle to plan that split.

  Beurer-Kellner et al.; Jun 2025; arXiv:2506.08837 [Preprint] — [arXiv HTML v3](https://arxiv.org/html/2506.08837v3)

**RLM and its 2026 follow-ups**
- **Recursive Language Models.**
  - The prompt is treated as an external environment in a Python REPL; the model writes code to inspect, slice and recurse via sub-calls.
  - Handles inputs about 100x beyond the context window.
  - Median gains of GPT-5 RLM: +26% vs a compaction agent, +130% vs CodeAct with sub-calls, +13% vs Claude Code.

  Alex L. Zhang, Tim Kraska, Omar Khattab; v1 31 Dec 2025, v3 11 May 2026; arXiv:2512.24601 [Preprint] — [arXiv](https://arxiv.org/abs/2512.24601)
- **RLM Table 1, GPT-5 rows** (sub-calls use GPT-5-mini). Score, with mean ± SD cost per run where noted — [HTML v3](https://arxiv.org/html/2512.24601v3):

  | Method | CodeQA | BrowseComp-Plus (1K docs) | OOLONG | OOLONG-Pairs (F1) |
  |---|---|---|---|---|
  | Base | 24.0* | 0.0* | 44.0 | 0.1 |
  | Compaction | 58.0 | 70.5 ($0.57 ± $0.10) | 46.0 | 0.1 |
  | CodeAct + BM25 | 22.0* | 51.0 | 38.0 | 24.7 |
  | RLM depth 0 (no sub-calls) | 58.0 | 88.0 ($0.44 ± $0.90) | 36.0 | 43.9 |
  | RLM depth 1 | 62.0 ($0.11 ± $0.10) | 91.3 ($0.99 ± $1.22) | 56.0 ($0.43 ± $0.85) | 58.0 ($0.33 ± $0.20) |

  \* = runs sometimes hit input-context limits.
- **RLM cost behavior and failure modes (v3)** — [HTML v3](https://arxiv.org/html/2512.24601v3):
  - Cost standard deviations often exceed means. Outlier trajectories, where the RLM struggles to find an answer, pull the mean up.
  - All LM calls ran sequentially, which slowed runs.
  - Without an explicit warning in the prompt, Qwen3-Coder issued thousands of sub-calls on basic tasks.
  - 16% of turns in the Qwen3-Coder training trajectories misused the final-answer tag.
  - Models sometimes returned a *plan* as their final answer.
  - The stated limitations include exploding sub-call costs and under-explored guardrails.
  - The emergent strategy is to probe the input, then decompose.
  - Explicit decomposition *hints* lifted GPT-5.2 on LongCoT-mini from 50.6 (plain RLM) to 65.6; the base model scored 38.7.
- **λ-RLM ("The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus").**
  - Argues that RLM's open-ended REPL makes runs hard to verify, predict and analyze.
  - Replaces it with a typed functional runtime: a compact library of pre-verified combinators, with neural calls only on bounded leaf subproblems.
  - Claims termination, closed-form cost bounds, controlled accuracy scaling with recursion depth, and an optimal partition rule under a simplified cost model.
  - Across 9 base models × 4 long-context tasks: wins 29/36 comparisons against standard RLM, raises average accuracy by up to 21.9 points, and cuts latency by up to 4.1x. The abstract does not explicitly name the baseline for the last two figures, presumably RLM.

  Amartya Roy, Rasul Tutunov, Xiaotong Ji, Matthieu Zimmer, Haitham Bou-Ammar; 20 Mar 2026; arXiv:2603.20105 [Preprint]; code at github.com/lambda-calculus-LLM/lambda-RLM — [arXiv](https://arxiv.org/abs/2603.20105)
- **SRLM ("Recursive Language Models Meet Uncertainty: The Surprising Effectiveness of Self-Reflective Program Search for Long Context").**
  - RLM's results depend heavily on which context-interaction programs get selected.
  - SRLM ranks candidate programs using self-consistency, reasoning length and verbalized confidence. It reaches up to 22% over RLM at an equal time budget.
  - Recursion itself is not the main performance driver.
  - Within the native window, recursive RLMs often perform worse than the base model.
  - RLM is weaker on semantically demanding tasks.

  Keivan Alizadeh, Parshin Shojaee, Minsik Cho, Mehrdad Farajtabar; 7 Mar 2026; arXiv:2603.15653 [Preprint] — [arXiv](https://arxiv.org/abs/2603.15653)
- **"Think, But Don't Overthink: Reproducing Recursive Language Models."**
  - Uses DeepSeek v3.2 and Kimi K2 on S-NIAH and OOLONG.
  - Depth-1 RLM helps on harder reasoning tasks. Depth-2 recursion, or using RLM for simple retrieval, hurts; the author calls this overthinking.
  - Time and token costs grow sharply; one example goes from 3.6 s to 344.5 s.

  Daren Wang; 3 Mar 2026; arXiv:2603.02615 [Preprint] — [arXiv](https://arxiv.org/abs/2603.02615)
- **Prime Intellect RLM environment** (GPT-5-mini, untrained, 50 rollouts per setting). Results are mixed:
  - RLM clearly better on real-data Oolong.
  - RLM worse on math-python.
  - DeepDive: worse without hints, better with hints.
  - Labeled synthetic Oolong: the RLM never called sub-LLMs, and regex alone scored perfectly.
  - Wall-clock time rose in every environment, and sub-LLMs were underused.

  [Blog] — [Prime Intellect](https://www.primeintellect.ai/blog/rlm)
- **LangChain Deep Agents with RLMs (Sydney Runkle; 1 Jul 2026).**
  - Frames REPL use as grep, partition, map and reduce operations.
  - Argues code provides "deterministic coverage": a loop is guaranteed to visit every batch.
  - OOLONG AgNews, without vs with REPL: 0.58 vs 0.67 at 64k tokens (21 examples × 5 runs); 0.44 vs 0.79 at 128k (19 examples × 3 runs).
  - The post presents this as a proof of concept, not a benchmark. The RLM agent was slower, and at 128k it cost more despite using fewer tokens.

  [Blog] — [LangChain](https://www.langchain.com/blog/how-to-use-rlms-in-deep-agents)
- **Related trained long-context methods (see Q2).**
  - MemAgent: RL-trained streaming memory; 3.5M-token QA with under 5% loss; ICLR 2026 Oral. — [arXiv](https://arxiv.org/abs/2507.02259)
  - Recursive models: ICML 2026. — [ICML](https://icml.cc/virtual/2026/poster/61752)

### Inferences
- **Novelty pressure on the target's core claim.** "An explicit plan constrains execution, compared with RLM's open-ended REPL" has largely been made already:
  - empirically, with formal guarantees, by λ-RLM (typed combinators; 29/36 wins);
  - conceptually, by DisCIPL (a planner writes the program, followers execute it) and the LLM Map-Reduce pattern.

  The target's distinctive elements are:
  - a planner limited to *cheap bash probes*, with no sub-LLM calls before it commits;
  - a human-readable, file-based plan DSL with two step types;
  - an executor that verifies intermediate files.

  A credible paper must position itself explicitly against λ-RLM and SRLM. It should beat them, or show complementary advantages, at matched model and cost.
- **Bash and regex probing alone can be strong.**
  - RLM depth 0 (code only, no sub-calls) reaches 88.0 on BrowseComp-Plus and 43.9 on OOLONG-Pairs.
  - Prime Intellect found regex alone solved labeled Oolong.
- **It also has limits.**
  - Without sub-calls, RLM falls back on keyword heuristics and drops below the base model on OOLONG (36.0 vs 44.0).
  - SRLM finds RLM weak on semantic tasks.

  So a bash-only planner should do well when structure is lexically visible. It needs llm_query steps, and probably adaptive replanning, when relevance is semantic.
- **What a 2026 reviewer will expect in the evaluation.**
  - The RLM benchmark suite: S-NIAH, BrowseComp-Plus, OOLONG, OOLONG-Pairs, LongBench-v2 CodeQA, and possibly LongCoT-mini.
  - A **within-window base-model baseline**, since SRLM and the reproduction show RLMs can hurt there.
  - **Cost distributions** (median, p90, max) rather than means, since RLM costs are heavy-tailed. A plan that fixes the number of llm_query calls up front should show lower variance and an a-priori cost bound. That is a measurable advantage, though λ-RLM already claims closed-form bounds.
- RLM's own result that *decomposition hints* lift LongCoT-mini from 50.6 to 65.6 suggests reframing the planner as an **automatic decomposition-hint generator**, with ablations showing the plan helps RLM-style executors as well.

### Gaps
- The λ-RLM and SRLM abstract pages did not show benchmark names, per-task scores or costs. Their full PDFs must be read before claiming parity or superiority.
- I found no 2026 paper that directly evaluates *planner-written static plans with bash-only probing* against RLM on OOLONG or BrowseComp-Plus.
- PEARL's and Chain of Agents' arXiv pages list no venue (both are widely reported as peer-reviewed, which I did not verify), and I did not read their absolute numbers.
- A search snippet attributed specific reproduction numbers to arXiv:2603.02615 (e.g., Kimi K2 at 86.6% without a scaffold vs 60.0% as a depth-1 RLM). These were not on the abstract page, so they are unverified.
- "Chained Recursive Language Models" (arXiv:2608.05124) and "State Representation and Termination for Recursive Reasoning Systems" (arXiv:2605.06690) surfaced in search but were not opened.

## Q4. Replanning, plan verification, and plan reuse or caching across questions over the same context or similar tasks

### Takeaway
The 2025–2026 frontier replaces "plan once" with:
- **evidence-conditioned incremental planning**: DAGent's Evaluate-then-Grow beats a Plan-then-Patch variant with fewer tokens, tool calls and steps;
- **scoped local replanning** (TDP);
- **verification by construction**: λ-RLM's typed combinators with termination and cost bounds;
- **verification by selection**: SRLM's uncertainty ranking of candidate programs;
- **validated traces** checked against formal semantics.

Plan **reuse** has solid evidence for general agents:
- Agentic Plan Caching (NeurIPS 2025): −50.31% cost and −27.28% latency.
- DeFT-RAG: 23.1% of sub-questions answered from cache.
- Shared-context serving: 3.7–6.0x faster for many questions over one document.

I found no paper that measures plan reuse across many questions over the *same long document*.

### Cited Findings
**Replanning**
- **LLMCompiler and plan-and-execute.**
  - LLMCompiler's "joiner" uses the execution history to decide whether to answer or replan.
  - Basic plan-and-execute replans after execution; ReWOO has no replanning loop.

  [Blog] — [LangChain](https://www.langchain.com/blog/planning-agents)
- **DAGent.**
  - Calls the common "Plan-then-Patch" pattern (commit to a task-level plan, then patch it mid-run) brittle: it commits most strongly when evidence is weakest, and spends compute on unwarranted branches.
  - Evaluate-then-Grow adds DAG nodes in batches, each conditioned on confidence and uncertainty from finished nodes.
  - At fixed architecture it reaches higher accuracy with fewer tokens, tool calls and steps than the Plan-then-Patch variant. The abstract gives no numbers for this.

  NeurIPS 2026 [PR] — [arXiv](https://arxiv.org/abs/2609.39154)
- **TDP.** Replanning stays inside the active sub-task's scoped context, which the authors say stops errors from propagating and fixes deviations locally. Up to 82% fewer tokens. [Preprint] — [arXiv](https://arxiv.org/abs/2601.07577)
- **Anthropic.**
  - Hybrid approach: an initial plan, then re-evaluation after each round of subagent results.
  - Engineering fixes for compounding errors: checkpoints, resumable execution, retry logic, and feeding tool failures back to the agent.

  [Blog] — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

**Plan verification and consistency**
- **λ-RLM.** Builds control flow from pre-verified combinators with formal guarantees (termination, closed-form cost bounds, an optimal partition rule). This is verification of control flow *by construction*. [Preprint] — [arXiv](https://arxiv.org/abs/2603.20105)
- **SRLM.** Generates candidate context-interaction programs and ranks them by self-consistency, reasoning length and verbalized confidence. Up to 22% over RLM at equal time. This is plan *selection* used as a proxy for verification. [Preprint] — [arXiv](https://arxiv.org/abs/2603.15653)
- **ConPAct.** Cross-checks planner and actor state assertions programmatically and relays contradictions back to both. MiniGrid 38.6%→54.4%. [Preprint] — [arXiv](https://arxiv.org/abs/2609.38891)
- **Formal-semantics study.** Validates plans against a hidden PDDL model rather than LLM judges, which the authors consider invalid verifiers. Agents rarely check state online: 78% solved offline vs 40% online. [Preprint] — [arXiv](https://arxiv.org/abs/2610.22469)

**Plan reuse and caching**
- **Agentic Plan Caching.**
  - Extracts plan templates from completed agent runs at test time.
  - Matches new requests by extracted keywords rather than semantic query similarity, and adapts templates with lightweight models.
  - Across multiple real-world agent applications: average −50.31% cost and −27.28% latency, while performance is reported as maintained.

  Qizheng Zhang, Michael Wornow, Gerry Wan, Kunle Olukotun; v1 Jun 2025, v2 26 Jan 2026; arXiv:2506.14852; NeurIPS 2025 [PR] — [arXiv](https://arxiv.org/abs/2506.14852)
- **DeFT-RAG.**
  - Decomposes multi-hop questions into self-contained sub-questions and keeps a QA cache.
  - With one cache serving 1,000 MuSiQue questions, 23.1% of sub-questions were answered from cache. LLM calls fell 12.9%, and the abstract reports no accuracy drop.
  - Ranked first among 13 baselines on MuSiQue, 2WikiMultiHopQA and HotpotQA, using gpt-4o-mini and Qwen3.6.

  Dingyi Kang, Bingzhe Li; Oct 2026; arXiv:2610.37826 [Preprint] — [arXiv](https://arxiv.org/abs/2610.37826)
- **Parallel Prompting ("Read Once, Answer Many").**
  - Targets many independent questions over one long document. Prefix caching avoids re-running prefill, but each question still re-reads the document's KV cache during decoding.
  - The method decodes P questions as separate streams within one request.
  - Setup: CodeLlama-7B, 8k–16k-token documents, 64–256 questions per document.
  - 3.7x faster than stock SGLang on A100 and 5.9–6.0x on RTX A6000; it won all 144 timed runs.
  - No accuracy metrics reported.

  Zekun Zhao, Jeffrey Flanigan; 11 Nov 2026; arXiv:2611.15130 [Preprint] — [arXiv](https://arxiv.org/abs/2611.15130)
- **In-context examples as plan priors.** In RLM, in-context examples improve the first decomposition attempt even when the example comes from an unrelated task. This is weak evidence that reusing earlier plans as exemplars helps. [Preprint] — [HTML v3](https://arxiv.org/html/2512.24601v3)

### Inferences
- **Multiple questions over the same file.** The results above suggest a layered reuse design for the target:
  1. Cache the planner's bash-probe results: file statistics and structure such as headers, line patterns and delimiters. These do not depend on the question.
  2. Cache plan *templates* keyed by question type, as in Agentic Plan Caching (about 50% cost reduction for general agents).
  3. Cache per-chunk llm_query outputs keyed by chunk hash plus normalized sub-question, as in DeFT-RAG's QA cache (23.1% hit rate, 12.9% fewer calls).
  4. Batch several sub-questions into each chunk call, the API-level analogue of Parallel Prompting.

  Measuring the cost and latency savings over a stream of questions on one context would be a **novel, measurable contribution**. I found no paper that does this for long-context QA.
- **Replanning.** A purely static plan is out of step with 2026 practice (DAGent, TDP, Anthropic, Learning When to Plan).
  - A minimal upgrade is a bounded "replan" step type, triggered when the executor's check of an intermediate file fails or when coverage or confidence is low.
  - Report how often replanning fires and what it costs.
- **Plan verification.** The plan DSL allows cheap *static* checks before any LLM call:
  - well-formedness;
  - the file-dependency DAG;
  - **coverage**: the llm_query chunks jointly span the whole input;
  - an a-priori budget of calls and tokens.

  These mirror λ-RLM's guarantees and LangChain's deterministic-coverage argument. The next step would be to choose among k candidate plans by uncertainty, as SRLM does.

### Gaps
- No verified paper measures plan or decomposition reuse across many questions over the *same* long document, reporting both accuracy and cost.
- The Agentic Plan Caching abstract page does not list its applications, baselines or accuracy retention. A search snippet claimed about 96.6% of accuracy-optimal performance across five workloads in v2; I could not confirm this on the page.
- Agent Workflow Memory and PlanGEN are known plan-reuse and plan-verification methods, but I did not open them this session, so they are not cited.

## Q5. How do recent papers and reviews treat "interpretable / auditable plans" as a contribution? Is it meaningful on its own, and how is interpretability measured?

### Takeaway
In 2025–2026, "the plan is interpretable or auditable" rarely counts as a contribution by itself. It carries weight when it is **operationalized** as one of these:
- security guarantees, i.e. control-flow integrity (CaMeL; the design-patterns paper);
- formal properties such as termination and cost bounds (λ-RLM);
- measured plan adherence (22–45% structure preservation; IBM's 21K-trajectory study);
- validated action traces (formal semantics);
- human-subject studies (CHI 2025, N=248).

When it is only asserted, it is weak. For example, Explore-Execute Chain motivated its design partly by interpretability and was withdrawn from ICLR 2026; I could not verify the reason. Reviewers ask for utility comparisons between plan-then-execute and ReAct when such properties are claimed.

### Cited Findings
- **CaMeL ("Defeating Prompt Injections by Design").**
  - Derives control flow and data flow from the trusted user query, so retrieved untrusted data cannot change program flow.
  - Capabilities enforce data-flow policies at tool calls.
  - On AgentDojo it solves 77% of tasks with provable security, versus 84% undefended.
  - The abstract does not claim interpretability; the selling point is *provable security*.

  Debenedetti, Shumailov, Fan, Hayes, Carlini, Fabian, Kern, Shi, Terzis, Tramèr; Mar 2025 (v2 Jun 2025); arXiv:2503.18813 [Preprint] — [arXiv](https://arxiv.org/abs/2503.18813)
- **Design Patterns for Securing LLM Agents against Prompt Injections.** Six patterns: Action-Selector, Plan-Then-Execute, LLM Map-Reduce, Dual LLM, Code-Then-Execute, Context-Minimization.
  - **Plan-Then-Execute** fixes the tool-call list *before* any untrusted data is seen.
    - The authors describe this as a form of control-flow integrity.
    - It does *not* stop manipulation of tool arguments, injections in the user's own prompt, or harmful combinations of harmless tools. The authors say plainly that it does not prevent all prompt injections.
    - Utility cost: it is hard to apply when later steps depend on earlier results.
  - **LLM Map-Reduce** isolates each untrusted item, so a malicious document cannot affect how other documents are processed. It requires a decomposable task.

  Authors from ETH Zurich, IBM, Invariant Labs, Google, Microsoft, Swisscom, EPFL and others; Jun 2025; arXiv:2506.08837 [Preprint] — [arXiv HTML v3](https://arxiv.org/html/2506.08837v3)
- **Architecting Resilient LLM Agents: A Guide to Secure Plan-then-Execute Implementations.**
  - Credits plan-then-execute with better predictability, cost-efficiency and reasoning quality than ReAct, and with built-in resilience to indirect prompt injection.
  - Calls it a strong foundation that still needs defense in depth: least privilege, task-scoped tools, sandboxed execution, human-in-the-loop checks, and dynamic re-planning loops.
  - It is a guide with no experiments.

  Ron F. Del Rosario, Klaudia Krawiecka, Christian Schroeder de Witt; 10 Sep 2025; arXiv:2509.08646 [Preprint] — [arXiv](https://arxiv.org/abs/2509.08646)
- **MetaPI (Nov 2026).**
  - Evaluated on AppWorld, VitaBench and Terminal-Bench under adaptive attacks.
  - None of the evaluated defenses achieved both strong utility and strong security.
  - The abstract does not single out plan-first designs.

  Peiran Wang et al.; arXiv:2611.10026 [Preprint] — [arXiv](https://arxiv.org/abs/2611.10026)
- **Plan-Then-Execute: An Empirical Study of User Trust and Team Performance When Using LLM Agents As A Daily Assistant.**
  - N=248 participants, six everyday tasks of differing risk, with varied user involvement in planning and in execution.
  - The authors describe the agents as a double-edged sword. They worked well when the plan was high quality and users were involved in execution as needed.
  - Plausible-looking plans could lead users to miscalibrated trust (paraphrase of the abstract). Readable plans do not by themselves calibrate trust.

  Gaole He, Gianluca Demartini, Ujwal Gadiraju; Feb 2025; arXiv:2502.01390; CHI 2025 (conditionally accepted per the arXiv comment; DOI 10.1145/3706598.3713218) [PR] — [arXiv](https://arxiv.org/abs/2502.01390)
- **Plan adherence as a measurable property.**
  - The Planning-as-Routing paper measures the "Plan Declaration–Execution Gap" as the share of trajectories that keep their declared structure: 22–45% for generic Plan+ReAct. It separates mode-selection errors from execution errors. — [arXiv:2609.38108](https://arxiv.org/abs/2609.38108)
  - The From Plan to Action study measures plan compliance over 21,120 SWE-agent trajectories and recommends fine-tuning models to follow supplied plans. — [arXiv:2604.12147](https://arxiv.org/abs/2604.12147)
- **Validated traces over judges.** The formal-semantics study argues that completion rates and LLM judges are not enough evidence for planning claims; it validates traces against hidden PDDL models. — [arXiv:2610.22469](https://arxiv.org/abs/2610.22469)
- **λ-RLM.** Argues that explicit typed control flow is easier to verify, predict and analyze than open REPL code. It operationalizes this as formal guarantees (termination, cost bounds), not as interpretability perceived by users. — [arXiv:2603.20105](https://arxiv.org/abs/2603.20105)
- **OpenReview signals.** Read via the OpenReview search API; full forum pages were blocked by a bot challenge.
  - **Explore-Execute Chain (E2C).** Listed as an ICLR 2026 withdrawn submission.
    - Its abstract argues that chain-of-thought mixes high-level planning with low-level execution and so loses interpretability, and that separating the two improves interpretability.
    - Its reported metrics are accuracy and efficiency, not interpretability: 58.1% on AIME 2024 with under 10% of the decoding tokens of comparable methods.
    - Forum 4pS3L3wtHp.
  - **Certified-execution submission** (ICLR 2027, Petri-net assurance between reasoning and action).
    - A reviewer asked for comparisons across plan-then-execute and ReAct-style agents.
    - The authors replied that the safety guarantee is architecture-independent but utility is not, and that they have no utility figure for a plan-then-execute agent.
    - Forum qZggkN54q1.

  [Under review / withdrawn] — [OpenReview search API](https://api2.openreview.net/notes/search?term=plan-then-execute&type=terms&content=all&group=all&source=all&limit=25)
- **Industry framing (Anthropic).**
  - Treats observability (production tracing of decision patterns) as an engineering necessity for debugging non-deterministic agents, not as a research contribution.
  - Evaluated end-state outcomes with an LLM judge plus human testers, because step-by-step checks do not fit when valid paths differ.

  — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

### Inferences
- "Interpretable and auditable" will likely be read as a **secondary benefit** unless it is measured. The 2025–2026 literature offers concrete metrics the target could adopt:
  - **Plan adherence rate:** executed vs declared steps, and the number and type of deviations.
  - **Coverage:** the fraction of the input covered by llm_query steps.
  - **Provenance:** the fraction of answer claims traceable to a specific chunk or intermediate file.
  - **Error localization:** the fraction of wrong answers whose faulty step a human or automatic checker can identify from the artifacts.
  - **Predictability:** a-priori call/token bound vs realized cost, and cost variance vs RLM.
  - A small **user study** on audit time and audit accuracy, following CHI 2025.
- **Security framing needs care.**
  - The design-patterns paper's plan-then-execute guarantee requires the plan to be fixed *before* the agent sees untrusted data. The target's planner reads file content via grep, head and tail, so text injected into the document could steer the plan. The target therefore does **not** automatically inherit control-flow integrity.
  - Its per-chunk llm_query steps resemble the **LLM Map-Reduce** pattern. That pattern does give item isolation, *if* sub-LLM outputs are constrained and aggregation is non-LLM or format-checked.
  - Testing on documents with injected instructions, MetaPI-style, would turn "auditable" into a measurable robustness claim.
- The reviewer request in the certified-execution forum, and the withdrawal of an interpretability-motivated planning/execution paper (reason unknown), fit the view that auditability claims need a **utility comparison at matched cost** against interleaved baselines (ReAct, RLM).

### Gaps
- I could not read OpenReview forum pages or full reviews: requests were redirected to a bot-challenge page, which I did not try to bypass. Reviewer ratings and full reviewer critiques of interpretability claims are therefore unavailable, and I cannot confirm why E2C was withdrawn.
- I found no standardized "plan interpretability" metric or benchmark. Measurement is ad hoc: adherence fractions, user studies, formal properties.
- The CHI 2025 study's quantitative effects (trust-calibration statistics) were not on the abstract page. A secondary summary says it used GPT-3.5-turbo; I did not verify this.
