# Recursive Language Models (RLM) and external-context navigation: prior and concurrent work (Jan 2025 - Dec 2026)

Scope note for the report writer: every item below was opened and checked (arXiv abstract or HTML page, the official blog or docs page, or arXiv API metadata). Items seen only in search snippets are listed under Gaps, not as findings. "Preprint" means arXiv-only with no venue on the arXiv page. "Peer-reviewed" means a venue is shown on the arXiv page or on the conference site. Numbers are copied from the source tables. Where versions or sources disagree, the disagreement is stated.

## Q1. What exactly does RLM do, and what did the paper report (OOLONG trec_coarse, OOLONG-Pairs, other benchmarks; per model, per length, cost)?

### Takeaway
RLM keeps the whole prompt outside the model, as a `context` variable in a Python REPL. The root LM writes code to peek at it, regex it and chunk it, and calls `llm_query` sub-LMs on the pieces; recursion depth is 1 by default. It returns its answer with `FINAL()` or `FINAL_VAR()`. With GPT-5 as root and GPT-5-mini for sub-calls, the scores were:
- OOLONG (trec_coarse, 131K tokens): 56.5, vs 44.0 for plain GPT-5.
- OOLONG-Pairs (32K tokens): 58.0 F1, vs 0.04.
- BrowseComp-Plus with 1K documents (6-11M tokens): 91.3%, vs 0. Plain GPT-5 cannot fit this input.
- Average cost: about $0.11-$0.99 per query.

With Qwen3-Coder-480B-A35B the gains were much smaller: 48.0, 23.11, 44.66 and 56.0 on CodeQA. That model badly over-used sub-calls and needed an extra prompt warning. The paper is now peer-reviewed (NeurIPS 2026 poster). v3 (May 2026) adds:
- recursion depths 0-3;
- coding-agent baselines with "context offloading" (context in a file): Claude Code and OpenCode;
- a LongCoT experiment;
- a small RL experiment.

### Cited Findings

#### Identity, versions, venue
- Title "Recursive Language Models"; authors Alex L. Zhang, Tim Kraska, Omar Khattab; arXiv 2512.24601 (cs.AI, cs.CL). The arXiv comment field is "9 pages, 43 with Appendix" and lists no venue. Versions:
  - v1: 31 Dec 2025
  - v2: 28 Jan 2026
  - v3: 11 May 2026
  - Source: [arXiv abs](https://arxiv.org/abs/2512.24601)
- Accepted at NeurIPS 2026 as a poster: Wed 9 Dec 2026, Hall C1 #A626 — [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/154541). The headline numbers on that page:
  - inputs ">10x" the context window;
  - median gains with GPT-5 of 26% over compaction, 130% over CodeAct with sub-calls, and 13% over Claude Code;
  - RLM-Qwen3-8B: 28% median gain over Qwen3-8B, close to GPT-5 on 3 tasks.
- The idea was first published as a blog post on 15 Oct 2025. The post now states that the full paper was accepted to NeurIPS 2026 — [Zhang blog, "Recursive Language Models"](https://alexzhang13.github.io/blog/2025/rlm/).
- The v3 abstract quotes the same GPT-5 median gains (26% / 130% / 13%) and "28.3%" for RLM-Qwen3-8B over Qwen3-8B — [arXiv abs](https://arxiv.org/abs/2512.24601).
  - Discrepancy: v2 calls the 28.3% a "median" in the intro but an "average" in the abstract.
  - Recomputing from the v2 Table 1 values gives a median of about 28% but a mean of about 170%, because BrowseComp+ goes 2.0 -> 14.0 — [arXiv v2 HTML](https://arxiv.org/html/2512.24601v2).

#### Method
- The context is stored in a REPL variable named `context`. The root model sees only metadata: type, total characters and chunk sizes. Sub-calls go through `llm_query(...)`, which the system prompt says can take "around 500K chars". Runs end with `FINAL(...)` or `FINAL_VAR(...)` — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3); [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1).
- Depth definitions in v3:
  - Depth 0 = no sub-calls.
  - Depth 1 = sub-calls are plain LLM calls. This is the default.
  - Depth 2 and above = sub-calls are themselves RLMs, via an added `rlm_query(context, query)` that falls back to `llm_query` at the depth limit.
  - Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- Strategies the authors observed: peeking, grepping, partition-and-map, summarization, and writing programs that produce long outputs in one shot. The original blog experiments used depth 1 only, and the authors deferred deeper recursion — [Zhang blog](https://alexzhang13.github.io/blog/2025/rlm/).
- Prompt budgets per sub-call differ by model:
  - GPT-5 base prompt: about 500K characters.
  - Qwen3-Coder variant: adds a warning, "Be very careful about using `llm_query` as it incurs high runtime costs", and targets about 200K characters per batch.
  - Qwen3-8B variant: assumes a 32K-token window and targets 10K-15K characters per batch.
  - Source: [arXiv v3 HTML, appendix](https://arxiv.org/html/2512.24601v3)
- Sub-call model:
  - GPT-5 runs use GPT-5 as root and GPT-5-mini for sub-calls.
  - The sub-call model for the Qwen3-Coder runs is not stated in the visible text.
  - Source: [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1); [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- Code is open source at github.com/alexzhang13/rlm and on PyPI as `rlms`. The README lists:
  - REPL backends: `local`, `ipython`, `docker`, `modal`, `prime` (Prime Intellect sandboxes), `daytona`, `e2b`.
  - Batching: `llm_query_batched` and `rlm_query_batched`. Docker supports parallel sub-call batches, capped by `max_concurrent_subcalls`.
  - Logging and visualization: an `RLMLogger` that writes JSONL trajectories, and a trajectory visualizer.
  - Training: a prime-rl/verifiers training environment, with OOLONG as the example.
  - Experimental speculative-tool-calling ("spec-ptc") support.
  - Known users: DSPy.RLM, Symbolica's ARC-AGI-2 results, and Prime Intellect.
  - Source: [rlm README](https://raw.githubusercontent.com/alexzhang13/rlm/main/README.md)

#### Benchmarks and lengths (paper)
- S-NIAH: 50 tasks; a single needle, with a fixed target, in a growing haystack — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- OOLONG: the trec_coarse split of OOLONG-synth.
  - 50 tasks, listed at 131K tokens.
  - Each task touches nearly every entry, so the work grows linearly with input size.
  - Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- OOLONG-Pairs: a new benchmark from this paper.
  - 20 queries built on trec_coarse, at 32K tokens.
  - Answers require combining pairs of entries, so the work grows quadratically.
  - Scored by F1 over list answers.
  - Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- BrowseComp-Plus (1K docs): 150 sampled multi-hop questions, each with 1,000 documents that always include the gold sources; 6M-11M tokens — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- LongBench-v2 CodeQA: 23K-4.2M tokens; the question count is not given in v3 — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- OOLONG itself is a separate benchmark:
  - Paper: Bertsch, Pratapa, Mitamura, Neubig, Gormley, "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities", arXiv 2511.02817. v1 4 Nov 2025, v2 5 Oct 2026; comment "COLM 2026" (peer-reviewed).
  - Two splits: Oolong-synth and Oolong-real.
  - GPT-5, Claude-Sonnet-4 and Gemini-2.5-Pro all score below 50% on both splits at 128K.
  - Source: [OOLONG arXiv abs](https://arxiv.org/abs/2511.02817)

#### Main results, v1 Table 1 (score; average API cost per query ± std in USD; * = exceeded input limit)
Source: [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1)

| Model / method | CodeQA | BrowseComp+ (1K) | OOLONG (trec_coarse, 131K) | OOLONG-Pairs (32K) |
|---|---|---|---|---|
| Qwen3-Coder-480B-A35B base | 20.00* ($0.13±0.08) | 0.00* | 36.00 ($0.06±0.00) | 0.06 ($0.05±0.01) |
| Qwen3-Coder CodeAct (+BM25) | 24.00* ($0.17±0.08) | 12.66 ($0.39±0.50) | 38.00 ($1.51±1.09) | 0.28 ($1.54±0.35) |
| Qwen3-Coder Summary agent | 50.00 ($1.26±1.50) | 38.00 ($8.98±2.12) | 44.06 ($0.15±0.01) | 0.31 ($0.05±0.00) |
| Qwen3-Coder RLM | 56.00 ($0.92±1.23) | 44.66 ($0.84±0.63) | 48.00 ($0.61±0.49) | 23.11 ($1.02±0.52) |
| Qwen3-Coder RLM (no sub-calls) | 66.00 ($0.18±0.58) | 46.00 ($0.82±0.69) | 43.50 ($0.32±0.13) | 17.34 ($1.77±1.23) |
| GPT-5 base | 24.00* ($0.13±0.07) | 0.00* | 44.00 ($0.14±0.02) | 0.04 ($0.16±0.10) |
| GPT-5 CodeAct (+BM25) | 22.00* ($0.06±0.08) | 51.00 ($0.71±1.20) | 38.00 ($0.61±1.06) | 24.67 ($0.75±0.43) |
| GPT-5 Summary agent | 58.00 ($1.31±1.46) | 70.47 ($0.57±0.10) | 46.00 ($0.13±0.01) | 0.01 ($0.13±0.09) |
| GPT-5 RLM | 62.00 ($0.11±0.10) | 91.33 ($0.99±1.22) | 56.50 ($0.43±0.85) | 58.00 ($0.33±0.20) |
| GPT-5 RLM (no sub-calls) | 58.00 ($0.18±0.56) | 88.00 ($0.44±0.90) | 36.00 ($0.37±0.42) | 43.93 ($0.69±1.16) |

#### v2 additions (28 Jan 2026): Qwen3-8B block and RLM-Qwen3-8B
Source for this subsection: [arXiv v2 HTML](https://arxiv.org/html/2512.24601v2)
- v2 adds a "CodeAct (+sub-calls)" baseline for both GPT-5 and Qwen3-Coder, and a Qwen3-8B block. Scores below are score (cost):

  | Method | CodeQA | BrowseComp+ (1K) | OOLONG | OOLONG-Pairs |
  |---|---|---|---|---|
  | Qwen3-8B base | 4.0† ($0.01) | 0.0† | 0.0† | 0.1 ($0.01) |
  | RLM(Qwen3-8B), prompted | 26.0 ($0.04) | 2.0 ($0.03) | 24.0 ($0.19) | 4.3 ($0.05) |
  | RLM-Qwen3-8B, fine-tuned | 32.0 ($0.02) | 14.0 ($0.01) | 32.0 ($0.04) | 5.2 ($0.02) |

- How RLM-Qwen3-8B was trained:
  - Method: SFT, not RL.
  - Teacher: Qwen3-Coder-480B-A35B-Instruct running as an RLM, with Qwen3-8B as the sub-call model, on 750 English LongBenchPro tasks.
  - Data: 2,250 candidate trajectories were filtered to 1,072, then reported as about 1,000 filtered trajectories.
  - Setup: prime-rl library, batch size 64, 300 steps, about 48 H100-hours.

#### v3 additions (11 May 2026): depth 0-3, coding agents with context offloading, LongCoT, RL
Source for this subsection: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- Extended Table 1, with the same columns (score (cost); † = some runs hit input limits):

  | Model / method | CodeQA | BrowseComp+ (1K) | OOLONG | OOLONG-Pairs |
  |---|---|---|---|---|
  | GPT-5 RLM depth 0 | 58.0 | 88.0 | 36.0 | 43.9 |
  | GPT-5 RLM depth 1 | 62.0 ($0.11±0.10) | 91.3 ($0.99±1.22) | 56.0 ($0.43±0.85) | 58.0 ($0.33±0.20) |
  | GPT-5 RLM depth 2 | 66.0 ($0.15±0.30) | 92.0 ($0.55±0.69) | 56.5 ($1.10±3.25) | 65.5 ($0.33±0.44) |
  | GPT-5 RLM depth 3 | 58.0 | 92.0 | 58.0 | 76.0 |
  | GPT-5 CodeAct + sub-calls | 24.0† | 0.0† | 40.0 ($0.85±1.27) | 28.4 ($1.11±0.62) |
  | GPT-5 OpenCode | 18.0† | 0.0† | 32.0 | 3.1 |
  | GPT-5 OpenCode + context offloading | 64.0 | 94.0 | 52.0 | 4.8 |
  | Qwen3-Coder RLM depth 0 | 66.0 | 46.0 | 43.5 | 17.3 |
  | Qwen3-Coder RLM depth 1 | 56.0 | 44.7 | 48.0 | 23.1 |
  | Qwen3-Coder RLM depth 2 | 54.0 ($1.88±3.30) | 68.0 ($1.05±0.67) | 26.0 ($1.03±1.65) | 19.0 ($1.61±0.99) |
  | Qwen3-Coder RLM depth 3 | 44.0 ($1.65±1.63) | 68.7 ($1.10±0.80) | 32.0 ($0.80±1.03) | 21.1 ($1.67±1.21) |
  | Qwen3-Coder CodeAct + sub-calls | 26.0† | 0.0† | 32.0 | 0.1 |
  | Qwen3-Coder OpenCode | 12.0† | 0.0† | 36.0 | 0.0 |
  | Qwen3-Coder OpenCode + context offloading | 40.0 | 58.0 | 24.0 | 2.1 |
  | Claude Opus 4.1 via Claude Code v2.0.0 | 12.0† ($2.03±0.57) | 0.0† | 40.2 ($3.43±1.60) | 0.1 ($6.75±3.57) |
  | Claude Opus 4.1 via Claude Code + context offloading | 62.0 ($1.25±0.54) | 84.0 ($2.03±1.49) | 48.0 ($0.98±0.55) | 6.5 ($2.99±1.16) |

  - "Context offloading" means the context is stored in a file, rather than passed directly as the first message.
  - The v3 depth-1 GPT-5 OOLONG value (56.0, as extracted) differs from v1 (56.50).
  - v3 text says RLM beats base GPT-5 on OOLONG by 28.4%, but 44.0 -> 56.0 is about 27%.
- LongCoT-mini solve rates (v3 Table 2):

  | System | Overall | MATH | CHEM | CS | LOGIC | CHESS |
  |---|---|---|---|---|---|---|
  | GPT-5.2 base | 38.7 | 26.0 | 37.0 | 40.4 | 53.6 | 36.6 |
  | RLM (GPT-5.2, depth 1) | 50.6 | 5.6 | 50.0 | 11.0 | 86.7 | 93.0 |
  | RLM + decomposition hints | 65.6 | 32.0 | 52.0 | 46.0 | 99.0 | 99.0 |

- RL with verifiable rewards: Qwen3-4B-Instruct trained on MRCRv2 (64K, 2-needle) generalizes to 1M, 8-needle. Values appear only in Figure 3b.
- Appendix B: Qwen3-235B-A22B goes from about 30% to 38% on OOLONG as an RLM.

#### Per-context-length results
- Figure 1 compares GPT-5 with RLM(GPT-5) on S-NIAH, OOLONG and OOLONG-Pairs from 2^13 to 2^18 tokens. The text says RLM beats GPT-5 at every length above 2^14 and keeps working past GPT-5's 272K window. Per-length values appear only in the plot — [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1).
- In v3, the S-NIAH sweep extends to 2^20, about 1M tokens; values are figure-only — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- The 2025 blog version (GPT-5-mini as the RLM, OOLONG trec_coarse):
  - At about 132K tokens, RLM(GPT-5-mini) beat GPT-5 by 34+ points (about 114%).
  - At about 263K tokens, it beat GPT-5 by 15+ points (about 49%) and was cheaper per query on average.
  - Removing recursion cost about 10% at 132K.
  - BrowseComp-Plus on 20 queries with 1,000 documents: RLM(GPT-5) was perfect.
  - The authors claim no degradation at 10M+ tokens.
  - Source: [Zhang blog](https://alexzhang13.github.io/blog/2025/rlm/)

#### Qwen3-Coder behavior, negative results, cost and latency
- Qwen3-Coder over-used sub-calls:
  - It made one sub-LM call per line, giving "thousands of recursive sub-calls" on simple OOLONG tasks, against about 10 for GPT-5.
  - Without the added prompt warning it tried to sub-call everything.
  - On OOLONG-Pairs it re-verified repeatedly, then returned a wrong answer that ignored the result it had already stored.
  - Source: [arXiv v1 HTML, App. B and D.1](https://arxiv.org/html/2512.24601v1)
- The "negative results" appendix (App. A) lists:
  - prompts do not port across models;
  - small models with weak coding ability struggle;
  - reasoning tokens exhaust the output budget (Qwen3-235B);
  - synchronous, blocking sub-calls make runs slow;
  - detecting the final answer is brittle (FINAL vs FINAL_VAR; models emit plans as answers).
  - Source: [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1)
- Blog limitations: no speed optimization; blocking sub-calls with no prefix caching; runs take seconds to minutes; cost is controlled only by an iteration cap — [Zhang blog](https://alexzhang13.github.io/blog/2025/rlm/).

### Inferences
- For a bash-plus-`llm_query` system tested with Qwen3-Coder, the directly comparable published RLM numbers are:
  - v1 RLM with Qwen3-Coder: OOLONG 48.00, OOLONG-Pairs 23.11, BrowseComp+ 44.66, CodeQA 56.00.
  - The same without sub-calls: 43.50 / 17.34 / 46.00 / 66.00.
  - v3 adds depth-2/3 rows: BrowseComp+ 68.0/68.7, but OOLONG 26.0/32.0.
  - The OOLONG figures are the trec_coarse split at 131K only, not a length sweep. A per-length comparison needs re-running RLM or reading values off the figures.
- RLM's sub-call budget assumption (about 500K chars for GPT-5; about 200K chars per batch for Qwen3-Coder) is much larger than a ~50K-character per-call chunk. A smaller chunk size means more sub-calls per input. This is relevant to the Qwen3-Coder over-calling failure mode, and to cost comparisons.
- The v3 "coding agent + context offloading" rows are the closest published analog to a shell agent working on a context file without sub-LLM calls:
  - They do well on BrowseComp+ (84-94) and CodeQA (62-64).
  - They nearly fail on OOLONG-Pairs (2.1-6.5 F1).
  - This suggests the semantic sub-call, not file access by itself, drives aggregation-heavy tasks.

### Gaps
- Exact per-length numbers (2^13-2^20) for S-NIAH, OOLONG and OOLONG-Pairs exist only in plots; none are given in the text.
- The sub-call model used with the Qwen3-Coder root is not stated in the visible paper text.
- No changelog lists exactly what v3 added compared with v2; the v3 contents were inferred from the tables.
- Some v3 cost cells appear duplicated in the extraction (for example, GPT-5 depth 3 has identical OOLONG and BrowseComp+ costs). Verify against the PDF before quoting v3 costs.

## Q2. Which RLM follow-ups appeared in 2026, and what did they find (RL/native training, failure modes, cost/latency, depth, parallelism)?

### Takeaway
2026 produced six kinds of follow-up:
- framework adoption: Prime Intellect RLMEnv (Jan) and DSPy `dspy.RLM`, which has now replaced DSPy's CodeAct;
- critiques and reproductions: deeper recursion hurts (Mar), and recursion is not the main driver (SRLM, Mar);
- constrained, typed variants: lambda-RLM (Mar);
- training work: RLM-Qwen3-8B by SFT (Jan/May), RL-trained RLM harnesses that generalize 8-64x in length (Jul blog / Nov arXiv, "RLM-27B"), and an SFT-trained 8K-context two-tool harness that rivals GPT-5.4 at 1M (Oct);
- latency work: speculative programmatic tool calling, with only a 1-1.2x RLM speedup (Aug);
- a large RLM-based agent harness: Prime Agent (Aug).

Recurring findings across these:
- Depth beyond 1 is unreliable outside GPT-5.
- Sequential sub-calls make runs slow.
- Sub-call over-use and answer-format failures are common.
- On inputs that fit in the window, plain models often win.

### Cited Findings

#### Dated map of RLM follow-ups (chronological)
- 2026-01-01 — Prime Intellect (Sebastian Müller), "Recursive Language Models: the paradigm of 2026" (blog). Source: [Prime Intellect blog](https://primeintellect.ai/blog/rlm)
  - RLMEnv is an experimental RLM in the `verifiers` library, usable for training with prime-rl.
  - Differences from the original RLM:
    - only sub-LLMs may call tools;
    - the answer is returned through an `answer` dictionary with a `ready` flag;
    - `llm_batch` runs sub-LLM calls in parallel;
    - REPL output is truncated to 8,192 characters;
    - each REPL call times out after 120 s;
    - depth is fixed at 1.
  - Environments: DeepDive, math-python, Oolong (synth, synth-with-labels and real subsets) and verbatim-copy.
  - Models: GPT-5-mini for the main ablations; GLM-4.6, GLM-4.5 Air and INTELLECT-3 also tested.
  - Findings:
    - RLM is much better on Oolong-real.
    - It is worse on Oolong-synth, where relying on sub-LLMs hurts.
    - It solves synth-with-labels with regex alone.
    - It is much worse on math-python.
    - RLM runs take substantially longer in every environment.
    - On Oolong-real, RLM beats the plain LLM up to about 1.5M characters (about 300-400K tokens); beyond that, no model succeeds.
    - GLM-4.6 scores 0 on Oolong-real as a plain LLM and "decently" as an RLM up to about 1.75M characters.
  - The authors stress these are relative comparisons with 50 rollouts per condition and noisy plots.
- 2026-01-28 — RLM v2: adds RLM-Qwen3-8B (SFT) and a CodeAct + sub-calls baseline. Source: [arXiv v2 HTML](https://arxiv.org/html/2512.24601v2)
- 2026 (date of first release not verified) — DSPy `dspy.RLM`. Source: [DSPy RLM API](https://dspy.ai/current/api/modules/RLM/)
  - The module is a Deno/Pyodide sandboxed REPL. Inside it the model has `llm_query` (about 500K characters), `llm_query_batched` (parallel) and `SUBMIT(...)`.
  - Defaults: `max_iters`=20, `max_llm_calls`=50, `max_output_chars`=10,000, and an optional cheaper `sub_lm`.
  - It carries no experimental label.
  - DSPy 3.4 deprecated `CodeAct` and `ProgramOfThought` and 3.5 removed them, with RLM as their replacement.
  - The page footer shows 10 Nov 2026.
- 2026-03-02 — Chenxiao Yang, Nathan Srebro, Zhiyuan Li, "Recursive Models for Long-Horizon Reasoning", arXiv 2603.02112 (v2 2 Jul 2026). Comment "in ICML 2026", so peer-reviewed. Source: [arXiv 2603.02112](https://arxiv.org/abs/2603.02112) (metadata verified via the arXiv API)
  - Theory: recursive self-calls in isolated contexts can need exponentially smaller active context than standard autoregressive models.
  - Experiments: recursive SAT solving, and a small model trained on Go game-tree traces.
- 2026-03-03 — Daren Wang, "Think, But Don't Overthink: Reproducing Recursive Language Models", arXiv 2603.02615 (preprint, single author; code at github.com/drbillwang/rlm-reproduction). Sources: [arXiv abs](https://arxiv.org/abs/2603.02615); [arXiv HTML](https://arxiv.org/html/2603.02615v1)
  - Setup: DeepSeek v3.2 and Kimi K2, each as a plain LLM, an RLM at depth 1 and an RLM at depth 2. Benchmarks: S-NIAH, and OOLONG trec_coarse filtered to 1,024-65,536 tokens. 20 samples per condition, single run.
  - Results (plain / depth 1 / depth 2):

    | Model | S-NIAH | OOLONG |
    |---|---|---|
    | DeepSeek v3.2 | 100 / 85 / 70 | 0.0 / 42.1 / 33.7 |
    | Kimi K2 | 100 / 90 (depth not stated) / not reported | 86.6 / 60.0 / 55.0 |

  - DeepSeek's 0.0 base score on OOLONG is attributed partly to answer-formatting failures.
  - DeepSeek S-NIAH runtime: 3.6 s plain, 89.3 s at depth 1, 344.5 s at depth 2.
  - Failure modes: overthinking with duplicate verification sub-calls; format failures (bare Python returned instead of "Answer: N"; `<thinking>` tags); and context loss at depth 2, where the model answered from pretraining knowledge.
- 2026-03-07 — Keivan Alizadeh, Parshin Shojaee, Minsik Cho, Mehrdad Farajtabar, "Recursive Language Models Meet Uncertainty: The Surprising Effectiveness of Self-Reflective Program Search for Long Context" (SRLM), arXiv 2603.15653. Preprint; the arXiv comment is "preprint". The arXiv page does not show affiliations; an Apple Machine Learning Research page for this paper appeared in search results but was not opened. Sources: [arXiv abs](https://arxiv.org/abs/2603.15653); [arXiv HTML](https://arxiv.org/html/2603.15653v1)
  - Method: sample K=8 candidate programs and select among them using self-consistency, reasoning length and verbalized confidence.
  - Main claims:
    - "recursion itself is not the primary driver" of RLM performance;
    - recursive RLMs often under-perform the base model within the native window;
    - SRLM beats RLM by up to 22% at an equal time budget. The time budget is 600 s per trajectory step, and the 8 trajectories run in parallel.
  - Table 1 (accuracy, % — the RLM rows are the authors' own re-runs of RLM):

    | Model / method | CodeQA | BrowseComp+ (1K) | OOLONG |
    |---|---|---|---|
    | Qwen3-Coder-480B base | 20.0* | 0.0* | 36.0 |
    | Qwen3-Coder RLM (re-run) | 59.8 | 37.1 | 45.7 |
    | Qwen3-Coder SRLM | 64.9 | 59.7 | 51.8 |
    | Qwen3-Coder SRLM, no sub-calls | 59.0 | 50.1 | 45.9 |
    | GPT-5 base | 24.0* | 0.0* | 44.0 |
    | GPT-5 RLM (re-run) | 59.5 | 86.0 | 53.0 |
    | GPT-5 RLM, no sub-calls (re-run) | 65.2 | 89.7 | 50.5 |
    | GPT-5 SRLM | 68.9 | 92.4 | 65.5 |
    | GPT-5 SRLM, no sub-calls | 74.1 | 94.6 | 60.7 |

  - The "up to 22%" matches 59.7 vs 37.1 (22.6 points absolute) on BrowseComp+ with Qwen3-Coder.
  - No dollar costs are reported; cost is measured as wall-clock time.
- 2026-03-20 — Amartya Roy, Rasul Tutunov, Xiaotong Ji, Matthieu Zimmer, Haitham Bou-Ammar, "The Y-Combinator for LLMs: Solving Long-Context Rot with lambda-Calculus" (lambda-RLM), arXiv 2603.20105. Preprint; code at github.com/lambda-calculus-LLM/lambda-RLM. Method details are in Q3. Sources: [arXiv abs](https://arxiv.org/abs/2603.20105); [arXiv HTML](https://arxiv.org/html/2603.20105)
  - Results: beats RLM on 29 of 36 model-task cells across 9 open models; up to +21.9 points average accuracy; up to 4.1x lower latency.
- 2026-04-09 — Alex Zhang, Zhening Li, Omar Khattab, "The Mismanaged Geniuses Hypothesis" (blog). Source: [MGH blog](https://alexzhang13.github.io/blog/2026/mgh/)
  - Argument: frontier models are under-used because the scaffolds managing them are weak. Models should build and execute their own decompositions; hand-built scaffolds are "brittle".
  - Evidence: an RLM on Qwen3-4B-Instruct solves almost 0% of MRCRv2 (1M context, 8 needles) before training, and 100% after RL on a 32K / 1-needle version.
  - Discrepancy: RLM v3 describes the RL training setting as 64K / 2-needle ([arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)).
- 2026-04-15 — Motwani, Nichols, London et al., "LongCoT: Benchmarking Long-Horizon Chain-of-Thought Reasoning", arXiv 2604.14140. Preprint. Source: [arXiv 2604.14140](https://arxiv.org/abs/2604.14140) (metadata via the arXiv API)
  - 2,500 problems; GPT 5.2 scores 9.8% and Gemini 3 Pro 6.1%.
  - RLM v3 evaluates RLMs on LongCoT-mini (Q1).
  - Follow-up blog: "A Mini Exercise on the Mismanaged Geniuses Hypothesis (RLMs on LongCoT)", 26 Apr 2026 — [Zhang blog index](https://alexzhang13.github.io/blog/) (post not opened).
- 2026-05-11 — RLM v3: depths 0-3, OpenCode and Claude Code with and without context offloading, LongCoT-mini, RL on MRCRv2. Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- 2026-07-20 — Alex Zhang & Omar Khattab, "Language model harnesses are compositional generalizers" (blog). Source: [harness blog](https://alexzhang13.github.io/blog/2026/harness/)
  - Training: RL only, with prime-rl (decoupled PPO with GRPO-style advantages), on Qwen3-30B-A3B-Instruct-2507 as both the RLM and the baseline Transformer.
  - Training environments (short splits): MRCRv2 (64K -> 2M), GraphWalks (<128K -> >1M), LongBenchPro, OOLONG, OOLONG-Pairs and Ada-LEval.
  - Findings:
    - RL-trained RLMs improved on splits 8-32x longer than training, with about 10x the eval lift of training the plain Transformer.
    - The gains transferred across domains.
    - The trained 30B RLM "approaches or beats GPT-5.5" on long evals of MRCRv2, GraphWalks, OOLONG and OOLONG-Pairs (plots only).
    - RLM training runs take about 1.5-3x longer because sub-calls block.
  - The authors warn against imposing rigid strategies such as MapReduce or dynamic programming. A "nudge to decompose" prompt, which asks the model to state its decomposition, helped on MRCRv2.
- 2026-08-24 — Alex Zhang, "Speculative Programmatic Tool Calling" (blog). Source: [spec-ptc blog](https://alexzhang13.github.io/blog/2026/spec-ptc/)
  - Idea: launch `llm_query` sub-calls from partial REPL code while it is still streaming, via a "shadow REPL".
  - Result on OOLONG (132K) and OOLONG-Pairs (32K), using a Qwen3-30B-A3B-Instruct model on vLLM with 8xH100: RLM speedups of "1-1.2x". No accuracy changes are reported.
- 2026-08-24 — Seth Karten, Alex L. Zhang, ..., Sami Jaghouar (11 authors), "Prime Agent: A Self-Improving RLM Harness", arXiv 2608.23552. Technical report, preprint; code under the PrimeIntellect-ai GitHub org. Source: [arXiv 2608.23552](https://arxiv.org/abs/2608.23552)
  - A long-lived IPython REPL "following the RLM abstraction", with recursive subagents and a "Continual Harness" that carries memory and skills across attempts.
  - ARC-AGI-3 (RHAE Best@1): 30% -> 95.5%.
  - Matches or beats other harnesses on long-context programming, GPU kernels, emulators and nanoGPT speedrun.
- 2026-10-01 — Bryce Sandlund, "Trained Agentic Context Management", arXiv 2610.02404. Preprint, "under review"; code at github.com/brycesandlund/infinite-context. Sources: [arXiv abs](https://arxiv.org/abs/2610.02404); [arXiv HTML](https://arxiv.org/html/2610.02404)
  - Harness: only two tools, `read_chunk(start, end)` and `spawn_subagent(subtask)`, with an 8K-token context per agent.
  - Model: Qwen3.6-35B-A3B with LoRA SFT on 4,618 synthetic problems across 31 task types.
  - An RL stage with an LLM judge was tried and abandoned as noisy.
  - Results on OOLONG-synth (mean of 3 task families):

    | Context length | 10K | 40K | 80K | 160K | 320K |
    |---|---|---|---|---|---|
    | Fine-tuned model, 8K harness | 0.606 | 0.535 | 0.561 | 0.464 | 0.470 |
    | GPT-5.4, full document in a 1M context | 0.718 | 0.600 | 0.539 | 0.556 | 0.479 |

  - On RULER the fine-tuned model scores 0.858 at 320K, against 0.954 for GPT-5.4.
  - The paper reports no RLM baseline. It notes that RLM relies on coding priors, whereas its own decomposition "needs to be taught".
- 2026-11-20 — Alex L. Zhang, Souradip Chakraborty, Omar Khattab, "Language Model Harnesses can be Compositional Generalizers", arXiv 2611.28298. Preprint; comment "12 pages, 63 pages with appendix". Source: [arXiv 2611.28298](https://arxiv.org/abs/2611.28298)
  - Claims:
    - RL-trained harnesses such as RLM transfer from short tasks to tasks 2x-64x longer.
    - "Surrogate harness training" uses synthetic environments with simulated tools and sub-calls.
    - RLM-27B (base given as "Qwen3.8-27B") gains 26.9% on average over the same base in the RLM harness, on hard long-context tasks such as CTC-Bench and ExpertLongBench, with about 2x fewer inference tokens.
  - Discrepancy: the July blog version used Qwen3-30B-A3B and reported 8-32x length transfer.
- 2026 (exact date not shown) — Laude Institute, "headlong": a bash agent "microharness" (about 11K lines of Bash) whose core, `shellm`, is described as "a Bash implementation of a recursive language model (RLM)". Alpha software, with no long-context benchmark results. Details in Q3. Source: [headlong GitHub](https://github.com/laude-institute/headlong)

#### Cross-cutting findings by theme
- **Native training**:
  - SFT distillation: RLM-Qwen3-8B, with small absolute scores — OOLONG 32.0, OOLONG-Pairs 5.2 ([arXiv v2 HTML](https://arxiv.org/html/2512.24601v2)).
  - RL: MRCRv2 transfer for Qwen3-4B ([MGH blog](https://alexzhang13.github.io/blog/2026/mgh/)); the 30B harness RL ([harness blog](https://alexzhang13.github.io/blog/2026/harness/)); RLM-27B ([arXiv 2611.28298](https://arxiv.org/abs/2611.28298)).
  - SFT of a minimal two-tool harness ([arXiv 2610.02404](https://arxiv.org/abs/2610.02404)).
- **Depth**:
  - In RLM v3, depth 2-3 helps GPT-5 on OOLONG-Pairs (58.0 -> 65.5 -> 76.0) but hurts Qwen3-Coder on OOLONG (48.0 -> 26.0 / 32.0) ([arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)).
  - Depth 2 hurts DeepSeek v3.2 and Kimi K2 in every reported cell ([Wang 2603.02615](https://arxiv.org/html/2603.02615v1)).
- **Do sub-calls matter?**:
  - The "no sub-calls" variants are often competitive: Qwen3-Coder CodeQA 66 vs 56; GPT-5 BrowseComp+ 88 vs 91 ([arXiv v1 HTML](https://arxiv.org/html/2512.24601v1)).
  - SRLM without sub-calls beats recursive RLM in 5 of 6 cells ([SRLM HTML](https://arxiv.org/html/2603.15653v1)).
- **Latency and parallelism**:
  - Sequential, blocking sub-calls are acknowledged as a limitation ([arXiv v1 HTML](https://arxiv.org/html/2512.24601v1)).
  - Parallel primitives exist in Prime Intellect RLMEnv (`llm_batch`), DSPy (`llm_query_batched`) and the official repo (`llm_query_batched`, `rlm_query_batched`, `max_concurrent_subcalls`) ([Prime Intellect](https://primeintellect.ai/blog/rlm); [DSPy](https://dspy.ai/current/api/modules/RLM/); [README](https://raw.githubusercontent.com/alexzhang13/rlm/main/README.md)).
  - Speculative execution gives only about 1-1.2x ([spec-ptc blog](https://alexzhang13.github.io/blog/2026/spec-ptc/)).
  - lambda-RLM's fixed programs are 3.2-4.1x faster than RLM on model averages ([lambda-RLM HTML](https://arxiv.org/html/2603.20105)).

### Inferences
- By late 2026 the RLM line has moved from "prompt a REPL scaffold" (2025) to "train the model inside the harness" (RL/SFT, Jul-Nov 2026). An untrained, prompt-only RLM variant evaluated in 2027 will be judged against trained RLMs (RLM-Qwen3-8B, RL-trained 30B, RLM-27B) as well as the original paper.
- The critiques (Wang; SRLM; lambda-RLM) converge on one point: open-ended, model-written recursion is costly and unstable for non-frontier models. This supports, but does not prove, the case for constraining control flow.
- The RLM authors' own position (MGH; harness blog) argues against hand-imposed rigid decompositions. A constrained, plan-first system has to show it does not lose the flexibility gains, especially on strong models.

### Gaps
- The DSPy RLM first-release date and version were not verified; only the current API page was opened.
- The Semantic Scholar "cited by" listing could not be retrieved (HTTP 429, then an output overflow), so the citation sweep is incomplete. Unindexed RLM follow-ups may exist.
- RLM-27B's base model ("Qwen3.8-27B") and the full benchmark list come only from the arXiv abstract page; the tables were not read.
- The headlong/shellm release date and any benchmark results were not found.
- No 2026 paper focused specifically on asynchronous or parallel sub-call scheduling for RLMs was found, beyond spec-ptc and framework batching primitives.

## Q3. Has anyone published an RLM-like system with an explicit planning stage, a reconnaissance-only planner, or a bash/shell environment instead of a Python REPL?

### Takeaway
No published system was found that combines all of the following:
- a reconnaissance-only planner that inspects the context file with shell tools;
- an LLM-written plan made of `bash:` and `llm_query:` steps;
- a separate executor that follows the plan with file checkpoints and verification.

Each piece has close precedents, however:
- **lambda-RLM (Mar 2026)** is the closest on "plan first, then constrained execution, instead of open-ended REPL loops". It peeks at the input, picks a task type with one LLM call, builds a fixed typed combinator plan and runs it once. Its plan is a table lookup, not a model-written plan; there is no bash and no executor agent.
- **Divide-and-conquer planner/worker/manager (ICLR 2026)** and **Chain-of-Agents (2024)** supply the planner/manager plus chunk-worker pattern.
- **headlong/shellm (Laude Institute, 2026)** is an RLM implemented in bash.
- RLM v3's **"Claude Code / OpenCode + context offloading"** baselines are coding agents navigating a context file without sub-LLM calls.

### Cited Findings

#### lambda-RLM: planning stage plus typed, constrained execution (closest on "constrained vs open-ended")
Sources for this subsection: [arXiv HTML](https://arxiv.org/html/2603.20105); [arXiv abs](https://arxiv.org/abs/2603.20105)
- Planning happens before any recursion. The planner:
  - peeks at the first 500 positions and the prompt length;
  - makes one base-model call to choose a task type (search, classify, aggregate, pairwise, summarise, multi-hop);
  - looks up a composition operator;
  - computes the chunk count k*, the leaf size tau* and the depth d;
  - builds a typed combinator program from Split, Peek, Map, Filter, Reduce, Concat and Cross, which is "executed once".
- The model writes no code; it only answers leaf sub-prompts.
- Claimed guarantees: termination, an exact call count of (k*)^d + 1, a closed-form cost bound, and an accuracy bound.
- Ablation (Qwen3-8B, OOLONG): letting the model write free-form code dropped accuracy from 48.3 to 24.1 and raised latency from about 62 s to about 242 s.
- Evaluation: 9 open models (Qwen3-8B/32B/235B-A22B, Llama-3.1-8B/3.3-70B/3.1-405B, Mistral-7B, Mixtral-8x22B, Codestral-22B) on S-NIAH, OOLONG and OOLONG-Pairs (8K-128K) and on CodeQA (23K-4.2M). No Qwen3-Coder and no BrowseComp-Plus.
- Average accuracy (direct / RLM / lambda-RLM):

  | Model | Direct | RLM | lambda-RLM |
  |---|---|---|---|
  | Qwen3-8B | 6.1 | 13.8 | 35.7 |
  | Qwen3-235B-A22B | 25.0 | 50.1 | 58.9 |
  | Llama-3.1-405B | 27.2 | 55.3 | 57.9 |

- Where it wins and loses:
  - lambda-RLM wins 12/12 cells on weak models, 11/12 on medium models and only 6/12 on strong models.
  - RLM keeps wins on CodeQA for the larger models.
- The extraction flagged internal inconsistencies in the paper: k* = 2 vs k* = 5; the "power-law" claim; table averages; and the abstract's "up to 4.1x" vs a 6.2x speedup on OOLONG-Pairs.
- Related work the paper names includes SRLM and the Xu et al. divide-and-conquer paper. It names no bash-based or reconnaissance-planner variant.

#### Planner / manager + chunk-worker designs (context in prompt chunks, not files)
- Zhen Xu, Shang Zhu, Jue Wang, Junlin Wang, Ben Athiwaratkun, Chi Wang, James Zou, Ce Zhang, "When Does Divide and Conquer Work for Long Context LLM? A Noise Decomposition Framework", arXiv 2506.16411 (v1 19 Jun 2025, v2 28 Feb 2026). Comment "ICLR 2026", so peer-reviewed. Sources: [arXiv 2506.16411](https://arxiv.org/abs/2506.16411) (metadata via the arXiv API); [Together AI blog, 26 Mar 2026](https://www.together.ai/blog/plan-divide-conquer)
  - A planner turns the task into worker instructions, parallel workers process chunks, and a manager aggregates.
  - Failures are decomposed into three sources: task noise (cross-chunk dependencies), model noise (confusion growing with length) and aggregator noise.
  - Weaker models with chunking can match or beat single-shot GPT-4o at 1K-64K.
  - The blog does not say whether the planner sees the context.
- Yusen Zhang, Ruoxi Sun, Yanfei Chen et al., "Chain of Agents: Large Language Models Collaborating on Long-Context Tasks", arXiv 2406.02818 (4 Jun 2024). Source: [arXiv 2406.02818](https://arxiv.org/abs/2406.02818) (metadata via the arXiv API)
  - Sequential worker agents read chunks and pass messages along; a manager agent produces the output.
  - Up to 10% better than RAG, full-context and multi-agent baselines.
- Byeongjin Kim, Gyuwan Kim, Seo Yeon Park, "PPA-Plan: Proactive Pitfall Avoidance for Reliable Planning in Long-Context LLM Reasoning", arXiv 2601.11908 (v1 17 Jan 2026, v2 30 Apr 2026). Accepted to the ACL 2026 main conference, so peer-reviewed. Source: [arXiv 2601.11908](https://arxiv.org/abs/2601.11908)
  - Plan-and-execute for long-context QA: before planning, it identifies likely reasoning traps and false premises and turns them into negative constraints on the planner.
  - The abstract names no external file, tools or chunked sub-calls.

#### Shell/bash-based RLM-like systems
- Laude Institute, "headlong" (GitHub; Apache-2.0; "Copyright 2026"). Source: [headlong GitHub](https://github.com/laude-institute/headlong)
  - Core `shellm` "sends context to an LLM, runs the bash the LLM writes back, and repeats".
  - It is described as "a Bash implementation of a recursive language model (RLM)", crediting Zhang's RLM and a 2023 "Recursive LLM" experiment.
  - Nesting is visible via run trees.
  - No planner stage, and no long-context benchmark results; there is only a `terminal_bench2_eval` folder.
- RLM v3 includes coding-agent baselines in which the context is stored in a file (they do not use sub-LLM calls):
  - Claude Code (Claude Opus 4.1, Claude Code v2.0.0) with context offloading: CodeQA 62.0, BrowseComp+ 84.0, OOLONG 48.0, OOLONG-Pairs 6.5.
  - OpenCode (GPT-5) with offloading: 64.0 / 94.0 / 52.0 / 4.8.
  - OpenCode (Qwen3-Coder) with offloading: 40.0 / 58.0 / 24.0 / 2.1.
  - Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
- No other published bash-environment RLM with long-context benchmark numbers was found.
- The official RLM repo supports Python REPL backends only (local, ipython, docker, modal, prime, daytona, e2b) — [README](https://raw.githubusercontent.com/alexzhang13/rlm/main/README.md). DSPy RLM uses a Deno/Pyodide Python sandbox — [DSPy](https://dspy.ai/current/api/modules/RLM/).

#### Other structural variants relevant to "constrained vs open-ended" control
- Prime Intellect RLMEnv (1 Jan 2026) — [Prime Intellect blog](https://primeintellect.ai/blog/rlm):
  - restricts tool use to sub-LLMs, so the root stays lean;
  - returns the answer via an `answer` dictionary with a `ready` flag, which allows refinement before finishing;
  - uses `llm_batch` for parallel calls;
  - caps the REPL output the model sees at 8,192 characters.
  - Prompt "tips" helped some models (INTELLECT-3) and hurt others (GLM-4.6 on DeepDive).
- SRLM (7 Mar 2026) samples 8 candidate programs or trajectories and selects among them using uncertainty signals; it has no explicit plan object — [SRLM HTML](https://arxiv.org/html/2603.15653v1).
- Trained Agentic Context Management (1 Oct 2026) — [arXiv HTML](https://arxiv.org/html/2610.02404):
  - Only two tools, `read_chunk` and `spawn_subagent`; no REPL or shell.
  - Decomposition strategies ("tree reduce", "sequential fold") are taught via SFT rather than planned at run time.
- RLM v3's "decomposition hints" lifted RLM(GPT-5.2) on LongCoT-mini from 50.6 to 65.6 overall — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- The harness blog reports that a "nudge to decompose" prompt, asking the model to state its decomposition first, helped on MRCRv2 — [harness blog](https://alexzhang13.github.io/blog/2026/harness/).

#### Industry plan / notes patterns (not RLMs but relevant to auditability)
- Manus maintains and rewrites a `todo.md` so the plan stays in the model's recent attention ("recitation") — [Manus blog, 18 Jul 2025](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).
- Anthropic describes:
  - structured note-taking (NOTES.md, the memory tool);
  - orchestrator / sub-agent architectures in which sub-agents return condensed 1,000-2,000-token summaries.
  - Source: [Anthropic, 29 Sep 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- The MGH post names the "orchestrator-subagent" pattern (as in Claude Code), where an orchestrator drafts a plan and delegates. It argues this may not suffice for longer tasks, because subagents called via tool calls limit how finely a long context can be divided — [MGH blog](https://alexzhang13.github.io/blog/2026/mgh/).

### Inferences
Closest matches and how each differs from the target system (an LLM-written, reconnaissance-grounded `bash:`/`llm_query:` plan, executed by a separate agent with checkpoint files and verification):

| System (date, status) | Plan before execution? | Who writes the plan | Recon before plan | Environment | Sub-LLM calls | Checkpoints / verification | Main difference from the target |
|---|---|---|---|---|---|---|---|
| lambda-RLM (Mar 2026, preprint) | Yes, a fixed combinator program | Rule table, after 1 LLM task-type call | Peek at the first 500 positions + length | Python runtime | Leaf calls only | Formal bounds; no runtime verification step | Plan is not model-written; no shell, no grep recon, no executor agent |
| D&C planner/worker/manager (ICLR 2026) | Yes, worker instructions | LLM planner | Not stated | Prompt chunks | Parallel workers | Manager aggregates | No file or shell, no recon, no step-level plan |
| Chain-of-Agents (2024) | No, fixed sequential chain | n/a | No | Prompt chunks | Sequential workers | Manager | No planning, no file |
| PPA-Plan (ACL 2026) | Yes | LLM with negative constraints | No (as far as the abstract shows) | In-prompt (inferred) | Not stated | Not stated | Not an external-context system |
| RLM (2025/26, NeurIPS 2026) | No, interleaved | n/a | Model peeks inside the loop | Python REPL | `llm_query`, model-chosen | None built in | Open-ended loop |
| headlong/shellm (2026, alpha) | No | n/a | Implicit | Bash | Recursive shellm runs | Trajectory logs | No plan stage, no benchmarks |
| Claude Code / OpenCode + offloading (RLM v3 baselines) | Agent's own to-dos | Agent | grep/read tools | Shell/file tools | None (in that setup) | None | No semantic sub-calls; fails on OOLONG-Pairs |
| TACM (Oct 2026, preprint) | No; strategies learned via SFT | n/a | `read_chunk` | Two tools | `spawn_subagent` | None | Trained, not planned; no shell |

- The novelty claim that survives is the specific combination: a separate planning phase restricted to shell reconnaissance; a human-readable plan whose steps are explicit `bash` and `llm_query` operations over files; and plan-following execution with file checkpoints and verification. It should be positioned against lambda-RLM, the most direct "structured instead of open-ended RLM" competitor, and against SRLM and the RLM v3 coding-agent-plus-offloading baselines.
- lambda-RLM's ablation (48.3 vs 24.1 for constrained vs free-form code on Qwen3-8B) and Qwen3-Coder's over-calling in RLM are the strongest published evidence that constraining control helps open and weaker models. The same lambda-RLM tables show the advantage shrinking on strong models (6/12 cells).

### Gaps
- PPA-Plan's benchmarks, models and numbers are not in its abstract; the full paper was not read.
- The D&C paper's exact numbers, and whether its planner sees the context, were not verified; only the blog and arXiv metadata were checked.
- Search did not surface any planner-executor RLM in bash with long-context results. GitHub projects, X/Twitter posts or workshop papers not indexed by the search engine cannot be ruled out.
- GRASP (arXiv 2605.16598, May 2026; compares against GraphReader and ReadAgent) appeared only in search results and was not opened.

## Q4. Which external-context navigation techniques are now standard in industry agents, and what evidence compares them with RAG or direct long-context prompting?

### Takeaway
The standard industry toolkit (Anthropic/Claude Code, Cursor, Manus, LangChain Deep Agents, DSPy) is:
- "just-in-time" agentic search (glob/grep/head/tail) instead of, or alongside, embedding RAG;
- offloading large tool outputs and history to files, keeping a pointer plus a preview;
- code-execution-based filtering of large data;
- sub-agents that return compressed summaries;
- compaction as a fallback.

The evidence is mostly vendor-internal:
- Claude Code reports agentic search "outperformed everything. By a lot", but based mainly on "vibes".
- Cursor finds grep plus semantic search beats grep alone (+12.5% average accuracy).
- An AWS preprint finds a keyword-only agent reaches more than 90% of RAG performance.

Controlled long-context comparisons come mainly from the RLM papers: direct prompting collapses on aggregation tasks, and external-context methods win, especially once inputs exceed the window.

### Cited Findings

#### Industry agents (dated)
- 2025-05-07 — Claude Code team (Boris Cherny, Cat Wu) on the Latent Space podcast. Source: [Latent Space episode](https://www.latent.space/p/claude-code)
  - Early Claude Code "indexed the code base", using off-the-shelf RAG with Voyage embeddings. The team "landed on just agentic search" ("glob, grep, just regular code search"), which "outperformed everything. By a lot".
  - The evidence was "mostly vibes" plus some internal benchmarks.
  - RAG's drawbacks: the index drifts out of sync with the code, and the index must be stored somewhere, which raises security concerns. Agentic search costs latency and tokens.
- 2025-07-18 — Manus (Yichao "Peak" Ji). Source: [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
  - The file system is "the ultimate context". Compression is kept restorable: a page can be dropped from context if its URL is kept, and a document if its sandbox path is kept.
  - Other practices: `todo.md` recitation and keeping errors in context.
  - About 100:1 input-to-output tokens, about 50 tool calls per task, and KV-cache hit rate treated as the key metric.
- 2025-09-29 — Anthropic, "Effective context engineering for AI agents" (Rajasekaran, Dixon, Ryan, Hadfield). Source: [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
  - Names "context rot" and an "attention budget".
  - Contrasts embedding-based pre-retrieval with "just in time" strategies: Claude Code uses glob/grep and head/tail, and saves query results rather than loading full data.
  - Also covers compaction, structured notes and sub-agents.
- 2025-11-04 — Anthropic, "Code execution with MCP" (Adam Jones, Conor Kelly). Source: [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
  - Agents call tools from code and filter data in the execution environment; tool definitions are disclosed progressively via the filesystem.
  - Example: token usage drops from 150,000 to 2,000 (98.7%). The measurement method is not described.
- 2025-11-06 — Cursor, "Improving agent with semantic search" (Heule, Jia, Jain). Source: [Cursor semsearch](https://cursor.com/blog/semsearch)
  - Adding semantic search to grep raises average QA accuracy by 12.5% (6.5%-23.5% across models).
  - Online A/B: +0.3% code retention overall and +2.6% on codebases with 1,000+ files; 2.2% more dissatisfied follow-ups without semantic search.
  - "Semantic search is currently necessary to achieve the best results"; using both together is best. There is no semantic-only arm.
- 2026-01-06 — Cursor, "Dynamic context discovery" (Jediah Katz). Source: [Cursor DCD](https://cursor.com/blog/dynamic-context-discovery)
  - Long tool outputs are written to files, which the agent reads with `tail` and further as needed.
  - Chat history is kept as files for recovery after summarization; Skills and MCP tool descriptions are loaded lazily; terminal sessions are kept as files.
  - Agent tokens dropped 46.9% in MCP-using runs (A/B test, high variance).
- 2026-01-28 — LangChain, "Context Management for Deep Agents" (Chester Curme, Mason Daugherty). Source: [LangChain blog](https://www.langchain.com/blog/context-management-for-deepagents)
  - Tool results above 20,000 tokens are offloaded to files, replaced by the path plus a 10-line preview.
  - Old write/edit tool inputs are truncated past 85% of the window.
  - Summarization is the fallback, with the original messages saved to disk.
  - Evaluation is trace-level only, on terminal-bench-2 with Claude Sonnet 4.5.
- DSPy (2026) made RLM its standard long-context/code module and removed `CodeAct` and `ProgramOfThought` in 3.5 — [DSPy RLM API](https://dspy.ai/current/api/modules/RLM/).

#### Evidence: agentic / keyword search vs RAG
- Shreyas Subramanian et al., "Keyword search is all you need: Achieving RAG-Level Performance without vector databases using agentic tool use", arXiv 2602.23368. Preprint, cs.IR; the page shows v1 dated 19 Dec 2025, which conflicts with the 2602 ID. Source: [arXiv 2602.23368](https://arxiv.org/abs/2602.23368)
  - An agent restricted to keyword search reaches more than 90% of traditional RAG performance without a vector index.
  - No datasets or models are named in the abstract.
- BrowseComp-Plus (Chen, Ma, Zhuang et al., arXiv 2508.06600, 8 Aug 2025): a fixed corpus that isolates the effect of the retriever. Source: [arXiv 2508.06600](https://arxiv.org/abs/2508.06600) (metadata via the arXiv API)
  - Search-R1 with BM25: 3.86%.
  - GPT-5 with BM25: 55.9%; with Qwen3-Embedding-8B: 70.1%, using fewer search calls.
  - Retriever quality matters even for agentic search.
- In RLM v1, CodeAct with BM25 retrieval (GPT-5) scored 51.0 on BrowseComp+ 1K, against 91.33 for RLM. On OOLONG it scored 38.0, against 44.0 for the plain model and 56.5 for RLM — [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1).

#### Evidence: external context vs direct long-context prompting
- Plain long-context models fail on aggregation:
  - OOLONG: GPT-5, Claude-Sonnet-4 and Gemini-2.5-Pro score below 50% at 128K ([OOLONG](https://arxiv.org/abs/2511.02817)).
  - OOLONG-Pairs: GPT-5 base scores 0.04 F1, against 58.0 for RLM ([arXiv v1 HTML](https://arxiv.org/html/2512.24601v1)).
- Simply moving the context into a file helps coding agents greatly. Claude Code (Opus 4.1) moves from 12 to 62 on CodeQA and from 0 to 84 on BrowseComp+. Gains on OOLONG are small (40.2 -> 48.0) and on OOLONG-Pairs negligible (0.1 -> 6.5) — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- Trained small-context harness vs a frontier model: an 8K-context harness (Qwen3.6-35B-A3B SFT) roughly matches full-document GPT-5.4 on OOLONG-synth at 80K and 320K, but trails at 40K and 160K — [TACM HTML](https://arxiv.org/html/2610.02404).
- Inside the window, recursion can hurt:
  - Recursive RLMs often under-perform the base model on inputs that fit ([SRLM abs](https://arxiv.org/abs/2603.15653)).
  - Kimi K2 drops from 86.6 to 60.0 on OOLONG (contexts of 64K or less) as an RLM ([Wang HTML](https://arxiv.org/html/2603.02615v1)).
  - Prime Intellect: the plain LLM wins only on the shortest Oolong contexts, and RLM is worse on math-python ([Prime Intellect](https://primeintellect.ai/blog/rlm)).

#### Reader / memory-agent research line (foundations -> 2025-26 successors)
- ReadAgent — Kuang-Huei Lee, Xinyun Chen, Hiroki Furuta et al., arXiv 2402.09727 (15 Feb 2024). Source: [arXiv 2402.09727](https://arxiv.org/abs/2402.09727) (metadata via the arXiv API)
  - Pages text into episodes, keeps a gist memory and looks up the original pages on demand.
  - Increases effective context 3.5-20x; beats retrieval and full-context baselines on QuALITY, NarrativeQA and QMSum.
- GraphReader — Shilong Li, Yancheng He, Hangyu Guo et al., arXiv 2406.14550. Comment "[EMNLP 2024]". Source: [arXiv 2406.14550](https://arxiv.org/abs/2406.14550) (metadata via the arXiv API)
  - Turns the document into a graph that an agent explores.
  - With a 4K window it beats GPT-4-128k across 16K-256K on LV-Eval.
- Chain-of-Agents (2024): see Q3 — [arXiv 2406.02818](https://arxiv.org/abs/2406.02818).
- MemAgent — Hongli Yu, Tinghong Chen, Jiangtao Feng et al. (ByteDance Seed / Tsinghua AIR, per the arXiv HTML header shown in search results; not on the opened metadata), arXiv 2507.02259 (v1 3 Jul 2025, v2 29 Jul 2026). "Accepted to ICLR 2026 as an Oral presentation", so peer-reviewed. Source: [arXiv 2507.02259](https://arxiv.org/abs/2507.02259) (metadata via the arXiv API)
  - Reads chunk by chunk with an overwritten fixed-length memory, trained with multi-conversation RL (a DAPO extension).
  - Trained on 32K with an 8K window, it extrapolates to 3.5M-token QA with under 5% loss and scores above 95% on 512K RULER.
- Context-Folding — Weiwei Sun, Miao Lu, Zhan Ling et al., "Scaling Long-Horizon LLM Agent via Context-Folding", arXiv 2510.11967 (13 Oct 2025). Preprint. Source: [arXiv 2510.11967](https://arxiv.org/abs/2510.11967) (metadata via the arXiv API)
  - Branches into sub-trajectories and folds them into summaries, trained with FoldGRPO RL.
  - Matches or beats ReAct on Deep Research and SWE tasks with a 10x smaller active context.
- AgentFold — Rui Ye, Zhongwang Zhang, Kuan Li et al., arXiv 2510.24699 (28 Oct 2025). Source: [arXiv 2510.24699](https://arxiv.org/abs/2510.24699) (metadata via the arXiv API)
  - Proactive context folding learned via SFT only.
  - The 30B-A3B model scores 36.2% on BrowseComp and 47.3% on BrowseComp-ZH.
- D&C noise framework (ICLR 2026) and Recursive Models for Long-Horizon Reasoning (ICML 2026): see Q2/Q3.

### Inferences
- "Context as files plus shell navigation" is now mainstream practice in coding agents (Claude Code, Cursor, LangChain, Manus). Using bash/grep over a context file is therefore not novel by itself. What distinguishes RLM-style systems is programmatic semantic sub-calls over chunks, which plain coding agents lack; this is visible in the OOLONG-Pairs gap.
- The grep-vs-RAG evidence is weak and mixed. Vendors favor grep for freshness and simplicity (Claude Code), but Cursor's controlled offline evaluation shows hybrid grep plus semantic search wins. Any claim that a grep-based recon planner is "as good as RAG" needs its own controlled comparison.

### Gaps
- No OpenAI (Codex) or Google DeepMind (Gemini CLI) engineering post on context offloading or agentic search was opened. Their practices are not covered here.
- No peer-reviewed head-to-head of grep-based agentic search vs RAG vs direct long-context prompting on long-document QA was found. The AWS preprint's datasets and metrics were not visible in its abstract.
- Follow-ups seen only in search snippets and not opened: ReSum, FoldAct (arXiv 2512.22733), U-Fold (2601.18285), ACM (2607.23809), ReFold (2610.07863), HyMem (2608.15703), GRASP (2605.16598).
- AgentFold's ICLR 2026 acceptance appeared only in a search snippet; the arXiv comment shows no venue.

## Q5. What is the best reported performance of external-context approaches on inputs of 1M+ tokens, and with which models?

### Takeaway
The main 1M+ testbed in this literature is BrowseComp-Plus with 1K documents (6M-11M tokens, gold documents always included). The best reported scores are all in the low-to-mid 90s, all with GPT-5:
- 94.6: SRLM without sub-calls.
- 94.0: OpenCode with context offloading.
- 92.0-92.4: RLM at depth 2-3, and SRLM.
- 91.3: RLM at depth 1.

Best open-model results are much lower:
- Qwen3-Coder-480B: RLM at depth 3 scores 68.7; SRLM scores 59.7.
- RLM-Qwen3-8B (fine-tuned): 14.0.

Other 1M+ claims:
- MemAgent: under 5% loss on 3.5M-token QA (RULER-HotpotQA style).
- An RL-trained Qwen3-4B RLM: 100% on MRCRv2 at 1M context with 8 needles.
- An RL-trained 30B RLM "approaching or beating GPT-5.5" on MRCRv2 (up to 2M) and GraphWalks (>1M); plots only.

### Cited Findings
- BrowseComp-Plus (1K docs; 6M-11M tokens; 150 questions):
  - Source: [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
    - RLM (GPT-5 root, GPT-5-mini sub-calls): 91.3 at depth 1; 92.0 at depth 2 and 3.
    - OpenCode (GPT-5) with context offloading: 94.0.
    - Claude Code (Opus 4.1) with offloading: 84.0.
    - Compaction agent (GPT-5): 70.5. CodeAct with BM25 (GPT-5): 51.0.
    - Base models: 0 (input too long).
  - Source: [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1); [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3)
    - Qwen3-Coder-480B: RLM depth 1 44.66-44.7; depth 2 68.0; depth 3 68.7.
    - OpenCode with offloading: 58.0.
  - Source: [SRLM HTML](https://arxiv.org/html/2603.15653v1)
    - SRLM (GPT-5): 92.4; without sub-calls 94.6; the authors' re-run of RLM scored 86.0.
    - SRLM (Qwen3-Coder): 59.7; the re-run of RLM scored 37.1.
  - RLM-Qwen3-8B (SFT): 14.0, vs 2.0 for the prompted RLM(Qwen3-8B) — [arXiv v2 HTML](https://arxiv.org/html/2512.24601v2).
- LongBench-v2 CodeQA (23K-4.2M tokens, mixed lengths):
  - SRLM (GPT-5) without sub-calls: 74.1 — [SRLM HTML](https://arxiv.org/html/2603.15653v1).
  - RLM depth 2 (GPT-5): 66.0; OpenCode with offloading (GPT-5): 64.0 — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
  - RLM without sub-calls (Qwen3-Coder): 66.0 — [arXiv v1 HTML](https://arxiv.org/html/2512.24601v1).
- MRCRv2 at 1M context, 8 needles:
  - An RLM on Qwen3-4B-Instruct goes from about 0% before RL to 100% after RL on an easier split — [MGH blog](https://alexzhang13.github.io/blog/2026/mgh/).
  - The RLM v3 Figure 3b shows the same transfer, with values only in the figure. It names Gemini 3.1 Pro as the 1M-context reference — [arXiv v3 HTML](https://arxiv.org/html/2512.24601v3).
- RL-trained 30B RLM (Qwen3-30B-A3B-Instruct-2507): long evals of MRCRv2 up to 2M/8-needle and GraphWalks above 1M. It "approaches or beats GPT-5.5 with an RLM harness" on MRCRv2, GraphWalks, OOLONG and OOLONG-Pairs; plots only, no numbers in the text — [harness blog](https://alexzhang13.github.io/blog/2026/harness/).
- MemAgent (RL-trained memory agent; 8K window; trained on 32K): under 5% performance loss on 3.5M-token QA; above 95% on 512K RULER — [arXiv 2507.02259](https://arxiv.org/abs/2507.02259).
- Prime Intellect RLMEnv (GPT-5-mini, GLM-4.6): on Oolong-real, RLM works up to about 1.5-1.75M characters (about 300-400K tokens). Beyond that no model succeeds — [Prime Intellect blog](https://primeintellect.ai/blog/rlm).
- The RLM blog claims no degradation at 10M+ input tokens, based on BrowseComp-Plus with 1,000 documents (20 queries) — [Zhang blog](https://alexzhang13.github.io/blog/2025/rlm/).

### Inferences
- On 1M+ inputs, a plain coding agent that simply reads a context file (OpenCode + offloading, 94.0) already matches or beats RLM on BrowseComp-Plus with GPT-5. BrowseComp-Plus therefore mainly tests search, not aggregation. To show an advantage at 1M+, a new system probably needs aggregation-heavy tasks at that scale: OOLONG or OOLONG-Pairs extended to 1M, MRCRv2 at 1M, or GraphWalks above 1M. Few published external-context results exist there, and those that do are mostly figure-only.
- For open models (Qwen3-Coder), the published 1M+ ceiling is about 68-69 on BrowseComp-Plus (RLM depth 2-3). That is the bar for a Qwen3-Coder-based system on this benchmark.

### Gaps
- No published table gives OOLONG or OOLONG-Pairs scores at 1M+ tokens for any external-context method. The RLM v3 S-NIAH sweep to 2^20 and MRCRv2 1M results are figure-only.
- The RLM-27B paper's per-benchmark numbers, which may include 1M+ settings, were not read; only the abstract was.
- Gemini 3.x / GPT-5.x native 1M-context results on OOLONG were not collected in this pass.
