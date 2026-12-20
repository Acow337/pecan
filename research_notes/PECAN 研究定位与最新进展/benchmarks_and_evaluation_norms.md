# Long-context reasoning benchmarks, current SOTA numbers, native long-context models, and evaluation norms for agentic long-context papers (Jan 2025 – Dec 2026)

*Compiled 17–18 Dec 2026. All web searches used generic topic terms only. "Target system" = the unpublished two-stage planner/executor prototype described by the coordinator (OOLONG-synth trec_coarse only, 8K–1M, Qwen3-Coder backbone, single run, avg 0.487 vs MemAgent 0.397 / RLM 0.375 / plain LLM 0.338). Every source cited below was opened. "Secondary" marks blogs, aggregators and AI-generated surveys. "Inference" marks my own reasoning or arithmetic.*

## 1. OOLONG (synth and real): task definitions, scoring, sample counts, latest numbers, leaderboards

### Takeaway
OOLONG-synth's **trec_coarse data exists only in the official *validation* split**: 650 questions, i.e. 13 lengths × 50. None of it is in the 5,200-question test split, which covers the 8 test datasets. So both the target system and RLM report dev-split numbers. Scoring is exact match, plus 0.75^|error| partial credit for numeric answers.

By late 2026 the best OOLONG-synth numbers come from coding-agent and recursive-harness systems with frontier backbones: Codex/GPT-5 71.75, RAH/GPT-5 81.36, and RAH/Sonnet 4.5 89.77 on long-length mixes, and 70–86% at 128K for four harnesses with a late-2026 GPT model. All of these are far above the target's 0.487. Almost none of these numbers are directly comparable, because samples, lengths, splits and backbones differ. Comparators must therefore be re-run on identical items.

### Cited Findings

#### Benchmark definition, construction, splits
- **OOLONG paper.** "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities". Authors: Amanda Bertsch, Adithya Pratapa, Teruko Mitamura, Graham Neubig, Matthew R. Gormley. arXiv 2511.02817, v1 4 Nov 2025, v2 5 Oct 2026.
  - The arXiv comments field lists "COLM 2026" (peer-reviewed per that note; I did not open a separate acceptance page).
  - Each question requires analysing many small chunks one at a time and then aggregating the per-chunk results to answer a distributional question.
  - At 128K, GPT-5, Claude-Sonnet-4 and Gemini-2.5-Pro all score below 50% on both Oolong-synth and Oolong-real.
  - [arXiv abs](https://arxiv.org/abs/2511.02817)
- **Oolong-synth source datasets.** Built from 10 text-classification datasets: Spam, TREC-QC-coarse ("trec_coarse": a 6-label question-type task, avg 39 tokens per example), AGNews, App Reviews, Pavlick Formality, IMDB, HiTZ Negation, Yahoo Topics, MultiNLI and Metaphors. [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
- **Oolong-synth lengths and counts.** [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
  - Context windows exist at every power of 2 from 1K to 4M tokens: 13 lengths.
  - Each dataset has 2 context windows per length, with 25 questions per window. That gives 50 questions per dataset per length and 400 test questions per length.
  - Label distributions, user IDs and dates are randomly sampled so the model cannot infer the true distribution.
  - The question appears only at the end of the prompt, to allow prompt caching.
- **Question families.** [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
  - Counting: the most frequent label, or the number of items per label.
  - User-based: answers require matching on user IDs.
  - Timeline: how the label distribution changes around a date or across months/years.
  - Answer types: label, date, user ID, comparison, number.
- **Splits as defined in the paper.** Two validation tasks (one 2-label, one 6-label) were "chosen so they don't share underlying tasks with the test set"; the remaining eight are test tasks. [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
- **HF dataset `oolongbench/oolong-synth`.** [HF dataset card](https://huggingface.co/datasets/oolongbench/oolong-synth)
  - Validation split 1.3k rows, test split 5.2k rows (6.5k total). MIT license.
  - Columns include `dataset`, `context_len`, `task_group` (counting/user/timeline) and `answer_type`.
  - The standard input is `context_window_text` + newline + `question`.
  - An update dated 6/20/2026 says: "Corrected 14 instances, mostly for very-long-context temporal queries."
- **trec_coarse split membership, checked directly through the HF datasets-server filter API.**
  - `dataset='trec_coarse'` returns **650 rows in `validation`**. The first row has context_len 1024, task_group counting, task MOST_FREQ. [validation query](https://datasets-server.huggingface.co/filter?dataset=oolongbench/oolong-synth&config=default&split=validation&where=%22dataset%22%3D%27trec_coarse%27&length=1)
  - It returns **0 rows in `test`**. [test query](https://datasets-server.huggingface.co/filter?dataset=oolongbench/oolong-synth&config=default&split=test&where=%22dataset%22%3D%27trec_coarse%27&length=1)
  - RAH (below) likewise describes its OOLONG samples as coming from the "Oolong-Synthetic validation split". [RAH HTML](https://arxiv.org/html/2606.13643)
- **Oolong-real.** [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
  - Data: Critical Role D&D episode transcripts (CRD3), with per-episode dice-roll and spell statistics from the hand-labelled fan project CritRoleStats.
  - Inputs span 1–24 episodes (about 55K–1.3M tokens).
  - The leaderboard reports 1, 2 and 3 episodes (55K / 118K / 175K).
- **Code.** GitHub `abertsch72/oolong`. [GitHub](https://github.com/abertsch72/oolong)
  - Eval script `src/eval/eval_script_batched.py`, LiteLLM-based, with `--dataset synth|real`.
  - The README has no leaderboard and no split guidance, and says "full code and eval scripts release coming soon".

#### Scoring
- **Official protocol.** [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
  - Exact match for label, date, user-ID and comparison answers.
  - Numeric answers get partial credit: **score = 0.75^|y − ŷ|**.
  - Parsing is best-effort, falling back to the last span that matches the answer type.
  - Overlong output or no answer scores 0.
  - The random baseline for numeric answers is N/|L| (N = examples in context, L = label set).
- **Use in follow-up work.**
  - RLM reports "OOLONG" on trec_coarse with this scoring. [RLM v2 HTML](https://arxiv.org/html/2512.24601v2)
  - SRLM additionally uses a GPT-5-mini judge to accept semantically equivalent non-numeric answers, which departs from pure exact match. [SRLM HTML](https://arxiv.org/html/2603.15653)

#### Official numbers for direct prompting (OOLONG paper, Appendix A, Table 3)
Synth average is over 8K–128K; real average is over 55K/118K/175K.
- **Synth average (8K → 128K) and real average.**
  - Gemini-3-Pro: synth 78.69 (8K 90.94, 16K 87.61, 32K 81.94, 64K 70.55, 128K 62.42); real 57.93.
  - GPT-5: synth 70.75 (85.56 → 46.36); real 47.00.
  - GPT-5-mini: 63.68 (128K 40.85).
  - o3: 62.37 (128K 37.45).
  - Claude-Sonnet-4: 58.18 (74.43 → 48.02).
  - Gemini-2.5-Pro: 55.29 (88.13 → 25.06); real 52.16.
  - GPT-5.2: 44.29 (61.80 → 23.10).
  - Qwen3-4B-Instruct: 40.67.
  - DeepSeek-R1: 13.11 on synth (below random), 32.00 on real.
  - Llama-4-Maverick: 16.37.
- **Table conventions and caveats.**
  - Lengths beyond a model's max context are counted as 0 in the averages (marked †).
  - The leaderboard stops at 128K, although the data go to 4M.
  - The appendix text says "GPT-5 performs the best", which contradicts the table (Gemini-3-Pro is top).
  - [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
- **The paper's only agentic baseline.** A smolagents iterative-retrieval agent (BM25 + code execution, ≤5 steps, GPT-5) on Oolong-real.
  - It scored 16.15 and 17.67 points *below* direct GPT-5 at 1 and 2 transcripts.
  - The authors conclude that Oolong "cannot be easily solved by a simple agentic retrieval system."
  - [OOLONG v2 HTML](https://arxiv.org/html/2511.02817v2)
- **Leaderboards.** I found no official public leaderboard website; the paper's Table 3 is the de facto one. [GitHub](https://github.com/abertsch72/oolong)
  - A third-party aggregator (SOTA2, secondary) lists 28 "OOLONG trec_coarse" entries, all tagged 2026.03, from several papers.
  - Its top entry is "Kimi K2 (base LLM) 86.6" with no context length given. That entry is not comparable to the 131K numbers.
  - [SOTA2 (secondary)](https://www.sota2.com/research/sota/long-context-reasoning-on-oolong-trec_coarse)

#### Agentic scaffolds on OOLONG: latest numbers (chronological)
- **RLM.** "Recursive Language Models". Authors: Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL). arXiv 2512.24601: v1 31 Dec 2025, v2 28 Jan 2026, v3 11 May 2026. **NeurIPS 2026 poster (peer-reviewed).**
  - OOLONG setting: trec_coarse, **50 tasks, 131K tokens**.
  - Table 1, score with cost per query in USD (mean ± SD):

  | Backbone | Base | CodeAct + BM25 | CodeAct + sub-calls | Summary agent | RLM | RLM, no sub-calls |
  |---|---|---|---|---|---|---|
  | GPT-5 | 44.0 ($0.14±0.02) | 38.0 | 40.0 | 46.0 ($0.13) | **56.5 ($0.43±0.85)** | 36.0 |
  | Qwen3-Coder-480B | **36.0 ($0.06)** | 38.0 ($1.51) | 32.0 | 44.1 ($0.15) | **48.0 ($0.61±0.49)** | 43.5 ($0.32) |
  | Qwen3-8B (~32K window) | 0.0\* | – | – | – | 24.0 | – |

  - The fine-tuned RLM-Qwen3-8B scores 32.0.
  - **OOLONG-Pairs**: 20 added trec_coarse queries requiring pairwise combination of chunks, 32K, scored by F1. GPT-5 base 0.1 vs RLM 58.0; Qwen3-Coder RLM 23.1.
  - Sources: [RLM v2 HTML](https://arxiv.org/html/2512.24601v2); [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/154541); [arXiv abs (v3)](https://arxiv.org/abs/2512.24601)
- **RLM v3 / NeurIPS abstract.**
  - With GPT-5, the median gain across benchmarks is 26% over compaction, 130% over "CodeAct with sub-calls", and **13% over Claude Code**. A coding-agent baseline is now part of the RLM comparison set.
  - The input-length claim differs between versions: arXiv v3 says ~100× beyond the context window, the NeurIPS page says more than ten times.
  - [arXiv abs](https://arxiv.org/abs/2512.24601); [NeurIPS poster](https://neurips.cc/virtual/2026/poster/154541)
- **SRLM.** "Recursive Language Models Meet Uncertainty: The Surprising Effectiveness of Self-Reflective Program Search for Long Context". Authors: Keivan Alizadeh, Parshin Shojaee, Minsik Cho, Mehrdad Farajtabar. arXiv 2603.15653, 7 Mar 2026, **preprint**.
  - Settings: trec_coarse at 131K (50 tasks), plus a ~650-task length sweep with 50 per length.
  - Their re-runs of RLM: 45.7 (Qwen3-Coder-480B) and 53.0 (GPT-5).
  - SRLM: 51.8 and 65.5. SRLM without sub-calls: 45.9 and 60.7.
  - They report "up to 22% improvement over RLM under the same time budget" (600 s per step, 30 steps).
  - They claim "recursion itself is not the primary driver of performance in RLM".
  - Appendix C.1: RLM "mostly underperforms the base model at shorter context lengths".
  - No seeds or variance are reported.
  - [SRLM HTML](https://arxiv.org/html/2603.15653); [abs](https://arxiv.org/abs/2603.15653)
- **RLM reproduction.** "Think, But Don't Overthink: Reproducing Recursive Language Models". Daren Wang. arXiv 2603.02615, 3 Mar 2026, **preprint**.
  - Models: DeepSeek v3.2 and Kimi K2.
  - Depth-1 RLM helps on hard reasoning. Depth-2 recursion, or RLM on simple lookup, hurts ("overthinking").
  - Runtime example: 3.6 s → 344.5 s.
  - Per-model numbers attributed to it by the SOTA2 aggregator (not in the abstract): RLM depth-1 Kimi K2 60 and depth-2 55; DeepSeek v3.2 depth-1 42.1, depth-2 33.7, base 0.
  - [arXiv abs](https://arxiv.org/abs/2603.02615); [SOTA2 (secondary)](https://www.sota2.com/research/sota/long-context-reasoning-on-oolong-trec_coarse)
- **Coding agents as long-context processors.** "Coding Agents are Effective Long-Context Processors". Authors: Weili Cao, Xunjian Yin, Bhuwan Dhingra, Shuyan Zhou (Duke University). arXiv 2603.20432, 20 Mar 2026, **preprint**.
  - Text is stored as files. Off-the-shelf Codex (GPT-5) and Claude Code (Sonnet 4.5) navigate it with grep, sed and Python. This is the closest prior art to the target's file + bash design.
  - 200 random examples per benchmark; baselines re-run on the same samples.
  - **Oolong-Syn** (avg 536K tokens):
    - GPT-5 full context (200K windows with 50K overlap, answers merged): 59.22.
    - RAG 45.53. ReAct 31.39. RLM 64.38 (quoted from the RLM work).
    - **Codex, no retriever: 71.75**, at $0.194/query vs $1.421 for full context and $0.920 for RLM.
  - **Oolong-Real** (avg 385K tokens): GPT-5 22.45; RLM 23.07; Codex 33.73; Claude Code + BM25 37.46.
  - [arXiv HTML](https://arxiv.org/html/2603.20432)
- **RAH.** "Recursive Agent Harnesses". Authors: Elias Lumer, Sahil Sen, Kevin Paul, Vamse Kumar Subbiah. arXiv 2606.13643, 11 Jun 2026, **preprint**.
  - 199 Oolong-synth **validation** samples, stratified over 13 length buckets from 1K to 4M (mean ~629K tokens).
  - **RAH with GPT-5: 81.36%** (95% bootstrap CI 76.0–86.5). **RAH with Sonnet 4.5: 89.77%**.
  - Baselines are copied from Cao et al. rather than re-run: full context 59.22, RLM 64.38, Codex 71.75.
  - Per-bucket results, 14–16 instances each:
    - GPT-5: 131K 73.3, 262K 57.1, 1M 53.3 (CI 26.7–80.0).
    - Sonnet 4.5: 131K 87.6, 1M 80.0, 4M 76.7.
  - No cost was measured. The parent prompt is task-agnostic.
  - [arXiv HTML](https://arxiv.org/html/2606.13643)
- **LongHarness Bench** (Sep 2026; details in Q2).
  - On a 50-example OOLONG-Synth subset at 128K with GPT-5.6-sol: **direct inference 64%** vs **70–86%** for four harnesses (RLM, OpenCode, mini-swe-agent, ReAct).
  - OOLONG-Synth per-instance costs range from $0.217 to $3.70.
  - [arXiv HTML](https://arxiv.org/html/2609.38137)
- **Trained Agentic Context Management.** Bryce Sandlund. arXiv 2610.02404, 1 Oct 2026, **preprint ("under review")**.
  - Qwen3.6-35B-A3B is fine-tuned on 4,618 synthetic problems to work within an 8K per-agent context, with recursive self-calls and token-range reads.
  - Evaluated on regenerated OOLONG-synth-style problems at 10K, 20K, 40K, 80K, 160K and 320K (~30 per length):

  | Length | 10K | 20K | 40K | 80K | 160K | 320K |
  |---|---|---|---|---|---|---|
  | Fine-tuned agent (8K context) | 0.606 | 0.540 | 0.535 | 0.561 | 0.464 | 0.470 |
  | GPT-5.4, 1M window, full document | 0.718 | 0.666 | 0.600 | 0.539 | 0.556 | 0.479 |

  - No runs, variance or costs are reported.
  - [arXiv HTML](https://arxiv.org/html/2610.02404)
- **Recursive Agent Optimization.** Authors: Apurva Gandhi, Satyaki Chakraborty, Xiangjun Wang, Aviral Kumar, Graham Neubig. arXiv 2605.06639, v1 7 May 2026, v2 2 Oct 2026, **preprint**.
  - RL training for agents that recursively delegate to copies of themselves.
  - The abstract gives no numbers. Search snippets said it uses OOLONG-Real at a 256K window, but I could not verify this on the abstract page.
  - [arXiv abs](https://arxiv.org/abs/2605.06639)

### Inferences
- **Dev-split evaluation plus task-matched few-shot.** trec_coarse is an official validation task (verified: 650 validation rows, 0 test rows). The target's planner few-shot plans are written for the same trec_coarse counting task. Its reported numbers are therefore tuned on, and measured on, the development task. A competitive paper must report on the 8 held-out test datasets (400 questions per length) and on Oolong-real, using task-agnostic prompts or clearly held-out few-shot examples.
- **Statistical resolution (arithmetic).**
  - If all trec_coarse questions were used, n = 50 per length, built from only **2 independent context windows × 25 questions**. Across the 8 lengths that is 400 questions.
  - Binomial upper bound at p ≈ 0.5: per-length 95% CI ≈ ±14 points; pooled over 400, ≈ ±5 points.
  - Clustering by context window widens these (see Miller in Q4).
  - Per-length gaps under ~15 points cannot be called real from a single run.
- **The "0 at 512K/1M" artifact (arithmetic).**
  - Qwen3-Coder's native window is 262,144 tokens, "extendable up to 1M tokens using Yarn". [HF model card](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct)
  - If 0.338 is a simple mean over 8 lengths with zeros at 512K and 1M, the plain LLM's mean over the six in-window lengths is 0.338 × 8 / 6 ≈ **0.451**. That is close to the target's overall 0.487.
  - The paper needs in-window-only averages, plus a chunk-and-merge baseline (as Cao et al. used) or a YaRN-1M baseline, to show genuine gains.
- **Same-backbone reference points.**
  - At 131K trec_coarse, published Qwen3-Coder-480B numbers are: RLM 48.0 (RLM paper) / 45.7 (SRLM re-run); summary agent 44.1; base 36.0.
  - The target's RLM average of 0.375 (over 8K–1M) is not directly comparable. Its per-length 128K values should be checked against 45.7–48.0, to rule out an under-tuned RLM baseline.
- **Where the frontier is now.** The top OOLONG-synth results now come from coding-agent and recursive-harness systems with frontier backbones (71.75 → 81.36 → 89.77), and from trained small agents. A prompting-only system that is evaluated only with Qwen3-Coder and only on trec_coarse will look behind the state of the art unless it adds frontier-backbone runs and same-item comparisons.

### Gaps
- The number of Oolong-real questions per setting was not visible in the fetched text.
- No official OOLONG leaderboard site exists. COLM 2026 acceptance is known only from the arXiv comment.
- I found no direct-prompting OOLONG numbers for GPT-5.5, Claude Opus 4.7/5/5.5 or Gemini 4. The latest direct numbers found are:
  - Gemini-3-Pro and GPT-5.2 in OOLONG v2;
  - GPT-5.4 in Sandlund;
  - GPT-5.6-sol in LongHarness.
- **Unclear RLM figure.** The RLM figure "64.38" quoted by Cao et al. and RAH does not match RLM v2 Table 1 (GPT-5 RLM 56.5 at 131K), so its provenance is unclear.
- **Unknown split.** Cao et al. do not say whether their 200 Oolong-Syn samples came from the validation or the test split.

## 2. Other key benchmarks for long-context reasoning, aggregation and agent memory

### Takeaway
In 2026, agentic long-context papers have converged on a small benchmark suite:
- OOLONG-synth and OOLONG-real (plus OOLONG-Pairs);
- BrowseComp-Plus;
- LongBench v2 (often its CodeQA subset);
- S-NIAH as a sanity check, and sometimes NQ.

Model vendors report OpenAI MRCR v2 (8-needle) and Graphwalks up to 1M. Memory-agent papers use MemoryAgentBench, LongMemEval and RULER-HotpotQA. Older synthetic suites (RULER, BABILong, NoLiMa, HELMET) are now foundations rather than decisive evidence. New 2026 benchmarks target harness efficiency and agent context growth: LongHarness Bench, LOCA-bench, PredicateLongBench and LongBench Pro.

### Cited Findings

#### Corpus-scale and agentic QA
- **BrowseComp-Plus.** arXiv 2508.06600, Waterloo (texttron); the repository's About section says "ACL 2026 Main" (**peer-reviewed**). [GitHub](https://github.com/texttron/BrowseComp-Plus)
  - 830 BrowseComp queries over a fixed corpus of ~100K human-verified documents. Prebuilt BM25 and Qwen3-Embedding indexes are provided.
  - Metrics: accuracy (Qwen3-32B judge), recall, search calls and calibration error. Only runs with status "completed" count as successes.
  - Running all 830 queries with o3 costs about $1,000.
  - The leaderboard is a Hugging Face Space (Tevatron/BrowseComp-Plus).
- **2026 BrowseComp-Plus numbers.**
  - RLM (1K-document subset, 150 questions, 6–11M tokens): GPT-5 base 0.0\*, summary agent 70.5, RLM 91.3 ($0.99/query). [RLM v2](https://arxiv.org/html/2512.24601v2)
  - SRLM on the same subset: 92.4 (94.6 without sub-calls). [SRLM](https://arxiv.org/html/2603.15653)
  - Full ~100K-document corpus, 200-sample subset (Cao et al.): Codex 88.50 vs ReAct 72.50, RAG 65.00, and GPT-5 given a random 100K-token sample 20.00. The "best published" full-set reference is 80.00 (openJiuwen). [Cao et al.](https://arxiv.org/html/2603.20432)
- **LongBench v2.** [leaderboard](https://longbench2.github.io/)
  - 503 multiple-choice questions over 8K–2M *words*, mostly under 128K, in six domains (single/multi-document QA, long in-context learning, dialogue history, code repositories, structured data).
  - Human experts score 53.7% with a 15-minute limit.
  - Leaderboard top: Gemini-2.5-Pro 63.3% (with CoT). The latest entry is dated 2025-07-28; there are no 2026 entries.
- **2026 LongBench v2 numbers.**
  - Cao et al. (200 samples): GPT-5 61.00, Codex 61.50, Claude Code 62.50. Essentially no agentic gain. [Cao et al.](https://arxiv.org/html/2603.20432)
  - LongHarness (90K–128K): every configuration falls between 60% and 68%. [LongHarness](https://arxiv.org/html/2609.38137)
  - RLM CodeQA subset: GPT-5 base 24.0\* vs RLM 62.0. [RLM v2](https://arxiv.org/html/2512.24601v2)
- **LongBench Pro.** "LongBench Pro: A More Realistic and Comprehensive Bilingual Long-Context Evaluation Benchmark". Authors: Ziyang Chen, Xing Wu, Junlong Jia, Chaochen Gao, Qi Fu, Debing Zhang, Songlin Hu. arXiv 2601.02872, 6 Jan 2026, **preprint**.
  - 1,500 natural samples in English and Chinese, 8K–256K tokens, 11 primary / 25 secondary task types, 46 models evaluated.
  - Findings: effective context length falls short of claimed length; long-context optimisation helps more than parameter scaling.
  - [arXiv abs](https://arxiv.org/abs/2601.02872)
  - The RLM authors trained RLM-Qwen3-8B on LongBench Pro tasks, which they treat as unrelated to their evaluation domains. [RLM v2](https://arxiv.org/html/2512.24601v2)
  - Secondary, unverified against the paper: Gemini 2.5 Pro 73.42, GPT-5 72.61, Claude-4-Sonnet 69.87. [yage.ai survey (secondary, AI-generated)](https://yage.ai/share/long-context-benchmark-en-20260315.html)

#### Retrieval and multi-hop probes used in model cards
- **OpenAI MRCR (`openai/mrcr`, released 4/12/2025; bugfix 12/5/2025).** [HF](https://huggingface.co/datasets/openai/mrcr)
  - Synthetic multi-turn chats in which 2, 4 or 8 identical requests ("needles") are hidden among distractors.
  - The model must return the i-th matching response, prefixed with a random string.
  - Grading: difflib SequenceMatcher ratio; score 0 if the prefix is missing.
  - 8 length bins from 4K to 1M, 100 samples per bin, 2,400 rows.
  - The 12/5/2025 bugfix addressed about 10% of samples with extra needles and about 5% with wrong reference answers.
- **Graphwalks** (BFS and parents tasks over graphs). Vendors report it at 256K and 1M; for example, GPT-5.5 BFS at 1M = 45.4 (F1). [OpenAI GPT-5.5](https://openai.com/index/introducing-gpt-5-5/)

#### Older synthetic and holistic suites
- **NoLiMa.** arXiv 2502.05167, Modarressi et al., **ICML 2025**.
  - Needle retrieval with minimal lexical overlap between question and needle.
  - 13 models, each claiming ≥128K context. At 32K, 11 of 13 fall below 50% of their own short-context baselines. GPT-4o drops from 99.3% to 69.7%.
  - [arXiv abs](https://arxiv.org/abs/2502.05167)
- **HELMET.** arXiv 2410.02694, Yen et al., **ICLR 2025**.
  - 7 application-centric categories, up to 128K, 59 models.
  - NIAH scores do not predict downstream performance, and categories correlate weakly with each other.
  - The authors recommend RAG tasks for fast development.
  - [arXiv abs](https://arxiv.org/abs/2410.02694)
- **RULER.** arXiv 2404.06654, Hsieh et al., **COLM 2024**.
  - 13 tasks (retrieval, multi-hop tracing, aggregation), 17 models.
  - Only half of the models maintain satisfactory performance at 32K.
  - [arXiv abs](https://arxiv.org/abs/2404.06654)
- **BABILong.** arXiv 2406.10149, Kuratov et al., **NeurIPS 2024 Datasets & Benchmarks**.
  - 20 reasoning tasks embedded in long natural text, with splits up to 10M tokens.
  - LLMs effectively use only 10–20% of their context. RAG reaches 60% on single-fact questions.
  - [arXiv abs](https://arxiv.org/abs/2406.10149)

#### Agent memory
- **MemoryAgentBench.** "Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions". Authors: Yuanzhe Hu, Yu Wang, Julian McAuley. arXiv 2507.05257, v1 Jul 2025 to v4 28 Jun 2026.
  - Four competencies: accurate retrieval, test-time learning, long-range understanding, selective forgetting.
  - Existing long-input datasets are recast as incremental multi-turn sessions.
  - "Current methods fall short of mastering all four competencies".
  - Venue not shown on the arXiv page; search results point to an ICLR 2026 poster page, which I did not open.
  - [arXiv abs](https://arxiv.org/abs/2507.05257)
- **MemAgent.** "MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent". Yu et al. arXiv 2507.02259 (v2 29 Jul 2026). **ICLR 2026 Oral (peer-reviewed).**
  - An RL-trained memory agent (multi-conversation DAPO) that reads text in segments and overwrites its memory.
  - "8K context trained on 32K text". Reports "performance loss < 5%" when extrapolating to a 3.5M QA task, and "95%+ in 512K RULER test".
  - [arXiv abs](https://arxiv.org/abs/2507.02259); [OpenReview API listing (ICLR 2026 Oral)](https://api2.openreview.net/notes/search?term=MemAgent%20long-context%20memory%20agent%20reinforcement&source=forum&limit=5)

#### New 2026 benchmarks
- **LongHarness Bench.** "LongHarness Bench: Stress-Testing Language Model Harnesses for Long-Context Reasoning". Authors: Quang Hieu Pham, Thuy Duong Nguyen, Jocelyn Qiaochu Chen, Xi Ye. arXiv 2609.38137, 29 Sep 2026, **preprint**.
  - Scores model–harness pairs on both accuracy and cost.
  - Four suites: Constraint Solving Search (~120K), Equivalent Program Pair Search (~100K), Program Execution Tracing, and Outlier Memo Detection.
  - Each instance is capped at 3M tokens (input + output, summed over all calls).
  - Five backbones: GPT-5.6-sol, Gemini 3.8 Flash, GLM-5.3, Qwen3.8-27B, Kimi-K2.6.
  - Harnesses: Direct, RLM, OpenCode, mini-swe-agent, ReAct.
  - Best result: GPT-5.6-sol + mini-swe-agent, 68.0% macro accuracy at $0.816/instance, vs Direct 60.0% at $0.822 and RLM 53.5% at $4.30.
  - The abstract argues existing long-context evaluations cannot separate modern harnesses (saturated accuracy, similar costs).
  - [arXiv HTML](https://arxiv.org/html/2609.38137)
- **LOCA-bench.** Weihao Zeng, Yuzhen Huang, Junxian He. arXiv 2602.07962, 8 Feb 2026, **preprint**.
  - Agents under controllable context growth: environment state is scaled programmatically while task semantics stay fixed.
  - Performance falls as environments grow more complex, and context-management strategies "substantially improve" success.
  - [arXiv abs](https://arxiv.org/abs/2602.07962)
- **PredicateLongBench.** Siddhartha Jain, Ameya Velingker. arXiv 2607.08284, 9 Jul 2026, **preprint**.
  - Task: find the longest run of words that satisfies given predicates. Difficulty can be scaled along several axes.
  - "Frontier models struggle to perform well" as difficulty rises. No LLM generation or LLM judge is needed.
  - [arXiv abs](https://arxiv.org/abs/2607.08284)

### Inferences
- **Minimal competitive suite for a late-2026 agentic long-context QA paper.**
  - OOLONG-synth test split (8 datasets, lengths up to ≥1M), Oolong-real and OOLONG-Pairs;
  - BrowseComp-Plus (at least RLM's 1K-document setting, ideally the full corpus);
  - LongBench v2 (CodeQA or full);
  - ideally one harness-stress set such as LongHarness Bench.
  - This is the union of what RLM (NeurIPS 2026), SRLM, Cao et al. and LongHarness report.
- **Role of the older suites.** NIAH, RULER, BABILong, NoLiMa and HELMET can serve as sanity checks (e.g., S-NIAH). Reviewers will expect aggregation-heavy and corpus-scale tasks as the main evidence.
- **Memory benchmarks are conditional.** MemoryAgentBench or LongMemEval matter only if the target claims memory or incremental-interaction abilities.
- **Report-anywhere, but don't win-on, LongBench v2.** It is mostly a "no-gain" benchmark for agentic methods (≈ ties with direct prompting). It is worth including as an honest boundary condition.

### Gaps
- Current top numbers on the live BrowseComp-Plus leaderboard (HF Space) were not retrieved.
- 2026 state-of-the-art numbers for MemoryAgentBench, HELMET, RULER and BABILong were not retrieved.
- LongHarness Bench does not state instance counts per suite (the paper's table hints at 50 each).
- The BrowseComp-Plus paper's own headline numbers were not opened (only the README).

## 3. Native long-context models in 2026: windows, prices, effective context, context rot; where agentic methods still win

### Takeaway
By December 2026, **1M-token windows are standard at all three frontier labs**: Anthropic's whole current lineup, GPT-5.5, and Gemini 4 Neon/Hydrogen. Frontier input prices run about $1.5–8 per million tokens, and some long-context surcharges have been removed.

Retrieval-type long context has improved sharply: GPT-5.5 scores 74.0% on MRCR v2 8-needle at 512K–1M, vs 36.6% for GPT-5.4. But **every 2026 measurement still shows degradation with length**, and it is worst for aggregation and multi-hop tasks:
- Graphwalks BFS at 1M: about 41–45 F1;
- OOLONG-synth at 128K: best model 62.4;
- Oolong-real at 175K: best model 54.1.

Agentic and external-context methods clearly win in four situations:
1. inputs beyond the window;
2. corpus-scale search;
3. dense aggregation at ≥128K;
4. weaker or open backbones.

They tie or lose on short inputs and on LongBench-v2-style multiple choice, and they can cost several times more.

### Cited Findings

#### Context rot: the foundational report
- **Chroma, "Context Rot: How Increasing Input Tokens Impacts LLM Performance".** Kelly Hong, Anton Troynikov, Jeff Huber (Chroma). 14 Jul 2025. Technical report, **not peer-reviewed**. [Chroma](https://www.trychroma.com/research/context-rot)
  - **Models (18):**
    - Anthropic: Claude Opus 4, Sonnet 4, Sonnet 3.7, Sonnet 3.5, Haiku 3.5.
    - OpenAI: o3, GPT-4.1 / 4.1 mini / 4.1 nano, GPT-4o, GPT-4 Turbo, GPT-3.5 Turbo.
    - Google: Gemini 2.5 Pro, 2.5 Flash, 2.0 Flash.
    - Qwen: Qwen3-235B, 32B, 8B.
  - About 194,480 LLM calls in total.
  - **Findings:**
    - Lower needle–question similarity degrades faster as input grows.
    - Distractors compound the loss.
    - Shuffled haystacks beat coherent ones for all 18 models.
    - LongMemEval: focused prompts (~300 tokens) score far higher than full ones (~113K).
    - Even copying a run of repeated words degrades with length.
  - **Conclusion:** performance "grows increasingly unreliable as input length grows"; the authors recommend context engineering.
  - **Not covered:** no aggregation tasks were tested.

#### 2026 evidence from vendors
- **OpenAI GPT-5.5** (released 23 Apr 2026). [OpenAI](https://openai.com/index/introducing-gpt-5-5/)
  - API window 1M (Codex 400K). Price $5 / $30 per million tokens; GPT-5.5 Pro $30 / $180. No long-context surcharge is mentioned on the page.
  - MRCR v2 8-needle by length bucket:

  | Bucket | 4–8K | 8–16K | 16–32K | 32–64K | 64–128K | 128–256K | 256–512K | 512K–1M |
  |---|---|---|---|---|---|---|---|---|
  | GPT-5.5 | 98.1 | 93.0 | 96.5 | 90.0 | 83.1 | 87.5 | 81.5 | **74.0** |
  | GPT-5.4 | 97.3 | 91.4 | 97.2 | 90.5 | 86.0 | 79.3 | 57.5 | **36.6** |
  | Claude Opus 4.7 | – | – | – | – | – | 59.2 | – | 32.2 |

  - Graphwalks at 1M (F1):

  | Task | GPT-5.5 | GPT-5.4 | Claude Opus 4.6 |
  |---|---|---|---|
  | BFS | 45.4 | 9.4 | 41.2 |
  | Parents | 58.5 | 44.4 | 72.0 |

- **Anthropic Claude Opus 4.6** (5 Feb 2026). [Anthropic](https://www.anthropic.com/news/claude-opus-4-6)
  - The first Opus-class model with a 1M window (beta at launch).
  - MRCR v2 8-needle at 1M: **76%**, vs 18.5% for Sonnet 4.5.
  - Anthropic describes context rot as a common complaint, and ships a compaction feature in beta.
  - Launch price $5 / $25, with a premium of $10 / $37.50 above 200K.
- **Anthropic 1M GA** (13 Mar 2026). [Claude blog](https://claude.com/blog/1m-context-ga)
  - 1M context is generally available for Opus 4.6 and Sonnet 4.6 with "No long-context premium".
  - Opus 4.6 MRCR v2 at 1M: **78.3%**, described as "the highest among frontier models at that context length".
  - Anthropic claims the models "maintain accuracy across the full 1M window" (vendor claim; no method given).
- **Anthropic lineup as of Dec 2026 (docs).** All have 1M context and 128K max output. [Claude docs](https://platform.claude.com/docs/en/models/opus-5/overview.md)
  - Claude Opus 5.5 (the current Opus): $4 / $20.
  - Claude Fable 5.2: $8 / $40.
  - Claude Sonnet 5.5: $2 / $10.
  - Claude Haiku 5.5: from $0.10 / $0.50.
  - Claude Opus 5 (released 24 Jul 2026, now legacy): $5 / $25.
- **Google Gemini pricing** (AI Studio page, fetched Dec 2026). [Google AI Studio pricing](https://aistudio.google.com/docs/pricing)
  - Gemini 4 Carbon: $4 / $20.
  - Gemini 4 Neon: $3 / $15, 1M window.
  - Gemini 4 Hydrogen: $1.50 / $7.50, 1M window.
  - Gemini 3.1 Pro Preview: $2 / $12 up to 200K, $4 / $18 above.
  - Gemini 3.8 Flash: $0.75 / $3.75, doubling on 1 Jan 2027.
- **Gemini MRCR numbers (secondary only).**
  - Gemini 3 Pro: 77.0% at 128K and 24.5–26.3% at 1M. Gemini 3.1 Pro: 84.9% at 128K and 26.3% at 1M (citing a Google table). The same survey warns that MRCR v2 numbers from different sources are not comparable. [yage.ai survey (secondary, AI-generated, 15 Mar 2026)](https://yage.ai/share/long-context-benchmark-en-20260315.html)
  - A third-party June 2026 summary of BenchLM.ai (not vendor cards): GPT-5.5 94.8% at 128K and 74.0% at 1M; Gemini 3.5 Flash 26.6% at 1M; DeepSeek V4 has a 1M window at $0.14 / $0.28. [llmtest.io (secondary)](https://llmtest.io/blog/best-llms-1m-context-2026)
- **Target backbone.** Qwen3-Coder-480B-A35B-Instruct (480B total, 35B active): 262,144-token native window, "extendable up to 1M tokens using Yarn". [HF model card](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct)

#### 2026 evidence on aggregation and reasoning
- **OOLONG v2 (Oct 2026).** Every model degrades with length. [OOLONG v2](https://arxiv.org/html/2511.02817v2)
  - Synth, 8K → 128K: Gemini-3-Pro 90.94 → 62.42; GPT-5 85.56 → 46.36; GPT-5.2 61.80 → 23.10.
  - Real, 55K → 175K: Gemini-3-Pro 64.71 → 54.07; GPT-5 58.74 → 36.53.
- **GPT-5.4 with full 1M window** on OOLONG-synth-style problems: 0.718 at 10K → 0.600 at 40K → 0.479 at 320K. [Sandlund 2610.02404](https://arxiv.org/html/2610.02404)
- **LongBench Pro**: effective context falls short of claimed length. [arXiv](https://arxiv.org/abs/2601.02872)
- **LOCA-bench** explicitly frames agent degradation as "context rot". [arXiv](https://arxiv.org/abs/2602.07962)
- **PredicateLongBench**: frontier models struggle as difficulty rises. [arXiv](https://arxiv.org/abs/2607.08284)
- **"You don't need long context."** Belcak, Muralidharan, … Molchanov. arXiv 2611.05306, 3 Nov 2026, technical report / **preprint**. [arXiv](https://arxiv.org/abs/2611.05306)
  - Later tokens cost up to 7× more to generate on capable open-weight models.
  - Repeated compaction keeps accuracy "nearly intact" on long-horizon and long-input tasks.
  - The authors question the need for long-context models.

#### Where agentic/external-context methods beat direct prompting
- **Beyond the window, or corpus scale.**
  - BrowseComp-Plus (~750M tokens): Codex 88.50 vs GPT-5 with a random 100K sample 20.00. [Cao et al.](https://arxiv.org/html/2603.20432)
  - NQ: Codex 56.00 vs 27.00. [Cao et al.](https://arxiv.org/html/2603.20432)
  - BrowseComp-Plus 1K-document subset (6–11M tokens): GPT-5 base 0.0\* vs RLM 91.3. [RLM v2](https://arxiv.org/html/2512.24601v2)
- **Dense aggregation at ≥128K.**
  - trec_coarse at 131K: RLM 56.5 vs GPT-5 44.0. OOLONG-Pairs: 58.0 vs 0.1. [RLM v2](https://arxiv.org/html/2512.24601v2)
  - OOLONG-Synth at 128K with GPT-5.6-sol: harnesses 70–86% vs direct 64%. [LongHarness](https://arxiv.org/html/2609.38137)
  - Oolong-Syn at avg 536K: Codex 71.75 vs windowed full-context GPT-5 59.22. Oolong-Real: 33.73 / 37.46 vs 22.45. [Cao et al.](https://arxiv.org/html/2603.20432)
- **Weak or open backbones.**
  - LongHarness: GLM-5.3 Direct 9.5% → mini-swe-agent 42.5%; Qwen3.8-27B Direct 0.0% → OpenCode 38.5% (but $7.06 vs $0.338 per instance). [LongHarness](https://arxiv.org/html/2609.38137)
  - RLM: Qwen3-8B 0.0 → 24.0 on OOLONG. [RLM v2](https://arxiv.org/html/2512.24601v2)

#### Where they tie or lose
- **Short inputs.**
  - SRLM: RLM "mostly underperforms the base model at shorter context lengths" (<131K). [SRLM](https://arxiv.org/html/2603.15653)
  - The RLM authors themselves note RLMs are slightly worse than the base model on short inputs, with costly long-tail trajectories. [RLM v2](https://arxiv.org/html/2512.24601v2)
- **LongBench v2.** Codex 61.5 / Claude Code 62.5 vs GPT-5 61.0 (Cao et al.). All LongHarness configurations land at 60–68%. [Cao et al.](https://arxiv.org/html/2603.20432); [LongHarness](https://arxiv.org/html/2609.38137)
- **Strong frontier backbone on harness-stress tasks.** With GPT-5.6-sol, Direct scores 60.0% at $0.822, beating RLM (53.5%, $4.30), OpenCode (40.5%, $2.90) and ReAct (43.0%, $1.93). Only mini-swe-agent beats it (68.0%, $0.816). [LongHarness](https://arxiv.org/html/2609.38137)
- **Simple retrieval agents.** A BM25 retrieval agent loses 16–18 points to direct GPT-5 on Oolong-real. [OOLONG v2](https://arxiv.org/html/2511.02817v2)
- **Cost.** On BrowseComp-Plus, Codex costs $0.70/query vs $0.275 for full context. RAG is the cheapest method on every benchmark. [Cao et al.](https://arxiv.org/html/2603.20432)
- **Within-window with the best model.** GPT-5.4 full-document beats the trained 8K-context agent at 10K–40K and at 160K. [Sandlund](https://arxiv.org/html/2610.02404)

### Inferences
- **Context rot is still a valid motivation, but the framing must change.**
  - Retrieval-type rot is shrinking quickly for frontier models: MRCR at 1M went from ~18% (Sonnet 4.5) to 74–78% (GPT-5.5, Opus 4.6) within about a year.
  - Aggregation and multi-hop rot persists: OOLONG at 128K ≤ 62; Graphwalks BFS at 1M ≤ 45.
  - The target should therefore position itself on aggregation-heavy tasks and on cost, not on the general claim that "LLMs cannot use long context".
- **Backbone choice.**
  - With a 256K mid-2025 open model, results beyond the window are trivial wins over a plain LLM that cannot even read the input.
  - 2026 reviewers will ask how the system compares, at matched cost, with a 1M-window frontier model prompted directly. Examples: Claude Sonnet 5.5 at $2 / $10, Gemini 4 Hydrogen at $1.50 / $7.50, GPT-5.5 at $5 / $30.
  - Current open backbones used in late-2026 papers include Qwen3.6-35B-A3B, Qwen3.8-27B, GLM-5.3 and Kimi-K2.6.
- **The cost argument is available but must be measured (arithmetic).** A direct 1M-token prompt costs roughly $1.5–5 in input tokens alone at 2026 frontier rates. A system that reads a fraction of the context has a legitimate cost case, but only if it reports tokens and dollars per query.

### Gaps
- I did not open a primary Google model card with MRCR or Graphwalks numbers; the Gemini figures above are secondary.
- I found no verified long-context numbers for Claude Opus 5/5.5, Fable 5.2, Gemini 4, or OpenAI models after GPT-5.5. The GPT-5.5 page linked to a newer announcement that I did not open.
- **Vendor MRCR numbers conflict:**
  - Anthropic reports 76% (Feb) and 78.3% (Mar) for Opus 4.6 at 1M.
  - OpenAI's table reports 32.2% for Opus 4.7 at 512K–1M.
  - These are vendor-run with different settings and cannot be reconciled.
- **MRCR's future status is unverified.** A secondhand social-media repost claims Anthropic is phasing MRCR out in favour of Graphwalks. I could not verify it.
- **Surcharges are unclear.** The GPT-5.5 page mentions none. Third-party write-ups claim 2× above 272K input tokens, and LongHarness notes higher GPT-5.6-sol rates above 272K.

## 4. Evaluation norms expected of agentic long-context papers in 2026

### Takeaway
The de facto 2026 standard, set by RLM (NeurIPS 2026) and its successors, is:
- several benchmarks (3–5);
- at least two backbones, typically one frontier API model and one open-weight model;
- per-query cost (mean ± SD) or tokens/time for every method;
- baselines re-run on identical items under matched budgets;
- component ablations;
- task-agnostic prompts.

Formal guidance goes further. The NeurIPS 2026 checklist, ABC, Miller's error-bar paper, "AI Agents That Matter", HAL and a 2026 disclosure audit call for:
- error bars or significance tests for the main claims;
- cost-aware comparisons;
- held-out evaluation sets;
- contamination and shortcut checks;
- full reproducibility manifests.

Actual practice is uneven: RLM, SRLM and Cao et al. report no accuracy error bars. Rigorous statistics are therefore a cheap way for a new paper to stand out.

### Cited Findings

#### Formal guidance
- **NeurIPS 2026 Paper Checklist.** [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist)
  - **Q7, statistical significance:** report error bars, CIs or significance tests "at least for the experiments that support the main claims". State the variability factors (data splits, initialisation, repeated runs) and how they were computed, and say whether bars show SD or SEM.
  - **Q8, compute:** hardware, per-run and total compute, and disclosure of unreported preliminary or failed runs.
  - **Q4–Q5:** a reasonable avenue for reproducibility, plus code and data.
  - **Q6:** experimental settings and how hyperparameters were chosen.
- **Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations".** Evan Miller. arXiv 2411.00640, Nov 2024, **preprint**. [arXiv HTML](https://arxiv.org/html/2411.00640v1)
  - Report the standard error of the mean together with the question count.
  - Use **clustered standard errors** when questions come in related groups. In his examples these were 1.1× to 3.05× the naive SE, and can be "over 3X larger".
  - Resample answers per question.
  - Do inference on **question-level paired differences** when comparing two models.
  - **Power analysis:** about 969 independent questions are needed to detect a 3-point gap at 80% power; "new evals should contain at least 1,000 questions".
- **ABC, "Establishing Best Practices for Building Rigorous Agentic Benchmarks".** Zhu, Jin, … Kapoor, Liang, Stoica, Zaharia, Kang (25 authors). arXiv 2507.02825, v5 Aug 2025, **preprint** (venue not verified).
  - Benchmark flaws can mis-estimate agent performance "by up to 100% in relative terms".
  - Reporting items:
    - R.3: guard against contamination.
    - R.6: state whether the model, the agent framework, or both are being evaluated.
    - R.10: report significance measures.
    - R.12: compare against appropriate baselines.
    - R.13: include trivial-agent baselines.
  - Task-validity items require preventing shortcuts.
  - [arXiv abs](https://arxiv.org/abs/2507.02825); [HTML v5](https://arxiv.org/html/2507.02825v5)
- **"AI Agents That Matter."** Kapoor, Stroebl, Siegel, Nadgir, Narayanan. arXiv 2407.01502, Jul 2024 (foundation). [arXiv abs](https://arxiv.org/abs/2407.01502)
  - Accuracy-only evaluation yields "needlessly complex and costly" agents; cost and accuracy should be optimised jointly.
  - Many benchmarks have "inadequate holdout sets", which leads to overfitting and shortcuts.
  - Lack of standardisation causes a "pervasive lack of reproducibility".
- **HAL, "Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation".** Kapoor et al. (31 authors). arXiv 2510.11977, 13 Oct 2025, **preprint**. [arXiv abs](https://arxiv.org/abs/2510.11977)
  - 21,730 rollouts, 9 models × 9 benchmarks, about $40,000 of spend.
  - Joint analysis of models × scaffolds × benchmarks.
  - Higher reasoning effort lowered accuracy in most runs.
  - LLM-assisted log review found agents searching for the benchmark on Hugging Face instead of solving the task.
- **Disclosure audit.** "What Twelve LLM Agent Benchmark Papers Disclose About Themselves: A Pilot Audit and an Open Scoring Schema". Mahdi Naser Moghadasi, Faezeh Ghaderi. arXiv 2605.21404, 20 May 2026, **preprint**. [arXiv HTML](https://arxiv.org/html/2605.21404)
  - Agent benchmark papers score 0.00 on cost disclosure and 0.38 overall, vs 0.66 for classical benchmarks.
  - Recommended disclosures:
    - tokens, tool calls, elapsed time and dollar cost, with the pricing rate stated;
    - seed, passes per task and aggregation rule;
    - prompt hash, harness version and run date for closed APIs.
  - Two SWE-bench Verified reports of the nominally same model differed by about 10 points.
- **LongHarness Bench recommendations.** [arXiv HTML](https://arxiv.org/html/2609.38137)
  - Evaluate "as model–harness combinations, with efficiency measured alongside accuracy".
  - Use several backbones, because no harness dominates.
  - Use explicit per-instance token caps and per-call API pricing.

#### Practice in the closest sub-literature
- **RLM (NeurIPS 2026).** [RLM v2](https://arxiv.org/html/2512.24601v2); [abs](https://arxiv.org/abs/2512.24601)
  - Scale and costs: 4 tasks plus S-NIAH; 3 backbones; cost per query (mean ± SD) for every method.
  - Comparisons: a no-sub-call ablation; CodeAct, summary-agent and (in v3) Claude Code baselines.
  - Gaps in rigour: no accuracy error bars, and small n (20–150 per task).
  - Stated limitations: one shared system prompt did not transfer cleanly across models; the training data for RLM-Qwen3-8B was deliberately drawn from LongBench Pro tasks "unrelated" to the evaluation domains.
- **SRLM.** Matched wall-clock budgets; RLM re-run by the authors; LLM judge; no seeds or variance. [SRLM](https://arxiv.org/html/2603.15653)
- **Cao et al.** [Cao et al.](https://arxiv.org/html/2603.20432)
  - All baselines re-run on the same 200 samples, with cost per query and ablations (retriever, file layout).
  - The paper advertises "no task-specific prompting", although its appendix prompts include benchmark-specific format notes.
  - The authors attribute GPT-5's non-trivial full-context accuracy on the corpus tasks to likely data contamination.
  - No variance is reported.
- **RAH.** Reports bootstrap 95% CIs and uses a task-agnostic parent prompt. However, it copies baselines from another paper and reports no cost. [RAH](https://arxiv.org/html/2606.13643)
- **Sandlund.** States the authors "do not train on our evaluation distributions" while training on "similar shapes", i.e. pre-empting the train/eval overlap critique. [Sandlund](https://arxiv.org/html/2610.02404)
- **OOLONG authors.** Designate validation tasks that do not share underlying tasks with the test set, release per-run outputs, and warn that API drift and model retirement limit replication. [OOLONG v2](https://arxiv.org/html/2511.02817v2)
- **Original MemAgent.** RL-trained (ICLR 2026 Oral). [arXiv abs](https://arxiv.org/abs/2507.02259)

### Inferences
**Concrete checklist for the target system to be competitive in late 2026:**
1. **Benchmarks.**
   - Evaluate on the OOLONG-synth **test** split: all 8 datasets, 400 questions per length, 8K–1M or wider.
   - Add Oolong-real, OOLONG-Pairs, BrowseComp-Plus (1K-document setting or full corpus) and LongBench v2 (CodeQA or full).
   - Optionally add LongHarness Bench.
2. **Prompts.**
   - Remove the trec_coarse-specific few-shot plans, or keep them only on the validation split and generalise them.
   - Report an ablation with vs without few-shot plans, and a cross-task transfer test (few-shot from task A, evaluated on task B).
3. **Backbones.** Use at least 2–3:
   - one current frontier API model (e.g., GPT-5.5, Claude Sonnet/Opus 5.5, Gemini 4);
   - one current open-weight model (e.g., Qwen3.6/3.8, GLM-5.3, Kimi-K2.6);
   - optionally Qwen3-Coder for continuity.
4. **Baselines, all re-run on identical items:**
   - direct prompting of a 1M-window model;
   - chunk-and-merge (or YaRN-1M) for inputs beyond the window;
   - the official RLM implementation with its reported configuration;
   - a Codex/Claude Code-style coding agent over files (Cao et al.), since it is the closest design;
   - a summary/compaction agent;
   - MemAgent using its official RL checkpoint. A prompting-only re-implementation on Qwen3-Coder must be labelled as such.
5. **Cost reporting.**
   - Report tokens, $ per query (mean ± SD and percentiles), latency, and number of LLM/sub-LLM calls and bash steps.
   - Include a cost–accuracy Pareto plot and matched-budget comparisons.
6. **Uncertainty.**
   - At least 3 seeds or resampled runs.
   - 95% CIs from a bootstrap clustered by context window.
   - Paired tests against each baseline.
   - Report averages for in-window and beyond-window lengths separately.
7. **Ablations.**
   - Remove the planner (executor only).
   - Remove sub-LLM calls (bash/code only).
   - Replace the explicit plan with free-form ReAct.
   - Vary plan repair / re-planning.
   - Error analysis by task family (counting / user / timeline).
8. **Reproducibility manifest.** Model IDs and dates, prompt hashes, dataset revision (after the 6/20/2026 correction), code release, compute totals.

**Prioritisation:** the task-matched few-shot plans, together with the trec_coarse-only (validation-split) evaluation, are the single most likely rejection reason. Single runs without CIs on 50 items per length come second, and the zero-scoring plain-LLM baseline beyond 256K comes third.

### Gaps
- **No reviewer comments retrieved.** OpenReview reviews for MemAgent (ICLR 2026 Oral) and RLM (NeurIPS 2026) could not be fetched: the OpenReview API redirected to a bot challenge, and the NeurIPS poster page carries no reviews. No verbatim reviewer comments are included.
- **No explicit rule found.** No 2026 venue guideline I found explicitly forbids task-matched few-shot examples. That norm is inferred from holdout-set guidance (AI Agents That Matter, ABC), OOLONG's own validation/test design, and the way 2026 papers (Cao et al., RAH) advertise task-agnostic prompts.
- **Guidelines not checked.** COLM 2026 and ICLR 2027 reviewer guidelines were not examined.
