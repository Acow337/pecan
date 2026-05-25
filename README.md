# LongContext-Agent (PECAN)

PECAN (Plan-Guided External Context Navigation) is an interpretable and reproducible framework for long-context QA.

In this repository, PECAN is implemented as a **two-stage agent workflow** for ultra-long contexts (8K to 1M+ tokens): keep context as an external file, then navigate it with tools step by step.

> Full slides and figures: `PECAN.html`

## What PECAN Does

Long-context QA often suffers from:

- **Context Rot**: reliability drops as context grows.
- **Error Accumulation**: multi-step reasoning drifts over long chains.

PECAN addresses this with constrained execution rather than open-ended exploration.

## Method Overview

### Stage 1: Plan Agent

Typical tools: `bash`, `finish`

- Reconnoiter global structure (e.g., `wc`, `grep`, `head` on `context.txt`)
- Produce an explicit execution plan with step/budget constraints

### Stage 2: Answer Agent

Typical tools: `bash`, `llm_query`, `finish`

- Execute the plan step by step
- Query small context slices via `llm_query`
- Keep intermediate checkpoints
- Aggregate evidence into final answer

## Repository Map

- PECAN runtime core:
  - `agent/skyrl_agent/agents/runtime/pecan/pecan_agent.py`
  - `agent/skyrl_agent/agents/runtime/pecan/pecan_answer_agent.py`
  - `agent/skyrl_agent/agents/runtime/pecan/pecan_runner.py`
  - `agent/skyrl_agent/agents/runtime/pecan/messages.py`
- Runtime registration:
  - `agent/skyrl_agent/agents/runtime/mapping.py`
- Evaluation entry used in this repo:
  - `agent/skyrl_agent/agents/evals/test.py`

PECAN is wired through:

- `AGENT_GENERATOR_REGISTRY`
- `AGENT_TRAJECTORY_REGISTRY`

with:

- `skyrl_agent.agents.runtime.pecan.PecanReActAgent`
- `skyrl_agent.agents.runtime.pecan.PecanReActTrajectory`

## Quick Start

### 1) Enter the runnable project root

```bash
cd agent
```

### 2) Set API key

```bash
export OPENAI_API_KEY="<your_key>"
```

### 3) Run evaluation entry

```bash
PYTHONPATH=$(pwd) ./.venv312/bin/python skyrl_agent/agents/evals/test.py
```

## Evaluation Pipeline (`test.py`)

`agent/skyrl_agent/agents/evals/test.py` currently does:

1. Load `oolongbench/oolong-synth` validation set
2. Filter `trec_coarse` subset by context length
3. Write each sample’s long context to `agent/workspace/context.txt`
4. Run plan stage (`tools=["bash","finish"]`)
5. Run answer stage (`tools=["bash","llm_query","finish"]`)
6. Save traces and scores

## Experimental Results (from `PECAN.html`)

### Setup

- Dataset: `Oolong-Synth` (`trec_coarse` subset)
- Task: long-context information localization + classification/answering
- Context length: `8K` to `1M` tokens
- Metric: Accuracy
- Unified model for comparison: `qwen-3-coder` (256K context window)
- Baselines: Pure LLM, MemAgent, RLM, PECAN

### Accuracy by Context Length

| Context | Pure LLM | MemAgent | RLM | PECAN |
|---|---:|---:|---:|---:|
| 8K | 0.561 | 0.637 | 0.523 | 0.634 |
| 16K | 0.378 | 0.520 | 0.399 | 0.589 |
| 32K | 0.451 | 0.302 | 0.403 | 0.513 |
| 64K | 0.391 | 0.320 | 0.300 | 0.460 |
| 128K | 0.500 | 0.300 | 0.395 | 0.500 |
| 256K | 0.420 | 0.460 | 0.280 | 0.462 |
| 512K | 0.000 | 0.400 | 0.320 | 0.360 |
| 1M | 0.000 | 0.240 | 0.380 | 0.380 |
| Avg | 0.338 | 0.397 | 0.375 | 0.487 |

### Key Observations

- Pure LLM drops to `0` at `512K` and `1M` in this setup.
- PECAN remains comparatively stable in ultra-long contexts.
- PECAN average accuracy is `0.487`, about `44%` above Pure LLM (`0.338`) in this report.

## Outputs

- Workspace: `agent/workspace/`
  - `context.txt`
- Result artifacts: `agent/outputs/`
  - `result_*.csv`
  - `trajectory_plan_*.jsonl`
  - `trajectory_answer_*.jsonl`

## Notes

For full visual examples, benchmark framing (OOLONG), and detailed narrative, see `PECAN.html`.
