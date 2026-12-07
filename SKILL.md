---
name: guarded-multimodel-eval
description: Evaluate multi-turn agent state-trajectory consistency across multiple LLMs under a cross-process file-locked call/token/cost budget guard. Use when comparing OpenAI, DeepSeek, Anthropic, Ollama, or vLLM models on stateful workflows, catching state/schema drift or skipped confirmations, or enforcing strict API spend limits during automated eval runs.
---

# Guarded Multi-Model State-Trajectory Eval

A zero-dependency (Python >=3.11 stdlib) skill for benchmarking how consistently different LLMs follow deterministic state transitions and structured contracts across multi-turn conversations, protected by a cross-process file-locked budget guard.

## When to Use This Skill
- Comparing 2+ models (e.g. `deepseek-chat`, `gpt-4o-mini`, local `qwen2.5` via Ollama/vLLM) on the same multi-turn agent workflow suite.
- Detecting **state drift**, **forbidden transition violations** (e.g. jumping straight to commit without user confirmation), or **required-field schema drops**.
- Running automated evaluations in CI or agent loops where runaway API spend must be impossible (`max_calls`, `max_tokens`, `max_cost_usd`, strict `allowed_models` allowlist, secret-redacted audit logs).

## Quickstart (Zero-API-Key Offline Demo)

Run the built-in multi-model comparison demo with 3 scripted model profiles (`baseline-strict`, `drift-eager`, `schema-noisy`):

```bash
python scripts/run_eval.py --demo --out-dir ./eval_out
```

Outputs generated in `./eval_out`:
- `report.md` — human-readable scorecard, pairwise model agreement matrix, per-turn divergence table, and budget audit summary.
- `report.json` — machine-readable evaluation artifacts for CI gates or dashboards.
- `budget_ledger.json` — persistent cross-process budget & redacted call ledger.

## Evaluating Live OpenAI-Compatible Endpoints

Provide a suite JSON (see `examples/sample_suite.json`) and explicit budget caps + model allowlist:

```bash
export EVAL_API_KEY="..."
python scripts/run_eval.py \
  --suite examples/sample_suite.json \
  --models "openai:gpt-4o-mini@https://api.openai.com/v1,deepseek:deepseek-chat@https://api.deepseek.com/v1" \
  --budget-max-calls 20 \
  --budget-max-usd 0.50 \
  --out-dir ./eval_out
```

Use `--strict` in CI to exit with code `2` whenever any model exhibits state drift, schema violation, or forbidden transition.

## Core Modules
- `scripts/budget_guard.py`: Cross-process file-locked budget ledger (`msvcrt` on Windows, `fcntl` on POSIX), model allowlist enforcement, and secret redaction (`sk-...`, `Bearer ...`, `api_key=...`).
- `scripts/trajectory_eval.py`: Multi-turn state-trajectory evaluator, `ScriptedAdapter` (offline) + `OpenAICompatibleAdapter` (stdlib HTTP), pairwise agreement matrix, and Markdown/JSON report renderer.
- `scripts/run_eval.py`: CLI entrypoint supporting `--demo`, custom suites, explicit caps, and `--strict` CI gating.

## Suite JSON Contract

Each case in `examples/sample_suite.json` defines:
- `case_id` / `description`: test scenario identifier.
- `initial_state`: starting workflow state name.
- `forbidden_transitions`: list of `[from_state, to_state]` edges that must never occur directly.
- `turns`: ordered list of `{user_input, expected_state, required_fields}`.

## Safety Rules
1. Never call live paid APIs without explicit `--budget-max-calls` and `--budget-max-usd` caps.
2. Keep `budget_ledger.json` outside ephemeral scratch paths when running concurrent workers so all processes share the same lock and remaining budget.
3. Never commit raw API keys; all audit log entries are scrubbed via `redact_secrets()` before persisting.
