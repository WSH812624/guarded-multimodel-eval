# guarded-multimodel-eval

**Cross-process budget-guarded multi-model state-trajectory evaluation Skill for openJiuwen & AI agent workflows.**

Evaluate whether multiple LLMs (or agent prompt/model configurations) produce consistent multi-turn state transitions and structured payloads on the same conversation suite — while enforcing hard cross-process call/token/USD budget limits and secret-redacted audit logs.

## Highlights
- **Zero third-party dependencies**: Pure Python `>= 3.11` standard library (`urllib`, `json`, `dataclasses`, `msvcrt`/`fcntl`).
- **Hard cross-process budget guard**: Atomic file-locked ledger (`BudgetGuard`) prevents concurrent agent runs or retry loops from exceeding `max_calls`, `max_input_tokens`, `max_output_tokens`, or `max_cost_usd`.
- **Model allowlist & secret redaction**: Rejects unlisted providers/models before any request leaves the host and strips credentials (`sk-...`, `Bearer ...`, `api_key=...`) from persisted audit logs.
- **Deterministic state-trajectory diffing**: Measures per-model state accuracy, schema compliance, forbidden-transition violations, and pairwise cross-model agreement matrix.
- **Instant offline `--demo` mode**: Runs out of the box with zero API keys so reviewers and CI pipelines can verify everything in <1 second.

## Directory Layout
```text
guarded-multimodel-eval/
├── SKILL.md                  # Agentic Hub / openJiuwen Skill manifest & instructions
├── README.md                 # Full documentation
├── LICENSE                   # Apache-2.0
├── pyproject.toml            # Packaging metadata
├── examples/
│   └── sample_suite.json     # Generic multi-turn workflow eval suite
├── scripts/
│   ├── __init__.py
│   ├── budget_guard.py       # File-locked call/token/cost ledger + redaction
│   ├── trajectory_eval.py    # Multi-model trajectory runner, diff engine & reporters
│   └── run_eval.py           # CLI entrypoint (--demo / live OpenAI-compatible)
└── tests/
    └── test_guarded_eval.py  # Offline unit & concurrency tests
```

## Quickstart

### 1. Run Offline Demo (No API Key Needed)
```bash
python scripts/run_eval.py --demo --out-dir ./demo_out
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Run Against Live OpenAI-Compatible Models (DeepSeek / OpenAI / Ollama / vLLM)
```bash
export EVAL_API_KEY="your-key"
python scripts/run_eval.py \
  --suite examples/sample_suite.json \
  --models "deepseek:deepseek-chat@https://api.deepseek.com/v1,local:qwen2.5@http://127.0.0.1:11434/v1" \
  --budget-max-calls 20 \
  --budget-max-usd 0.50 \
  --out-dir ./live_out
```

## License
Apache-2.0
