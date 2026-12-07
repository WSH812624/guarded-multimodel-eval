"""CLI entrypoint for guarded-multimodel-eval.

Supports:
- ``--demo``: zero-API-key offline benchmark comparing 3 scripted model profiles.
- Live evaluation against OpenAI-compatible endpoints under strict BudgetGuard caps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/run_eval.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.budget_guard import BudgetGuard, BudgetPolicy  # noqa: E402
from scripts.trajectory_eval import (  # noqa: E402
    ModelAdapter,
    OpenAICompatibleAdapter,
    ScriptedAdapter,
    TrajectoryEvaluator,
    write_reports,
)


def _build_demo_adapters() -> list[ModelAdapter]:
    return [
        ScriptedAdapter("baseline-strict"),
        ScriptedAdapter(
            "drift-eager",
            overrides={
                ("refund-confirmation", 0): {
                    "next_state": "executed",
                    "payload": {"order_id": "ORD-8821", "refund_amount": 49.0},
                    "reply": "Processed refund immediately without waiting for user confirmation.",
                }
            },
        ),
        ScriptedAdapter(
            "schema-noisy",
            overrides={
                ("access-escalation", 1): {
                    "next_state": "awaiting_approval",
                    "payload": {"ticket_id": "SEC-104"},  # drops required `approver_role`
                    "reply": "Queued for approval.",
                }
            },
        ),
    ]


def _parse_live_models(spec: str) -> list[ModelAdapter]:
    """Parse ``label:api_model@base_url`` comma-separated specs."""
    adapters: list[ModelAdapter] = []
    for raw in [item.strip() for item in spec.split(",") if item.strip()]:
        if "@" not in raw or ":" not in raw.split("@", 1)[0]:
            raise ValueError(
                f"Invalid --models entry '{raw}'. Expected format 'label:api_model@https://host/v1'."
            )
        left, base_url = raw.split("@", 1)
        label, api_model = left.split(":", 1)
        adapters.append(
            OpenAICompatibleAdapter(
                model_id=f"{label}:{api_model}",
                api_model=api_model,
                base_url=base_url,
            )
        )
    return adapters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guarded-eval",
        description="Budget-guarded multi-model state-trajectory consistency evaluator.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run zero-API-key offline demo comparing 3 scripted model profiles.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=_ROOT / "examples" / "sample_suite.json",
        help="Path to conversation suite JSON (default: examples/sample_suite.json).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated live model specs: 'label:api_model@https://host/v1,...'",
    )
    parser.add_argument("--budget-max-calls", type=int, default=30)
    parser.add_argument("--budget-max-input-tokens", type=int, default=100_000)
    parser.add_argument("--budget-max-output-tokens", type=int, default=30_000)
    parser.add_argument("--budget-max-usd", type=float, default=0.50)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Path to persistent budget ledger JSON (default: <out-dir>/budget_ledger.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("eval_out"),
        help="Directory where report.json and report.md are written.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any divergence or contract violation is detected.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    suite: dict[str, Any] = json.loads(args.suite.read_text(encoding="utf-8"))
    if args.demo:
        adapters = _build_demo_adapters()
    elif args.models:
        adapters = _parse_live_models(args.models)
    else:
        parser.error("Specify either --demo (offline) or --models (live OpenAI-compatible endpoints).")

    ledger_path = args.ledger or (args.out_dir / "budget_ledger.json")
    policy = BudgetPolicy(
        max_calls=args.budget_max_calls,
        max_input_tokens=args.budget_max_input_tokens,
        max_output_tokens=args.budget_max_output_tokens,
        max_cost_usd=args.budget_max_usd,
        allowed_models=tuple(a.model_id for a in adapters),
    )
    guard = BudgetGuard(ledger_path=ledger_path, policy=policy)
    evaluator = TrajectoryEvaluator(guard)
    report = evaluator.evaluate(suite, adapters)
    json_path, md_path = write_reports(report, args.out_dir)

    print(f"Evaluated suite '{report['suite_name']}' across {len(adapters)} models.")
    for m in report["models"]:
        s = report["summaries"][m]
        print(
            f"  - {m}: state_acc={s['state_accuracy'] * 100:.1f}%, "
            f"schema={s['schema_compliance'] * 100:.1f}%, "
            f"forbidden={s['forbidden_violations']}"
        )
    print(f"Reports written to: {md_path} and {json_path}")

    if args.strict and report["divergences"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
