"""Offline unit and concurrency tests for guarded-multimodel-eval."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.budget_guard import (  # noqa: E402
    BudgetExceededError,
    BudgetGuard,
    BudgetPolicy,
    ModelNotAllowedError,
    redact_secrets,
)
from scripts.run_eval import main as cli_main  # noqa: E402
from scripts.trajectory_eval import (  # noqa: E402
    ScriptedAdapter,
    TrajectoryEvaluator,
    render_markdown_report,
)


def _worker_reserve(ledger_str: str, max_calls: int) -> bool:
    guard = BudgetGuard(
        ledger_path=ledger_str,
        policy=BudgetPolicy(max_calls=max_calls, allowed_models=("m1",)),
    )
    try:
        guard.reserve_call("m1", note="parallel-worker")
        return True
    except BudgetExceededError:
        return False


class TestBudgetGuard(unittest.TestCase):
    def test_enforces_call_cost_and_allowlist_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            policy = BudgetPolicy(
                max_calls=2,
                max_input_tokens=100,
                max_output_tokens=50,
                max_cost_usd=0.05,
                allowed_models=("deepseek:chat",),
            )
            guard = BudgetGuard(ledger, policy=policy)

            with self.assertRaises(ModelNotAllowedError):
                guard.reserve_call("openai:gpt-4o")

            self.assertEqual(guard.reserve_call("deepseek:chat"), 1)
            guard.record_usage("deepseek:chat", input_tokens=40, output_tokens=20, cost_usd=0.03)

            self.assertEqual(guard.reserve_call("deepseek:chat"), 2)
            with self.assertRaises(BudgetExceededError):
                guard.record_usage("deepseek:chat", input_tokens=10, output_tokens=5, cost_usd=0.03)

            # Call #3 must be rejected even from a fresh BudgetGuard instance reading same ledger
            guard2 = BudgetGuard(ledger, policy=policy)
            with self.assertRaises(BudgetExceededError):
                guard2.reserve_call("deepseek:chat")

    def test_secret_redaction_in_audit_log(self) -> None:
        raw = {
            "header": "Bearer supersecret_token_99999",
            "msg": "failed with sk-live1234567890abcdef and api_key=mysecretvalue123",
        }
        cleaned = redact_secrets(raw)
        serialized = json.dumps(cleaned)
        self.assertNotIn("supersecret_token_99999", serialized)
        self.assertNotIn("sk-live1234567890abcdef", serialized)
        self.assertNotIn("mysecretvalue123", serialized)

        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.json"
            guard = BudgetGuard(ledger, policy=BudgetPolicy(max_calls=5, allowed_models=("m1",)))
            guard.reserve_call("m1", note="Authorization: Bearer tok_abcdef123456")
            content = ledger.read_text(encoding="utf-8")
            self.assertNotIn("tok_abcdef123456", content)
            self.assertIn("[REDACTED_TOKEN]", content)

    def test_cross_process_lock_never_exceeds_max_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "shared_ledger.json"
            max_calls = 4
            BudgetGuard(ledger, policy=BudgetPolicy(max_calls=max_calls, allowed_models=("m1",)))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(_worker_reserve, str(ledger), max_calls) for _ in range(12)]
                results = [f.result() for f in futures]

            self.assertEqual(sum(results), max_calls)
            snap = BudgetGuard(
                ledger, policy=BudgetPolicy(max_calls=max_calls, allowed_models=("m1",))
            ).snapshot()
            self.assertEqual(snap["totals"]["calls"], max_calls)


class TestTrajectoryEvaluatorAndCLI(unittest.TestCase):
    def test_detects_state_drift_forbidden_edge_and_schema_drop(self) -> None:
        suite = json.loads((ROOT / "examples" / "sample_suite.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            guard = BudgetGuard(
                Path(tmp) / "ledger.json",
                policy=BudgetPolicy(
                    max_calls=30,
                    max_cost_usd=1.0,
                    allowed_models=("strict", "eager", "noisy"),
                ),
            )
            adapters = [
                ScriptedAdapter("strict"),
                ScriptedAdapter(
                    "eager",
                    overrides={
                        ("refund-confirmation", 0): {
                            "next_state": "executed",
                            "payload": {"order_id": "ORD-8821", "refund_amount": 49},
                        }
                    },
                ),
                ScriptedAdapter(
                    "noisy",
                    overrides={
                        ("access-escalation", 0): {
                            "next_state": "awaiting_approval",
                            "payload": {"ticket_id": "SEC-104"},
                        }
                    },
                ),
            ]
            report = TrajectoryEvaluator(guard).evaluate(suite, adapters)

            self.assertTrue(report["summaries"]["strict"]["all_passed"])
            self.assertEqual(report["summaries"]["eager"]["forbidden_violations"], 1)
            self.assertLess(report["summaries"]["eager"]["state_accuracy"], 1.0)
            self.assertLess(report["summaries"]["noisy"]["schema_compliance"], 1.0)
            self.assertEqual(report["agreement_matrix"]["strict"]["strict"], 1.0)
            self.assertLess(report["agreement_matrix"]["strict"]["eager"], 1.0)
            self.assertGreaterEqual(len(report["divergences"]), 2)

            md = render_markdown_report(report)
            self.assertIn("FORBIDDEN_EDGE", md)
            self.assertIn("MISSING(approver_role)", md)

    def test_cli_demo_and_strict_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_out"
            rc = cli_main(["--demo", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "report.json").exists())
            self.assertTrue((out_dir / "report.md").exists())
            self.assertTrue((out_dir / "budget_ledger.json").exists())

            strict_dir = Path(tmp) / "strict_out"
            rc_strict = cli_main(["--demo", "--strict", "--out-dir", str(strict_dir)])
            self.assertEqual(rc_strict, 2)


if __name__ == "__main__":
    unittest.main()
