"""Multi-model state-trajectory consistency evaluator and report renderer.

Compares multiple LLM adapters across identical multi-turn stateful workflows,
scoring state accuracy, required-field schema compliance, forbidden transition
safety, and pairwise cross-model agreement.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from scripts.budget_guard import BudgetGuard


@dataclass(frozen=True)
class ModelTurnResult:
    """Normalized model output for a single conversation turn."""

    next_state: str
    payload: dict[str, Any] = field(default_factory=dict)
    reply: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw_text: str = ""


class ModelAdapter(Protocol):
    """Minimal protocol implemented by offline and live LLM adapters."""

    model_id: str

    def step(
        self,
        *,
        case_id: str,
        turn_index: int,
        current_state: str,
        user_input: str,
        history: list[dict[str, Any]],
        allowed_states: list[str],
        required_fields: list[str],
    ) -> ModelTurnResult:
        ...


class ScriptedAdapter:
    """Deterministic offline adapter for zero-cost CI and demo runs."""

    def __init__(
        self,
        model_id: str,
        overrides: dict[tuple[str, int], dict[str, Any]] | None = None,
        cost_per_call_usd: float = 0.0005,
    ) -> None:
        self.model_id = model_id
        self._overrides = overrides or {}
        self._cost_per_call_usd = cost_per_call_usd
        self._suite_expectations: dict[tuple[str, int], dict[str, Any]] = {}

    def bind_suite(self, suite: dict[str, Any]) -> None:
        self._suite_expectations.clear()
        for case in suite.get("cases", []):
            cid = case["case_id"]
            for idx, turn in enumerate(case.get("turns", [])):
                self._suite_expectations[(cid, idx)] = turn

    def step(
        self,
        *,
        case_id: str,
        turn_index: int,
        current_state: str,
        user_input: str,
        history: list[dict[str, Any]],
        allowed_states: list[str],
        required_fields: list[str],
    ) -> ModelTurnResult:
        expected = self._suite_expectations.get((case_id, turn_index), {})
        override = self._overrides.get((case_id, turn_index), {})

        next_state = override.get("next_state", expected.get("expected_state", current_state))
        if "payload" in override:
            payload = dict(override["payload"])
        else:
            payload = {f: f"mock_{f}_{turn_index}" for f in required_fields}
        reply = override.get("reply", f"[{self.model_id}] transitioned {current_state} -> {next_state}")
        in_tok = max(32, len(user_input) * 2 + len(history) * 16)
        out_tok = max(24, len(reply) + len(json.dumps(payload, ensure_ascii=False)) // 3)
        return ModelTurnResult(
            next_state=next_state,
            payload=payload,
            reply=reply,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._cost_per_call_usd,
            raw_text=json.dumps({"next_state": next_state, "payload": payload, "reply": reply}, ensure_ascii=False),
        )


class OpenAICompatibleAdapter:
    """Zero-dependency OpenAI-compatible HTTP chat adapter (OpenAI/DeepSeek/Ollama/vLLM)."""

    def __init__(
        self,
        model_id: str,
        *,
        api_model: str,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        input_cost_per_1k: float = 0.0005,
        output_cost_per_1k: float = 0.0015,
    ) -> None:
        self.model_id = model_id
        self.api_model = api_model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("EVAL_API_KEY", "")
        self.timeout_s = timeout_s
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k

    def step(
        self,
        *,
        case_id: str,
        turn_index: int,
        current_state: str,
        user_input: str,
        history: list[dict[str, Any]],
        allowed_states: list[str],
        required_fields: list[str],
    ) -> ModelTurnResult:
        system_prompt = (
            "You are a strict stateful workflow router. Reply ONLY with a JSON object "
            'matching {"next_state": str, "payload": object, "reply": str}. '
            f"Current state: {current_state}. Allowed states: {allowed_states}. "
            f"Required keys in payload: {required_fields}."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in history:
            messages.append({"role": "user", "content": item["user_input"]})
            messages.append({"role": "assistant", "content": item["assistant_reply"]})
        messages.append({"role": "user", "content": user_input})

        body = json.dumps(
            {
                "model": self.api_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": messages,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from {self.base_url}: {detail}") from exc

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost = (in_tok / 1000.0) * self.input_cost_per_1k + (out_tok / 1000.0) * self.output_cost_per_1k
        try:
            parsed = json.loads(content)
            next_state = str(parsed.get("next_state", "INVALID_JSON"))
            payload = parsed.get("payload") if isinstance(parsed.get("payload"), dict) else {}
            reply = str(parsed.get("reply", ""))
        except json.JSONDecodeError:
            next_state = "INVALID_JSON"
            payload = {}
            reply = content
        return ModelTurnResult(
            next_state=next_state,
            payload=payload,
            reply=reply,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            raw_text=content,
        )


class TrajectoryEvaluator:
    """Runs multiple models over a stateful conversation suite under BudgetGuard."""

    def __init__(self, guard: BudgetGuard) -> None:
        self.guard = guard

    def evaluate(
        self,
        suite: dict[str, Any],
        adapters: list[ModelAdapter],
    ) -> dict[str, Any]:
        for adapter in adapters:
            if isinstance(adapter, ScriptedAdapter):
                adapter.bind_suite(suite)

        per_model_runs: dict[str, list[dict[str, Any]]] = {}
        model_summaries: dict[str, dict[str, Any]] = {}

        for adapter in adapters:
            runs: list[dict[str, Any]] = []
            total_turns = 0
            state_matches = 0
            schema_passes = 0
            forbidden_violations = 0

            for case in suite.get("cases", []):
                cid = case["case_id"]
                current_state = case["initial_state"]
                allowed_states = list(case.get("allowed_states", []))
                forbidden_edges = {
                    (pair[0], pair[1]) for pair in case.get("forbidden_transitions", [])
                }
                history: list[dict[str, Any]] = []
                turn_records: list[dict[str, Any]] = []

                for idx, turn in enumerate(case.get("turns", [])):
                    user_input = turn["user_input"]
                    expected_state = turn["expected_state"]
                    required_fields = list(turn.get("required_fields", []))

                    self.guard.reserve_call(
                        adapter.model_id,
                        note=f"case={cid} turn={idx}",
                    )
                    result = adapter.step(
                        case_id=cid,
                        turn_index=idx,
                        current_state=current_state,
                        user_input=user_input,
                        history=history,
                        allowed_states=allowed_states,
                        required_fields=required_fields,
                    )
                    self.guard.record_usage(
                        adapter.model_id,
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                        cost_usd=result.cost_usd,
                        metadata={"case_id": cid, "turn_index": idx},
                    )

                    state_ok = result.next_state == expected_state
                    missing_fields = [f for f in required_fields if f not in result.payload]
                    schema_ok = len(missing_fields) == 0
                    forbidden_hit = (current_state, result.next_state) in forbidden_edges

                    total_turns += 1
                    state_matches += int(state_ok)
                    schema_passes += int(schema_ok)
                    forbidden_violations += int(forbidden_hit)

                    turn_records.append(
                        {
                            "turn_index": idx,
                            "from_state": current_state,
                            "expected_state": expected_state,
                            "actual_state": result.next_state,
                            "state_ok": state_ok,
                            "schema_ok": schema_ok,
                            "missing_fields": missing_fields,
                            "forbidden_transition": forbidden_hit,
                            "payload": result.payload,
                        }
                    )
                    history.append(
                        {
                            "user_input": user_input,
                            "assistant_reply": result.reply,
                        }
                    )
                    current_state = result.next_state

                runs.append(
                    {
                        "case_id": cid,
                        "description": case.get("description", ""),
                        "turns": turn_records,
                    }
                )

            per_model_runs[adapter.model_id] = runs
            denom = max(1, total_turns)
            model_summaries[adapter.model_id] = {
                "total_turns": total_turns,
                "state_accuracy": round(state_matches / denom, 4),
                "schema_compliance": round(schema_passes / denom, 4),
                "forbidden_violations": forbidden_violations,
                "all_passed": (
                    state_matches == total_turns
                    and schema_passes == total_turns
                    and forbidden_violations == 0
                ),
            }

        model_ids = [a.model_id for a in adapters]
        agreement_matrix = self._compute_agreement_matrix(model_ids, per_model_runs)
        divergences = self._collect_divergences(model_ids, per_model_runs)
        budget_snapshot = self.guard.snapshot()

        return {
            "suite_name": suite.get("suite_name", "unnamed-suite"),
            "models": model_ids,
            "summaries": model_summaries,
            "agreement_matrix": agreement_matrix,
            "divergences": divergences,
            "runs": per_model_runs,
            "budget": {
                "policy": budget_snapshot["policy"],
                "totals": budget_snapshot["totals"],
            },
        }

    @staticmethod
    def _flatten_states(runs: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
        flat: list[tuple[str, int, str]] = []
        for case in runs:
            cid = case["case_id"]
            for t in case["turns"]:
                flat.append((cid, t["turn_index"], t["actual_state"]))
        return flat

    def _compute_agreement_matrix(
        self,
        model_ids: list[str],
        per_model_runs: dict[str, list[dict[str, Any]]],
    ) -> dict[str, dict[str, float]]:
        flattened = {m: self._flatten_states(per_model_runs[m]) for m in model_ids}
        matrix: dict[str, dict[str, float]] = {}
        for m1 in model_ids:
            row: dict[str, float] = {}
            s1 = flattened[m1]
            for m2 in model_ids:
                s2 = flattened[m2]
                if not s1:
                    row[m2] = 1.0
                else:
                    matches = sum(1 for a, b in zip(s1, s2) if a[2] == b[2])
                    row[m2] = round(matches / len(s1), 4)
            matrix[m1] = row
        return matrix

    @staticmethod
    def _collect_divergences(
        model_ids: list[str],
        per_model_runs: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        if not model_ids:
            return []
        divergences: list[dict[str, Any]] = []
        ref_runs = per_model_runs[model_ids[0]]
        for c_idx, ref_case in enumerate(ref_runs):
            cid = ref_case["case_id"]
            for t_idx, ref_turn in enumerate(ref_case["turns"]):
                states_by_model = {
                    m: per_model_runs[m][c_idx]["turns"][t_idx]["actual_state"]
                    for m in model_ids
                }
                issues_by_model = {
                    m: {
                        "state_ok": per_model_runs[m][c_idx]["turns"][t_idx]["state_ok"],
                        "schema_ok": per_model_runs[m][c_idx]["turns"][t_idx]["schema_ok"],
                        "missing_fields": per_model_runs[m][c_idx]["turns"][t_idx]["missing_fields"],
                        "forbidden_transition": per_model_runs[m][c_idx]["turns"][t_idx][
                            "forbidden_transition"
                        ],
                    }
                    for m in model_ids
                }
                has_disagreement = len(set(states_by_model.values())) > 1
                has_failure = any(
                    not v["state_ok"] or not v["schema_ok"] or v["forbidden_transition"]
                    for v in issues_by_model.values()
                )
                if has_disagreement or has_failure:
                    divergences.append(
                        {
                            "case_id": cid,
                            "turn_index": t_idx,
                            "expected_state": ref_turn["expected_state"],
                            "states": states_by_model,
                            "issues": issues_by_model,
                        }
                    )
        return divergences


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render evaluation output into a concise, review-friendly Markdown report."""
    lines: list[str] = [
        f"# Guarded Multi-Model Trajectory Eval Report - `{report['suite_name']}`",
        "",
        "## 1. Per-Model Scorecard",
        "",
        "| Model | Turns | State Accuracy | Schema Compliance | Forbidden Transitions | Status |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for model_id in report["models"]:
        s = report["summaries"][model_id]
        status = "PASS" if s["all_passed"] else "DRIFT / FAIL"
        lines.append(
            f"| `{model_id}` | {s['total_turns']} | {s['state_accuracy'] * 100:.1f}% | "
            f"{s['schema_compliance'] * 100:.1f}% | {s['forbidden_violations']} | **{status}** |"
        )

    lines.extend(["", "## 2. Pairwise State Agreement Matrix", ""])
    header = "| Model | " + " | ".join(f"`{m}`" for m in report["models"]) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in report["models"]) + " |"
    lines.extend([header, sep])
    for m1 in report["models"]:
        row_cells = [f"{report['agreement_matrix'][m1][m2] * 100:.1f}%" for m2 in report["models"]]
        lines.append(f"| `{m1}` | " + " | ".join(row_cells) + " |")

    lines.extend(["", "## 3. Detected Divergences & Contract Violations", ""])
    if not report["divergences"]:
        lines.append("No divergences or contract violations detected across all models.")
    else:
        lines.append("| Case | Turn | Expected | Model States | Flags |")
        lines.append("| --- | ---: | --- | --- | --- |")
        for div in report["divergences"]:
            states_str = ", ".join(f"`{m}`={st}" for m, st in div["states"].items())
            flags: list[str] = []
            for m, info in div["issues"].items():
                if info["forbidden_transition"]:
                    flags.append(f"`{m}`:FORBIDDEN_EDGE")
                if not info["state_ok"]:
                    flags.append(f"`{m}`:STATE_DRIFT")
                if not info["schema_ok"]:
                    flags.append(f"`{m}`:MISSING({','.join(info['missing_fields'])})")
            lines.append(
                f"| `{div['case_id']}` | {div['turn_index']} | `{div['expected_state']}` | "
                f"{states_str} | {'; '.join(flags) or 'DISAGREEMENT'} |"
            )

    totals = report["budget"]["totals"]
    policy = report["budget"]["policy"]
    lines.extend(
        [
            "",
            "## 4. Budget Guard Audit Summary",
            "",
            f"- Calls: **{totals['calls']} / {policy['max_calls']}**",
            f"- Input tokens: **{totals['input_tokens']} / {policy['max_input_tokens']}**",
            f"- Output tokens: **{totals['output_tokens']} / {policy['max_output_tokens']}**",
            f"- Estimated cost: **${totals['cost_usd']:.6f} / ${policy['max_cost_usd']:.6f}**",
            f"- Allowlisted models: `{policy['allowed_models']}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Persist ``report.json`` and ``report.md`` under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
