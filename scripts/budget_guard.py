"""Cross-process file-locked API budget guard and secret-redacted audit ledger.

Enforces hard caps on total calls, input/output tokens, and USD cost across
concurrent threads and processes using OS file locks (``msvcrt`` on Windows,
``fcntl`` on POSIX). Designed for zero third-party dependencies (Python >= 3.11).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class BudgetGuardError(RuntimeError):
    """Base error raised by BudgetGuard."""


class BudgetExceededError(BudgetGuardError):
    """Raised when an operation would violate a configured budget cap."""


class ModelNotAllowedError(BudgetGuardError):
    """Raised when a model is not present in the configured allowlist."""


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(r"(?i)(api[_-]?key|token|secret|authorization)(\s*[:=]\s*)['\"]?[^\s,'\"&;]{6,}['\"]?"),
        r"\1\2[REDACTED]",
    ),
)


def redact_secrets(value: Any) -> Any:
    """Recursively scrub API keys, bearer tokens, and secret assignments."""
    if isinstance(value, str):
        redacted = value
        for pattern, replacement in _SECRET_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v) for v in value)
    return value


@dataclass(frozen=True)
class BudgetPolicy:
    """Hard caps enforced by :class:`BudgetGuard`."""

    max_calls: int = 50
    max_input_tokens: int = 200_000
    max_output_tokens: int = 50_000
    max_cost_usd: float = 1.0
    allowed_models: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_cost_usd": self.max_cost_usd,
            "allowed_models": list(self.allowed_models),
        }


class BudgetGuard:
    """Cross-process file-locked ledger enforcing call, token, and USD limits."""

    def __init__(
        self,
        ledger_path: str | Path,
        policy: BudgetPolicy | None = None,
        lock_timeout_s: float = 10.0,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.lock_path = Path(f"{self.ledger_path}.lock")
        self.policy = policy or BudgetPolicy()
        self.lock_timeout_s = lock_timeout_s
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._acquire_lock():
            if not self.ledger_path.exists():
                self._write_state(self._empty_state())

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "policy": self.policy.to_dict(),
            "totals": {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            },
            "events": [],
        }

    @contextlib.contextmanager
    def _acquire_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            deadline = time.monotonic() + self.lock_timeout_s
            while True:
                try:
                    fh.seek(0)
                    if os.name == "nt":
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out after {self.lock_timeout_s:.1f}s waiting for lock {self.lock_path}"
                        )
                    time.sleep(0.01)
            try:
                yield
            finally:
                fh.seek(0)
                if os.name == "nt":
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def _read_state(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return self._empty_state()
        raw = self.ledger_path.read_text(encoding="utf-8")
        if not raw.strip():
            return self._empty_state()
        return json.loads(raw)

    def _write_state(self, state: dict[str, Any]) -> None:
        tmp = self.ledger_path.with_name(
            f".{self.ledger_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def _check_allowlist(self, model_id: str) -> None:
        if self.policy.allowed_models and model_id not in self.policy.allowed_models:
            raise ModelNotAllowedError(
                f"Model '{model_id}' is not in allowed_models={list(self.policy.allowed_models)}"
            )

    def _check_limits(
        self,
        totals: dict[str, Any],
        *,
        add_calls: int = 0,
        add_input: int = 0,
        add_output: int = 0,
        add_cost: float = 0.0,
    ) -> None:
        if totals["calls"] + add_calls > self.policy.max_calls:
            raise BudgetExceededError(
                f"Call cap exceeded: {totals['calls'] + add_calls} > max_calls={self.policy.max_calls}"
            )
        if totals["input_tokens"] + add_input > self.policy.max_input_tokens:
            raise BudgetExceededError(
                f"Input token cap exceeded: {totals['input_tokens'] + add_input} > "
                f"max_input_tokens={self.policy.max_input_tokens}"
            )
        if totals["output_tokens"] + add_output > self.policy.max_output_tokens:
            raise BudgetExceededError(
                f"Output token cap exceeded: {totals['output_tokens'] + add_output} > "
                f"max_output_tokens={self.policy.max_output_tokens}"
            )
        if totals["cost_usd"] + add_cost > self.policy.max_cost_usd + 1e-12:
            raise BudgetExceededError(
                f"Cost cap exceeded: ${totals['cost_usd'] + add_cost:.6f} > "
                f"max_cost_usd=${self.policy.max_cost_usd:.6f}"
            )

    def reserve_call(
        self,
        model_id: str,
        *,
        estimated_input_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        note: str = "",
    ) -> int:
        """Atomically verify allowlist + remaining budget and reserve 1 call slot."""
        self._check_allowlist(model_id)
        with self._acquire_lock():
            state = self._read_state()
            totals = state["totals"]
            self._check_limits(
                totals,
                add_calls=1,
                add_input=estimated_input_tokens,
                add_cost=estimated_cost_usd,
            )
            totals["calls"] += 1
            call_index = totals["calls"]
            state["events"].append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "event": "reserve",
                    "call_index": call_index,
                    "model": model_id,
                    "note": redact_secrets(note),
                }
            )
            self._write_state(state)
            return call_index

    def record_usage(
        self,
        model_id: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record realized token/cost usage and enforce post-call hard ceilings."""
        self._check_allowlist(model_id)
        with self._acquire_lock():
            state = self._read_state()
            totals = state["totals"]
            self._check_limits(
                totals,
                add_input=input_tokens,
                add_output=output_tokens,
                add_cost=cost_usd,
            )
            totals["input_tokens"] += int(input_tokens)
            totals["output_tokens"] += int(output_tokens)
            totals["cost_usd"] = round(float(totals["cost_usd"]) + float(cost_usd), 8)
            state["events"].append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "event": "usage",
                    "model": model_id,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "cost_usd": round(float(cost_usd), 8),
                    "metadata": redact_secrets(metadata or {}),
                }
            )
            self._write_state(state)
            return dict(totals)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread/process-safe snapshot of the current ledger state."""
        with self._acquire_lock():
            return self._read_state()
