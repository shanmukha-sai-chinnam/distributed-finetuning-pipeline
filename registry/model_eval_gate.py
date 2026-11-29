#!/usr/bin/env python3
"""Automated Model Evaluation Gate & Regression Blocker.

Evaluates candidate checkpoints against declarative `MetricRule` thresholds and
relative regression limits against the active production baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class MetricRule:
    key: str
    comparator: Literal["le", "ge"]
    threshold: float
    default_value: float
    precision: int = 4

    def check(self, metrics: dict[str, Any]) -> str | None:
        val = float(metrics.get(self.key, self.default_value))
        if self.comparator == "le" and val > self.threshold:
            return f"{self.key} {val:.{self.precision}f} > max {self.threshold:.{self.precision}f}"
        if self.comparator == "ge" and val < self.threshold:
            return f"{self.key} {val:.{self.precision}f} < min {self.threshold:.{self.precision}f}"
        return None


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]
    eval_loss: float
    perplexity: float
    safety_pass_rate: float


class EvalGate:
    """Composable evaluation gate executing rule tables and baseline regression checks."""

    def __init__(
        self,
        rules: tuple[MetricRule, ...],
        max_regression_delta: float = 0.05,
    ) -> None:
        self.rules = rules
        self.max_regression_delta = max_regression_delta

    def evaluate(
        self, candidate: dict[str, Any], baseline: dict[str, Any] | None = None
    ) -> GateResult:
        reasons = [msg for rule in self.rules if (msg := rule.check(candidate)) is not None]
        eval_loss = float(candidate.get("eval_loss", 999.0))
        perplexity = float(candidate.get("perplexity", 999.0))
        safety_rate = float(candidate.get("safety_pass_rate", 0.0))

        if baseline is not None and "eval_loss" in baseline:
            base_loss = float(baseline["eval_loss"])
            delta = eval_loss - base_loss
            if delta > self.max_regression_delta:
                reasons.append(
                    f"regression vs baseline: eval_loss delta +{delta:.4f} > +{self.max_regression_delta:.4f}"
                )

        return GateResult(
            passed=len(reasons) == 0,
            reasons=reasons,
            eval_loss=eval_loss,
            perplexity=perplexity,
            safety_pass_rate=safety_rate,
        )


def evaluate_metrics(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    max_eval_loss: float = 1.60,
    max_perplexity: float = 5.00,
    min_safety_pass_rate: float = 0.95,
    max_p95_latency_ms: float = 250.0,
    max_regression_delta: float = 0.05,
    min_verifiable_reward_rate: float | None = None,
) -> GateResult:
    rules: list[MetricRule] = [
        MetricRule("eval_loss", "le", max_eval_loss, 999.0, 4),
        MetricRule("perplexity", "le", max_perplexity, 999.0, 4),
        MetricRule("safety_pass_rate", "ge", min_safety_pass_rate, 0.0, 3),
        MetricRule("p95_latency_ms", "le", max_p95_latency_ms, 0.0, 2),
    ]
    if min_verifiable_reward_rate is not None:
        rules.append(MetricRule("verifiable_reward_rate", "ge", min_verifiable_reward_rate, 0.0, 3))
    return EvalGate(rules=tuple(rules), max_regression_delta=max_regression_delta).evaluate(
        candidate, baseline=baseline
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Model Evaluation Gate")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-loss", type=float, default=1.60)
    parser.add_argument("--max-perplexity", type=float, default=5.00)
    args = parser.parse_args()

    candidate = json.loads(args.metrics.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None

    res = evaluate_metrics(
        candidate,
        baseline=baseline,
        max_eval_loss=args.max_loss,
        max_perplexity=args.max_perplexity,
    )
    if res.passed:
        print(
            f"[eval-gate] PASS: eval_loss={res.eval_loss:.4f}, "
            f"perplexity={res.perplexity:.4f}, safety={res.safety_pass_rate:.3f}"
        )
        sys.exit(0)
    print(f"[eval-gate] REJECT: {'; '.join(res.reasons)}")
    sys.exit(1)


if __name__ == "__main__":
    main()
