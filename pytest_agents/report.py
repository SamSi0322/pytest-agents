"""Test report with agent-specific metrics.

Generates a summary section showing aggregated agent metrics after
a test run completes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pytest_agents.trace import AgentTrace


@dataclass
class AgentTestMetrics:
    """Aggregated metrics across all agent tests in a run."""

    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tools_asserted: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    total_steps: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    traces: list[AgentTrace] = field(default_factory=list)

    def record_trace(self, trace: AgentTrace) -> None:
        """Record a trace from a completed test."""
        self.traces.append(trace)
        self.total_tokens += trace.total_tokens
        self.total_cost += trace.total_cost
        self.total_steps += trace.step_count
        self.tools_asserted += len(trace.tools_called)

    def record_pass(self) -> None:
        """Record a passing test."""
        self.tests_run += 1
        self.tests_passed += 1

    def record_fail(self) -> None:
        """Record a failing test."""
        self.tests_run += 1
        self.tests_failed += 1

    @property
    def avg_steps_per_test(self) -> float:
        """Average number of steps per test."""
        if self.tests_run == 0:
            return 0.0
        return self.total_steps / self.tests_run

    @property
    def cache_hit_rate(self) -> float:
        """Cache hit rate as a percentage."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return 0.0
        return (self.cache_hits / total) * 100.0


def format_report(metrics: AgentTestMetrics) -> list[str]:
    """Format agent metrics as report lines.

    Args:
        metrics: The aggregated metrics.

    Returns:
        List of formatted strings for the report section.
    """
    lines = [
        "====== Agent Test Report ======",
        f"Tests run:       {metrics.tests_run}",
        f"Tests passed:    {metrics.tests_passed}",
        f"Tests failed:    {metrics.tests_failed}",
        f"Tools asserted:  {metrics.tools_asserted}",
        f"Total tokens:    {metrics.total_tokens:,}",
        f"Total cost:      ${metrics.total_cost:.2f}",
        f"Avg steps/test:  {metrics.avg_steps_per_test:.1f}",
        f"Cache hit rate:  {metrics.cache_hit_rate:.0f}%",
        "===============================",
    ]
    return lines
