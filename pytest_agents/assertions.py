"""Behavioral assertion helpers for agent tests.

All assertion functions raise AssertionError with descriptive messages
on failure, making them compatible with pytest's native assertion reporting.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from pytest_agents.trace import AgentTrace


def assert_tools_called(trace: AgentTrace, expected_tools: list[str]) -> None:
    """Assert that exactly these tools were called (order-independent).

    Args:
        trace: The agent execution trace.
        expected_tools: List of tool names that should have been called.

    Raises:
        AssertionError: If the sets of tools don't match.
    """
    actual = sorted(trace.tools_called)
    expected = sorted(expected_tools)
    if actual != expected:
        missing = set(expected_tools) - set(trace.tools_called)
        extra = set(trace.tools_called) - set(expected_tools)
        parts = [f"Tool call mismatch."]
        parts.append(f"  Expected: {expected_tools}")
        parts.append(f"  Actual:   {trace.tools_called}")
        if missing:
            parts.append(f"  Missing:  {sorted(missing)}")
        if extra:
            parts.append(f"  Extra:    {sorted(extra)}")
        raise AssertionError("\n".join(parts))


def assert_tools_called_in_order(trace: AgentTrace, expected_tools: list[str]) -> None:
    """Assert that tools were called in this exact order.

    Args:
        trace: The agent execution trace.
        expected_tools: List of tool names in expected call order.

    Raises:
        AssertionError: If tools weren't called in the expected order.
    """
    if trace.tools_called != expected_tools:
        raise AssertionError(
            f"Tool call order mismatch.\n"
            f"  Expected: {expected_tools}\n"
            f"  Actual:   {trace.tools_called}"
        )


def assert_tool_not_called(trace: AgentTrace, tool_name: str) -> None:
    """Assert that a specific tool was NOT called.

    Args:
        trace: The agent execution trace.
        tool_name: The tool name that should not appear.

    Raises:
        AssertionError: If the tool was called.
    """
    if tool_name in trace.tools_called:
        count = trace.tools_called.count(tool_name)
        raise AssertionError(
            f"Tool '{tool_name}' should not have been called, but was called {count} time(s)."
        )


def assert_output_contains(trace: AgentTrace, substrings: Sequence[str]) -> None:
    """Assert that the final output contains all given substrings.

    Args:
        trace: The agent execution trace.
        substrings: Strings that must appear in the output.

    Raises:
        AssertionError: If any substring is missing from the output.
    """
    if trace.final_output is None:
        raise AssertionError(
            f"Agent produced no output. Expected output containing: {list(substrings)}"
        )
    missing = [s for s in substrings if s not in trace.final_output]
    if missing:
        raise AssertionError(
            f"Output missing expected substrings: {missing}\n"
            f"  Output: {trace.final_output!r}"
        )


def assert_output_format(trace: AgentTrace, fmt: str) -> None:
    """Assert that the final output matches a format.

    Supported formats:
        - "json": Valid JSON
        - "markdown": Contains markdown headers (#)
        - "list": Contains bullet points or numbered items

    Args:
        trace: The agent execution trace.
        fmt: The expected format ("json", "markdown", "list").

    Raises:
        AssertionError: If the output doesn't match the format.
    """
    if trace.final_output is None:
        raise AssertionError(f"Agent produced no output. Expected {fmt} format.")

    output = trace.final_output.strip()

    if fmt == "json":
        try:
            json.loads(output)
        except (json.JSONDecodeError, ValueError) as e:
            raise AssertionError(
                f"Output is not valid JSON: {e}\n  Output: {output!r}"
            )
    elif fmt == "markdown":
        if not re.search(r"^#{1,6}\s", output, re.MULTILINE):
            raise AssertionError(
                f"Output does not appear to be markdown (no headers found).\n"
                f"  Output: {output!r}"
            )
    elif fmt == "list":
        list_pattern = re.compile(r"^(\s*[-*]\s|^\s*\d+[.)]\s)", re.MULTILINE)
        if not list_pattern.search(output):
            raise AssertionError(
                f"Output does not appear to be a list (no bullet points or numbered items).\n"
                f"  Output: {output!r}"
            )
    else:
        raise ValueError(f"Unknown format: {fmt!r}. Supported: 'json', 'markdown', 'list'")


def assert_within_budget(
    trace: AgentTrace,
    max_tokens: int | None = None,
    max_cost: float | None = None,
) -> None:
    """Assert that the agent stayed within token/cost budget.

    Args:
        trace: The agent execution trace.
        max_tokens: Maximum allowed total tokens (None = no limit).
        max_cost: Maximum allowed total cost in dollars (None = no limit).

    Raises:
        AssertionError: If the agent exceeded the budget.
    """
    violations = []
    if max_tokens is not None and trace.total_tokens > max_tokens:
        violations.append(
            f"Token budget exceeded: {trace.total_tokens} > {max_tokens}"
        )
    if max_cost is not None and trace.total_cost > max_cost:
        violations.append(
            f"Cost budget exceeded: ${trace.total_cost:.4f} > ${max_cost:.4f}"
        )
    if violations:
        raise AssertionError("Budget violation:\n  " + "\n  ".join(violations))


def assert_max_steps(trace: AgentTrace, max_steps: int) -> None:
    """Assert that the agent completed within a maximum number of steps.

    Args:
        trace: The agent execution trace.
        max_steps: Maximum allowed number of steps.

    Raises:
        AssertionError: If the agent exceeded the step limit.
    """
    if trace.step_count > max_steps:
        raise AssertionError(
            f"Step count exceeded: {trace.step_count} > {max_steps}"
        )


def assert_no_errors(trace: AgentTrace) -> None:
    """Assert that the agent did not encounter any errors.

    Args:
        trace: The agent execution trace.

    Raises:
        AssertionError: If any errors were recorded.
    """
    if trace.errors:
        raise AssertionError(
            f"Agent encountered {len(trace.errors)} error(s):\n"
            + "\n".join(f"  - {e}" for e in trace.errors)
        )


def assert_tool_args_match(
    trace: AgentTrace,
    tool_name: str,
    expected_args: dict[str, Any],
) -> None:
    """Assert that a tool was called with specific arguments.

    Checks that the expected key-value pairs are a subset of the actual
    tool args (allows extra keys in the actual call).

    Args:
        trace: The agent execution trace.
        tool_name: The tool to check.
        expected_args: Dict of argument key-value pairs to match.

    Raises:
        AssertionError: If the tool wasn't called or args don't match.
    """
    matching_steps = [
        s for s in trace.steps
        if s.type == "tool_call" and s.tool_name == tool_name
    ]
    if not matching_steps:
        raise AssertionError(
            f"Tool '{tool_name}' was never called.\n"
            f"  Tools called: {trace.tools_called}"
        )

    # Check if any call matches the expected args
    for step in matching_steps:
        actual_args = step.tool_args or {}
        if all(actual_args.get(k) == v for k, v in expected_args.items()):
            return  # Found a matching call

    # No call matched
    actual_calls = [
        {"call": i + 1, "args": s.tool_args}
        for i, s in enumerate(matching_steps)
    ]
    raise AssertionError(
        f"Tool '{tool_name}' was called but args didn't match.\n"
        f"  Expected (subset): {expected_args}\n"
        f"  Actual calls: {actual_calls}"
    )
