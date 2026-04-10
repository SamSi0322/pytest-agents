"""pytest-agents: pytest for AI agents.

Agents break silently. pytest-agents catches it.

A pytest plugin that makes it trivial to write behavioral tests for AI agents --
assert on tool calls, output format, step count, cost, and detect regressions
when prompts/models change. Framework-agnostic, works with any agent.
"""

__version__ = "0.1.0"

from pytest_agents.trace import (
    AgentStep,
    AgentTrace,
    current_trace,
    record_llm_call,
    record_tool_call,
)
from pytest_agents.assertions import (
    assert_max_steps,
    assert_no_errors,
    assert_output_contains,
    assert_output_format,
    assert_tool_args_match,
    assert_tool_not_called,
    assert_tools_called,
    assert_tools_called_in_order,
    assert_within_budget,
)

__all__ = [
    "__version__",
    "AgentStep",
    "AgentTrace",
    "current_trace",
    "record_llm_call",
    "record_tool_call",
    "assert_max_steps",
    "assert_no_errors",
    "assert_output_contains",
    "assert_output_format",
    "assert_tools_called",
    "assert_tools_called_in_order",
    "assert_tool_not_called",
    "assert_tool_args_match",
    "assert_within_budget",
]
