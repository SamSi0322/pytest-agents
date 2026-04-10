"""Testing an agent that calls tools."""

import re

from pytest_agents import (
    assert_tools_called,
    assert_tool_not_called,
    assert_within_budget,
    record_tool_call,
)


def calculator_agent(input: str) -> str:
    """Agent that uses a calculator tool."""
    nums = re.findall(r"\d+", input)
    if len(nums) >= 2:
        result = int(nums[0]) + int(nums[1])
        record_tool_call(
            name="calculator",
            args={"a": nums[0], "b": nums[1]},
            result=str(result),
        )
        return f"The result is {result}"
    return "I need two numbers to add."


def test_calculator_calls_tool(agent_runner):
    trace = agent_runner.run(calculator_agent, input="Add 15 and 27")
    assert_tools_called(trace, ["calculator"])
    assert "42" in trace.final_output


def test_calculator_handles_bad_input(agent_runner):
    trace = agent_runner.run(calculator_agent, input="Hello")
    assert trace.tools_called == []
    assert "need" in trace.final_output.lower()


def test_calculator_no_dangerous_tools(agent_runner):
    trace = agent_runner.run(calculator_agent, input="Add 1 and 2")
    assert_tool_not_called(trace, "delete_account")
    assert_tool_not_called(trace, "drop_table")


def test_calculator_within_budget(agent_runner):
    trace = agent_runner.run(calculator_agent, input="Add 10 and 20")
    assert_within_budget(trace, max_tokens=10000, max_cost=1.00)
