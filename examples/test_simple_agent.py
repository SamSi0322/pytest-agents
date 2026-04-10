"""Simplest possible agent test."""

from pytest_agents import assert_output_contains


def simple_agent(input: str) -> str:
    """A trivial agent for demo purposes."""
    return f"You asked: {input}. The answer is 42."


def test_simple_agent(agent_runner):
    trace = agent_runner.run(simple_agent, input="What is the meaning of life?")
    assert trace.final_output is not None
    assert "42" in trace.final_output
    assert trace.duration_ms < 1000  # should be fast (no API call)


def test_simple_agent_output_contains(agent_runner):
    trace = agent_runner.run(simple_agent, input="Tell me something")
    assert_output_contains(trace, ["You asked", "42"])


def test_simple_agent_no_tools(agent_runner):
    trace = agent_runner.run(simple_agent, input="Hello")
    assert trace.tools_called == []
    assert trace.total_tokens == 0
