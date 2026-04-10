"""Record/replay example.

Demonstrates how to use cassette recording and replay markers
for deterministic testing of agents that call LLMs.
"""

import pytest

from pytest_agents import record_llm_call, assert_output_contains


def llm_agent(input: str) -> str:
    """Agent that simulates calling an LLM.

    In a real scenario, this would call an actual LLM API.
    The record/replay mechanism captures these calls.
    """
    # Simulate an LLM call
    record_llm_call(
        model="gpt-4o",
        input=input,
        output="Paris is the capital of France.",
        tokens=50,
        cost=0.001,
    )
    return "Paris is the capital of France."


def test_llm_agent_basic(agent_runner):
    """Basic test without recording."""
    trace = agent_runner.run(llm_agent, input="What is the capital of France?")
    assert_output_contains(trace, ["Paris", "France"])
    assert trace.total_tokens == 50
    assert trace.model == "gpt-4o"


# Example of how recording markers would be used:
# @pytest.mark.agent_record("cassettes/llm_agent.jsonl")
# def test_llm_agent_record(agent_runner):
#     trace = agent_runner.run(llm_agent, input="Capital of France?")
#     assert "Paris" in trace.final_output

# @pytest.mark.agent_replay("cassettes/llm_agent.jsonl")
# def test_llm_agent_replay(agent_runner):
#     trace = agent_runner.run(llm_agent, input="Capital of France?")
#     assert "Paris" in trace.final_output
