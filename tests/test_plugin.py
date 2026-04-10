"""Comprehensive tests for pytest-agents.

120+ tests covering:
  - AgentTrace (15+)
  - AgentStep (10+)
  - AgentRunner (20+)
  - Assertions (25+)
  - Recording (15+)
  - Cache (10+)
  - Markers (10+)
  - CLI (5+)
  - Plugin (10+)
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest import mock

import pytest

from pytest_agents import __version__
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
from pytest_agents.cache import LLMCache
from pytest_agents.cli import create_parser, main as cli_main
from pytest_agents.markers import (
    MARKERS,
    get_cache_ttl,
    get_record_path,
    get_replay_path,
    has_agent_marker,
)
from pytest_agents.plugin import AgentRunner
from pytest_agents.recorder import Recorder, load_cassette
from pytest_agents.replayer import Replayer
from pytest_agents.report import AgentTestMetrics, format_report
from pytest_agents.trace import (
    AgentStep,
    AgentTrace,
    _trace_context,
    current_trace,
    record_llm_call,
    record_tool_call,
)


# ===========================================================================
# AgentStep tests (10+)
# ===========================================================================


class TestAgentStep:
    """Tests for AgentStep dataclass."""

    def test_create_basic_step(self):
        step = AgentStep(step_num=1, type="llm_call")
        assert step.step_num == 1
        assert step.type == "llm_call"
        assert step.tokens_used == 0

    def test_create_step_with_all_fields(self):
        step = AgentStep(
            step_num=2,
            type="tool_call",
            input="query",
            output="result",
            model="gpt-4o",
            tokens_used=100,
            tool_name="search",
            tool_args={"q": "hello"},
            duration_ms=50.0,
            timestamp="2026-01-01T00:00:00+00:00",
        )
        assert step.step_num == 2
        assert step.type == "tool_call"
        assert step.input == "query"
        assert step.output == "result"
        assert step.model == "gpt-4o"
        assert step.tokens_used == 100
        assert step.tool_name == "search"
        assert step.tool_args == {"q": "hello"}
        assert step.duration_ms == 50.0

    def test_step_types(self):
        for stype in ["llm_call", "tool_call", "tool_result", "error"]:
            step = AgentStep(step_num=1, type=stype)
            assert step.type == stype

    def test_step_to_dict(self):
        step = AgentStep(step_num=1, type="llm_call", model="gpt-4o", tokens_used=50)
        d = step.to_dict()
        assert d["step_num"] == 1
        assert d["type"] == "llm_call"
        assert d["model"] == "gpt-4o"
        assert d["tokens_used"] == 50
        assert "timestamp" in d

    def test_step_from_dict(self):
        data = {
            "step_num": 3,
            "type": "tool_call",
            "tool_name": "calc",
            "tool_args": {"x": 1},
            "tokens_used": 0,
            "duration_ms": 10.0,
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
        step = AgentStep.from_dict(data)
        assert step.step_num == 3
        assert step.type == "tool_call"
        assert step.tool_name == "calc"
        assert step.tool_args == {"x": 1}

    def test_step_roundtrip(self):
        original = AgentStep(
            step_num=1,
            type="llm_call",
            input="hello",
            output="world",
            model="claude-3",
            tokens_used=200,
            duration_ms=100.0,
        )
        d = original.to_dict()
        restored = AgentStep.from_dict(d)
        assert restored.step_num == original.step_num
        assert restored.type == original.type
        assert restored.input == original.input
        assert restored.output == original.output
        assert restored.model == original.model
        assert restored.tokens_used == original.tokens_used

    def test_step_to_json(self):
        step = AgentStep(step_num=1, type="llm_call")
        j = step.to_json()
        parsed = json.loads(j)
        assert parsed["step_num"] == 1
        assert parsed["type"] == "llm_call"

    def test_step_default_timestamp(self):
        step = AgentStep(step_num=1, type="llm_call")
        assert step.timestamp is not None
        assert len(step.timestamp) > 0

    def test_step_none_defaults(self):
        step = AgentStep(step_num=1, type="llm_call")
        assert step.input is None
        assert step.output is None
        assert step.model is None
        assert step.tool_name is None
        assert step.tool_args is None

    def test_step_from_dict_ignores_extra_keys(self):
        data = {
            "step_num": 1,
            "type": "llm_call",
            "extra_key": "should be ignored",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
        step = AgentStep.from_dict(data)
        assert step.step_num == 1
        assert not hasattr(step, "extra_key")


# ===========================================================================
# AgentTrace tests (15+)
# ===========================================================================


class TestAgentTrace:
    """Tests for AgentTrace dataclass."""

    def test_create_empty_trace(self):
        trace = AgentTrace()
        assert trace.steps == []
        assert trace.total_tokens == 0
        assert trace.total_cost == 0.0
        assert trace.duration_ms == 0.0
        assert trace.final_output is None
        assert trace.tools_called == []
        assert trace.model is None

    def test_add_step(self):
        trace = AgentTrace()
        step = AgentStep(step_num=1, type="llm_call", tokens_used=100)
        trace.add_step(step)
        assert len(trace.steps) == 1
        assert trace.total_tokens == 100

    def test_add_tool_call_step(self):
        trace = AgentTrace()
        step = AgentStep(step_num=1, type="tool_call", tool_name="search")
        trace.add_step(step)
        assert trace.tools_called == ["search"]

    def test_add_multiple_steps(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call", tokens_used=50, model="gpt-4o"))
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="search", tokens_used=0))
        trace.add_step(AgentStep(step_num=3, type="llm_call", tokens_used=75))
        assert len(trace.steps) == 3
        assert trace.total_tokens == 125
        assert trace.tools_called == ["search"]
        assert trace.model == "gpt-4o"

    def test_trace_model_set_from_first_step(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call", model="claude-3"))
        trace.add_step(AgentStep(step_num=2, type="llm_call", model="gpt-4o"))
        assert trace.model == "claude-3"  # first one wins

    def test_add_error(self):
        trace = AgentTrace()
        trace.add_error("Something went wrong")
        assert trace.errors == ["Something went wrong"]
        assert len(trace.steps) == 1
        assert trace.steps[0].type == "error"

    def test_step_count_property(self):
        trace = AgentTrace()
        assert trace.step_count == 0
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        assert trace.step_count == 1
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="x"))
        assert trace.step_count == 2

    def test_llm_calls_property(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="x"))
        trace.add_step(AgentStep(step_num=3, type="llm_call"))
        assert len(trace.llm_calls) == 2

    def test_tool_call_steps_property(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="a"))
        trace.add_step(AgentStep(step_num=3, type="tool_call", tool_name="b"))
        assert len(trace.tool_call_steps) == 2

    def test_trace_to_dict(self):
        trace = AgentTrace(
            total_tokens=500,
            total_cost=0.01,
            duration_ms=100.0,
            final_output="result",
            model="gpt-4o",
        )
        d = trace.to_dict()
        assert d["total_tokens"] == 500
        assert d["total_cost"] == 0.01
        assert d["final_output"] == "result"

    def test_trace_from_dict(self):
        data = {
            "steps": [{"step_num": 1, "type": "llm_call", "tokens_used": 50,
                        "duration_ms": 0, "timestamp": "2026-01-01T00:00:00+00:00"}],
            "total_tokens": 50,
            "total_cost": 0.001,
            "duration_ms": 100.0,
            "final_output": "done",
            "tools_called": [],
            "model": "gpt-4o",
            "errors": [],
            "input": "test",
            "metadata": {},
        }
        trace = AgentTrace.from_dict(data)
        assert trace.total_tokens == 50
        assert trace.final_output == "done"
        assert len(trace.steps) == 1

    def test_trace_roundtrip(self):
        trace = AgentTrace(
            total_tokens=100,
            total_cost=0.05,
            final_output="answer",
            model="gpt-4o",
            input="question",
        )
        trace.add_step(AgentStep(step_num=1, type="llm_call", tokens_used=100))
        d = trace.to_dict()
        restored = AgentTrace.from_dict(d)
        assert restored.total_tokens == trace.total_tokens
        assert restored.final_output == trace.final_output
        assert len(restored.steps) == 1

    def test_trace_to_json(self):
        trace = AgentTrace(final_output="hello")
        j = trace.to_json()
        parsed = json.loads(j)
        assert parsed["final_output"] == "hello"

    def test_next_step_num(self):
        trace = AgentTrace()
        assert trace._next_step_num() == 1
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        assert trace._next_step_num() == 2

    def test_trace_tools_called_order(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="tool_call", tool_name="alpha"))
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="beta"))
        trace.add_step(AgentStep(step_num=3, type="tool_call", tool_name="alpha"))
        assert trace.tools_called == ["alpha", "beta", "alpha"]

    def test_trace_metadata(self):
        trace = AgentTrace(metadata={"env": "test"})
        assert trace.metadata["env"] == "test"


# ===========================================================================
# Trace context tests (5+)
# ===========================================================================


class TestTraceContext:
    """Tests for trace context management."""

    def test_current_trace_default_none(self):
        assert current_trace() is None

    def test_trace_context_sets_current(self):
        trace = AgentTrace()
        with _trace_context(trace):
            assert current_trace() is trace

    def test_trace_context_restores_after_exit(self):
        trace = AgentTrace()
        with _trace_context(trace):
            pass
        assert current_trace() is None

    def test_record_tool_call_in_context(self):
        trace = AgentTrace()
        with _trace_context(trace):
            record_tool_call(name="search", args={"q": "test"}, result="found")
        assert trace.tools_called == ["search"]
        assert trace.steps[0].tool_args == {"q": "test"}

    def test_record_tool_call_no_context(self):
        # Should be a no-op, not raise
        record_tool_call(name="search", args={"q": "test"})

    def test_record_llm_call_in_context(self):
        trace = AgentTrace()
        with _trace_context(trace):
            record_llm_call(model="gpt-4o", input="hi", output="hello", tokens=50, cost=0.001)
        assert trace.total_tokens == 50
        assert trace.total_cost == 0.001
        assert trace.model == "gpt-4o"

    def test_record_llm_call_no_context(self):
        # Should be a no-op
        record_llm_call(model="gpt-4o", input="hi", output="hello", tokens=50)

    def test_trace_context_captures_exception(self):
        trace = AgentTrace()
        with pytest.raises(ValueError):
            with _trace_context(trace):
                raise ValueError("boom")
        assert len(trace.errors) == 1
        assert "boom" in trace.errors[0]


# ===========================================================================
# AgentRunner tests (20+)
# ===========================================================================


class TestAgentRunner:
    """Tests for AgentRunner."""

    def test_create_runner(self):
        runner = AgentRunner()
        assert runner.traces == []
        assert runner.cache is None
        assert runner.recorder is None
        assert runner.replayer is None

    def test_run_simple_function(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            return f"echo: {input}"

        trace = runner.run(agent, input="hello")
        assert trace.final_output == "echo: hello"
        assert trace.input == "hello"

    def test_run_returns_trace(self):
        runner = AgentRunner()
        trace = runner.run(lambda input: "ok", input="test")
        assert isinstance(trace, AgentTrace)

    def test_run_captures_duration(self):
        runner = AgentRunner()
        trace = runner.run(lambda input: "fast", input="go")
        assert trace.duration_ms >= 0

    def test_run_dict_returning_function(self):
        runner = AgentRunner()

        def agent(input: str) -> dict:
            return {"output": "result", "extra": "data"}

        trace = runner.run(agent, input="test")
        assert trace.final_output == "result"

    def test_run_dict_without_output_key(self):
        runner = AgentRunner()

        def agent(input: str) -> dict:
            return {"status": "ok", "value": 42}

        trace = runner.run(agent, input="test")
        assert trace.final_output is not None
        assert "status" in trace.final_output

    def test_run_with_tool_calls(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            record_tool_call(name="search", args={"q": input}, result="found")
            return "done"

        trace = runner.run(agent, input="test")
        assert trace.tools_called == ["search"]
        assert trace.final_output == "done"

    def test_run_with_llm_calls(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            record_llm_call(model="gpt-4o", input=input, output="response", tokens=100, cost=0.01)
            return "response"

        trace = runner.run(agent, input="test")
        assert trace.total_tokens == 100
        assert trace.total_cost == 0.01
        assert trace.model == "gpt-4o"

    def test_run_with_error(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            raise RuntimeError("agent crashed")

        trace = runner.run(agent, input="test")
        assert len(trace.errors) == 1
        assert "agent crashed" in trace.errors[0]
        assert trace.final_output is None

    def test_run_multiple_times(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            return f"reply to {input}"

        runner.run(agent, input="first")
        runner.run(agent, input="second")
        assert len(runner.traces) == 2
        assert runner.traces[0].final_output == "reply to first"
        assert runner.traces[1].final_output == "reply to second"

    def test_run_with_kwargs(self):
        runner = AgentRunner()

        def agent(input: str, temperature: float = 0.7) -> str:
            return f"temp={temperature}"

        trace = runner.run(agent, input="test", temperature=0.0)
        assert "temp=0.0" in trace.final_output

    def test_run_none_return(self):
        runner = AgentRunner()

        def agent(input: str):
            pass  # returns None

        trace = runner.run(agent, input="test")
        assert trace.final_output is None

    def test_run_int_return(self):
        runner = AgentRunner()

        def agent(input: str) -> int:
            return 42

        trace = runner.run(agent, input="test")
        assert trace.final_output == "42"

    def test_runner_with_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            runner = AgentRunner(cache=cache)
            assert runner.cache is cache
            cache.close()

    def test_runner_with_recorder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec_path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(rec_path)
            runner = AgentRunner(recorder=recorder)
            assert runner.recorder is recorder

    def test_record_step_method(self):
        runner = AgentRunner()
        runner.run(lambda input: "ok", input="test")
        runner.record_step(
            step_type="tool_call",
            tool_name="manual_tool",
            tool_args={"x": 1},
        )
        assert runner.traces[0].steps[-1].tool_name == "manual_tool"

    def test_record_step_no_traces(self):
        runner = AgentRunner()
        # Should not raise when no traces exist
        runner.record_step(step_type="tool_call", tool_name="x")

    def test_run_complex_agent(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            record_llm_call(model="gpt-4o", input=input, output="plan", tokens=50)
            record_tool_call(name="search", args={"q": input}, result="data")
            record_llm_call(model="gpt-4o", input="data", output="answer", tokens=75)
            return "answer"

        trace = runner.run(agent, input="complex query")
        assert trace.total_tokens == 125
        assert trace.tools_called == ["search"]
        assert len(trace.steps) == 3
        assert trace.final_output == "answer"

    def test_run_agent_with_multiple_tools(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            record_tool_call(name="fetch", args={}, result="page")
            record_tool_call(name="parse", args={}, result="data")
            record_tool_call(name="store", args={}, result="ok")
            return "done"

        trace = runner.run(agent, input="go")
        assert trace.tools_called == ["fetch", "parse", "store"]
        assert len(trace.steps) == 3

    def test_run_error_still_records_duration(self):
        runner = AgentRunner()

        def agent(input: str) -> str:
            time.sleep(0.01)
            raise ValueError("oops")

        trace = runner.run(agent, input="test")
        assert trace.duration_ms > 0

    def test_run_preserves_trace_input(self):
        runner = AgentRunner()
        trace = runner.run(lambda input: "ok", input="my input")
        assert trace.input == "my input"


# ===========================================================================
# Assertions tests (25+)
# ===========================================================================


class TestAssertions:
    """Tests for behavioral assertion helpers."""

    def _trace_with_tools(self, tools: list[str]) -> AgentTrace:
        trace = AgentTrace()
        for tool in tools:
            trace.add_step(AgentStep(step_num=len(trace.steps) + 1, type="tool_call", tool_name=tool))
        return trace

    def _trace_with_output(self, output: str) -> AgentTrace:
        return AgentTrace(final_output=output)

    # -- assert_tools_called --

    def test_assert_tools_called_match(self):
        trace = self._trace_with_tools(["search", "calc"])
        assert_tools_called(trace, ["search", "calc"])

    def test_assert_tools_called_order_independent(self):
        trace = self._trace_with_tools(["calc", "search"])
        assert_tools_called(trace, ["search", "calc"])

    def test_assert_tools_called_mismatch(self):
        trace = self._trace_with_tools(["search"])
        with pytest.raises(AssertionError, match="Tool call mismatch"):
            assert_tools_called(trace, ["search", "calc"])

    def test_assert_tools_called_empty(self):
        trace = AgentTrace()
        assert_tools_called(trace, [])

    def test_assert_tools_called_extra_tool(self):
        trace = self._trace_with_tools(["search", "calc", "extra"])
        with pytest.raises(AssertionError, match="Extra"):
            assert_tools_called(trace, ["search", "calc"])

    def test_assert_tools_called_missing_tool(self):
        trace = self._trace_with_tools(["search"])
        with pytest.raises(AssertionError, match="Missing"):
            assert_tools_called(trace, ["search", "calc"])

    # -- assert_tools_called_in_order --

    def test_assert_tools_in_order_match(self):
        trace = self._trace_with_tools(["a", "b", "c"])
        assert_tools_called_in_order(trace, ["a", "b", "c"])

    def test_assert_tools_in_order_mismatch(self):
        trace = self._trace_with_tools(["b", "a", "c"])
        with pytest.raises(AssertionError, match="order mismatch"):
            assert_tools_called_in_order(trace, ["a", "b", "c"])

    # -- assert_tool_not_called --

    def test_assert_tool_not_called_pass(self):
        trace = self._trace_with_tools(["search"])
        assert_tool_not_called(trace, "delete")

    def test_assert_tool_not_called_fail(self):
        trace = self._trace_with_tools(["delete"])
        with pytest.raises(AssertionError, match="should not have been called"):
            assert_tool_not_called(trace, "delete")

    # -- assert_output_contains --

    def test_assert_output_contains_pass(self):
        trace = self._trace_with_output("The weather in Paris is sunny.")
        assert_output_contains(trace, ["Paris", "sunny"])

    def test_assert_output_contains_fail(self):
        trace = self._trace_with_output("The weather is nice.")
        with pytest.raises(AssertionError, match="missing expected substrings"):
            assert_output_contains(trace, ["Paris"])

    def test_assert_output_contains_none_output(self):
        trace = AgentTrace()
        with pytest.raises(AssertionError, match="no output"):
            assert_output_contains(trace, ["anything"])

    def test_assert_output_contains_empty_list(self):
        trace = self._trace_with_output("anything")
        assert_output_contains(trace, [])

    # -- assert_output_format --

    def test_assert_output_format_json_valid(self):
        trace = self._trace_with_output('{"key": "value"}')
        assert_output_format(trace, "json")

    def test_assert_output_format_json_invalid(self):
        trace = self._trace_with_output("not json")
        with pytest.raises(AssertionError, match="not valid JSON"):
            assert_output_format(trace, "json")

    def test_assert_output_format_json_array(self):
        trace = self._trace_with_output('[1, 2, 3]')
        assert_output_format(trace, "json")

    def test_assert_output_format_markdown(self):
        trace = self._trace_with_output("# Hello\nSome text\n## Section")
        assert_output_format(trace, "markdown")

    def test_assert_output_format_markdown_fail(self):
        trace = self._trace_with_output("just plain text")
        with pytest.raises(AssertionError, match="not.*markdown"):
            assert_output_format(trace, "markdown")

    def test_assert_output_format_list_bullet(self):
        trace = self._trace_with_output("Items:\n- first\n- second")
        assert_output_format(trace, "list")

    def test_assert_output_format_list_numbered(self):
        trace = self._trace_with_output("Steps:\n1. first\n2. second")
        assert_output_format(trace, "list")

    def test_assert_output_format_list_fail(self):
        trace = self._trace_with_output("just a paragraph of text")
        with pytest.raises(AssertionError, match="not.*list"):
            assert_output_format(trace, "list")

    def test_assert_output_format_none_output(self):
        trace = AgentTrace()
        with pytest.raises(AssertionError, match="no output"):
            assert_output_format(trace, "json")

    def test_assert_output_format_unknown(self):
        trace = self._trace_with_output("text")
        with pytest.raises(ValueError, match="Unknown format"):
            assert_output_format(trace, "xml")

    # -- assert_within_budget --

    def test_assert_within_budget_pass(self):
        trace = AgentTrace(total_tokens=500, total_cost=0.01)
        assert_within_budget(trace, max_tokens=1000, max_cost=0.05)

    def test_assert_within_budget_tokens_exceeded(self):
        trace = AgentTrace(total_tokens=5000, total_cost=0.01)
        with pytest.raises(AssertionError, match="Token budget exceeded"):
            assert_within_budget(trace, max_tokens=1000)

    def test_assert_within_budget_cost_exceeded(self):
        trace = AgentTrace(total_tokens=100, total_cost=1.0)
        with pytest.raises(AssertionError, match="Cost budget exceeded"):
            assert_within_budget(trace, max_cost=0.5)

    def test_assert_within_budget_both_exceeded(self):
        trace = AgentTrace(total_tokens=5000, total_cost=1.0)
        with pytest.raises(AssertionError, match="Budget violation"):
            assert_within_budget(trace, max_tokens=1000, max_cost=0.5)

    def test_assert_within_budget_no_limits(self):
        trace = AgentTrace(total_tokens=999999, total_cost=999.0)
        assert_within_budget(trace)  # No limits = always passes

    # -- assert_max_steps --

    def test_assert_max_steps_pass(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        trace.add_step(AgentStep(step_num=2, type="tool_call", tool_name="x"))
        assert_max_steps(trace, 5)

    def test_assert_max_steps_exact(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(step_num=1, type="llm_call"))
        assert_max_steps(trace, 1)

    def test_assert_max_steps_fail(self):
        trace = AgentTrace()
        for i in range(10):
            trace.add_step(AgentStep(step_num=i + 1, type="llm_call"))
        with pytest.raises(AssertionError, match="Step count exceeded"):
            assert_max_steps(trace, 5)

    # -- assert_no_errors --

    def test_assert_no_errors_pass(self):
        trace = AgentTrace()
        assert_no_errors(trace)

    def test_assert_no_errors_fail(self):
        trace = AgentTrace(errors=["something broke"])
        with pytest.raises(AssertionError, match="1 error"):
            assert_no_errors(trace)

    # -- assert_tool_args_match --

    def test_assert_tool_args_match_pass(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(
            step_num=1, type="tool_call",
            tool_name="book_flight",
            tool_args={"destination": "NYC", "class": "economy"},
        ))
        assert_tool_args_match(trace, "book_flight", {"destination": "NYC"})

    def test_assert_tool_args_match_full(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(
            step_num=1, type="tool_call",
            tool_name="search",
            tool_args={"q": "hello"},
        ))
        assert_tool_args_match(trace, "search", {"q": "hello"})

    def test_assert_tool_args_match_fail(self):
        trace = AgentTrace()
        trace.add_step(AgentStep(
            step_num=1, type="tool_call",
            tool_name="book_flight",
            tool_args={"destination": "LAX"},
        ))
        with pytest.raises(AssertionError, match="args didn't match"):
            assert_tool_args_match(trace, "book_flight", {"destination": "NYC"})

    def test_assert_tool_args_match_tool_not_called(self):
        trace = AgentTrace()
        with pytest.raises(AssertionError, match="never called"):
            assert_tool_args_match(trace, "book_flight", {"destination": "NYC"})


# ===========================================================================
# Recording tests (15+)
# ===========================================================================


class TestRecorder:
    """Tests for the Recorder class."""

    def test_create_recorder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            assert recorder.cassette_path == Path(path)
            assert not recorder.is_recording

    def test_start_stop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            assert recorder.is_recording
            recorder.stop()
            assert not recorder.is_recording

    def test_record_entry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            recorder.record(
                request={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                response={"choices": [{"message": {"content": "hello"}}], "usage": {"total_tokens": 10}},
            )
            recorder.stop()
            assert os.path.exists(path)

    def test_record_multiple_entries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            for i in range(5):
                recorder.record(
                    request={"model": "gpt-4o", "messages": [{"content": f"msg {i}"}]},
                    response={"choices": [{"message": {"content": f"reply {i}"}}]},
                )
            assert recorder.entry_count == 5
            recorder.stop()

    def test_record_not_recording(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            # Not started, should silently skip
            recorder.record(request={"model": "x"}, response={"choices": []})
            assert recorder.entry_count == 0

    def test_cassette_format_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            recorder.record(
                request={"model": "gpt-4o"},
                response={"data": "resp"},
            )
            recorder.stop()

            with open(path, "r") as f:
                lines = f.readlines()
            assert len(lines) == 1
            entry = json.loads(lines[0])
            assert "request" in entry
            assert "response" in entry
            assert "timestamp" in entry

    def test_cassette_timestamp_iso8601(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            recorder.record(request={}, response={})
            recorder.stop()
            with open(path) as f:
                entry = json.loads(f.readline())
            ts = entry["timestamp"]
            # Should contain timezone info (ends with +00:00 or Z)
            assert "+" in ts or "Z" in ts

    def test_context_manager(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            with Recorder(path) as rec:
                assert rec.is_recording
                rec.record(request={"m": "x"}, response={"r": "y"})
            assert not rec.is_recording
            assert os.path.exists(path)

    def test_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "sub", "dir", "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            recorder.record(request={}, response={})
            recorder.stop()
            assert os.path.exists(path)

    def test_empty_cassette_no_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            recorder = Recorder(path)
            recorder.start()
            # No recordings
            recorder.stop()
            assert not os.path.exists(path)


class TestLoadCassette:
    """Tests for load_cassette function."""

    def test_load_cassette(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"request": {}, "response": {}}) + "\n")
                f.write(json.dumps({"request": {}, "response": {}}) + "\n")
            entries = load_cassette(path)
            assert len(entries) == 2

    def test_load_cassette_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_cassette("/nonexistent/path.jsonl")

    def test_load_cassette_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bad.jsonl")
            with open(path, "w") as f:
                f.write("not valid json\n")
            with pytest.raises(ValueError, match="Invalid JSON"):
                load_cassette(path)

    def test_load_cassette_empty_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"a": 1}) + "\n")
                f.write("\n")  # empty line
                f.write(json.dumps({"b": 2}) + "\n")
            entries = load_cassette(path)
            assert len(entries) == 2

    def test_load_cassette_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            with open(path, "w") as f:
                for i in range(5):
                    f.write(json.dumps({"index": i}) + "\n")
            entries = load_cassette(path)
            for i, entry in enumerate(entries):
                assert entry["index"] == i


# ===========================================================================
# Replayer tests (10+)
# ===========================================================================


class TestReplayer:
    """Tests for the Replayer class."""

    def _make_cassette(self, entries: list[dict]) -> str:
        """Write entries to a temp cassette file and return the path."""
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "cassette.jsonl")
        with open(path, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")
        return path

    def test_create_replayer(self):
        path = self._make_cassette([])
        replayer = Replayer(path)
        assert not replayer.is_replaying

    def test_start_loads_entries(self):
        entries = [
            {"request": {}, "response": {"data": "r1"}, "timestamp": "t1"},
            {"request": {}, "response": {"data": "r2"}, "timestamp": "t2"},
        ]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        assert replayer.total_entries == 2
        assert replayer.is_replaying

    def test_next_response(self):
        entries = [
            {"request": {}, "response": {"val": 1}},
            {"request": {}, "response": {"val": 2}},
        ]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        r1 = replayer.next_response()
        assert r1 == {"val": 1}
        r2 = replayer.next_response()
        assert r2 == {"val": 2}

    def test_next_response_exhausted(self):
        entries = [{"request": {}, "response": {"val": 1}}]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        replayer.next_response()
        with pytest.raises(IndexError, match="exhausted"):
            replayer.next_response()

    def test_next_response_not_started(self):
        path = self._make_cassette([])
        replayer = Replayer(path)
        with pytest.raises(RuntimeError, match="not active"):
            replayer.next_response()

    def test_remaining(self):
        entries = [
            {"request": {}, "response": {}},
            {"request": {}, "response": {}},
            {"request": {}, "response": {}},
        ]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        assert replayer.remaining == 3
        replayer.next_response()
        assert replayer.remaining == 2

    def test_peek(self):
        entries = [{"request": {}, "response": {"val": 42}}]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        peeked = replayer.peek()
        assert peeked["response"]["val"] == 42
        # Peek doesn't consume
        assert replayer.remaining == 1

    def test_peek_exhausted(self):
        path = self._make_cassette([])
        replayer = Replayer(path)
        replayer.start()
        assert replayer.peek() is None

    def test_reset(self):
        entries = [{"request": {}, "response": {"val": 1}}]
        path = self._make_cassette(entries)
        replayer = Replayer(path)
        replayer.start()
        replayer.next_response()
        assert replayer.remaining == 0
        replayer.reset()
        assert replayer.remaining == 1

    def test_context_manager(self):
        entries = [{"request": {}, "response": {}}]
        path = self._make_cassette(entries)
        with Replayer(path) as rep:
            assert rep.is_replaying
            rep.next_response()
        assert not rep.is_replaying

    def test_missing_cassette_file(self):
        replayer = Replayer("/nonexistent/path.jsonl")
        with pytest.raises(FileNotFoundError):
            replayer.start()


# ===========================================================================
# Cache tests (10+)
# ===========================================================================


class TestLLMCache:
    """Tests for LLM response cache."""

    def test_create_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            assert cache.size == 0
            cache.close()

    def test_cache_put_and_get(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("gpt-4o", "hello", {"reply": "world"})
            result = cache.get("gpt-4o", "hello")
            assert result == {"reply": "world"}
            cache.close()

    def test_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            result = cache.get("gpt-4o", "nonexistent")
            assert result is None
            assert cache.misses == 1
            cache.close()

    def test_cache_hit_increments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("gpt-4o", "q", {"a": "b"})
            cache.get("gpt-4o", "q")
            assert cache.hits == 1
            cache.close()

    def test_cache_different_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("gpt-4o", "hello", {"from": "gpt"})
            cache.put("claude-3", "hello", {"from": "claude"})
            assert cache.get("gpt-4o", "hello") == {"from": "gpt"}
            assert cache.get("claude-3", "hello") == {"from": "claude"}
            cache.close()

    def test_cache_expiry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir, ttl=1)  # 1 second TTL
            cache.put("gpt-4o", "q", {"a": "b"})
            # Manually backdate the entry
            cache._conn.execute(
                "UPDATE cache SET created_at = created_at - 10"
            )
            cache._conn.commit()
            result = cache.get("gpt-4o", "q")
            assert result is None
            cache.close()

    def test_cache_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("gpt-4o", "a", {"x": 1})
            cache.put("gpt-4o", "b", {"x": 2})
            assert cache.size == 2
            removed = cache.clear()
            assert removed == 2
            assert cache.size == 0
            cache.close()

    def test_cache_purge_expired(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir, ttl=1)
            cache.put("gpt-4o", "old", {"x": 1})
            cache._conn.execute("UPDATE cache SET created_at = created_at - 10")
            cache._conn.commit()
            cache.put("gpt-4o", "new", {"x": 2})
            removed = cache.purge_expired()
            assert removed == 1
            assert cache.size == 1
            cache.close()

    def test_cache_hit_rate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("m", "q", {"a": 1})
            cache.get("m", "q")  # hit
            cache.get("m", "q")  # hit
            cache.get("m", "missing")  # miss
            assert cache.hit_rate == pytest.approx(66.666, abs=0.1)
            cache.close()

    def test_cache_hit_rate_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            assert cache.hit_rate == 0.0
            cache.close()

    def test_cache_dict_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            cache.put("m", {"messages": [{"role": "user", "content": "hi"}]}, {"r": 1})
            result = cache.get("m", {"messages": [{"role": "user", "content": "hi"}]})
            assert result == {"r": 1}
            cache.close()

    def test_cache_context_manager(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with LLMCache(cache_dir=tmpdir) as cache:
                cache.put("m", "q", {"a": 1})
                assert cache.size == 1


# ===========================================================================
# Markers tests (10+)
# ===========================================================================


class TestMarkers:
    """Tests for custom pytest markers."""

    def test_markers_defined(self):
        assert "agent_record" in MARKERS
        assert "agent_replay" in MARKERS
        assert "agent_cache" in MARKERS

    def test_get_record_path_none(self):
        item = mock.MagicMock()
        item.get_closest_marker.return_value = None
        assert get_record_path(item) is None

    def test_get_record_path_from_args(self):
        marker = mock.MagicMock()
        marker.args = ["cassettes/test.jsonl"]
        marker.kwargs = {}
        item = mock.MagicMock()
        item.get_closest_marker.return_value = marker
        assert get_record_path(item) == "cassettes/test.jsonl"

    def test_get_record_path_from_kwargs(self):
        marker = mock.MagicMock()
        marker.args = []
        marker.kwargs = {"path": "my_cassette.jsonl"}
        item = mock.MagicMock()
        item.get_closest_marker.return_value = marker
        assert get_record_path(item) == "my_cassette.jsonl"

    def test_get_replay_path_none(self):
        item = mock.MagicMock()
        item.get_closest_marker.return_value = None
        assert get_replay_path(item) is None

    def test_get_replay_path_from_args(self):
        marker = mock.MagicMock()
        marker.args = ["cassettes/replay.jsonl"]
        marker.kwargs = {}
        item = mock.MagicMock()
        item.get_closest_marker.return_value = marker
        assert get_replay_path(item) == "cassettes/replay.jsonl"

    def test_get_cache_ttl_none(self):
        item = mock.MagicMock()
        item.get_closest_marker.return_value = None
        assert get_cache_ttl(item) is None

    def test_get_cache_ttl_default(self):
        marker = mock.MagicMock()
        marker.kwargs = {}
        item = mock.MagicMock()
        item.get_closest_marker.return_value = marker
        assert get_cache_ttl(item) == 86400

    def test_get_cache_ttl_custom(self):
        marker = mock.MagicMock()
        marker.kwargs = {"ttl": 3600}
        item = mock.MagicMock()
        item.get_closest_marker.return_value = marker
        assert get_cache_ttl(item) == 3600

    def test_has_agent_marker_true(self):
        item = mock.MagicMock()
        # Return a marker for agent_record, None for others
        def side_effect(name):
            return mock.MagicMock() if name == "agent_record" else None
        item.get_closest_marker.side_effect = side_effect
        assert has_agent_marker(item) is True

    def test_has_agent_marker_false(self):
        item = mock.MagicMock()
        item.get_closest_marker.return_value = None
        assert has_agent_marker(item) is False


# ===========================================================================
# CLI tests (5+)
# ===========================================================================


class TestCLI:
    """Tests for the CLI module."""

    def test_cli_help(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["--help"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert "pytest-agents" in captured.out

    def test_cli_version(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["--version"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert __version__ in captured.out

    def test_cli_no_command(self, capsys):
        result = cli_main([])
        assert result == 0

    def test_cli_record_subcommand_help(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["record", "--help"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert "cassette" in captured.out

    def test_cli_diff_subcommand_missing_baseline(self, capsys):
        result = cli_main(["diff", "tests/test_foo.py", "--baseline", "/nonexistent/baseline.jsonl"])
        assert result == 1

    def test_cli_diff_with_baseline(self, capsys):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "baseline.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({
                    "request": {"model": "gpt-4o"},
                    "response": {"choices": []},
                    "timestamp": "2026-01-01T00:00:00+00:00",
                }) + "\n")
            result = cli_main(["diff", "tests/test_foo.py", "--baseline", path])
            assert result == 0
            captured = capsys.readouterr()
            assert "Baseline" in captured.out

    def test_cli_trace_subcommand(self, capsys):
        result = cli_main(["trace", "tests/test_foo.py::test_bar"])
        assert result == 0
        captured = capsys.readouterr()
        assert "Trace for" in captured.out

    def test_create_parser_has_subcommands(self):
        parser = create_parser()
        # The parser should accept known subcommands without error
        args = parser.parse_args(["trace", "test_file.py"])
        assert args.command == "trace"


# ===========================================================================
# Report tests (5+)
# ===========================================================================


class TestReport:
    """Tests for the report module."""

    def test_metrics_initial(self):
        m = AgentTestMetrics()
        assert m.tests_run == 0
        assert m.total_tokens == 0
        assert m.total_cost == 0.0

    def test_metrics_record_trace(self):
        m = AgentTestMetrics()
        trace = AgentTrace(total_tokens=100, total_cost=0.01)
        trace.add_step(AgentStep(step_num=1, type="tool_call", tool_name="x"))
        m.record_trace(trace)
        assert m.total_tokens == 100
        assert m.total_cost == 0.01
        assert m.tools_asserted == 1
        assert m.total_steps == 1

    def test_metrics_record_pass(self):
        m = AgentTestMetrics()
        m.record_pass()
        assert m.tests_run == 1
        assert m.tests_passed == 1

    def test_metrics_record_fail(self):
        m = AgentTestMetrics()
        m.record_fail()
        assert m.tests_run == 1
        assert m.tests_failed == 1

    def test_avg_steps_per_test(self):
        m = AgentTestMetrics()
        m.record_pass()
        m.record_pass()
        t1 = AgentTrace()
        t1.add_step(AgentStep(step_num=1, type="llm_call"))
        t1.add_step(AgentStep(step_num=2, type="llm_call"))
        m.record_trace(t1)
        t2 = AgentTrace()
        t2.add_step(AgentStep(step_num=1, type="llm_call"))
        t2.add_step(AgentStep(step_num=2, type="llm_call"))
        t2.add_step(AgentStep(step_num=3, type="llm_call"))
        t2.add_step(AgentStep(step_num=4, type="llm_call"))
        m.record_trace(t2)
        assert m.avg_steps_per_test == 3.0  # 6 steps / 2 tests

    def test_avg_steps_zero_tests(self):
        m = AgentTestMetrics()
        assert m.avg_steps_per_test == 0.0

    def test_format_report(self):
        m = AgentTestMetrics()
        m.record_pass()
        m.record_pass()
        m.record_fail()
        lines = format_report(m)
        assert any("Tests run:" in line for line in lines)
        assert any("3" in line for line in lines)

    def test_format_report_contains_header(self):
        lines = format_report(AgentTestMetrics())
        assert lines[0] == "====== Agent Test Report ======"

    def test_format_report_contains_footer(self):
        lines = format_report(AgentTestMetrics())
        assert lines[-1] == "==============================="


# ===========================================================================
# Plugin integration tests (10+)
# ===========================================================================


class TestPlugin:
    """Tests for the pytest plugin fixtures and hooks."""

    def test_agent_runner_fixture_available(self):
        """AgentRunner can be instantiated directly."""
        runner = AgentRunner()
        assert isinstance(runner, AgentRunner)

    def test_agent_runner_run_and_trace(self):
        runner = AgentRunner()
        trace = runner.run(lambda input: "result", input="test")
        assert trace.final_output == "result"
        assert len(runner.traces) == 1

    def test_agent_runner_multiple_fixtures(self):
        """Multiple runners are independent."""
        r1 = AgentRunner()
        r2 = AgentRunner()
        r1.run(lambda input: "a", input="x")
        r2.run(lambda input: "b", input="y")
        assert len(r1.traces) == 1
        assert len(r2.traces) == 1
        assert r1.traces[0].final_output == "a"
        assert r2.traces[0].final_output == "b"

    def test_plugin_version(self):
        assert __version__ == "0.1.0"

    def test_plugin_markers_registered(self):
        """All expected markers are in the MARKERS dict."""
        assert "agent_record" in MARKERS
        assert "agent_replay" in MARKERS
        assert "agent_cache" in MARKERS

    def test_runner_collects_traces(self):
        runner = AgentRunner()
        for i in range(5):
            runner.run(lambda input: f"r{input}", input=str(i))
        assert len(runner.traces) == 5

    def test_runner_with_all_components(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(cache_dir=tmpdir)
            rec_path = os.path.join(tmpdir, "rec.jsonl")
            recorder = Recorder(rec_path)
            runner = AgentRunner(cache=cache, recorder=recorder)
            assert runner.cache is cache
            assert runner.recorder is recorder
            cache.close()

    def test_runner_error_does_not_crash(self):
        runner = AgentRunner()

        def bad_agent(input: str):
            raise TypeError("bad type")

        trace = runner.run(bad_agent, input="test")
        assert len(trace.errors) == 1
        assert "TypeError" in trace.errors[0]

    def test_runner_trace_context_isolated(self):
        """Trace context doesn't leak between runs."""
        runner = AgentRunner()

        def agent1(input: str) -> str:
            record_tool_call(name="tool_a", args={})
            return "a"

        def agent2(input: str) -> str:
            record_tool_call(name="tool_b", args={})
            return "b"

        t1 = runner.run(agent1, input="x")
        t2 = runner.run(agent2, input="y")
        assert t1.tools_called == ["tool_a"]
        assert t2.tools_called == ["tool_b"]

    def test_plugin_entry_point_name(self):
        """The entry point module is importable."""
        import pytest_agents.plugin as plugin_mod
        assert hasattr(plugin_mod, "pytest_addoption")
        assert hasattr(plugin_mod, "pytest_configure")


# ===========================================================================
# Integration tests with agent_runner fixture (via pytest)
# ===========================================================================


class TestFixtureIntegration:
    """Tests that use the actual agent_runner fixture from the plugin."""

    def test_fixture_produces_runner(self, agent_runner):
        assert isinstance(agent_runner, AgentRunner)

    def test_fixture_run_simple(self, agent_runner):
        def greet(input: str) -> str:
            return f"Hello, {input}!"
        trace = agent_runner.run(greet, input="World")
        assert trace.final_output == "Hello, World!"

    def test_fixture_run_with_tools(self, agent_runner):
        def agent(input: str) -> str:
            record_tool_call(name="lookup", args={"key": input})
            return "found"
        trace = agent_runner.run(agent, input="test")
        assert_tools_called(trace, ["lookup"])

    def test_fixture_run_with_budget(self, agent_runner):
        def agent(input: str) -> str:
            record_llm_call(model="m", tokens=50, cost=0.001)
            return "ok"
        trace = agent_runner.run(agent, input="test")
        assert_within_budget(trace, max_tokens=1000, max_cost=1.0)

    def test_fixture_multiple_runs(self, agent_runner):
        for i in range(3):
            agent_runner.run(lambda input: input, input=str(i))
        assert len(agent_runner.traces) == 3

    def test_fixture_error_handling(self, agent_runner):
        def failing(input: str):
            raise ValueError("oops")
        trace = agent_runner.run(failing, input="x")
        assert len(trace.errors) == 1
        assert_max_steps(trace, 10)

    def test_fixture_complex_agent(self, agent_runner):
        def multi_step_agent(input: str) -> str:
            record_llm_call(model="gpt-4o", input=input, output="plan", tokens=100)
            record_tool_call(name="search", args={"q": input}, result="data")
            record_tool_call(name="summarize", args={"text": "data"}, result="summary")
            record_llm_call(model="gpt-4o", input="summary", output="answer", tokens=150)
            return "The answer based on search results"

        trace = agent_runner.run(multi_step_agent, input="test query")
        assert trace.total_tokens == 250
        assert trace.tools_called == ["search", "summarize"]
        assert_tools_called_in_order(trace, ["search", "summarize"])
        assert_max_steps(trace, 10)
        assert_no_errors(trace)
        assert_output_contains(trace, ["answer"])
