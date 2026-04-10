"""pytest plugin -- conftest hooks, fixtures, and AgentRunner.

Auto-discovered via the pytest11 entry point. Provides:
  - agent_runner fixture (function-scoped)
  - agent_cache fixture (session-scoped)
  - Custom marker registration
  - CLI options: --agent-record, --agent-replay
  - Custom report section with agent metrics
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import pytest

from pytest_agents.cache import LLMCache
from pytest_agents.markers import (
    MARKERS,
    get_cache_ttl,
    get_record_path,
    get_replay_path,
)
from pytest_agents.recorder import Recorder
from pytest_agents.replayer import Replayer
from pytest_agents.report import AgentTestMetrics, format_report
from pytest_agents.trace import AgentStep, AgentTrace, _trace_context


class AgentRunner:
    """Executes agent functions and captures traces.

    This is the core fixture that wraps agent execution, providing
    tracing, recording, replaying, and caching capabilities.
    """

    def __init__(
        self,
        cache: Optional[LLMCache] = None,
        recorder: Optional[Recorder] = None,
        replayer: Optional[Replayer] = None,
    ):
        self.cache = cache
        self.recorder = recorder
        self.replayer = replayer
        self.traces: list[AgentTrace] = []

    def run(
        self,
        agent_fn: Callable,
        input: str = "",
        **kwargs: Any,
    ) -> AgentTrace:
        """Execute an agent function and capture a trace.

        The agent_fn should be a callable that:
          - Takes at least an 'input' string parameter
          - Returns a string (the final output) or a dict with 'output' key
          - Can optionally report tool calls via the trace context

        Args:
            agent_fn: The agent function to execute.
            input: The input string to pass to the agent.
            **kwargs: Additional keyword arguments for the agent.

        Returns:
            An AgentTrace capturing the execution.
        """
        trace = AgentTrace(input=input)

        with _trace_context(trace):
            start = time.time()
            try:
                result = agent_fn(input=input, **kwargs)
            except Exception as e:
                trace.add_error(f"{type(e).__name__}: {e}")
                trace.duration_ms = (time.time() - start) * 1000
                self.traces.append(trace)
                return trace
            trace.duration_ms = (time.time() - start) * 1000

        if isinstance(result, str):
            trace.final_output = result
        elif isinstance(result, dict):
            trace.final_output = result.get("output", str(result))
        elif result is not None:
            trace.final_output = str(result)

        self.traces.append(trace)
        return trace

    def record_step(
        self,
        step_type: str,
        input: Any = None,
        output: Any = None,
        model: Optional[str] = None,
        tokens_used: int = 0,
        tool_name: Optional[str] = None,
        tool_args: Optional[dict] = None,
        duration_ms: float = 0.0,
    ) -> None:
        """Manually record a step in the most recent trace.

        Used by agent code to report tool calls, LLM calls, etc.
        """
        if not self.traces:
            return
        trace = self.traces[-1]
        step = AgentStep(
            step_num=trace._next_step_num(),
            type=step_type,
            input=input,
            output=output,
            model=model,
            tokens_used=tokens_used,
            tool_name=tool_name,
            tool_args=tool_args,
            duration_ms=duration_ms,
        )
        trace.add_step(step)


# ---- pytest hooks ----

# Global metrics collector
_metrics = AgentTestMetrics()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add agent-related CLI options."""
    group = parser.getgroup("agents", "Agent testing options")
    group.addoption(
        "--agent-record",
        action="store",
        default=None,
        metavar="DIR",
        help="Record all agent LLM calls to cassettes in DIR.",
    )
    group.addoption(
        "--agent-replay",
        action="store",
        default=None,
        metavar="DIR",
        help="Replay all agent LLM calls from cassettes in DIR.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    for name, description in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


@pytest.fixture(scope="session")
def agent_cache(tmp_path_factory: pytest.TempPathFactory) -> LLMCache:
    """Session-scoped LLM response cache.

    Creates a temporary cache directory for the test session.
    """
    cache_dir = tmp_path_factory.mktemp("agent_cache")
    cache = LLMCache(cache_dir=cache_dir)
    yield cache
    cache.close()


@pytest.fixture
def agent_runner(request: pytest.FixtureRequest, agent_cache: LLMCache) -> AgentRunner:
    """Function-scoped agent runner fixture.

    Automatically configures recording/replaying based on markers
    and CLI options.
    """
    recorder = None
    replayer = None
    cache = None

    # Check for markers
    record_path = get_record_path(request.node)
    replay_path = get_replay_path(request.node)
    cache_ttl = get_cache_ttl(request.node)

    # CLI options override markers
    cli_record = request.config.getoption("--agent-record", default=None)
    cli_replay = request.config.getoption("--agent-replay", default=None)

    if cli_record:
        record_path = f"{cli_record}/{request.node.name}.jsonl"
    if cli_replay:
        replay_path = f"{cli_replay}/{request.node.name}.jsonl"

    if record_path:
        recorder = Recorder(record_path)
        recorder.start()
    if replay_path:
        replayer = Replayer(replay_path)
        replayer.start()
    if cache_ttl is not None:
        cache = agent_cache
        cache.ttl = cache_ttl

    runner = AgentRunner(cache=cache, recorder=recorder, replayer=replayer)
    yield runner

    # Collect metrics from all traces in this test
    for trace in runner.traces:
        _metrics.record_trace(trace)

    # Cleanup
    if recorder and recorder.is_recording:
        recorder.stop()
    if replayer and replayer.is_replaying:
        replayer.stop()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Track pass/fail counts for agent tests."""
    if report.when == "call":
        if report.passed:
            _metrics.record_pass()
        elif report.failed:
            _metrics.record_fail()


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Add agent metrics to the terminal summary."""
    if _metrics.tests_run > 0:
        terminalreporter.write_sep("=", "Agent Test Report")
        for line in format_report(_metrics):
            terminalreporter.write_line(line)
