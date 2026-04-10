# pytest-agents

![version](https://img.shields.io/badge/version-0.1.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytest](https://img.shields.io/badge/pytest-7%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Agents break silently. pytest-agents catches it.**

The pytest plugin for testing AI agent behavior -- assert on tool calls, output format, token budget, and detect regressions.

Framework-agnostic. Works with any agent. No vendor lock-in.

---

## The Problem

Agent developers are shipping blind.

- **Compound failure is brutal.** 85% per-step accuracy sounds good until you run a 10-step workflow. That's 0.85^10 = **20% end-to-end success**. One flaky tool call tanks the whole chain.

- **Most teams don't test offline.** Only 52.4% of teams run offline agent evaluations. The rest discover regressions in production, from users.

- **Model updates break things silently.** The Claude Code Feb 2026 regressions broke thousands of developers' workflows overnight. No one had programmatic tests to catch it. Everyone noticed at the same time -- in production.

- **There's no simple way to ask "did my agent do the right thing?"** Unit tests cover functions. Integration tests cover APIs. Nothing covers agent *behavior* -- which tools it called, in what order, whether it stayed on budget, whether the output makes sense.

**pytest-agents fixes this.** Write behavioral tests for your agents the same way you write tests for everything else: with pytest.

---

## Quick Start

```bash
pip install pytest-agents
```

```python
# test_my_agent.py
from pytest_agents import assert_tools_called, assert_output_contains

def test_agent_does_the_right_thing(agent_runner):
    trace = agent_runner.run(my_agent, input="Summarize the Q3 report")

    assert_tools_called(trace, ["read_file", "summarize"])
    assert_output_contains(trace, ["Q3", "revenue"])
    assert trace.total_tokens < 5000
```

```bash
pytest test_my_agent.py -v
```

That's it. The `agent_runner` fixture handles tracing, recording, and caching. You write assertions against what the agent actually did.

---

## Core Features

### Agent Runner Fixture

The `agent_runner` fixture wraps your agent function, captures a full execution trace, and returns it for assertions. Your agent just needs to accept `input` and return a string.

```python
def test_my_agent(agent_runner):
    trace = agent_runner.run(my_agent, input="What is 2 + 2?")
    assert trace.final_output is not None
    assert trace.duration_ms < 5000
```

### Behavioral Assertions

Test *what the agent did*, not just what it returned.

```python
from pytest_agents import (
    assert_tools_called,
    assert_tools_called_in_order,
    assert_tool_not_called,
    assert_tool_args_match,
    assert_output_contains,
    assert_output_format,
    assert_within_budget,
    assert_max_steps,
    assert_no_errors,
)

def test_agent_behavior(agent_runner):
    trace = agent_runner.run(my_agent, input="Delete old backups")

    # Did it call the right tools?
    assert_tools_called(trace, ["list_backups", "delete_backup"])
    assert_tools_called_in_order(trace, ["list_backups", "delete_backup"])

    # Did it avoid dangerous tools?
    assert_tool_not_called(trace, "drop_database")

    # Did it pass the right arguments?
    assert_tool_args_match(trace, "delete_backup", {"older_than_days": 30})

    # Is the output sane?
    assert_output_contains(trace, ["deleted", "backups"])
    assert_output_format(trace, "json")

    # Did it stay within budget?
    assert_within_budget(trace, max_tokens=10000, max_cost=0.50)
    assert_max_steps(trace, max_steps=5)

    # No errors?
    assert_no_errors(trace)
```

Every assertion raises a standard `AssertionError` with a clear, diff-friendly message. They work with pytest's native assertion reporting out of the box.

### Tool Call Recording

Instrument your agent code to report what it does. Both functions are no-ops outside tests -- zero production overhead.

```python
from pytest_agents import record_tool_call, record_llm_call

def my_agent(input: str) -> str:
    result = call_some_api(query)
    record_tool_call(name="search_api", args={"query": query}, result=result)
    record_llm_call(model="claude-sonnet-4-20250514", tokens=1500, cost=0.003)
    return final_answer
```

### Cassette Recording and Replay

Record a golden run, then replay it deterministically -- no API calls, no flakiness, no cost.

```python
@pytest.mark.agent_record("cassettes/golden.jsonl")
def test_record_golden(agent_runner):
    trace = agent_runner.run(my_agent, input="Generate the report")
    assert_output_contains(trace, ["summary", "recommendations"])

@pytest.mark.agent_replay("cassettes/golden.jsonl")
def test_replay_golden(agent_runner):
    trace = agent_runner.run(my_agent, input="Generate the report")
    assert_output_contains(trace, ["summary", "recommendations"])
```

### LLM Response Caching

SQLite-backed cache keyed by `(model, input_hash)`. Same input + same model = cached response. Configurable TTL.

```python
@pytest.mark.agent_cache(ttl=3600)  # cache for 1 hour
def test_with_caching(agent_runner):
    # First run: hits the API
    # Second run: instant, from cache
    trace = agent_runner.run(my_agent, input="Analyze this data")
    assert_within_budget(trace, max_tokens=8000)
```

The `agent_cache` fixture is session-scoped. Cache persists across tests in the same run.

### Custom Test Report

After a test run, pytest-agents prints an agent-specific summary:

```
====== Agent Test Report ======
Tests run:       12
Tests passed:    11
Tests failed:    1
Tools asserted:  34
Total tokens:    45,200
Total cost:      $0.23
Avg steps/test:  3.8
Cache hit rate:  67%
===============================
```

---

## Assertion Reference

| Assertion | Signature | What it checks |
|---|---|---|
| `assert_tools_called` | `(trace, expected_tools: list[str])` | Exactly these tools were called (order-independent) |
| `assert_tools_called_in_order` | `(trace, expected_tools: list[str])` | Tools were called in this exact sequence |
| `assert_tool_not_called` | `(trace, tool_name: str)` | A specific tool was never invoked |
| `assert_tool_args_match` | `(trace, tool_name: str, expected_args: dict)` | A tool was called with these arguments (subset match) |
| `assert_output_contains` | `(trace, substrings: Sequence[str])` | Final output contains all given substrings |
| `assert_output_format` | `(trace, fmt: str)` | Output matches a format: `"json"`, `"markdown"`, or `"list"` |
| `assert_within_budget` | `(trace, max_tokens=None, max_cost=None)` | Token count and/or dollar cost stayed under limits |
| `assert_max_steps` | `(trace, max_steps: int)` | Agent completed in N steps or fewer |
| `assert_no_errors` | `(trace)` | No errors were recorded during execution |

All assertions raise `AssertionError` with descriptive messages that include expected vs. actual values.

---

## Recording and Replay

Cassettes are JSONL files -- one JSON object per line, each containing a request/response pair and a timestamp:

```json
{"request": {"model": "claude-sonnet-4-20250514", "messages": [...]}, "response": {"choices": [...], "usage": {...}}, "timestamp": "2026-04-10T12:00:00+00:00"}
```

### Record a golden run

```bash
pytest-agents record tests/test_agent.py --cassette cassettes/golden.jsonl
```

Or via pytest directly:

```bash
pytest tests/test_agent.py --agent-record=cassettes/
```

### Replay without API calls

```bash
pytest-agents replay tests/test_agent.py --cassette cassettes/golden.jsonl
```

Or via pytest:

```bash
pytest tests/test_agent.py --agent-replay=cassettes/
```

### Diff against a baseline

```bash
pytest-agents diff tests/test_agent.py --baseline cassettes/golden.jsonl
```

This shows you what changed between the recorded golden run and the current behavior -- tool call differences, output drift, token count changes.

### Markers vs. CLI

You can configure recording and replay per-test with markers or globally with CLI flags. CLI flags override markers.

```python
# Per-test markers
@pytest.mark.agent_record("cassettes/my_test.jsonl")
@pytest.mark.agent_replay("cassettes/my_test.jsonl")
@pytest.mark.agent_cache(ttl=7200)
```

```bash
# Global CLI flags
pytest --agent-record=cassettes/
pytest --agent-replay=cassettes/
```

---

## CLI

pytest-agents ships a standalone CLI for common workflows:

```
pytest-agents record <test_path> --cassette <path>    Record a golden run
pytest-agents replay <test_path> --cassette <path>    Replay from cassette
pytest-agents diff <test_path> --baseline <path>      Diff against baseline
pytest-agents trace <test_path>::<test_name>           Show trace summary
pytest-agents --version                                Print version
```

The `record` and `replay` commands delegate to pytest under the hood, passing the appropriate `--agent-record` or `--agent-replay` flags.

---

## How It Works

**Trace context via `contextvars`.** When `agent_runner.run()` executes your agent function, it sets a thread-safe context variable (`_current_trace`). Any calls to `record_tool_call()` or `record_llm_call()` inside your agent automatically attach to the active trace. Multiple agents can run concurrently without interfering.

**pytest plugin hooks.** The plugin registers via the `pytest11` entry point. It provides:

- **Fixtures**: `agent_runner` (function-scoped) and `agent_cache` (session-scoped)
- **Markers**: `@pytest.mark.agent_record`, `@pytest.mark.agent_replay`, `@pytest.mark.agent_cache`
- **CLI options**: `--agent-record`, `--agent-replay`
- **Terminal report**: Aggregated agent metrics appended to the pytest summary

**Cassettes are plain JSONL.** No magic formats. You can inspect them, version-control them, diff them with standard tools.

**Cache is SQLite.** Keyed by `(model, sha256(input))` with configurable TTL. Session-scoped so it persists across tests in a single run.

```
agent code                pytest-agents                 assertions
    |                          |                             |
    |-- record_tool_call() --> | trace.add_step()            |
    |-- record_llm_call() --> | trace.add_step()            |
    |                          |                             |
    |<-- return output ------- | trace.final_output = ...    |
    |                          |                             |
    |                          | assert_tools_called(trace) -|-> pass/fail
    |                          | assert_within_budget(trace) |-> pass/fail
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
