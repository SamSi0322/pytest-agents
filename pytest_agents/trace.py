"""Agent execution trace capture.

Thread-safe trace context using contextvars so multiple agents can run
concurrently without interfering with each other.
"""

from __future__ import annotations

import contextvars
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# Thread-safe context variable for the current trace
_current_trace: contextvars.ContextVar[Optional["AgentTrace"]] = contextvars.ContextVar(
    "_current_trace", default=None
)


@dataclass
class AgentStep:
    """A single step in an agent's execution trace."""

    step_num: int
    type: str  # "llm_call", "tool_call", "tool_result", "error"
    input: Optional[Any] = None
    output: Optional[Any] = None
    model: Optional[str] = None
    tokens_used: int = 0
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    duration_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        """Serialize step to a dictionary."""
        return {
            "step_num": self.step_num,
            "type": self.type,
            "input": self.input,
            "output": self.output,
            "model": self.model,
            "tokens_used": self.tokens_used,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgentStep":
        """Deserialize step from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_json(self) -> str:
        """Serialize step to JSON string."""
        return json.dumps(self.to_dict())


@dataclass
class AgentTrace:
    """Captures everything an agent does during execution."""

    steps: list[AgentStep] = field(default_factory=list)
    total_tokens: int = 0
    total_cost: float = 0.0
    duration_ms: float = 0.0
    final_output: Optional[str] = None
    tools_called: list[str] = field(default_factory=list)
    model: Optional[str] = None
    errors: list[str] = field(default_factory=list)
    input: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def add_step(self, step: AgentStep) -> None:
        """Add a step to the trace and update aggregates."""
        self.steps.append(step)
        self.total_tokens += step.tokens_used
        if step.tool_name and step.type == "tool_call":
            self.tools_called.append(step.tool_name)
        if step.model and self.model is None:
            self.model = step.model

    def add_error(self, error: str) -> None:
        """Record an error in the trace."""
        self.errors.append(error)
        step = AgentStep(
            step_num=len(self.steps) + 1,
            type="error",
            output=error,
        )
        self.steps.append(step)

    def _next_step_num(self) -> int:
        """Get the next step number."""
        return len(self.steps) + 1

    def to_dict(self) -> dict:
        """Serialize trace to a dictionary."""
        return {
            "steps": [s.to_dict() for s in self.steps],
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "duration_ms": self.duration_ms,
            "final_output": self.final_output,
            "tools_called": self.tools_called,
            "model": self.model,
            "errors": self.errors,
            "input": self.input,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgentTrace":
        """Deserialize trace from a dictionary."""
        trace = cls(
            total_tokens=data.get("total_tokens", 0),
            total_cost=data.get("total_cost", 0.0),
            duration_ms=data.get("duration_ms", 0.0),
            final_output=data.get("final_output"),
            tools_called=data.get("tools_called", []),
            model=data.get("model"),
            errors=data.get("errors", []),
            input=data.get("input"),
            metadata=data.get("metadata", {}),
        )
        for step_data in data.get("steps", []):
            trace.steps.append(AgentStep.from_dict(step_data))
        return trace

    def to_json(self) -> str:
        """Serialize trace to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @property
    def step_count(self) -> int:
        """Number of steps in the trace."""
        return len(self.steps)

    @property
    def llm_calls(self) -> list[AgentStep]:
        """Get all LLM call steps."""
        return [s for s in self.steps if s.type == "llm_call"]

    @property
    def tool_call_steps(self) -> list[AgentStep]:
        """Get all tool call steps."""
        return [s for s in self.steps if s.type == "tool_call"]


def current_trace() -> Optional[AgentTrace]:
    """Get the current agent trace from context, if any."""
    return _current_trace.get()


class _trace_context:
    """Context manager that sets the current trace for the duration of execution."""

    def __init__(self, trace: AgentTrace):
        self.trace = trace
        self.token: Optional[contextvars.Token] = None

    def __enter__(self) -> AgentTrace:
        self.token = _current_trace.set(self.trace)
        return self.trace

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.token is not None:
            _current_trace.reset(self.token)
        if exc_type is not None:
            self.trace.add_error(f"{exc_type.__name__}: {exc_val}")
        return None  # Don't suppress exceptions


def record_tool_call(
    name: str,
    args: Optional[dict] = None,
    result: Optional[Any] = None,
    duration_ms: float = 0.0,
) -> None:
    """Record a tool call in the current trace context.

    Can be called from within agent code to report tool usage.
    If no trace context is active, this is a no-op.
    """
    trace = _current_trace.get()
    if trace is None:
        return
    step = AgentStep(
        step_num=trace._next_step_num(),
        type="tool_call",
        input=args,
        output=result,
        tool_name=name,
        tool_args=args or {},
        duration_ms=duration_ms,
    )
    trace.add_step(step)


def record_llm_call(
    model: str,
    input: Optional[Any] = None,
    output: Optional[Any] = None,
    tokens: int = 0,
    cost: float = 0.0,
    duration_ms: float = 0.0,
) -> None:
    """Record an LLM call in the current trace context.

    Can be called from within agent code to report LLM usage.
    If no trace context is active, this is a no-op.
    """
    trace = _current_trace.get()
    if trace is None:
        return
    step = AgentStep(
        step_num=trace._next_step_num(),
        type="llm_call",
        input=input,
        output=output,
        model=model,
        tokens_used=tokens,
        duration_ms=duration_ms,
    )
    trace.add_step(step)
    trace.total_cost += cost
