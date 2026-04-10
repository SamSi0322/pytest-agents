"""Record LLM API calls to JSONL cassettes for deterministic testing.

Cassette format (JSONL - one JSON object per line):
    {"request": {"model": "...", "messages": [...]},
     "response": {"choices": [...], "usage": {...}},
     "timestamp": "ISO8601"}
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class Recorder:
    """Records LLM API calls to a JSONL cassette file."""

    def __init__(self, cassette_path: str | Path):
        self.cassette_path = Path(cassette_path)
        self._entries: list[dict] = []
        self._recording = False

    def start(self) -> None:
        """Start recording."""
        self._recording = True
        self._entries = []

    def stop(self) -> None:
        """Stop recording and flush to disk."""
        self._recording = False
        self._flush()

    @property
    def is_recording(self) -> bool:
        """Whether the recorder is currently active."""
        return self._recording

    def record(
        self,
        request: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        """Record a single request/response pair.

        Args:
            request: The API request data (model, messages, etc.).
            response: The API response data (choices, usage, etc.).
        """
        if not self._recording:
            return

        entry = {
            "request": request,
            "response": response,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._entries.append(entry)

    def _flush(self) -> None:
        """Write all recorded entries to the cassette file."""
        if not self._entries:
            return

        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cassette_path, "w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @property
    def entry_count(self) -> int:
        """Number of recorded entries."""
        return len(self._entries)

    def __enter__(self) -> "Recorder":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def load_cassette(cassette_path: str | Path) -> list[dict]:
    """Load entries from a JSONL cassette file.

    Args:
        cassette_path: Path to the cassette file.

    Returns:
        List of recorded entries.

    Raises:
        FileNotFoundError: If the cassette file doesn't exist.
    """
    path = Path(cassette_path)
    if not path.exists():
        raise FileNotFoundError(f"Cassette file not found: {path}")

    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {line_num} of {path}: {e}"
                )
    return entries
