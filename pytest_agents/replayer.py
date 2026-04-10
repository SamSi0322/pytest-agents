"""Replay recorded LLM responses for deterministic tests.

Reads JSONL cassette files written by the recorder and serves stored
responses in sequence, eliminating the need for real API calls during
test runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from pytest_agents.recorder import load_cassette


class Replayer:
    """Replays recorded LLM API responses from a cassette file."""

    def __init__(self, cassette_path: str | Path):
        self.cassette_path = Path(cassette_path)
        self._entries: list[dict] = []
        self._index: int = 0
        self._active = False

    def start(self) -> None:
        """Load the cassette and start replaying."""
        self._entries = load_cassette(self.cassette_path)
        self._index = 0
        self._active = True

    def stop(self) -> None:
        """Stop replaying."""
        self._active = False

    @property
    def is_replaying(self) -> bool:
        """Whether the replayer is currently active."""
        return self._active

    @property
    def total_entries(self) -> int:
        """Total number of entries in the loaded cassette."""
        return len(self._entries)

    @property
    def remaining(self) -> int:
        """Number of entries remaining to replay."""
        return max(0, len(self._entries) - self._index)

    def next_response(self, request: Optional[dict] = None) -> dict[str, Any]:
        """Get the next recorded response.

        Args:
            request: Optional request to match against (currently unused,
                     responses are served in order).

        Returns:
            The recorded response data.

        Raises:
            RuntimeError: If the replayer is not active.
            IndexError: If all recorded responses have been exhausted.
        """
        if not self._active:
            raise RuntimeError("Replayer is not active. Call start() first.")

        if self._index >= len(self._entries):
            raise IndexError(
                f"Cassette exhausted: all {len(self._entries)} recorded "
                f"responses have been replayed. The agent made more API "
                f"calls than were recorded."
            )

        entry = self._entries[self._index]
        self._index += 1
        return entry.get("response", {})

    def peek(self) -> Optional[dict]:
        """Peek at the next entry without consuming it.

        Returns:
            The next entry, or None if exhausted.
        """
        if self._index >= len(self._entries):
            return None
        return self._entries[self._index]

    def reset(self) -> None:
        """Reset the replay position to the beginning."""
        self._index = 0

    def __enter__(self) -> "Replayer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
