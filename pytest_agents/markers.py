"""Custom pytest markers for agent tests.

Provides marker definitions and utilities for:
  - @pytest.mark.agent_record(cassette_path)
  - @pytest.mark.agent_replay(cassette_path)
  - @pytest.mark.agent_cache(ttl=3600)
"""

from __future__ import annotations

from typing import Optional

import pytest


# Marker definitions for registration
MARKERS = {
    "agent_record": "Record LLM API calls to a cassette file. Args: cassette_path (str).",
    "agent_replay": "Replay LLM API calls from a cassette file. Args: cassette_path (str).",
    "agent_cache": "Enable LLM response caching for this test. Kwargs: ttl (int, seconds).",
}


def get_record_path(item: pytest.Item) -> Optional[str]:
    """Extract the cassette path from an agent_record marker.

    Args:
        item: The pytest test item.

    Returns:
        The cassette path string, or None if not marked.
    """
    marker = item.get_closest_marker("agent_record")
    if marker is None:
        return None
    if marker.args:
        return marker.args[0]
    return marker.kwargs.get("path")


def get_replay_path(item: pytest.Item) -> Optional[str]:
    """Extract the cassette path from an agent_replay marker.

    Args:
        item: The pytest test item.

    Returns:
        The cassette path string, or None if not marked.
    """
    marker = item.get_closest_marker("agent_replay")
    if marker is None:
        return None
    if marker.args:
        return marker.args[0]
    return marker.kwargs.get("path")


def get_cache_ttl(item: pytest.Item) -> Optional[int]:
    """Extract the TTL from an agent_cache marker.

    Args:
        item: The pytest test item.

    Returns:
        The TTL in seconds, or None if not marked.
    """
    marker = item.get_closest_marker("agent_cache")
    if marker is None:
        return None
    return marker.kwargs.get("ttl", 86400)


def has_agent_marker(item: pytest.Item) -> bool:
    """Check if a test item has any agent marker."""
    return any(
        item.get_closest_marker(name) is not None
        for name in MARKERS
    )
