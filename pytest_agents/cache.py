"""LLM response cache for fast test reruns.

Uses SQLite to cache LLM responses keyed by (model, input_hash).
Same input + same model = cached response. Configurable TTL.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


DEFAULT_CACHE_DIR = ".pytest-agents"
DEFAULT_CACHE_DB = "cache.db"
DEFAULT_TTL = 86400  # 24 hours


class LLMCache:
    """SQLite-backed cache for LLM responses."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        ttl: int = DEFAULT_TTL,
    ):
        if cache_dir is None:
            cache_dir = Path(DEFAULT_CACHE_DIR)
        else:
            cache_dir = Path(cache_dir)

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = cache_dir / DEFAULT_CACHE_DB
        self.ttl = ttl
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

        # Stats
        self.hits = 0
        self.misses = 0

    def _init_db(self) -> None:
        """Initialize the SQLite database and create tables if needed."""
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                response TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def _hash_input(input_data: Any) -> str:
        """Create a stable hash of the input data."""
        if isinstance(input_data, str):
            data = input_data
        else:
            data = json.dumps(input_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @staticmethod
    def _make_key(model: str, input_hash: str) -> str:
        """Create a cache key from model and input hash."""
        return f"{model}:{input_hash}"

    def get(self, model: str, input_data: Any) -> Optional[dict]:
        """Look up a cached response.

        Args:
            model: The model name.
            input_data: The input data (string or dict).

        Returns:
            The cached response dict, or None if not found/expired.
        """
        input_hash = self._hash_input(input_data)
        key = self._make_key(model, input_hash)
        now = time.time()

        cursor = self._conn.execute(
            "SELECT response, created_at FROM cache WHERE key = ?",
            (key,),
        )
        row = cursor.fetchone()

        if row is None:
            self.misses += 1
            return None

        response_json, created_at = row
        if now - created_at > self.ttl:
            # Expired
            self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            self._conn.commit()
            self.misses += 1
            return None

        self.hits += 1
        return json.loads(response_json)

    def put(self, model: str, input_data: Any, response: dict) -> None:
        """Store a response in the cache.

        Args:
            model: The model name.
            input_data: The input data (string or dict).
            response: The response data to cache.
        """
        input_hash = self._hash_input(input_data)
        key = self._make_key(model, input_hash)
        response_json = json.dumps(response, ensure_ascii=False)
        now = time.time()

        self._conn.execute(
            """
            INSERT OR REPLACE INTO cache (key, model, input_hash, response, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key, model, input_hash, response_json, now),
        )
        self._conn.commit()

    def clear(self) -> int:
        """Clear all cached entries.

        Returns:
            Number of entries removed.
        """
        cursor = self._conn.execute("SELECT COUNT(*) FROM cache")
        count = cursor.fetchone()[0]
        self._conn.execute("DELETE FROM cache")
        self._conn.commit()
        return count

    def purge_expired(self) -> int:
        """Remove all expired entries.

        Returns:
            Number of entries removed.
        """
        now = time.time()
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM cache WHERE ? - created_at > ?",
            (now, self.ttl),
        )
        count = cursor.fetchone()[0]
        self._conn.execute(
            "DELETE FROM cache WHERE ? - created_at > ?",
            (now, self.ttl),
        )
        self._conn.commit()
        return count

    @property
    def size(self) -> int:
        """Number of entries in the cache."""
        cursor = self._conn.execute("SELECT COUNT(*) FROM cache")
        return cursor.fetchone()[0]

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as a percentage."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return (self.hits / total) * 100.0

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "LLMCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
