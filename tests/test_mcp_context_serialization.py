"""Regression tests for MCP context response serialization."""

import json
from pathlib import Path

from tldr.daemon.cached_queries import cached_context
from tldr.salsa import SalsaDB


def test_cached_context_returns_json_serializable_result(tmp_path: Path):
    """cached_context should return JSON-safe payloads for daemon transport."""
    source = """\
def helper() -> int:
    return 1


def main() -> int:
    return helper()
"""
    (tmp_path / "app.py").write_text(source)

    db = SalsaDB()
    # Call query function directly to avoid ambiguity about SalsaDB.query arg binding.
    result = cached_context(db, str(tmp_path), "main", "python", 1)

    assert result["status"] == "ok"
    assert isinstance(result["result"], str)
    assert "Code Context" in result["result"]

    # Regression guard: daemon serializes responses via json.dumps().
    json.dumps(result)
