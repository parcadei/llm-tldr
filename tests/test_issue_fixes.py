"""Regression tests for consolidated issue fixes.

Covers:
- #70 — TS arrow function declarations (export const fn = () => {}) are
  extracted by name via the variable_declarator parent.
- #37 — Daemon reads call_graph.json from .tldr/cache/call_graph.json
  (matches the path where _handle_warm writes it).
- #44 — search() caps per-match content length to keep daemon/MCP
  transport payloads bounded on minified / lock-file matches.
- #71/#60/#36 — semantic_search raises SemanticIndexNotReady when the
  index is missing, daemon surfaces a structured readiness error, and
  MCP _send_raw translates an empty daemon response into a structured
  error instead of a JSONDecodeError.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


# --- #70 -----------------------------------------------------------------


def _extract_ts(source: str, filename: str = "test.ts"):
    from tldr.hybrid_extractor import HybridExtractor

    tmp = Path(tempfile.mkdtemp())
    path = tmp / filename
    path.write_text(source)
    return HybridExtractor().extract(path)


def test_arrow_function_const_export_extracted():
    source = """
export const greet = (name: string): string => {
    return "hi " + name;
};
"""
    info = _extract_ts(source)
    names = [f.name for f in info.functions]
    assert "greet" in names, f"expected arrow-function 'greet' in {names}"


def test_arrow_function_plain_const_extracted():
    source = """
const multiply = (a: number, b: number): number => a * b;
"""
    info = _extract_ts(source)
    names = [f.name for f in info.functions]
    assert "multiply" in names, f"expected 'multiply' in {names}"


def test_mixed_arrow_and_function_declaration():
    source = """
function named(a: number): number {
    return a + 1;
}
export const arrow = (a: number): number => a * 2;
const anotherArrow = () => 3;
"""
    info = _extract_ts(source)
    names = {f.name for f in info.functions}
    assert {"named", "arrow", "anotherArrow"}.issubset(names), (
        f"missing expected functions in {names}"
    )


def test_nested_arrow_inside_object_not_named_by_variable_declarator():
    """Arrow functions inside object literals must not inherit the outer
    variable name — they should still pick up the pair's property name."""
    source = """
export const router = {
    handler: () => "ok",
};
"""
    info = _extract_ts(source)
    names = {f.name for f in info.functions}
    assert "handler" in names, f"expected 'handler' (pair) in {names}"
    assert "router" not in names, (
        f"'router' must not be used as function name — should be 'handler'. Got {names}"
    )


# --- #37 -----------------------------------------------------------------


def test_daemon_call_graph_read_path_matches_warm_write_path():
    """_ensure_call_graph_loaded reads from .tldr/cache/call_graph.json
    (where _handle_warm writes), not from .tldr/call_graph.json."""
    import inspect

    from tldr.daemon.core import TLDRDaemon

    src = inspect.getsource(TLDRDaemon._ensure_call_graph_loaded)
    assert '"cache"' in src, "_ensure_call_graph_loaded must look in cache/"
    assert '"call_graph.json"' in src


# --- #44 -----------------------------------------------------------------


def test_search_caps_long_content_lines():
    from tldr.api import search

    tmp = Path(tempfile.mkdtemp())
    # Single line ~10KB with the pattern near the start.
    long_line = "ASYNC_MARKER_" + ("x" * 10_000)
    (tmp / "lockfile.yaml").write_text(long_line + "\n")

    results = search("ASYNC_MARKER_", tmp, max_line_chars=500)
    assert len(results) == 1
    content = results[0]["content"]
    # 500 chars + one-character ellipsis.
    assert len(content) <= 501, f"content length {len(content)} exceeded cap"
    assert content.endswith("…")


def test_search_unlimited_when_max_line_chars_zero():
    from tldr.api import search

    tmp = Path(tempfile.mkdtemp())
    long_line = "NEEDLE_" + ("y" * 2_000)
    (tmp / "a.txt").write_text(long_line + "\n")

    results = search("NEEDLE_", tmp, max_line_chars=0)
    assert len(results) == 1
    assert results[0]["content"] == long_line


# --- #71/#60/#36 ----------------------------------------------------------


def test_semantic_search_raises_ready_exception_when_index_missing():
    from tldr.semantic import SemanticIndexNotReady, semantic_search

    tmp = Path(tempfile.mkdtemp())
    # Make it look like a project root so semantic picks this dir.
    (tmp / "pyproject.toml").write_text("")

    with pytest.raises(SemanticIndexNotReady):
        semantic_search(str(tmp), "some query", k=1)


def test_semantic_index_not_ready_is_filenotfound_subclass():
    """Callers that already catch FileNotFoundError still work."""
    from tldr.semantic import SemanticIndexNotReady

    assert issubclass(SemanticIndexNotReady, FileNotFoundError)


def test_mcp_send_raw_empty_response_returns_structured_error(monkeypatch):
    """When the daemon closes the socket without sending bytes, MCP should
    surface a structured error instead of JSONDecodeError."""
    import tldr.mcp_server as mcp_server

    class FakeSock:
        def connect(self, _):
            pass

        def sendall(self, _):
            pass

        def recv(self, _):
            return b""

        def close(self):
            pass

    monkeypatch.setattr(mcp_server, "_get_connection_info", lambda _: ("/tmp/x", None))
    monkeypatch.setattr(mcp_server.socket, "socket", lambda *a, **kw: FakeSock())

    result = mcp_server._send_raw(".", {"cmd": "ping"})
    assert result["status"] == "error"
    assert result.get("reason") == "daemon_empty_response"


def test_mcp_send_raw_non_json_response_returns_structured_error(monkeypatch):
    import tldr.mcp_server as mcp_server

    class FakeSock:
        def __init__(self):
            self._sent = False

        def connect(self, _):
            pass

        def sendall(self, _):
            pass

        def recv(self, _):
            if not self._sent:
                self._sent = True
                return b"not-json-at-all"
            return b""

        def close(self):
            pass

    monkeypatch.setattr(mcp_server, "_get_connection_info", lambda _: ("/tmp/x", None))
    monkeypatch.setattr(mcp_server.socket, "socket", lambda *a, **kw: FakeSock())

    result = mcp_server._send_raw(".", {"cmd": "ping"})
    assert result["status"] == "error"
    assert result.get("reason") == "daemon_invalid_response"
