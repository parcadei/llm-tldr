"""Tests for daemon startup and lock management."""

import os
import tempfile
from pathlib import Path

import pytest


class TestIsProcessAlive:
    """Tests for process alive detection."""

    def test_is_process_alive_current_process(self):
        """Should return True for current process PID."""
        from tldr.daemon.startup import is_process_alive

        result = is_process_alive(os.getpid())
        assert result is True, f"Current process {os.getpid()} should be alive"

    def test_is_process_alive_nonexistent_pid(self):
        """Should return False for non-existent PID."""
        from tldr.daemon.startup import is_process_alive

        # Use a very high PID that likely doesn't exist
        fake_pid = 999999999
        result = is_process_alive(fake_pid)
        assert result is False, f"PID {fake_pid} should not be alive"

    def test_is_process_alive_zero_pid(self):
        """Should return False for invalid PID 0."""
        from tldr.daemon.startup import is_process_alive

        result = is_process_alive(0)
        assert result is False, "PID 0 should not be considered alive"
