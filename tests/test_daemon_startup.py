"""Tests for daemon startup and lock management."""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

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


class TestCleanupZombieLock:
    """Tests for zombie lock cleanup."""

    def test_cleanup_removes_stale_lock_when_pid_file_missing(self, tmp_path):
        """Should remove lock file when PID file doesn't exist but lock exists."""
        from tldr.daemon.startup import cleanup_zombie_lock

        project = tmp_path / "test_project"
        project.mkdir()

        # Create lock file only (no pid file)
        lock_path = tmp_path / "tldr-test.lock"
        lock_path.write_text("")

        with patch("tldr.daemon.startup._get_lock_path", return_value=lock_path):
            with patch(
                "tldr.daemon.startup._get_pid_path",
                return_value=tmp_path / "tldr-test.pid",
            ):
                with patch("tldr.daemon.startup.is_process_alive", return_value=False):
                    cleanup_zombie_lock(project)

        assert not lock_path.exists(), "Lock file should be removed"

    def test_cleanup_removes_lock_when_process_dead(self, tmp_path):
        """Should remove lock and pid files when process is not alive."""
        from tldr.daemon.startup import cleanup_zombie_lock

        project = tmp_path / "test_project"
        project.mkdir()

        lock_path = tmp_path / "tldr-test.lock"
        pid_path = tmp_path / "tldr-test.pid"
        lock_path.write_text("lock")  # Must have content for r+ mode
        pid_path.write_text("999999")  # Non-existent process

        with patch("tldr.daemon.startup._get_lock_path", return_value=lock_path):
            with patch("tldr.daemon.startup._get_pid_path", return_value=pid_path):
                with patch("tldr.daemon.startup.is_process_alive", return_value=False):
                    cleanup_zombie_lock(project)

        assert not lock_path.exists(), "Lock file should be removed"
        assert not pid_path.exists(), "PID file should be removed"

    def test_cleanup_keeps_lock_when_process_alive(self, tmp_path):
        """Should keep lock file when process is alive."""
        from tldr.daemon.startup import cleanup_zombie_lock

        project = tmp_path / "test_project"
        project.mkdir()

        lock_path = tmp_path / "tldr-test.lock"
        pid_path = tmp_path / "tldr-test.pid"
        lock_path.write_text("")
        pid_path.write_text(str(os.getpid()))

        with patch("tldr.daemon.startup._get_lock_path", return_value=lock_path):
            with patch("tldr.daemon.startup._get_pid_path", return_value=pid_path):
                with patch("tldr.daemon.startup.is_process_alive", return_value=True):
                    cleanup_zombie_lock(project)

        assert lock_path.exists(), "Lock file should be kept when process alive"

    def test_cleanup_no_op_when_no_lock_file(self, tmp_path):
        """Should do nothing when no lock file exists."""
        from tldr.daemon.startup import cleanup_zombie_lock

        project = tmp_path / "test_project"
        project.mkdir()

        with patch(
            "tldr.daemon.startup._get_lock_path",
            return_value=tmp_path / "nonexistent.lock",
        ):
            cleanup_zombie_lock(project)  # Should not raise
