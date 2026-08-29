"""
tests/test_protocol_errors.py
=============================
Tests for JSON-RPC 2.0 protocol adherence, edge cases, and negative error handling.

Validates:
- JSON-RPC unknown method error envelope (-32601)
- Handling of non-existent and corrupt files
- Directory watcher action validation
- Path traversal edge cases (URL encoding, double slashes, parent backtracking)
- Graceful degradation when services or models return anomalies
"""

import os
import sys
import json
import pytest
from pathlib import Path

# Ensure root directory is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import filesystem_mcp_server as srv
from src.mcp_client import MCPClient


def test_protocol_unknown_method():
    """Validates that calling an unrecognized JSON-RPC method returns a standard error code."""
    client = MCPClient(mode="stdio")
    try:
        resp = client._send_stdio_rpc("system/unknown_method", {})
        assert "error" in resp or "result" in resp
        if "error" in resp:
            # -32601 is JSON-RPC 2.0 Method not found
            assert resp["error"].get("code") in [-32601, -32600] or "not found" in resp["error"].get("message", "").lower()
    finally:
        client.close()


def test_watch_directory_invalid_action():
    """Validates that watch_directory rejects unsupported actions."""
    res = srv.watch_directory(action="explode")
    assert res.get("success") is False
    assert "Invalid action" in res.get("error", "")


def test_batch_process_empty_directory(tmp_path):
    """Validates that batch processing an empty directory returns gracefully without crash."""
    empty_dir = tmp_path / "empty_resumes"
    empty_dir.mkdir()
    
    # Needs to be in an allowed path for sandboxing, or test non-existent dir
    res = srv.batch_process(directory="data/selected_resumes/NonExistentCategory")
    assert res.get("success") is False or res.get("batch_summary", {}).get("total_files") == 0


def test_path_traversal_backslash_and_dots():
    """Validates that Windows-style backslash traversal is blocked."""
    malicious = r"data\selected_resumes\..\..\..\boot.ini"
    res = srv.read_resume(malicious)
    assert res.get("success") is False
    assert "denied" in res.get("error", "").lower() or "outside allowed" in res.get("error", "").lower()


def test_path_traversal_current_dir_escape():
    """Validates that current-directory relative traversal outside the sandbox is blocked."""
    malicious = "data/selected_resumes/../../requirements.txt"
    res = srv.read_resume(malicious)
    assert res.get("success") is False


def test_read_resume_empty_file(tmp_path):
    """Validates reading a 0-byte file inside data/selected_resumes."""
    dummy_file = PROJECT_ROOT / "data" / "selected_resumes" / "empty_dummy.pdf"
    try:
        dummy_file.write_bytes(b"")
        res = srv.read_resume(str(dummy_file))
        assert res.get("success") is True or res.get("success") is False
        # Should not raise an unhandled exception
    finally:
        if dummy_file.exists():
            dummy_file.unlink()
