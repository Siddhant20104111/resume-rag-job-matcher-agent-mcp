"""
tests/test_mcp_server.py
========================
Unit tests for Core Filesystem MCP Server (filesystem_mcp_server.py).

Tests:
- Core MCP Tools: read_resume, list_resumes, search_resumes_fs, extract_resume_metadata
- Advanced Capabilities: watch_directory, batch_process
- MCP Resources: resume://catalog, resume://{category}/{filename}
- Security Sandboxing: Path traversal defense (relative ../, absolute paths, bad extensions)
- Error boundaries & Graceful fallbacks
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


# -----------------------------------------------------------------------------
# 1. MCP Tools Unit Tests
# -----------------------------------------------------------------------------

def test_tool_read_resume_success():
    """Validates reading an existing resume PDF file within the sandbox."""
    test_pdf = "data/selected_resumes/Python Developer/103.pdf"
    result = srv.read_resume(test_pdf)
    assert result.get("success") is True, f"Failed reading resume: {result.get('error')}"
    assert "Python" in result.get("text", "") or "developer" in result.get("text", "").lower()
    assert result.get("character_count", 0) > 0
    assert result.get("filename") == "103.pdf"
    assert result.get("category") == "Python Developer"


def test_tool_read_resume_missing_file():
    """Validates error response when reading a non-existent file within sandbox."""
    res = srv.read_resume("data/selected_resumes/Python Developer/non_existent_file.pdf")
    assert res.get("success") is False
    assert "not found" in res.get("error", "").lower()


def test_tool_read_resume_invalid_extension(tmp_path):
    """Validates error response when requesting an unsupported file extension."""
    dummy_exe = PROJECT_ROOT / "data" / "selected_resumes" / "test_malicious.exe"
    try:
        dummy_exe.write_text("dummy payload")
        res = srv.read_resume(str(dummy_exe))
        assert res.get("success") is False
        assert "unsupported" in res.get("error", "").lower()
    finally:
        if dummy_exe.exists():
            dummy_exe.unlink()


def test_tool_list_resumes_default():
    """Validates discoverability across default allowed directories."""
    result = srv.list_resumes()
    assert result.get("success") is True
    assert result.get("total_count", 0) >= 50
    assert "files" in result
    assert len(result.get("files", [])) >= 50


def test_tool_list_resumes_category_filter():
    """Validates listing files within a specific subfolder."""
    result = srv.list_resumes(directory="data/selected_resumes/Python Developer")
    assert result.get("success") is True
    assert result.get("total_count", 0) >= 5
    assert len(result.get("files", [])) >= 5


def test_tool_search_resumes_fs():
    """Validates keyword search over resumes stored on disk."""
    result = srv.search_resumes_fs(query="Python", max_results=5)
    assert result.get("success") is True
    assert result.get("total_matches", 0) > 0
    results = result.get("results", [])
    assert len(results) <= 5
    for m in results:
        assert m.get("match_count", 0) > 0
        assert "snippet" in m


def test_tool_extract_resume_metadata():
    """Validates structured extraction of candidate metadata from a resume."""
    test_pdf = "data/selected_resumes/Python Developer/103.pdf"
    result = srv.extract_resume_metadata(test_pdf)
    assert result.get("success") is True
    meta = result.get("metadata", {})
    assert "skills" in meta
    assert isinstance(meta.get("skills"), list)
    assert "total_years_experience" in meta
    assert "highest_education" in meta


# -----------------------------------------------------------------------------
# 2. Advanced Capabilities Unit Tests
# -----------------------------------------------------------------------------

def test_tool_watch_directory_lifecycle():
    """Validates the full lifecycle (status, start, poll, stop) of directory watching."""
    # 1. Status query
    st = srv.watch_directory(action="status")
    assert st.get("success") is True
    assert "watcher_status" in st

    # 2. Start watcher
    start_res = srv.watch_directory(action="start", directory="data/selected_resumes/Python Developer")
    assert start_res.get("success") is True
    assert "started" in start_res.get("message", "").lower()

    # 3. Poll events (should return empty or populated list safely)
    poll_res = srv.watch_directory(action="poll")
    assert poll_res.get("success") is True
    assert isinstance(poll_res.get("events"), list)

    # 4. Stop watcher
    stop_res = srv.watch_directory(action="stop")
    assert stop_res.get("success") is True
    assert "stopped" in stop_res.get("message", "").lower()


def test_tool_batch_process():
    """Validates batch resume processing with error isolation and aggregated statistics."""
    res = srv.batch_process(directory="data/selected_resumes/Python Developer", max_files=3)
    assert res.get("success") is True
    summary = res.get("batch_summary", {})
    assert summary.get("total_files") == 3
    assert summary.get("successful") == 3
    assert summary.get("failed") == 0
    assert summary.get("total_characters_extracted") > 0
    assert len(res.get("results", [])) == 3


# -----------------------------------------------------------------------------
# 3. MCP Resources Unit Tests
# -----------------------------------------------------------------------------

def test_resource_catalog():
    """Validates reading the static resume://catalog JSON resource."""
    catalog_str = srv.get_resume_catalog()
    assert catalog_str is not None
    data = json.loads(catalog_str)
    assert data.get("total_count", 0) >= 50
    assert "files" in data


def test_resource_resume_content():
    """Validates reading individual resume content via parameterized URI template."""
    content = srv.get_resume_content("Python Developer", "103.pdf")
    assert content is not None
    assert len(content) > 50
    assert "Python" in content or "developer" in content.lower()


# -----------------------------------------------------------------------------
# 4. Security Sandboxing Unit Tests
# -----------------------------------------------------------------------------

def test_security_path_traversal_relative_parent():
    """Verifies that relative path traversal (../) attempts are rejected."""
    malicious_path = "data/selected_resumes/../../windows/win.ini"
    res = srv.read_resume(malicious_path)
    assert res.get("success") is False
    assert "Permission denied" in res.get("error", "") or "Access denied" in res.get("error", "")


def test_security_path_traversal_absolute_system():
    """Verifies that absolute paths outside allowed directories are rejected."""
    malicious_path = r"C:\Windows\System32\drivers\etc\hosts"
    res = srv.read_resume(malicious_path)
    assert res.get("success") is False
    assert "Access denied" in res.get("error", "") or "outside allowed" in res.get("error", "")
