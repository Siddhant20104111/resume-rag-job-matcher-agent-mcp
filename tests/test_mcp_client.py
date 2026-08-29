"""
tests/test_mcp_client.py
========================
Unit and integration tests for ResumeMCPClient (src/mcp_client.py).

Validates:
- MCP Client in 'in_process' mode (zero subprocess latency)
- MCP Client in 'stdio' mode (JSON-RPC 2.0 subprocess IPC)
- High-level domain convenience methods
- Resource reading through MCP client
- Error isolation and fault resilience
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

from src.mcp_client import get_mcp_client, MCPClient


# -----------------------------------------------------------------------------
# 1. In-Process MCP Client Tests
# -----------------------------------------------------------------------------

def test_client_in_process_init_and_tool_discovery():
    """Validates MCP client initialization and tool discovery in in_process mode."""
    client = get_mcp_client("in_process")
    assert client is not None
    tools = client.list_tools()
    assert len(tools) == 6
    tool_names = [t["name"] for t in tools]
    for expected in ["read_resume", "list_resumes", "search_resumes_fs", "extract_resume_metadata", "watch_directory", "batch_process"]:
        assert expected in tool_names


def test_client_in_process_read_resume():
    """Validates high-level read_resume method via MCP client."""
    client = get_mcp_client("in_process")
    res = client.read_resume("data/selected_resumes/Python Developer/103.pdf")
    assert res.get("success") is True
    assert "Python" in res.get("text", "") or "developer" in res.get("text", "").lower()
    assert res.get("character_count", 0) > 0


def test_client_in_process_list_resumes():
    """Validates list_resumes convenience method via MCP client."""
    client = get_mcp_client("in_process")
    res = client.list_resumes()
    assert res.get("success") is True
    assert res.get("total_count", 0) >= 50
    assert "files" in res


def test_client_in_process_search_resumes_fs():
    """Validates filesystem search convenience method via MCP client."""
    client = get_mcp_client("in_process")
    res = client.search_resumes_fs(query="FastAPI", max_results=3)
    assert res.get("success") is True
    assert "results" in res


def test_client_in_process_batch_process():
    """Validates batch processing convenience method via MCP client."""
    client = get_mcp_client("in_process")
    res = client.batch_process(directory="data/selected_resumes/Python Developer", max_files=2)
    assert res.get("success") is True
    assert res.get("batch_summary", {}).get("successful") == 2


def test_client_in_process_watch_directory():
    """Validates watch_directory convenience method via MCP client."""
    client = get_mcp_client("in_process")
    res = client.watch_directory(action="status")
    assert res.get("success") is True
    assert "watcher_status" in res


def test_client_in_process_read_resources():
    """Validates reading catalog and resume content resources via MCP client."""
    client = get_mcp_client("in_process")
    
    # 1. Catalog resource
    catalog_text = client.read_resource("resume://catalog")
    assert catalog_text is not None
    catalog_data = json.loads(catalog_text)
    assert catalog_data.get("total_count", 0) >= 50

    # 2. Individual resume resource
    resume_text = client.read_resource("resume://Python Developer/103.pdf")
    assert resume_text is not None
    assert len(resume_text) > 50


def test_client_in_process_unknown_tool():
    """Validates error isolation when calling an unknown tool on MCP client."""
    client = get_mcp_client("in_process")
    res = client.call_tool("non_existent_tool", {})
    assert res.get("success") is False
    assert "not found" in res.get("error", "").lower()


# -----------------------------------------------------------------------------
# 2. Stdio Subprocess MCP Client Tests
# -----------------------------------------------------------------------------

def test_client_stdio_mode_lifecycle():
    """Validates stdio subprocess client instantiation, handshake, and tool listing."""
    client = MCPClient(mode="stdio")
    try:
        tools = client.list_tools()
        assert len(tools) == 6
        tool_names = [t["name"] for t in tools]
        assert "read_resume" in tool_names
        assert "batch_process" in tool_names

        # Execute read_resume over stdio pipe
        res = client.read_resume("data/selected_resumes/Python Developer/103.pdf")
        assert res.get("success") is True
        assert res.get("character_count", 0) > 0
    finally:
        client.close()
