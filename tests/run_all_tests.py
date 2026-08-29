"""
tests/run_all_tests.py
======================
Comprehensive Test Runner for Phase 6 (Unit + Integration + Error Handling).

Executes:
1. tests/test_mcp_server.py (MCP Tools, Resources & Security Sandboxing)
2. tests/test_mcp_client.py (ResumeMCPClient in-process & stdio modes)
3. tests/test_agent_mcp_integration.py (LangGraph StateGraph & Node Routing)
4. tests/test_protocol_errors.py (Protocol validation & Error handling)

Prints a structured test execution matrix and exit code.
"""

import sys
import time
import pytest
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_comprehensive_test_suite():
    print("\n" + "=" * 70)
    print("      MCP RESUME RAG AGENT — COMPREHENSIVE TEST SUITE (PHASE 6)")
    print("=" * 70)
    print(f"Python Executable : {sys.executable}")
    print(f"Project Root Path : {PROJECT_ROOT}")
    print("=" * 70 + "\n")

    test_files = [
        "tests/test_mcp_server.py",
        "tests/test_mcp_client.py",
        "tests/test_agent_mcp_integration.py",
        "tests/test_protocol_errors.py"
    ]

    total_start = time.time()
    exit_code = pytest.main(["-v", "-s", *test_files])
    duration = time.time() - total_start

    print("\n" + "=" * 70)
    if exit_code == 0:
        print(f"🎉 ALL TEST SUITES PASSED in {duration:.2f}s!")
    else:
        print(f"❌ TEST SUITE FAILED with exit code {exit_code} in {duration:.2f}s.")
    print("=" * 70 + "\n")

    return exit_code


if __name__ == "__main__":
    sys.exit(run_comprehensive_test_suite())
