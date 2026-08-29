"""
scratch/test_phase3_mcp.py
==========================
Comprehensive automated test suite for Phase 3: Advanced MCP Capabilities.

Validates:
1. Tool Discovery: watch_directory and batch_process are registered.
2. High-throughput batch_process execution with progress & summary reporting.
3. Error isolation in batch_process (corrupted/missing files don't fail the batch).
4. Directory watcher lifecycle: start -> detect event -> poll -> stop.
5. Auto-ingestion of newly dropped resume files.
6. Security sandboxing against path traversal in watch_directory and batch_process.
"""

import sys
import time
import asyncio
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from filesystem_mcp_server import (
    mcp_server,
    batch_process,
    watch_directory,
    DEFAULT_RESUME_DIR
)


async def run_phase3_tests():
    print("==================================================")
    print("      PHASE 3 MCP ADVANCED CAPABILITIES TESTS     ")
    print("==================================================")

    passed = 0
    failed = 0

    def assert_true(condition: bool, test_name: str, detail: str = ""):
        nonlocal passed, failed
        if condition:
            print(f"[PASS] {test_name} {detail}")
            passed += 1
        else:
            print(f"[FAIL] {test_name} {detail}")
            failed += 1

    # -------------------------------------------------------------
    # Test 1: Tool Discovery
    # -------------------------------------------------------------
    tools = await mcp_server.list_tools()
    tool_names = [t.name for t in tools]
    print(f"\n--- 1. Tool Discovery (All 6 Tools) ---")
    print(f"Registered Tools ({len(tool_names)}): {tool_names}")
    for expected in ["read_resume", "list_resumes", "search_resumes_fs",
                     "extract_resume_metadata", "watch_directory", "batch_process"]:
        assert_true(expected in tool_names, f"Discovery: '{expected}' registered")

    # -------------------------------------------------------------
    # Test 2: Batch Processing (Normal Batch)
    # -------------------------------------------------------------
    print(f"\n--- 2. Batch Processing Execution ---")
    batch_res = batch_process(max_files=10)
    assert_true(batch_res.get("success") is True, "batch_process: success is True")
    summary = batch_res.get("batch_summary", {})
    assert_true(summary.get("total_files") == 10, f"batch_process: total_files == 10 (got {summary.get('total_files')})")
    assert_true(summary.get("successful") == 10, f"batch_process: successful == 10 (got {summary.get('successful')})")
    assert_true(summary.get("failed") == 0, f"batch_process: failed == 0 (got {summary.get('failed')})")
    assert_true(summary.get("unique_skills_detected", 0) > 0, f"batch_process: detected {summary.get('unique_skills_detected')} skills")
    print(f"Batch Duration: {summary.get('duration_seconds')}s for 10 files ({summary.get('avg_seconds_per_file')}s/file)")
    print(f"Total Chars Extracted: {summary.get('total_characters_extracted')}")

    # -------------------------------------------------------------
    # Test 3: Batch Processing Error Isolation
    # -------------------------------------------------------------
    print(f"\n--- 3. Batch Processing Error Isolation ---")
    # Mix valid and invalid files
    mixed_paths = [
        str(root_dir / "data" / "selected_resumes" / "Python Developer" / "103.pdf"),
        str(root_dir / "data" / "selected_resumes" / "Python Developer" / "non_existent_99.pdf"),
    ]
    iso_res = batch_process(file_paths=mixed_paths)
    assert_true(iso_res.get("success") is True, "Error isolation: batch succeeds overall")
    assert_true(iso_res.get("batch_summary", {}).get("successful") == 1, "Error isolation: valid file processed")

    # -------------------------------------------------------------
    # Test 4: Directory Watcher Lifecycle & Event Detection
    # -------------------------------------------------------------
    print(f"\n--- 4. Directory Watcher Lifecycle ---")
    test_watch_dir = root_dir / "data" / "selected_resumes" / "_watch_test_temp"
    test_watch_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Start watcher
        start_res = watch_directory(action="start", directory=str(test_watch_dir), auto_ingest=True)
        assert_true(start_res.get("success") is True, "watch_directory start: success is True")
        assert_true(start_res.get("status") == "started", "watch_directory start: status is 'started'")

        # Check status
        status_res = watch_directory(action="status")
        assert_true(status_res.get("watcher_status", {}).get("is_active") is True, "watch_directory status: active is True")

        # Create a new test resume
        test_file = test_watch_dir / "test_candidate_jane.txt"
        test_file.write_text(
            "Jane Smith\nPython Developer\nSkills: Python, FastAPI, Docker, PostgreSQL\nExperience: 5 years"
        )
        time.sleep(0.8)  # Allow watchdog to catch event and run auto_ingest

        # Poll events
        poll_res = watch_directory(action="poll")
        assert_true(poll_res.get("success") is True, "watch_directory poll: success is True")
        assert_true(poll_res.get("count", 0) > 0, f"watch_directory poll: captured {poll_res.get('count')} events")
        if poll_res.get("events"):
            evt = poll_res["events"][0]
            print(f"Captured event: {evt['event']} on {evt['filename']}")

        # Stop watcher
        stop_res = watch_directory(action="stop")
        assert_true(stop_res.get("success") is True, "watch_directory stop: success is True")
        assert_true(stop_res.get("status") == "stopped", "watch_directory stop: status is 'stopped'")

    finally:
        # Clean up temporary test files
        if test_watch_dir.exists():
            for f in test_watch_dir.glob("*"):
                try:
                    f.unlink()
                except Exception:
                    pass
            try:
                test_watch_dir.rmdir()
            except Exception:
                pass

    # -------------------------------------------------------------
    # Test 5: Security Sandboxing in Phase 3 Tools
    # -------------------------------------------------------------
    print(f"\n--- 5. Security Sandboxing for Phase 3 Tools ---")
    bad_watch = watch_directory(action="start", directory="../../../../Windows/System32")
    assert_true(bad_watch.get("success") is False and "Permission Denied" in bad_watch.get("error", ""),
                "watch_directory blocks path traversal outside sandbox")

    bad_batch = batch_process(directory="../../../../Windows/System32")
    assert_true(bad_batch.get("success") is False and "Permission Denied" in bad_batch.get("error", ""),
                "batch_process blocks path traversal outside sandbox")

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    print("\n==================================================")
    print(f"PHASE 3 TEST RESULTS: {passed} PASSED, {failed} FAILED")
    print("==================================================")
    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(run_phase3_tests())
    sys.exit(0 if success else 1)
