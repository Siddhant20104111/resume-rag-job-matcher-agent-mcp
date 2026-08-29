"""
scratch/test_phase2_mcp.py
==========================
Comprehensive automated test suite for Phase 2: Core Filesystem MCP Server.

Validates:
1. MCP Server instance and registration.
2. Tool discovery (tools/list).
3. Resource discovery (resources/list and resource templates).
4. Safe resume listing (list_resumes).
5. Safe resume reading (read_resume).
6. Filesystem keyword search (search_resumes_fs).
7. Structured metadata extraction (extract_resume_metadata).
8. Direct resource retrieval (read_resource).
9. Security sandboxing & path traversal rejection.
10. Proper error handling for invalid files and unsupported formats.
"""

import sys
import asyncio
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from filesystem_mcp_server import (
    mcp_server,
    validate_safe_path,
    read_resume,
    list_resumes,
    search_resumes_fs,
    extract_resume_metadata,
    ALLOWED_DIRECTORIES,
)


async def run_tests():
    print("==================================================")
    print("      PHASE 2 MCP SERVER FUNCTIONALITY TESTS      ")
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
    print(f"\n--- 1. Tool Discovery ---")
    print(f"Registered Tools: {tool_names}")
    assert_true("read_resume" in tool_names, "Tool Discovery: read_resume registered")
    assert_true("list_resumes" in tool_names, "Tool Discovery: list_resumes registered")
    assert_true("search_resumes_fs" in tool_names, "Tool Discovery: search_resumes_fs registered")
    assert_true("extract_resume_metadata" in tool_names, "Tool Discovery: extract_resume_metadata registered")

    # -------------------------------------------------------------
    # Test 2: Resource Discovery
    # -------------------------------------------------------------
    templates = await mcp_server.list_resource_templates()
    template_uris = [t.uri_template for t in templates]
    print(f"\n--- 2. Resource Template Discovery ---")
    print(f"Registered Resource Templates: {template_uris}")
    assert_true(
        any("resume://{category}/{filename}" in u for u in template_uris),
        "Resource Discovery: resume://{category}/{filename} template registered"
    )

    # -------------------------------------------------------------
    # Test 3: List Resumes Tool
    # -------------------------------------------------------------
    print(f"\n--- 3. Tool Invocation: list_resumes ---")
    list_result = list_resumes()
    assert_true(list_result.get("success") is True, "list_resumes: success is True")
    assert_true(list_result.get("total_count", 0) > 0, f"list_resumes: found {list_result.get('total_count')} files")
    sample_file = list_result["files"][0] if list_result.get("files") else None
    print(f"Sample discovered file: {sample_file['filename'] if sample_file else 'None'}")

    # -------------------------------------------------------------
    # Test 4: Read Resume Tool
    # -------------------------------------------------------------
    print(f"\n--- 4. Tool Invocation: read_resume ---")
    if sample_file:
        read_res = read_resume(sample_file["path"])
        assert_true(read_res.get("success") is True, f"read_resume: successfully read {sample_file['filename']}")
        assert_true(read_res.get("character_count", 0) > 50, "read_resume: character count > 50")
        assert_true("metadata" in read_res, "read_resume: contains metadata dict")
        print(f"Read excerpt: {read_res.get('text', '')[:120]}...")
    else:
        assert_true(False, "read_resume: no sample file to read")

    # -------------------------------------------------------------
    # Test 5: Search Resumes Filesystem Tool
    # -------------------------------------------------------------
    print(f"\n--- 5. Tool Invocation: search_resumes_fs ---")
    search_res = search_resumes_fs("management experience", max_results=3)
    assert_true(search_res.get("success") is True, "search_resumes_fs: success is True")
    assert_true(search_res.get("total_matches", 0) > 0, f"search_resumes_fs: found {search_res.get('total_matches')} matches")
    if search_res.get("results"):
        top_match = search_res["results"][0]
        print(f"Top match: {top_match['filename']} (Hits: {top_match['match_count']})")
        print(f"Snippet: {top_match['snippet'][:120]}...")

    # -------------------------------------------------------------
    # Test 6: Extract Resume Metadata Tool
    # -------------------------------------------------------------
    print(f"\n--- 6. Tool Invocation: extract_resume_metadata ---")
    if sample_file:
        meta_res = extract_resume_metadata(sample_file["path"])
        assert_true(meta_res.get("success") is True, "extract_resume_metadata: success is True")
        meta = meta_res.get("metadata", {})
        assert_true("candidate_name" in meta, "extract_resume_metadata: candidate_name extracted")
        assert_true("skills" in meta, "extract_resume_metadata: skills list extracted")
        print(f"Candidate: {meta.get('candidate_name')}, Skills count: {len(meta.get('skills', []))}")

    # -------------------------------------------------------------
    # Test 7: Direct Resource Read via MCP Server
    # -------------------------------------------------------------
    print(f"\n--- 7. Resource Access via read_resource ---")
    if sample_file:
        category = sample_file["category"]
        filename = sample_file["filename"]
        resource_uri = f"resume://{category}/{filename}"
        try:
            res_content = await mcp_server.read_resource(resource_uri)
            assert_true(len(res_content) > 0, f"read_resource: retrieved content for {resource_uri}")
            print(f"Resource URI: {resource_uri} -> Length: {len(res_content[0].content)} chars")
        except Exception as exc:
            assert_true(False, f"read_resource failed for {resource_uri}: {exc}")

    # -------------------------------------------------------------
    # Test 8: Security & Sandboxing (Path Traversal Prevention)
    # -------------------------------------------------------------
    print(f"\n--- 8. Security & Path Traversal Validation ---")
    traversal_paths = [
        "../../../../Windows/System32/cmd.exe",
        "../../../../etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "../.env",
    ]

    for bad_path in traversal_paths:
        try:
            validate_safe_path(bad_path, must_exist=False)
            assert_true(False, f"Security: Failed to block traversal path: {bad_path}")
        except PermissionError:
            assert_true(True, f"Security: Successfully blocked traversal attack: '{bad_path}'")

    # Verify tool response when path traversal is attempted
    bad_read = read_resume("../../../../Windows/System32/notepad.exe")
    assert_true(
        bad_read.get("success") is False and "Permission Denied" in bad_read.get("error", ""),
        "read_resume tool safely returns permission error on traversal attempt"
    )

    # -------------------------------------------------------------
    # Test 9: Error Handling for Non-existent and Unsupported Files
    # -------------------------------------------------------------
    print(f"\n--- 9. Error Handling Tests ---")
    not_found_res = read_resume("data/selected_resumes/non_existent_file_999.pdf")
    assert_true(
        not_found_res.get("success") is False and "File Not Found" in not_found_res.get("error", ""),
        "read_resume returns proper File Not Found error"
    )

    empty_query_res = search_resumes_fs("")
    assert_true(
        empty_query_res.get("success") is False and "Query cannot be empty" in empty_query_res.get("error", ""),
        "search_resumes_fs validates empty query"
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    print("\n==================================================")
    print(f"PHASE 2 TEST RESULTS: {passed} PASSED, {failed} FAILED")
    print("==================================================")
    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(run_tests())
    sys.exit(0 if success else 1)
