"""
scratch/test_phase4_protocol.py
===============================
Comprehensive automated test suite for Phase 4: Resource Discovery & JSON-RPC 2.0
Protocol Verification over Standard I/O (stdio).

Verifies the complete MCP JSON-RPC 2.0 lifecycle:
1. Handshake & Capability Negotiation ('initialize').
2. Client initialized notification ('notifications/initialized').
3. Dynamic Tool Discovery ('tools/list') and JSON Schema validation.
4. Static Resource Discovery ('resources/list').
5. Dynamic Resource Template Discovery ('resources/templates/list').
6. Direct Resource Retrieval ('resources/read') for both static and template URIs.
7. Remote Tool Invocation ('tools/call') with parameter validation.
8. JSON-RPC 2.0 Error Envelope handling (Method Not Found -32601 and validation errors).
"""

import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, Any

root_dir = Path(__file__).parent.parent
python_exe = root_dir / "venv_mcp" / "Scripts" / "python.exe"
server_py = root_dir / "filesystem_mcp_server.py"


def run_protocol_verification():
    print("==================================================")
    print("      PHASE 4 MCP JSON-RPC 2.0 PROTOCOL TESTS     ")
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

    # Start the MCP server process with piped stdio
    proc = subprocess.Popen(
        [str(python_exe), str(server_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1
    )

    request_id = 0

    def send_request(method: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        nonlocal request_id
        request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params if params is not None else {}
        }
        line = json.dumps(payload) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()

        # Read JSON-RPC response from stdout
        resp_line = proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("Empty response received from MCP server process.")
        return json.loads(resp_line.strip())

    def send_notification(method: str, params: Dict[str, Any] = None):
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params if params is not None else {}
        }
        line = json.dumps(payload) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()

    try:
        # -------------------------------------------------------------
        # Test 1: Handshake & Capability Negotiation (initialize)
        # -------------------------------------------------------------
        print("\n--- 1. Handshake & Capability Negotiation ('initialize') ---")
        init_resp = send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "langgraph-recruiter-test-client",
                "version": "1.0.0"
            }
        })
        assert_true(init_resp.get("jsonrpc") == "2.0", "Initialize: jsonrpc is '2.0'")
        assert_true("result" in init_resp, "Initialize: response contains 'result'")
        result = init_resp.get("result", {})
        assert_true("protocolVersion" in result, f"Initialize: negotiated protocolVersion '{result.get('protocolVersion')}'")
        assert_true("serverInfo" in result, f"Initialize: serverInfo returned ({result.get('serverInfo', {}).get('name')})")
        assert_true("capabilities" in result, "Initialize: server capabilities declared")

        # -------------------------------------------------------------
        # Test 2: Initialized Notification
        # -------------------------------------------------------------
        print("\n--- 2. Client Initialized Notification ---")
        send_notification("notifications/initialized")
        assert_true(True, "Notification: 'notifications/initialized' sent successfully")

        # -------------------------------------------------------------
        # Test 3: Tool Discovery (tools/list)
        # -------------------------------------------------------------
        print("\n--- 3. Dynamic Tool Discovery ('tools/list') ---")
        tools_resp = send_request("tools/list")
        assert_true(tools_resp.get("jsonrpc") == "2.0", "tools/list: jsonrpc is '2.0'")
        tools_list = tools_resp.get("result", {}).get("tools", [])
        tool_names = [t.get("name") for t in tools_list]
        print(f"Discovered Tools ({len(tools_list)}): {tool_names}")
        assert_true(len(tools_list) == 6, f"tools/list: 6 tools discovered (got {len(tools_list)})")
        
        # Validate JSON Schema of inputSchema for each tool
        for t in tools_list:
            schema = t.get("inputSchema", {})
            has_schema = schema.get("type") == "object" and "properties" in schema
            assert_true(has_schema, f"Schema: '{t.get('name')}' defines valid JSON Schema inputSchema")

        # -------------------------------------------------------------
        # Test 4: Static Resource Discovery (resources/list)
        # -------------------------------------------------------------
        print("\n--- 4. Static Resource Discovery ('resources/list') ---")
        res_list_resp = send_request("resources/list")
        assert_true(res_list_resp.get("jsonrpc") == "2.0", "resources/list: jsonrpc is '2.0'")
        resources = res_list_resp.get("result", {}).get("resources", [])
        resource_uris = [r.get("uri") for r in resources]
        print(f"Static Resources ({len(resources)}): {resource_uris}")
        assert_true(any(u == "resume://catalog" for u in resource_uris), "resources/list: exposes 'resume://catalog'")

        # -------------------------------------------------------------
        # Test 5: Dynamic Resource Template Discovery (resources/templates/list)
        # -------------------------------------------------------------
        print("\n--- 5. Dynamic Resource Template Discovery ('resources/templates/list') ---")
        templates_resp = send_request("resources/templates/list")
        assert_true(templates_resp.get("jsonrpc") == "2.0", "resources/templates/list: jsonrpc is '2.0'")
        templates = templates_resp.get("result", {}).get("resourceTemplates", [])
        template_uris = [t.get("uriTemplate") for t in templates]
        print(f"Resource Templates ({len(templates)}): {template_uris}")
        assert_true(
            any("resume://{category}/{filename}" in u for u in template_uris),
            "resources/templates/list: exposes 'resume://{category}/{filename}'"
        )

        # -------------------------------------------------------------
        # Test 6: Resource Retrieval (resources/read)
        # -------------------------------------------------------------
        print("\n--- 6. Resource Retrieval ('resources/read') ---")
        # 6a: Read static catalog
        catalog_resp = send_request("resources/read", {"uri": "resume://catalog"})
        assert_true(catalog_resp.get("jsonrpc") == "2.0", "resources/read (catalog): jsonrpc is '2.0'")
        contents = catalog_resp.get("result", {}).get("contents", [])
        assert_true(len(contents) > 0, "resources/read (catalog): returned content item")
        catalog_data = json.loads(contents[0].get("text", "{}"))
        assert_true(catalog_data.get("total_count", 0) > 0, f"resources/read (catalog): catalog has {catalog_data.get('total_count')} files")

        # 6b: Read specific resume via template URI
        resume_uri = "resume://Python Developer/103.pdf"
        read_resp = send_request("resources/read", {"uri": resume_uri})
        assert_true(read_resp.get("jsonrpc") == "2.0", f"resources/read ({resume_uri}): jsonrpc is '2.0'")
        res_contents = read_resp.get("result", {}).get("contents", [])
        assert_true(len(res_contents) > 0 and len(res_contents[0].get("text", "")) > 100,
                    f"resources/read ({resume_uri}): returned resume text ({len(res_contents[0].get('text', ''))} chars)")

        # -------------------------------------------------------------
        # Test 7: Tool Execution (tools/call)
        # -------------------------------------------------------------
        print("\n--- 7. Tool Execution ('tools/call') ---")
        call_resp = send_request("tools/call", {
            "name": "read_resume",
            "arguments": {
                "file_path": "data/selected_resumes/Python Developer/103.pdf"
            }
        })
        assert_true(call_resp.get("jsonrpc") == "2.0", "tools/call (read_resume): jsonrpc is '2.0'")
        tool_content = call_resp.get("result", {}).get("content", [])
        assert_true(len(tool_content) > 0, "tools/call (read_resume): returned result content")
        tool_result_data = json.loads(tool_content[0].get("text", "{}"))
        assert_true(tool_result_data.get("success") is True, "tools/call (read_resume): payload success is True")

        # -------------------------------------------------------------
        # Test 8: JSON-RPC 2.0 Error Envelopes
        # -------------------------------------------------------------
        print("\n--- 8. JSON-RPC 2.0 Error Envelope Verification ---")
        # 8a: Method not found (-32601)
        err_resp = send_request("nonexistent/unknown_rpc_method")
        assert_true(err_resp.get("jsonrpc") == "2.0", "Error Envelope: jsonrpc is '2.0'")
        assert_true("error" in err_resp, "Error Envelope: response contains 'error' object")
        err_obj = err_resp.get("error", {})
        assert_true(err_obj.get("code") == -32601, f"Error Envelope: error code is -32601 Method Not Found (got {err_obj.get('code')})")
        print(f"Standard Error Received: code={err_obj.get('code')}, message='{err_obj.get('message')}'")

        # 8b: Tool invocation with security sandboxing rejection
        sandboxed_call = send_request("tools/call", {
            "name": "read_resume",
            "arguments": {
                "file_path": "../../../../Windows/System32/cmd.exe"
            }
        })
        assert_true(sandboxed_call.get("jsonrpc") == "2.0", "tools/call traversal: jsonrpc is '2.0'")
        sandboxed_data = json.loads(sandboxed_call.get("result", {}).get("content", [])[0].get("text", "{}"))
        assert_true(sandboxed_data.get("success") is False and "Permission Denied" in sandboxed_data.get("error", ""),
                    "tools/call traversal: gracefully captured as structured Permission Denied")

    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print("\n==================================================")
    print(f"PHASE 4 PROTOCOL RESULTS: {passed} PASSED, {failed} FAILED")
    print("==================================================")
    return failed == 0


if __name__ == "__main__":
    success = run_protocol_verification()
    sys.exit(0 if success else 1)
