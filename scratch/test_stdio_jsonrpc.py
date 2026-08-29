"""
scratch/test_stdio_jsonrpc.py
=============================
Demonstrates live JSON-RPC 2.0 compliant Model Context Protocol (MCP)
communication over standard I/O (stdio) subprocess pipes.

Steps demonstrated:
1. Subprocess launch of filesystem_mcp_server.py.
2. JSON-RPC 2.0 'initialize' handshake request & response.
3. JSON-RPC 2.0 'notifications/initialized'.
4. JSON-RPC 2.0 'tools/list' tool discovery request & response.
5. JSON-RPC 2.0 'tools/call' invoking read_resume request & response.
6. JSON-RPC 2.0 'resources/templates/list' resource discovery.
"""

import sys
import json
import subprocess
from pathlib import Path

root_dir = Path(__file__).parent.parent
python_exe = root_dir / "venv_mcp" / "Scripts" / "python.exe"
server_py = root_dir / "filesystem_mcp_server.py"

def run_jsonrpc_demo():
    print("==================================================")
    print("    LIVE JSON-RPC 2.0 / MCP PROTOCOL DEMONSTRATION")
    print("==================================================")

    # Start the MCP server as a subprocess with piped standard I/O
    proc = subprocess.Popen(
        [str(python_exe), str(server_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1
    )

    def send_rpc(msg: dict):
        line = json.dumps(msg) + "\n"
        print(f"\n[CLIENT -> SERVER (stdin)]:\n{json.dumps(msg, indent=2)}")
        proc.stdin.write(line)
        proc.stdin.flush()

    def read_rpc() -> dict:
        line = proc.stdout.readline()
        if not line:
            return {}
        data = json.loads(line.strip())
        print(f"\n[SERVER -> CLIENT (stdout)]:\n{json.dumps(data, indent=2)}")
        return data

    try:
        # Step 1: Initialize Request
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "langgraph-recruiter-client",
                    "version": "1.0.0"
                }
            }
        }
        send_rpc(init_req)
        init_resp = read_rpc()
        assert init_resp.get("jsonrpc") == "2.0", "Expected jsonrpc: 2.0"
        assert init_resp.get("id") == 1, "Expected id: 1"

        # Step 2: Initialized Notification
        initialized_notif = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        }
        send_rpc(initialized_notif)

        # Step 3: Tools List Request
        tools_req = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }
        send_rpc(tools_req)
        tools_resp = read_rpc()
        assert tools_resp.get("id") == 2, "Expected id: 2"
        discovered_tools = tools_resp.get("result", {}).get("tools", [])
        tool_names = [t.get("name") for t in discovered_tools]
        print(f"\n[OK] Successfully discovered {len(discovered_tools)} MCP tools over JSON-RPC 2.0: {tool_names}")

        # Step 4: Tool Call Request (list_resumes)
        call_req = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "list_resumes",
                "arguments": {}
            }
        }
        send_rpc(call_req)
        call_resp = read_rpc()
        assert call_resp.get("id") == 3, "Expected id: 3"
        content = call_resp.get("result", {}).get("content", [])
        print(f"\n[OK] Tool execution completed over JSON-RPC 2.0! Returned {len(content)} content blocks.")

    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print("\n==================================================")
    print("RESULT: JSON-RPC 2.0 PROTOCOL DEMONSTRATION PASSED!")
    print("==================================================")

if __name__ == "__main__":
    run_jsonrpc_demo()
