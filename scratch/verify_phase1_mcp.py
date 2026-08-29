import sys
import os
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

def run_mcp_verification():
    print("==================================================")
    print("      PHASE 1 MCP ENVIRONMENT & SDK VERIFICATION  ")
    print("==================================================")
    
    errors = []

    # 1. Verify Python Version >= 3.10
    py_ver = sys.version_info
    print(f"Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if py_ver >= (3, 10):
        print(f"[OK] Python version is >= 3.10 (Required for official MCP SDK)")
    else:
        err = f"[FAIL] Python {py_ver.major}.{py_ver.minor} detected. Official MCP SDK requires Python 3.10+."
        print(err)
        errors.append(err)

    # 2. Verify Official MCP SDK Import (supports both mcp 2.x MCPServer and 1.x FastMCP)
    server_cls = None
    try:
        try:
            from mcp.server.mcpserver import MCPServer
            server_cls = MCPServer
            sdk_type = "mcp 2.x (MCPServer)"
        except ImportError:
            from mcp.server.fastmcp import FastMCP
            server_cls = FastMCP
            sdk_type = "mcp 1.x (FastMCP)"
        print(f"[OK] Official MCP SDK imported successfully [{sdk_type}]")
    except Exception as e:
        err = f"[FAIL] Failed to import official MCP SDK: {e}"
        print(err)
        errors.append(err)

    # 3. Verify MCP Server Instantiation & Tool Registration
    if server_cls is not None:
        try:
            test_server = server_cls("test-server")
            @test_server.tool()
            def ping() -> str:
                return "pong"
            print(f"[OK] MCP Server instance created and successfully registered tool 'ping'")
        except Exception as e:
            err = f"[FAIL] MCP Server instantiation failed: {e}"
            print(err)
            errors.append(err)

    # 4. Verify Existing Core Project Modules
    modules_to_test = [
        "langgraph",
        "langchain_core",
        "chromadb",
        "sentence_transformers",
        "src.agent_state",
        "src.document_processor",
        "src.vector_store",
        "src.job_matcher",
    ]

    for mod in modules_to_test:
        try:
            __import__(mod)
            print(f"[OK] Successfully imported: {mod}")
        except Exception as e:
            err = f"[FAIL] Failed to import core project dependency {mod}: {e}"
            print(err)
            errors.append(err)

    # 5. Verify requirements.txt contains mcp
    req_file = root_dir / "requirements.txt"
    if req_file.exists():
        req_content = req_file.read_text(encoding="utf-8")
        if "mcp" in req_content:
            print("[OK] requirements.txt explicitly tracks 'mcp'")
        else:
            err = "[FAIL] 'mcp' dependency missing from requirements.txt"
            print(err)
            errors.append(err)
    else:
        err = "[FAIL] requirements.txt not found"
        print(err)
        errors.append(err)

    # 6. Verify No API Secrets Hardcoded
    for py_file in root_dir.glob("src/*.py"):
        text = py_file.read_text(encoding="utf-8")
        if "sk-or-v1-" in text or "sk-proj-" in text:
            err = f"[FAIL] Potential API secret pattern found in {py_file.name}"
            print(err)
            errors.append(err)

    print("==================================================")
    if not errors:
        print("RESULT: ALL PHASE 1 MCP FOUNDATION CHECKS PASSED!")
    else:
        print(f"RESULT: {len(errors)} ERRORS DETECTED:")
        for e in errors:
            print(f" - {e}")
    print("==================================================")
    return len(errors) == 0

if __name__ == "__main__":
    success = run_mcp_verification()
    sys.exit(0 if success else 1)
