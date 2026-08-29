"""
src/mcp_client.py
=================
Model Context Protocol (MCP) Client for the LangGraph Resume Job Matcher Agent.

Provides a unified client interface for communicating with the Filesystem MCP Server
(filesystem_mcp_server.py) to access resumes, execute tools, and retrieve resources.

Features:
- Dual-mode support:
  1. 'in_process': Invokes the MCP server tools and resources in-process for high speed,
     memory efficiency, and zero subprocess IPC overhead in web apps / agents.
  2. 'stdio': Communicates with filesystem_mcp_server.py via standard I/O pipes using
     strict JSON-RPC 2.0 message envelopes.
- High-level domain methods for LangGraph nodes (read_resume, list_resumes, batch_process, etc.).
- Complete error isolation and security validation.
"""

import os
import sys
import time
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class MCPClient:
    """
    Client for Model Context Protocol (MCP) filesystem server.
    """

    def __init__(self, mode: str = "in_process", server_script: Optional[Path] = None):
        """
        Initializes the MCP Client.

        Args:
            mode: 'in_process' (default, high-performance in-memory) or 'stdio' (subprocess JSON-RPC).
            server_script: Path to filesystem_mcp_server.py (defaults to root/filesystem_mcp_server.py).
        """
        self.mode = mode.lower()
        self.server_script = server_script or (PROJECT_ROOT / "filesystem_mcp_server.py")
        self._server_proc = None
        self._request_id = 0

        # Cached direct server references for in_process mode
        self._in_process_server = None
        if self.mode == "in_process":
            self._init_in_process()

    def _init_in_process(self):
        """Imports server modules for in-process direct execution."""
        try:
            import filesystem_mcp_server as srv
            self._in_process_server = srv
        except Exception as exc:
            # Fall back to stdio if in_process fails to import
            self.mode = "stdio"

    # -------------------------------------------------------------------------
    # Core MCP Protocol Methods
    # -------------------------------------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        """Discovers available tools registered on the MCP server."""
        if self.mode == "in_process" and self._in_process_server:
            # Emulate tools/list response
            return [
                {
                    "name": "read_resume",
                    "description": "Extract text and metadata from a specific resume file.",
                    "inputSchema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}
                },
                {
                    "name": "list_resumes",
                    "description": "List all discoverable resumes in allowed directories.",
                    "inputSchema": {"type": "object", "properties": {"directory": {"type": "string"}}}
                },
                {
                    "name": "search_resumes_fs",
                    "description": "Keyword search across resumes on disk.",
                    "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}
                },
                {
                    "name": "extract_resume_metadata",
                    "description": "Structured extraction of candidate name, skills, and experience.",
                    "inputSchema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}
                },
                {
                    "name": "watch_directory",
                    "description": "Monitors a resume folder for newly added or modified resume files.",
                    "inputSchema": {"type": "object", "properties": {"action": {"type": "string"}, "directory": {"type": "string"}}}
                },
                {
                    "name": "batch_process",
                    "description": "High-throughput batch extraction and metadata indexing across multiple resumes.",
                    "inputSchema": {"type": "object", "properties": {"directory": {"type": "string"}, "max_files": {"type": "integer"}}}
                }
            ]
        else:
            resp = self._send_stdio_rpc("tools/list", {})
            return resp.get("result", {}).get("tools", [])

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes a registered tool on the MCP server.

        Args:
            tool_name: The name of the tool to execute.
            arguments: Dictionary of arguments matching the tool's inputSchema.

        Returns:
            Dict containing tool execution result payload.
        """
        if self.mode == "in_process" and self._in_process_server:
            srv = self._in_process_server
            tool_map = {
                "read_resume": srv.read_resume,
                "list_resumes": srv.list_resumes,
                "search_resumes_fs": srv.search_resumes_fs,
                "extract_resume_metadata": srv.extract_resume_metadata,
                "watch_directory": srv.watch_directory,
                "batch_process": srv.batch_process,
            }
            fn = tool_map.get(tool_name)
            if not fn:
                return {"success": False, "error": f"Tool '{tool_name}' not found on MCP server."}
            try:
                return fn(**arguments)
            except Exception as exc:
                return {"success": False, "error": f"Tool execution failed: {str(exc)}"}
        else:
            resp = self._send_stdio_rpc("tools/call", {
                "name": tool_name,
                "arguments": arguments
            })
            content_list = resp.get("result", {}).get("content", [])
            if content_list and content_list[0].get("type") == "text":
                try:
                    return json.loads(content_list[0].get("text", "{}"))
                except Exception:
                    return {"success": True, "raw_content": content_list[0].get("text")}
            return resp.get("result", {})

    def read_resource(self, uri: str) -> str:
        """
        Reads content from an MCP resource URI (e.g. resume://catalog or resume://category/filename).

        Args:
            uri: Target resource URI string.

        Returns:
            Extracted text content of the resource.
        """
        if self.mode == "in_process" and self._in_process_server:
            srv = self._in_process_server
            if uri == "resume://catalog":
                return srv.get_resume_catalog()
            elif uri.startswith("resume://"):
                parts = uri.replace("resume://", "").split("/", 1)
                if len(parts) == 2:
                    return srv.get_resume_content(parts[0], parts[1])
                elif len(parts) == 1:
                    return srv.get_resume_content("General", parts[0])
            raise ValueError(f"Unsupported resource URI: {uri}")
        else:
            resp = self._send_stdio_rpc("resources/read", {"uri": uri})
            contents = resp.get("result", {}).get("contents", [])
            if contents:
                return contents[0].get("text", "")
            return ""

    # -------------------------------------------------------------------------
    # High-Level Domain Convenience Methods
    # -------------------------------------------------------------------------

    def read_resume(self, file_path: str) -> Dict[str, Any]:
        """Convenience method to safely read a resume via MCP tool."""
        return self.call_tool("read_resume", {"file_path": file_path})

    def list_resumes(self, directory: Optional[str] = None) -> Dict[str, Any]:
        """Convenience method to list resumes in the allowed directory via MCP tool."""
        args = {"directory": directory} if directory else {}
        return self.call_tool("list_resumes", args)

    def search_resumes_fs(self, query: str, directory: Optional[str] = None, max_results: int = 10) -> Dict[str, Any]:
        """Convenience method to keyword search resumes on disk via MCP tool."""
        args = {"query": query, "max_results": max_results}
        if directory:
            args["directory"] = directory
        return self.call_tool("search_resumes_fs", args)

    def extract_resume_metadata(self, file_path: str) -> Dict[str, Any]:
        """Convenience method to extract candidate metadata via MCP tool."""
        return self.call_tool("extract_resume_metadata", {"file_path": file_path})

    def batch_process(
        self,
        directory: Optional[str] = None,
        file_paths: Optional[List[str]] = None,
        max_files: Optional[int] = None
    ) -> Dict[str, Any]:
        """Convenience method to execute high-throughput batch resume processing via MCP tool."""
        args: Dict[str, Any] = {}
        if directory:
            args["directory"] = directory
        if file_paths:
            args["file_paths"] = file_paths
        if max_files:
            args["max_files"] = max_files
        return self.call_tool("batch_process", args)

    def watch_directory(
        self,
        action: str = "status",
        directory: Optional[str] = None,
        recursive: bool = True,
        auto_ingest: bool = False
    ) -> Dict[str, Any]:
        """Convenience method to monitor resume directories via MCP tool."""
        args = {
            "action": action,
            "recursive": recursive,
            "auto_ingest": auto_ingest
        }
        if directory:
            args["directory"] = directory
        return self.call_tool("watch_directory", args)

    def get_catalog(self) -> Dict[str, Any]:
        """Convenience method to retrieve catalog resource."""
        raw_json = self.read_resource("resume://catalog")
        try:
            return json.loads(raw_json)
        except Exception:
            return {"error": "Failed to parse catalog JSON", "raw": raw_json}

    # -------------------------------------------------------------------------
    # Internal stdio JSON-RPC Subprocess Communication
    # -------------------------------------------------------------------------

    def _get_best_python_executable(self) -> str:
        """Finds the Python interpreter that has the mcp SDK installed."""
        # 1. Prioritize workspace venv_mcp (Python 3.12 with mcp SDK v2.1.1)
        mcp_venv_exe = PROJECT_ROOT / "venv_mcp" / "Scripts" / "python.exe"
        if mcp_venv_exe.exists():
            return str(mcp_venv_exe)

        # 2. Fall back to current interpreter
        return sys.executable

    def _ensure_stdio_proc(self):
        """Ensures the background MCP server subprocess is running for stdio mode."""
        if self._server_proc is None or self._server_proc.poll() is not None:
            python_exe = self._get_best_python_executable()
            self._server_proc = subprocess.Popen(
                [python_exe, "-u", str(self.server_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1
            )
            # Give process a brief moment to initialize or fail
            time.sleep(0.15)
            if self._server_proc.poll() is not None:
                err_msg = self._server_proc.stderr.read() if self._server_proc.stderr else ""
                raise RuntimeError(
                    f"MCP server subprocess exited immediately with code {self._server_proc.returncode} "
                    f"using '{python_exe}'. Stderr: {err_msg}"
                )

            # Perform initial handshake
            self._send_stdio_raw({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "langgraph-mcp-client", "version": "1.0.0"}
                }
            })
            self._read_stdio_raw()
            # Send initialized notification
            self._send_stdio_raw({
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {}
            })

    def _send_stdio_raw(self, msg: dict):
        if self._server_proc is None or self._server_proc.poll() is not None:
            err = self._server_proc.stderr.read() if (self._server_proc and self._server_proc.stderr) else ""
            raise RuntimeError(
                f"Cannot write to MCP server: Subprocess terminated with code "
                f"{self._server_proc.returncode if self._server_proc else 'None'}. Error: {err}"
            )
        line = json.dumps(msg) + "\n"
        self._server_proc.stdin.write(line)
        self._server_proc.stdin.flush()

    def _read_stdio_raw(self) -> dict:
        line = self._server_proc.stdout.readline()
        if not line:
            return {}
        return json.loads(line.strip())

    def _send_stdio_rpc(self, method: str, params: dict) -> dict:
        self._ensure_stdio_proc()
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params
        }
        self._send_stdio_raw(payload)
        return self._read_stdio_raw()

    def close(self):
        """Terminates stdio subprocess if active."""
        if self._server_proc:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=2)
            except Exception:
                pass
            self._server_proc = None


# -----------------------------------------------------------------------------
# Singleton Accessor
# -----------------------------------------------------------------------------
_global_mcp_client: Optional[MCPClient] = None

def get_mcp_client(mode: str = "in_process") -> MCPClient:
    """Singleton accessor for obtaining the global MCP client instance."""
    global _global_mcp_client
    if _global_mcp_client is None or _global_mcp_client.mode != mode:
        _global_mcp_client = MCPClient(mode=mode)
    return _global_mcp_client
