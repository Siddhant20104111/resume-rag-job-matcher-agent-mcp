# MCP Resume RAG Job Matcher Agent — System Architecture & Protocol Specification

## 1. System Overview

The **MCP Resume RAG Job Matcher Agent** is an enterprise-grade agentic system combining **Model Context Protocol (MCP)**, **LangGraph**, **ChromaDB**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **BM25**, and **OpenRouter LLMs (`openrouter/free`)**.

The platform decouples AI cognitive orchestration from local filesystem storage using the open Model Context Protocol standard. The system provides sandboxed resume access, metadata extraction, live directory watching, high-throughput batch ingestion, hybrid 0–100 candidate ranking, side-by-side comparison, ranking explanations, and a 3-round candidate screening funnel.

---

## 2. End-to-End System Architecture

```
+----------------------------------------------------------------------------------------------------+
|                                    Streamlit Web UI / Recruiter CLI                                 |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                               LangGraph Cognitive Agent State Machine                              |
|                                       (src/matching_agent.py)                                       |
|                                                                                                    |
|  [ START ] ──► [ intent_classifier ]                                                               |
|                        │                                                                           |
|       ┌────────────────┼───────────────────┬───────────────────┬───────────────────┐               |
|       ▼                ▼                   ▼                   ▼                   ▼               |
| [ parse_and_refine ] [ compare_candidates ] [ explain_ranking ] [ mcp_batch ] [ mcp_watcher ]       |
|       │                                                                            │               |
|       ▼                                                                            │               |
| [ search_resumes ]                                                                 │               |
|       │                                                                            │               |
|       ▼                                                                            │               |
| [ rank_candidates ]                                                                │               |
|       │                                                                            │               |
|       ▼                                                                            │               |
| [ generate_report ]                                                                │               |
|       │                                                                            │               |
|       └────────────────┬───────────────────┴───────────────────┴───────────────────┘               |
|                        ▼                                                                           |
|              [ human_feedback_node ] ──► [ END ]                                                   |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  │ Python Method Invocations
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                                     MCP Client Integration Layer                                   |
|                                         (src/mcp_client.py)                                         |
|                                                                                                    |
|   Modes:                                                                                           |
|   - 'in_process': Ultra-low latency in-memory direct invocation                                    |
|   - 'stdio'     : Strict JSON-RPC 2.0 over standard I/O pipes (Process Boundary)                   |
|                                                                                                    |
|   Capabilities:                                                                                    |
|   - list_tools(), call_tool(name, args)                                                            |
|   - list_resources(), read_resource(uri)                                                           |
|   - read_resume(), list_resumes(), search_resumes_fs(), batch_process(), watch_directory()         |
+----------------------------------------------------------------------------------------------------+
                                                  │
                         Bidirectional JSON-RPC 2.0 over stdin/stdout
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                                     Filesystem MCP Server                                          |
|                                  (filesystem_mcp_server.py)                                        |
|                                                                                                    |
|   Registered Tools:                             Registered Resources:                              |
|   1. read_resume(file_path)                     1. resume://catalog (Static JSON list)            |
|   2. list_resumes(directory)                    2. resume://{category}/{filename} (Direct Text)    |
|   3. search_resumes_fs(query, max_results)                                                         |
|   4. extract_resume_metadata(file_path)         Security Sandbox:                                  |
|   5. watch_directory(action, directory)         - validate_safe_path() (Path traversal defense)   |
|   6. batch_process(directory, max_files)        - ALLOWED_DIRECTORIES whitelist                    |
|                                                 - ALLOWED_EXTENSIONS (.pdf, .docx, .txt)           |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                                    Sandboxed Storage Subsystem                                      |
|                                      data/selected_resumes/                                         |
|   ├── Python Developer/  ├── Data Science/    ├── Java Developer/   ├── DevOps Engineer/           |
+----------------------------------------------------------------------------------------------------+
```

---

## 3. MCP Protocol Flow & Message Exchange Lifecycle

The server implements the official **Model Context Protocol Specification (v2024-11-05)** over standard input and output pipes (`stdio`).

```mermaid
sequenceDiagram
    autonumber
    participant Client as MCP Client (src/mcp_client.py)
    participant Server as MCP Server (filesystem_mcp_server.py)
    participant FS as Sandboxed Filesystem (data/selected_resumes)

    Note over Client,Server: 1. Connection & Protocol Handshake
    Client->>Server: {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}
    Server-->>Client: {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{},"resources":{}},"serverInfo":{"name":"resume-filesystem-mcp-server","version":"2.0.0"}}}
    Client->>Server: {"jsonrpc":"2.0","method":"notifications/initialized","params":{}}

    Note over Client,Server: 2. Dynamic Tool & Resource Discovery
    Client->>Server: {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
    Server-->>Client: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"read_resume",...},{"name":"batch_process",...}]}}

    Client->>Server: {"jsonrpc":"2.0","id":3,"method":"resources/list","params":{}}
    Server-->>Client: {"jsonrpc":"2.0","id":3,"result":{"resources":[{"uri":"resume://catalog","name":"Resume Catalog"}]}}

    Note over Client,Server: 3. Tool Execution with Security Validation
    Client->>Server: {"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"read_resume","arguments":{"file_path":"data/selected_resumes/Python Developer/103.pdf"}}}
    Server->>FS: validate_safe_path() & read binary
    FS-->>Server: Raw document bytes
    Server-->>Client: {"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"{\"success\":true,\"character_count\":1854,...}"}]}}

    Note over Client,Server: 4. Resource Content Reading
    Client->>Server: {"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"resume://Python Developer/103.pdf"}}
    Server->>FS: Resolve category/filename
    FS-->>Server: Resume text content
    Server-->>Client: {"jsonrpc":"2.0","id":5,"result":{"contents":[{"uri":"resume://Python Developer/103.pdf","text":"..."}]}}
```

---

## 4. MCP Tools & Resources Specification

### Tools (`tools/list`)
| Tool Name | Parameters | Description |
| :--- | :--- | :--- |
| `read_resume` | `file_path: str` | Safely extracts text, character count, and structured metadata from a resume. |
| `list_resumes` | `directory: Optional[str]` | Lists all discoverable resumes within the allowed sandbox directory with file sizes and categories. |
| `search_resumes_fs` | `query: str, max_results: int` | Fast keyword search across resumes on disk, returning match counts and excerpts. |
| `extract_resume_metadata` | `file_path: str` | Extracts candidate name, contact information, skills list, experience years, and education. |
| `watch_directory` | `action: str, directory: Optional[str]` | Manages thread-safe filesystem monitoring (`start`, `stop`, `status`, `poll`). |
| `batch_process` | `directory: Optional[str], max_files: int` | High-throughput batch document parsing with per-file error isolation and aggregate analytics. |

### Resources (`resources/list` & `resources/templates/list`)
| Resource URI / Template | Type | Description |
| :--- | :--- | :--- |
| `resume://catalog` | Static Resource | Returns a JSON catalog of all resumes categorized across departments. |
| `resume://{category}/{filename}` | Resource Template | Exposes direct read-only text content of any resume via parameterized URI. |

---

## 5. Security Sandboxing Architecture

To prevent arbitrary filesystem reads or malicious path traversal (`Directory Traversal Attacks`), all file and directory inputs pass through `validate_safe_path()`:

```text
User Input: "../../windows/system32/cmd.exe"
               │
               ▼
      [ Path Resolution ]
(PROJECT_ROOT / input).resolve()  ──► C:\Windows\System32\cmd.exe
               │
               ▼
   [ Sandbox Whitelist Check ]
Does resolved path start with ANY entry in ALLOWED_DIRECTORIES?
- d:\AI PROJECTS\resume-rag-job-matcher-agent-mcp\data\selected_resumes
- d:\AI PROJECTS\resume-rag-job-matcher-agent-mcp\data\resumes
- d:\AI PROJECTS\resume-rag-job-matcher-agent-mcp\data\job_descriptions
               │
               ├── NO ──► raise PermissionError("Access Denied: Path outside approved sandbox")
               │
               └── YES ─► [ Extension Whitelist Check: .pdf, .docx, .txt ]
```

---

## 6. Multi-Round Screening Funnel Integration

The agent's multi-round screening funnel operates with MCP grounding:

1. **Round 1 (Initial Screening)**:
   - Queries ChromaDB and BM25 to rank all resumes.
   - Bounded deterministically to the **Top 10 candidates** (`INITIAL_SCREENING_LIMIT = 10`).
2. **Round 2 (Deep Qualitative Analysis)**:
   - Calls `mcp_client.read_resume()` to fetch full resume text from the filesystem.
   - Evaluates demonstrated skills, resume evidence, gaps, risks, and culture fit via LLM.
   - Selects the **Top 3 finalists** (`FINALIST_LIMIT = 3`).
3. **Round 3 (Final Evaluation & Hire Recommendation)**:
   - Audits finalists against mandatory must-have skills.
   - Hard Rule: If a candidate lacks a mandatory skill, an explicit **NO-HIRE** decision is rendered with full justification.
