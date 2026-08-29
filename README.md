# MCP Resume RAG Job Matcher Agent — Stateful Recruiter Assistant

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![MCP](https://img.shields.io/badge/MCP-v2.1.1-purple.svg)](https://modelcontextprotocol.io/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Tests](https://img.shields.io/badge/tests-38%20passed-brightgreen.svg)](tests/)

An enterprise-grade, stateful AI Recruiter Agent combining the **Model Context Protocol (MCP)**, **LangGraph**, **ChromaDB**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **BM25**, and **OpenRouter LLMs (`openrouter/free`)**.

The agent decouples cognitive reasoning from storage subsystems using the open MCP standard, providing sandboxed resume access, metadata extraction, live directory watching, high-throughput batch ingestion, hybrid 0–100 candidate ranking, side-by-side comparison, ranking explanations, and a 3-round candidate screening funnel.

---

## 🌟 System Architecture

```text
                                  Streamlit Web Interface / CLI
                                                │
                                                ▼
                                    LangGraph State Machine
                                     (src/matching_agent.py)
                                                │
                 ┌──────────────────────────────┼──────────────────────────────┐
                 ▼                              ▼                              ▼
          Intent Classifier              Hybrid RAG Engine             MCP Recruiter Tools
       (src/intent_classifier.py)      (src/job_matcher.py)             (src/agent_nodes.py)
                 │                              │                              │
                 ▼                              ▼                              ▼
          OpenRouter LLM              ChromaDB & BM25 Matcher           ResumeMCPClient
        (openrouter/free)             (50% Vec + 30% BM25 + 20% Exp)   (src/mcp_client.py)
                                                                               │
                                    Bidirectional JSON-RPC 2.0 (stdio)         ▼
                                  ◄────────────────────────────────►   Filesystem MCP Server
                                                                     (filesystem_mcp_server.py)
                                                                               │
                                                                               ▼
                                                                     Sandboxed File Storage
                                                                     (data/selected_resumes/)
```

### Architectural Responsibilities

* **Model Context Protocol (`filesystem_mcp_server.py` & `src/mcp_client.py`)**:
  - Implements the official MCP Specification over standard I/O pipes (`stdio`) using strict JSON-RPC 2.0 messages.
  - Exposes 6 registered tools (`read_resume`, `list_resumes`, `search_resumes_fs`, `extract_resume_metadata`, `watch_directory`, `batch_process`).
  - Exposes static and parameterized resources (`resume://catalog`, `resume://{category}/{filename}`).
  - Enforces path traversal sandboxing via `validate_safe_path()`.
* **LangGraph Cognitive Engine (`src/matching_agent.py`)**:
  - Stateful StateGraph state machine managing conversation history and candidate pools in `AgentState`.
  - Checkpointer-based memory persistence using `MemorySaver` and session `thread_id` UUIDs.
  - Conditional intent routing to RAG search, candidate comparison, ranking explanations, batch ingestion, and directory watching.
* **Hybrid Candidate Ranking (`src/job_matcher.py`)**:
  - Deterministic 0–100 candidate scoring: **50% Semantic Vector Similarity** (`all-MiniLM-L6-v2`) + **30% BM25 Keyword & Skill Overlap** + **20% Experience Ratio**.
* **Multi-Round Screening Funnel (`src/screening_nodes.py`)**:
  - **Round 1 (Initial Screening)**: Narrows ~100 raw resumes to the Top 10 shortlist.
  - **Round 2 (Deep Qualitative Analysis)**: OpenRouter LLM evaluates evidence, gaps, risks, and culture fit, selecting Top 3 finalists.
  - **Round 3 (Final Evaluation)**: Hard rule audit against mandatory must-have skills, issuing grounded **HIRE** or **NO-HIRE** recommendations.

---

## 🚀 Key Features

1. **Model Context Protocol Integration**: Complete separation between LLM reasoning and file access via MCP client-server architecture over `stdio`.
2. **Dual-Mode MCP Client**: Supports both `in_process` (zero IPC latency for local tests/embedded apps) and `stdio` (isolated subprocess JSON-RPC 2.0 IPC).
3. **High-Throughput Batch Ingestion**: `batch_process` tool ingests multiple resumes in parallel with per-file error isolation and aggregated performance metrics.
4. **Live Filesystem Monitoring**: Thread-safe `watch_directory` tool using `watchdog` to detect new or modified candidate resumes in real time.
5. **Security Sandboxing**: Intercepts directory traversal attempts (`../`, absolute paths outside sandbox, invalid file extensions) with structured `Permission Denied` responses.
6. **Stateful Conversation Memory**: LangGraph `MemorySaver` checkpointer retains candidate context across turns without re-executing costly RAG searches.
7. **Ranking Explainability & Comparison**: Explains why Candidate A ranked higher than Candidate B using factual score deltas and resume evidence excerpts.

---

## 📁 Repository Structure

```text
resume-rag-job-matcher-agent-mcp/
├── filesystem_mcp_server.py        # Core Filesystem MCP Server (Tools, Resources, Security)
├── app.py                          # Streamlit Recruiter Web Interface
├── requirements.txt                # Pinned dependencies
├── README.md                       # Project overview and documentation
│
├── src/                            # Core Source Package
│   ├── mcp_client.py               # Unified ResumeMCPClient (in_process & stdio modes)
│   ├── matching_agent.py           # LangGraph StateGraph, router & run_agent API
│   ├── agent_nodes.py              # LangGraph agent nodes & MCP tool wrappers
│   ├── agent_state.py              # AgentState TypedDict & CandidateMatch schemas
│   ├── agent_tools.py              # Candidate comparison, ranking explanation & interview tools
│   ├── screening_nodes.py          # Multi-round screening pipeline nodes (Rounds 1-3)
│   ├── job_matcher.py              # Hybrid job matching engine (50/30/20 scoring)
│   ├── intent_classifier.py        # OpenRouter intent classifier & response schemas
│   ├── llm_config.py               # OpenRouter LLM initialization helper
│   ├── document_processor.py       # PDF, DOCX, TXT document parser & fallback extractor
│   ├── text_processor.py           # Section-aware chunker & text cleaner
│   ├── metadata_extractor.py       # Candidate name, skill, experience extractor
│   ├── embeddings.py               # Local SentenceTransformers wrapper
│   ├── vector_store.py             # ChromaDB persistent store & query interface
│   └── resume_rag.py               # Document ingestion pipeline
│
├── tests/                          # Comprehensive Automated Test Suite (Phase 6)
│   ├── run_all_tests.py            # Master test runner with timing & exit codes
│   ├── test_mcp_server.py          # Unit tests for MCP server tools, resources, sandbox
│   ├── test_mcp_client.py          # Tests for MCP client (in_process & stdio IPC)
│   ├── test_agent_mcp_integration.py # Integration tests for LangGraph StateGraph & nodes
│   └── test_protocol_errors.py     # Negative tests (JSON-RPC -32601, bad paths, corrupt files)
│
├── docs/                           # Architectural Documentation & Demo Deliverables
│   ├── architecture.md             # Complete system architecture & protocol specification
│   ├── demo_script.md              # 5–6 minute live demonstration walkthrough
│   └── assignment_checklist.md     # Assignment requirement verification matrix
│
├── scratch/                        # Diagnostic Protocol & Wire Verification Scripts
│   ├── test_phase4_protocol.py     # Live stdio JSON-RPC 2.0 wire protocol test
│   └── test_phase5_agent.py        # Agent MCP integration verification script
│
└── data/                           # Sandboxed Resume Storage
    └── selected_resumes/           # 50 curated resumes across 10 job categories
```

---

## 🛠️ Setup & Installation

### 1. Prerequisites
* Python 3.10 - 3.12 (Tested on Python 3.12.4 Windows 64-bit).
* Git.

### 2. Environment Setup
```powershell
# Clone the repository
git clone https://github.com/Siddhant20104111/resume-rag-job-matcher-agent-mcp.git
cd resume-rag-job-matcher-agent-mcp

# Create and activate virtual environment
python -m venv venv_mcp
.\venv_mcp\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in the root directory:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

---

## 🧪 Running Automated Tests

Execute the comprehensive Phase 6 test suite (38 automated unit, integration, and protocol tests):
```powershell
# Run the master test runner
.\venv_mcp\Scripts\python.exe tests/run_all_tests.py

# Or run directly via pytest
.\venv_mcp\Scripts\pytest.exe -v tests/
```

### Verified Test Results
```text
tests/test_mcp_server.py             (13/13 PASSED)
tests/test_mcp_client.py             (9/9 PASSED)
tests/test_agent_mcp_integration.py  (10/10 PASSED)
tests/test_protocol_errors.py        (6/6 PASSED)
============================= 38 passed in 37.00s =============================
```

---

## 💬 Running the Application

Launch the Streamlit recruiter interface:
```powershell
.\venv_mcp\Scripts\streamlit.exe run app.py
```

### Sample Conversational Prompts to Try:
* **Batch Ingestion**: `"Batch process 5 resumes into the system"`
* **Watcher Query**: `"Check resume directory watcher status"`
* **Candidate Search**: `"Find Senior Python Developers with 3+ years experience in FastAPI and Docker"`
* **Candidate Comparison**: `"Compare candidate 0 and candidate 1 side by side"`
* **Ranking Explanation**: `"Why did the top candidate rank higher than the second candidate?"`
* **Multi-Round Screening**: `"Screen all candidates for Python Developer position"`
* **Requirement Refinement**: `"Actually, make Docker mandatory"`

---

## 🎓 Viva & Interview Preparation Highlights

1. **What is MCP and why was it created?**  
   The Model Context Protocol (MCP) is an open standard created by Anthropic to solve the fragmentation of custom LLM integrations. It standardizes how AI models discover and interact with tools, resources, and prompts across varied environments.
2. **MCP vs Traditional REST APIs / Function Calling?**  
   REST APIs require custom client-side parsing code for every service. Function calling defines JSON schemas but leaves transport, discovery, and state handling to ad-hoc logic. MCP standardizes the entire lifecycle over JSON-RPC 2.0 (`initialize`, `tools/list`, `resources/read`, `tools/call`) over standard transports (`stdio`, `SSE`).
3. **Tools vs Resources in MCP?**  
   - **Tools**: Dynamic, executable functions with side effects (`tools/call`) that return active results (e.g., `batch_process`, `watch_directory`).  
   - **Resources**: Passive, read-only data sources (`resources/read`) addressed via URIs (`resume://catalog`, `resume://{category}/{filename}`) that feed context into the LLM without modifying system state.
4. **How is security handled in your MCP server?**  
   Through deterministic sandboxing: `validate_safe_path()` resolves all paths and strictly asserts they are descendants of `ALLOWED_DIRECTORIES` (`data/selected_resumes`). Any attempt to use `../` or absolute system paths triggers an immediate `PermissionError`.
