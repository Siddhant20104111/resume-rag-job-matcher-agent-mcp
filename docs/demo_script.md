# MCP Resume RAG Job Matcher Agent — 5 to 6 Minute Live Demonstration Script

## Demonstration Overview
* **Project Name**: MCP Resume RAG Job Matcher Agent
* **Core Technologies**: Model Context Protocol (MCP v2.1.1), LangGraph, ChromaDB, SentenceTransformers (`all-MiniLM-L6-v2`), BM25, OpenRouter (`openrouter/free`), Streamlit.
* **Target Audience**: Technical Evaluators, System Architects, Recruiting Leads.
* **Total Duration**: 5 Minutes 30 Seconds.

---

## Live Presentation Flow

```text
[0:00 - 0:45] Introduction & The "Why MCP?" Value Proposition
      │
[0:45 - 1:30] Architecture: LangGraph Brain + MCP Client-Server Subsystem
      │
[1:30 - 2:30] Live MCP Protocol Inspection (JSON-RPC 2.0 stdio, tools/list, resources/read)
      │
[2:30 - 3:30] High-Throughput Ingestion & Directory Watching (batch_process & watch_directory)
      │
[3:30 - 4:45] Conversational Recruiter Workflow (Hybrid 50/30/20 matching & MCP-grounded comparison)
      │
[4:45 - 5:30] Multi-Round Screening Funnel (Top 10 -> Top 3 -> Grounded Hire/No-Hire)
      │
[5:30 - 6:00] Conclusion & Viva Q&A Readiness
```

---

### Minute 0:00 – 0:45 | Introduction & The "Why MCP?" Value Proposition
* **Presenter Action**: Open the terminal and launch the application UI or test harness.
* **Spoken Script**:
  > *"Good morning! Today I am presenting our **MCP-powered Resume Job Matching Agent**.  
  > In standard AI applications, agents interact with files through raw, direct OS commands. This creates security risks like path traversal, tightly couples business logic to local disk layouts, and prevents agents from interacting with remote or sandboxed filesystems.  
  > To solve this, we migrated our architecture to Anthropic's **Model Context Protocol (MCP)**. Our agent acts as an MCP Client communicating over strict JSON-RPC 2.0 with an isolated MCP Filesystem Server, providing sandboxed file access, live directory watching, and batch ingestion."*

---

### Minute 0:45 – 1:30 | Architecture: LangGraph Brain + MCP Subsystem
* **Presenter Action**: Open `docs/architecture.md` showing the system diagram.
* **Spoken Script**:
  > *"Our system consists of two primary tiers:  
  > 1. **The Cognitive Orchestrator**: A stateful LangGraph state machine (`src/matching_agent.py`) managing conversational memory via `MemorySaver` checkpointers.  
  > 2. **The MCP Subsystem**: An MCP Filesystem Server (`filesystem_mcp_server.py`) exposing 6 registered tools and 2 resource endpoints, consumed by our unified `ResumeMCPClient` (`src/mcp_client.py`).  
  > The client supports both `in_process` execution for zero-latency local workflows and `stdio` subprocess mode for strict process boundary isolation."*

---

### Minute 1:30 – 2:30 | Live MCP Protocol Inspection (JSON-RPC 2.0 stdio)
* **Presenter Action**: Open terminal and execute protocol verification:
  ```powershell
  .\venv_mcp\Scripts\python.exe scratch\test_phase4_protocol.py
  ```
* **Spoken Script**:
  > *"Let's inspect the live protocol on the wire. As you can see:  
  > 1. The client sends an `initialize` handshake negotiating protocol version `2024-11-05`.  
  > 2. The client discovers all available capabilities via `tools/list`—including `read_resume`, `batch_process`, and `watch_directory` with complete JSON schemas.  
  > 3. The client queries `resources/list`, discovering `resume://catalog`, and reads resume content directly through `resources/read`.  
  > 4. If a malicious client attempts to call an unknown method or access `../../windows/win.ini`, our server intercepts the attack, returning official JSON-RPC error code `-32601` or a `Permission Denied` security envelope."*

---

### Minute 2:30 – 3:30 | High-Throughput Ingestion & Directory Watching
* **Presenter Action**: Run prompt in chat or CLI:
  ```text
  "Batch process 5 resumes into the system and check directory watcher status."
  ```
* **Spoken Script**:
  > *"Now let's demonstrate high-throughput resume ingestion.  
  > When the recruiter submits this prompt, LangGraph's intent classifier detects the batch task and conditionally routes to our `mcp_batch_process` node.  
  > The MCP server ingests resumes in parallel with per-file error isolation, ensuring that a single corrupt file cannot crash the batch. It outputs an executive report showing total characters extracted and unique skills detected.  
  > Simultaneously, our `watch_directory` tool uses `watchdog` to monitor the folder for newly dropped candidate resumes."*

---

### Minute 3:30 – 4:45 | Conversational Recruiter Workflow & Grounded Comparison
* **Presenter Action**: Run candidate search prompt:
  ```text
  "Find Senior Python Developers with 3+ years experience in FastAPI and Docker."
  ```
  Followed by:
  ```text
  "Compare candidate 0 and candidate 1 side by side."
  ```
* **Spoken Script**:
  > *"Next, let's look at candidate retrieval and ranking.  
  > The agent parses mandatory skills (`Python`, `FastAPI`, `Docker`) and queries our hybrid engine: 50% dense vector similarity using `all-MiniLM-L6-v2`, 30% BM25 keyword matching, and 20% experience ratios.  
  > When we ask to compare Candidate 0 and Candidate 1, LangGraph reuses the existing candidate pool in `AgentState` via `thread_id` without re-running a costly vector search. Notice that our comparison tool uses `mcp_client.read_resume()` to fetch ground-truth excerpts directly from disk, ensuring the LLM's comparative analysis is completely grounded in verified resume text."*

---

### Minute 4:45 – 5:30 | Multi-Round Screening Funnel (Top 10 -> Top 3 -> Hire Decision)
* **Presenter Action**: Run multi-round screening prompt:
  ```text
  "Screen all candidates for the Python Developer position."
  ```
* **Spoken Script**:
  > *"Finally, let's examine our 3-Round Screening Funnel:  
  > - **Round 1 (Initial Screening)**: Narrows the resume database to the Top 10 shortlisted candidates.  
  > - **Round 2 (Deep Qualitative Analysis)**: OpenRouter evaluates qualitative evidence, gaps, and risks, selecting the Top 3 finalists.  
  > - **Round 3 (Final Evaluation)**: Enforces hard recruitment guardrails. If a candidate lacks a mandatory must-have skill, the agent issues an explicit **NO-HIRE** decision with structured reasoning.  
  > As you can see, Jessica Claire is recommended for **HIRE** with high confidence, while candidates missing Docker are flagged with clear gap rationale."*

---

### Minute 5:30 – 6:00 | Conclusion & Test Verification
* **Presenter Action**: Run comprehensive master test runner:
  ```powershell
  .\venv_mcp\Scripts\python.exe tests/run_all_tests.py
  ```
* **Spoken Script**:
  > *"To ensure enterprise robustness, our entire pipeline is backed by 38 automated unit, integration, and protocol tests, all passing cleanly.  
  > In conclusion, this project demonstrates how adopting the open Model Context Protocol elevates standard RAG agents into secure, scalable, and standardized AI systems. Thank you, and I welcome your questions!"*
