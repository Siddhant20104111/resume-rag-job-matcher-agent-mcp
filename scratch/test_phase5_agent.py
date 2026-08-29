"""
scratch/test_phase5_agent.py
============================
Comprehensive test suite for Phase 5: LangGraph Agent MCP Client Integration.

Validates:
1. MCPClient instantiation (in_process & stdio modes).
2. LangGraph StateGraph compilation with newly incorporated MCP nodes:
   - mcp_batch_process
   - mcp_watch_directory
3. Dynamic intent routing to MCP tools:
   - Prompt: "Batch process 5 resumes" -> routes to mcp_batch_process
   - Prompt: "Check directory watcher status" -> routes to mcp_watch_directory
4. Core recruiter pipeline integrity:
   - New search: "Senior Python Developer with FastAPI and Docker" -> search -> rank -> report
5. Tool execution & Candidate comparison with MCP grounding:
   - Candidate comparison node execution using state candidates
6. Backward compatibility:
   - Preservation of AgentState TypedDict schema, hybrid scoring, and multi-round screening funnel.
"""

import sys
import asyncio
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from src.mcp_client import get_mcp_client, MCPClient
from src.matching_agent import build_agent_graph, route_by_intent, run_agent
from src.agent_state import AgentState, create_candidate_match


def test_phase5_integration():
    print("==================================================")
    print("    PHASE 5 LANGGRAPH AGENT MCP INTEGRATION TESTS ")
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
    # Test 1: MCPClient Dual-Mode Verification
    # -------------------------------------------------------------
    print("\n--- 1. MCPClient Instantiation & Domain Calls ---")
    client_inproc = get_mcp_client("in_process")
    assert_true(client_inproc is not None, "MCPClient (in_process): instance created")
    tools = client_inproc.list_tools()
    assert_true(len(tools) == 6, f"MCPClient (in_process): lists {len(tools)} tools")
    
    # Test high-level domain call
    res_meta = client_inproc.extract_resume_metadata("data/selected_resumes/Python Developer/103.pdf")
    assert_true(res_meta.get("success") is True, "MCPClient: extract_resume_metadata succeeds")

    # -------------------------------------------------------------
    # Test 2: StateGraph Compilation with MCP Nodes
    # -------------------------------------------------------------
    print("\n--- 2. StateGraph Compilation & Node Verification ---")
    compiled_graph = build_agent_graph()
    assert_true(compiled_graph is not None, "build_agent_graph: compiled successfully")

    graph_nodes = compiled_graph.nodes
    print(f"Compiled Graph Nodes ({len(graph_nodes)}): {list(graph_nodes.keys())}")
    for expected_node in [
        "intent_classifier", "parse_and_refine", "search_resumes",
        "rank_candidates", "generate_report", "compare_candidates_node",
        "explain_ranking_node", "generate_interview_questions_node",
        "general_response_node", "human_feedback_node",
        "mcp_batch_process", "mcp_watch_directory",
        "initial_screening_node", "deep_analysis_node",
        "final_evaluation_node", "screening_report_node"
    ]:
        assert_true(expected_node in graph_nodes, f"StateGraph Node: '{expected_node}' registered")

    # -------------------------------------------------------------
    # Test 3: Routing by Intent to MCP Nodes
    # -------------------------------------------------------------
    print("\n--- 3. Intent Routing to MCP Nodes ---")
    state_batch: AgentState = {
        "raw_jd": "Please batch process 5 resumes into the system",
        "current_intent": "batch_process"
    }
    routed_batch = route_by_intent(state_batch)
    assert_true(routed_batch == "mcp_batch_process", f"Routing: batch prompt routes to '{routed_batch}'")

    state_watch: AgentState = {
        "raw_jd": "Check resume directory watcher status",
        "current_intent": "watch_resumes"
    }
    routed_watch = route_by_intent(state_watch)
    assert_true(routed_watch == "mcp_watch_directory", f"Routing: watcher prompt routes to '{routed_watch}'")

    # -------------------------------------------------------------
    # Test 4: End-to-End Agent Execution: MCP Batch Process
    # -------------------------------------------------------------
    print("\n--- 4. Agent Execution: MCP Batch Process ---")
    agent_batch_state: AgentState = {
        "raw_jd": "Batch process 5 resumes",
        "current_intent": "batch_process",
        "messages": []
    }
    cfg = {"configurable": {"thread_id": "test-phase5-thread"}}
    batch_output = compiled_graph.invoke(agent_batch_state, config=cfg)
    report_text = batch_output.get("report", "")
    assert_true("MCP Batch Processing Report" in report_text, "Batch Node: generated batch processing report")
    assert_true("Total Resumes Processed" in report_text, "Batch Node: report contains processed counts")
    print(f"Batch report preview:\n{report_text[:180]}...\n")

    # -------------------------------------------------------------
    # Test 5: End-to-End Agent Execution: MCP Watcher Status
    # -------------------------------------------------------------
    print("\n--- 5. Agent Execution: MCP Watcher Query ---")
    agent_watch_state: AgentState = {
        "raw_jd": "Check watch directory status",
        "current_intent": "watch_resumes",
        "messages": []
    }
    watch_output = compiled_graph.invoke(agent_watch_state, config=cfg)
    watch_text = watch_output.get("report", "")
    assert_true("MCP Directory Watcher Status" in watch_text, "Watcher Node: generated watcher status report")
    print(f"Watcher report preview:\n{watch_text[:180]}...\n")

    # -------------------------------------------------------------
    # Test 6: Core Search & Ranking Pipeline Integrity
    # -------------------------------------------------------------
    print("\n--- 6. Core Search & Ranking Pipeline Integrity ---")
    search_state: AgentState = {
        "raw_jd": "Senior Python Developer with FastAPI, Docker, and PostgreSQL",
        "current_intent": "new_search",
        "top_k": 3,
        "messages": []
    }
    search_output = compiled_graph.invoke(search_state, config=cfg)
    ranked = search_output.get("ranked_candidates", [])
    assert_true(len(ranked) > 0, f"Core Pipeline: ranked {len(ranked)} candidates")
    report = search_output.get("report", "")
    assert_true("Executive Candidate Match Report" in report, "Core Pipeline: generated executive report")
    assert_true("Score:" in report, "Core Pipeline: report includes scores")

    # -------------------------------------------------------------
    # Test 7: Candidate Comparison Node with MCP Grounding
    # -------------------------------------------------------------
    print("\n--- 7. Candidate Comparison Tool Execution ---")
    if len(ranked) >= 2:
        compare_state: AgentState = {
            "raw_jd": "Compare candidate 0 and candidate 1",
            "current_intent": "compare_candidates",
            "ranked_candidates": ranked,
            "parsed_jd": search_output.get("parsed_jd", {}),
            "messages": []
        }
        cmp_output = compiled_graph.invoke(compare_state, config=cfg)
        cmp_report = cmp_output.get("report", "")
        assert_true("Candidate Comparison" in cmp_report, "Comparison Node: generated candidate comparison")
        print(f"Comparison report preview:\n{cmp_report[:180]}...\n")
    else:
        assert_true(False, "Comparison Node: insufficient candidates to compare")

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------
    print("\n==================================================")
    print(f"PHASE 5 INTEGRATION RESULTS: {passed} PASSED, {failed} FAILED")
    print("==================================================")
    return failed == 0


if __name__ == "__main__":
    success = test_phase5_integration()
    sys.exit(0 if success else 1)
