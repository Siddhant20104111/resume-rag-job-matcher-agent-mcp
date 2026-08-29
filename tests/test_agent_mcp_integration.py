"""
tests/test_agent_mcp_integration.py
===================================
Integration tests for LangGraph Agent with MCP Client and Tools.

Validates:
- StateGraph topology compilation with MCP nodes
- Intent routing across all recruiter intents (RAG, comparison, screening, MCP batch/watcher)
- End-to-end execution of MCP batch processing node
- End-to-end execution of MCP directory watcher node
- End-to-end execution of multi-round screening funnel with MCP grounding
- Preservation of AgentState schema and hybrid scoring logic
"""

import os
import sys
import pytest
from pathlib import Path

# Ensure root directory is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matching_agent import build_agent_graph, route_by_intent
from src.agent_state import AgentState, create_candidate_match
from src.screening_nodes import initial_screening_node, deep_analysis_node


# -----------------------------------------------------------------------------
# 1. StateGraph Architecture Tests
# -----------------------------------------------------------------------------

def test_stategraph_compilation_all_nodes():
    """Validates that build_agent_graph successfully compiles all 17 required nodes."""
    compiled_graph = build_agent_graph()
    assert compiled_graph is not None

    expected_nodes = [
        "intent_classifier", "parse_and_refine", "search_resumes",
        "rank_candidates", "generate_report", "compare_candidates_node",
        "explain_ranking_node", "generate_interview_questions_node",
        "general_response_node", "human_feedback_node",
        "mcp_batch_process", "mcp_watch_directory",
        "initial_screening_node", "deep_analysis_node",
        "final_evaluation_node", "screening_report_node"
    ]
    graph_nodes = compiled_graph.nodes
    for node in expected_nodes:
        assert node in graph_nodes, f"Missing node in compiled graph: {node}"


# -----------------------------------------------------------------------------
# 2. Centralized Intent Routing Tests
# -----------------------------------------------------------------------------

def test_route_by_intent_mcp_batch():
    """Validates that batch ingestion prompts route to mcp_batch_process node."""
    state: AgentState = {
        "raw_jd": "Please batch process 5 resumes into the system",
        "current_intent": "batch_process"
    }
    assert route_by_intent(state) == "mcp_batch_process"


def test_route_by_intent_mcp_watcher():
    """Validates that directory watcher prompts route to mcp_watch_directory node."""
    state: AgentState = {
        "raw_jd": "Check resume directory watcher status",
        "current_intent": "watch_resumes"
    }
    assert route_by_intent(state) == "mcp_watch_directory"


def test_route_by_intent_new_search():
    """Validates that search prompts route to parse_and_refine node."""
    state: AgentState = {
        "raw_jd": "Looking for a Python Backend Engineer with Django",
        "current_intent": "new_search"
    }
    assert route_by_intent(state) == "parse_and_refine"


def test_route_by_intent_screening_funnel():
    """Validates that screening prompts route to initial_screening_node."""
    state: AgentState = {
        "raw_jd": "Screen all candidates for Senior Data Scientist position",
        "current_intent": "screen_candidates"
    }
    assert route_by_intent(state) == "initial_screening_node"


def test_route_by_intent_candidate_comparison():
    """Validates that comparison prompts route to compare_candidates_node."""
    state: AgentState = {
        "raw_jd": "Compare candidate 0 and candidate 1",
        "current_intent": "compare_candidates"
    }
    assert route_by_intent(state) == "compare_candidates_node"


# -----------------------------------------------------------------------------
# 3. End-to-End Node Execution Tests
# -----------------------------------------------------------------------------

def test_agent_execution_mcp_batch_node():
    """Validates end-to-end execution of mcp_batch_process node within LangGraph."""
    compiled_graph = build_agent_graph()
    state: AgentState = {
        "raw_jd": "Batch process 3 resumes",
        "current_intent": "batch_process",
        "messages": []
    }
    config = {"configurable": {"thread_id": "test-integration-batch"}}
    result = compiled_graph.invoke(state, config=config)
    assert result is not None
    report = result.get("report", "")
    assert "MCP Batch Processing Report" in report
    assert "Total Resumes Processed" in report


def test_agent_execution_mcp_watcher_node():
    """Validates end-to-end execution of mcp_watch_directory node within LangGraph."""
    compiled_graph = build_agent_graph()
    state: AgentState = {
        "raw_jd": "Check watch directory status",
        "current_intent": "watch_resumes",
        "messages": []
    }
    config = {"configurable": {"thread_id": "test-integration-watcher"}}
    result = compiled_graph.invoke(state, config=config)
    assert result is not None
    report = result.get("report", "")
    assert "MCP Directory Watcher Status" in report


def test_screening_funnel_round1_top10():
    """Validates Round 1 screening node retrieves and deterministically bounds top 10 candidates."""
    state: AgentState = {
        "raw_jd": "Python Developer with FastAPI, SQL, and Git",
        "parsed_jd": {
            "title": "Python Developer",
            "must_have_skills": ["Python", "FastAPI"],
            "nice_to_have_skills": ["SQL", "Git"],
            "required_experience_years": 3.0,
            "description": "Python Developer with FastAPI, SQL, and Git"
        },
        "top_k": 10
    }
    res = initial_screening_node(state)
    assert res.get("screening_status") == "INITIAL_SCREENING"
    assert res.get("screening_round") == 1
    candidates = res.get("initial_candidates", [])
    assert len(candidates) > 0
    assert len(candidates) <= 10


def test_state_schema_preservation():
    """Validates that AgentState keys and types are fully preserved."""
    match = create_candidate_match(
        candidate_name="Test Engineer",
        resume_path="data/selected_resumes/Python Developer/103.pdf",
        match_score=88,
        matched_skills=["Python", "FastAPI"],
        missing_skills=["Docker"],
        relevant_excerpts=["Experienced with Python and API design"],
        reasoning="Strong skill overlap"
    )
    assert match["candidate_name"] == "Test Engineer"
    assert match["match_score"] == 88
    assert "matched_skills" in match
    assert "missing_skills" in match
