"""Assemble and run the cyclical retrieve → generate → critique graph."""

from langgraph.graph import END, StateGraph
from nodes import (
    RAGState,
    critique_node,
    fallback_node,
    generate_node,
    mark_answered,
    reformulate_node,
    retrieve_node,
    route_after_critique,
)


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("critique", critique_node)
    graph.add_node("reformulate", reformulate_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("mark_answered", mark_answered)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "critique")
    graph.add_conditional_edges(
        "critique",
        route_after_critique,
        {"accept": "mark_answered", "retry": "reformulate", "fallback": "fallback"},
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("mark_answered", END)
    graph.add_edge("fallback", END)
    return graph.compile()


rag_graph = build_graph()


def run_query(query: str, max_retries: int | None = None) -> dict:
    """Run one query with an optional per-request healing budget."""
    initial_state = {
        "query": query,
        "active_query": query,
        "retry_count": 0,
        "max_retries": max_retries,
        "trace": [],
    }
    if max_retries is None:
        initial_state.pop("max_retries")
    return rag_graph.invoke(initial_state)
