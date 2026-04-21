# graph/pipeline.py
from langgraph.graph import StateGraph, END
from agents.retrieval import retrieval_node
from agents.generation import generation_node
from agents.validation import validation_node
from agents.refinement import refinement_node
from models.state import AgentState

MAX_RETRIES = 2


def should_retry(state: AgentState) -> str:
    if state["validation_passed"]:
        return "refine"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "refine"
    return "generate"


def increment_retry(state: AgentState) -> AgentState:
    state["retry_count"] = state.get("retry_count", 0) + 1
    return state


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieval_node)
    g.add_node("generate", generation_node)
    g.add_node("validate", validation_node)
    g.add_node("increment", increment_retry)
    g.add_node("refine", refinement_node)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "validate")
    g.add_conditional_edges(
        "validate",
        should_retry,
        {"generate": "increment", "refine": "refine"}
    )
    g.add_edge("increment", "generate")
    g.add_edge("refine", END)
    return g.compile()


pipeline = build_graph()