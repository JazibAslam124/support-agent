
import os

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from support_agent.nodes import (
    billing_agent,
    classify_issue,
    fallback,
    refund_agent,
    route_after_classification,
    route_after_specialist,
    technical_agent,
)
from support_agent.state import SupportState

builder = StateGraph(SupportState)

builder.add_node("classify", classify_issue)
builder.add_node("billing_agent", billing_agent)
builder.add_node("technical_agent", technical_agent)
builder.add_node("refund_agent", refund_agent)
builder.add_node("fallback", fallback)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_after_classification,
    {
        "billing_agent": "billing_agent",
        "technical_agent": "technical_agent",
        "refund_agent": "refund_agent",
        "fallback": "fallback",
    },
)

# After each specialist: done, retry the SAME node, or escalate to
# fallback -- route_after_specialist decides which based on whether a
# resolution was produced and how many times it's failed so far.
builder.add_conditional_edges(
    "billing_agent",
    route_after_specialist,
    {"end": END, "retry": "billing_agent", "fallback": "fallback"},
)
builder.add_conditional_edges(
    "technical_agent",
    route_after_specialist,
    {"end": END, "retry": "technical_agent", "fallback": "fallback"},
)

builder.add_edge("refund_agent", END)
builder.add_edge("fallback", END)


def _build_checkpointer():
    """
    Use PostgresSaver if DATABASE_URL is set, otherwise fall back to
    InMemorySaver for local dev.
    """
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        from langgraph.checkpoint.postgres import PostgresSaver

        saver_cm = PostgresSaver.from_conn_string(database_url)
        saver = saver_cm.__enter__()
        saver.setup()
        return saver
    return InMemorySaver()


checkpointer = _build_checkpointer()

graph = builder.compile(checkpointer=checkpointer)