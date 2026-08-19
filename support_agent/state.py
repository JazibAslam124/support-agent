from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SupportState(TypedDict):
    # Conversation history. add_messages appends new messages and also
    # knows how to handle message updates/deletes -- see LangGraph docs
    # if you're curious how the reducer works internally.
    messages: Annotated[list[BaseMessage], add_messages]

    # Set by customer at session start (in a real system this would come
    # from auth, not user input).
    customer_id: str

    # Set by the classify_issue node. One of: "billing", "technical",
    # "refund", or None before classification has happened.
    issue_type: str | None

    # Set by whichever specialist agent handles the issue.
    resolution: str | None

    # Only used on the refund path.
    refund_amount: float | None
    refund_approved: bool | None

    # Bumped whenever a node's LLM/tool call fails. Read by the
    # conditional edge after each specialist to decide retry vs.
    # fallback-to-human.
    error_count: int
