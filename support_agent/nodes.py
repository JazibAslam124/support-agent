"""
Nodes are plain functions: (state) -> partial state update.

Uses Groq for LLM inference. Classification uses a Pydantic schema for
structured output instead of parsing raw text -- this eliminates a real
class of bugs (extra words, punctuation, capitalization) that plain
string parsing is vulnerable to.
"""

import logging

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from typing import Literal

from support_agent.state import SupportState
from support_agent.tools import check_account_status, look_up_order

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(funcName)s] %(message)s")
logger = logging.getLogger(__name__)

# Free Groq API key from https://console.groq.com
# Groq deprecated the Llama chat model lineup -- openai/gpt-oss-20b is
# their current recommended general-purpose model as of Aug 2026.
llm = ChatGroq(model="openai/gpt-oss-20b")

MAX_RETRIES = 2


# ---------------------------------------------------------------------
# Structured output schema for classification. Using Literal restricts
# the model to exactly these three values at the schema level -- no
# string parsing, no punctuation stripping, no guesswork.
# ---------------------------------------------------------------------
class IssueClassification(BaseModel):
    """The category of a customer support issue."""
    issue_type: Literal["billing", "technical", "refund"] = Field(
        description="The category that best matches the customer's message"
    )


def classify_issue(state: SupportState) -> dict:
    last_message = state["messages"][-1].content

    system = SystemMessage(
        content=(
            "Classify the customer's message into the correct category "
            "based on what they're asking about."
        )
    )
    try:
        structured_llm = llm.with_structured_output(IssueClassification)
        result = structured_llm.invoke([system, ("human", last_message)])
        logger.info("Classified as: %s", result.issue_type)
        return {"issue_type": result.issue_type}

    except Exception as e:
        logger.error("Classification failed: %s: %s", type(e).__name__, e)
        return {"issue_type": None, "error_count": state.get("error_count", 0) + 1}


def route_after_classification(state: SupportState) -> str:
    issue_type = state.get("issue_type")
    if issue_type == "billing":
        return "billing_agent"
    if issue_type == "technical":
        return "technical_agent"
    if issue_type == "refund":
        return "refund_agent"
    return "fallback"


def route_after_specialist(state: SupportState) -> str:
    """
    Decides what happens after a specialist agent runs.

    - If the agent produced a real resolution, we're done.
    - If it failed (no resolution) and we haven't hit MAX_RETRIES yet,
      loop back to the SAME node to try again.
    - If it's failed too many times, escalate to a human via fallback.
    """
    if state.get("resolution") is not None:
        return "end"
    if state.get("error_count", 0) <= MAX_RETRIES:
        return "retry"
    return "fallback"


def _run_tool_using_agent(state: SupportState, system_prompt: str, tools: list) -> dict:
    llm_with_tools = llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    # Tell the model the real customer_id explicitly, instead of letting
    # it guess one from conversation text -- this is what was causing
    # tool calls to silently return "no account found" earlier.
    system = SystemMessage(
        content=(
            f"{system_prompt}\n\n"
            f"The current customer's ID is exactly: {state['customer_id']}. "
            f"Always use this exact ID when calling tools -- never guess "
            f"or invent a different one."
        )
    )

    try:
        response = llm_with_tools.invoke([system, *state["messages"]])

        messages_out = [response]
        if response.tool_calls:
            logger.info("Tool calls: %s", [c["name"] for c in response.tool_calls])
            for call in response.tool_calls:
                result = tool_map[call["name"]].invoke(call["args"])
                logger.info("Tool result: %s", result)
                messages_out.append(
                    ToolMessage(content=str(result), tool_call_id=call["id"])
                )
            final = llm_with_tools.invoke([system, *state["messages"], *messages_out])
            messages_out.append(final)
            resolution = final.content
        else:
            logger.info("No tool call needed, direct response")
            resolution = response.content

        return {"messages": messages_out, "resolution": resolution}

    except Exception as e:
        logger.error("Agent call failed: %s: %s", type(e).__name__, e)
        return {"error_count": state.get("error_count", 0) + 1}


def billing_agent(state: SupportState) -> dict:
    return _run_tool_using_agent(
        state,
        system_prompt=(
            "You are a billing support specialist. Use check_account_status "
            "to look up real account details before answering. Be concise. "
            "Only state facts returned by the tool -- never invent details "
            "like plan features, charges, or upgrade reasons that weren't "
            "in the tool's result. If the tool doesn't explain something "
            "(like why a bill changed), say you don't have that detail "
            "rather than guessing."
        ),
        tools=[check_account_status],
    )


def technical_agent(state: SupportState) -> dict:
    return _run_tool_using_agent(
        state,
        system_prompt=(
            "You are a technical support specialist. Use look_up_order if "
            "the issue might be order-related. Give clear troubleshooting "
            "steps. Only state facts returned by the tool -- never invent "
            "details like dates, tracking numbers, or carrier names that "
            "weren't in the tool's result."
        ),
        tools=[look_up_order],
    )


def refund_agent(state: SupportState) -> dict:
    proposed_amount = 49.99

    decision = interrupt(
        {
            "question": "Approve this refund?",
            "customer_id": state["customer_id"],
            "amount": proposed_amount,
        }
    )

    approved = decision == "approve"
    message = (
        f"Refund of ${proposed_amount} approved and processed."
        if approved
        else f"Refund of ${proposed_amount} was not approved by support staff."
    )
    return {
        "messages": [AIMessage(content=message)],
        "refund_amount": proposed_amount,
        "refund_approved": approved,
        "resolution": message,
    }


def fallback(state: SupportState) -> dict:
    message = (
        "I wasn't able to resolve this automatically. I'm escalating "
        "your case to a human support agent, who will follow up shortly."
    )
    return {
        "messages": [AIMessage(content=message)],
        "resolution": message,
    }