import sys
import os

# Fix the path to find the support_agent package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env from the root project directory (not the script directory)
from dotenv import load_dotenv
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(env_path)

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from support_agent.graph import graph

st.set_page_config(page_title="Support Agent", page_icon="🤖")
st.title("🤖 Support Agent")
st.caption("Multi-agent routing + human-in-the-loop refund approval (LangGraph)")

CUSTOMER_ID = "demo-customer-1"
CONFIG = {"configurable": {"thread_id": CUSTOMER_ID}}

# --- session state -----------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text) for display
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None  # payload dict, or None


def _initial_state(message: str) -> dict:
    return {
        "messages": [HumanMessage(content=message)],
        "customer_id": CUSTOMER_ID,
        "issue_type": None,
        "resolution": None,
        "refund_amount": None,
        "refund_approved": None,
        "error_count": 0,
    }


def _handle_result(result: dict):
    """Common handling after any graph.invoke() call: either the graph
    paused (interrupt) or it finished (resolution)."""
    if "__interrupt__" in result:
        st.session_state.pending_interrupt = result["__interrupt__"][0].value
    else:
        st.session_state.pending_interrupt = None
        resolution = result.get("resolution", "(no resolution returned)")
        st.session_state.chat_history.append(("assistant", resolution))


# --- render existing chat history --------------------------------------
for role, text in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(text)

# --- pending approval gate ----------------------------------------------
if st.session_state.pending_interrupt:
    payload = st.session_state.pending_interrupt
    with st.chat_message("assistant"):
        st.warning(
            f"**Approval needed** — refund of "
            f"${payload.get('amount')} for {payload.get('customer_id')}"
        )
        col1, col2 = st.columns(2)
        if col1.button("✅ Approve", use_container_width=True):
            result = graph.invoke(Command(resume="approve"), CONFIG)
            _handle_result(result)
            st.rerun()
        if col2.button("❌ Reject", use_container_width=True):
            result = graph.invoke(Command(resume="reject"), CONFIG)
            _handle_result(result)
            st.rerun()

# --- normal chat input ---------------------------------------------------
else:
    user_input = st.chat_input("Type a support message...")
    if user_input:
        st.session_state.chat_history.append(("user", user_input))
        with st.chat_message("user"):
            st.write(user_input)

        with st.spinner("Routing your request..."):
            result = graph.invoke(_initial_state(user_input), CONFIG)
        _handle_result(result)
        st.rerun()

with st.sidebar:
    st.subheader("Debug: thread state")
    st.caption(f"thread_id: `{CUSTOMER_ID}`")
    if st.button("Reset conversation"):
        st.session_state.chat_history = []
        st.session_state.pending_interrupt = None
        st.rerun()