

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel

from support_agent.graph import graph

load_dotenv()

app = FastAPI(title="Support Agent API")


class ChatRequest(BaseModel):
    customer_id: str
    message: str


class ApproveRequest(BaseModel):
    customer_id: str
    decision: str  # "approve" or "reject"


def _config_for(customer_id: str) -> dict:
    return {"configurable": {"thread_id": customer_id}}


@app.post("/chat")
def chat(req: ChatRequest):
    config = _config_for(req.customer_id)
    result = graph.invoke(
        {
            "messages": [HumanMessage(content=req.message)],
            "customer_id": req.customer_id,
            "issue_type": None,
            "resolution": None,
            "refund_amount": None,
            "refund_approved": None,
            "error_count": 0,
        },
        config,
    )

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return {"status": "pending_approval", "detail": payload}

    return {"status": "resolved", "resolution": result.get("resolution")}


@app.post("/approve")
def approve(req: ApproveRequest):
    config = _config_for(req.customer_id)
    result = graph.invoke(Command(resume=req.decision), config)
    return {"status": "resolved", "resolution": result.get("resolution")}
