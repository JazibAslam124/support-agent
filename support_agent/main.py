
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from support_agent.graph import graph

load_dotenv()


def run():
    config = {"configurable": {"thread_id": "demo-customer-1"}}

    customer_message = input("Customer message: ")

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=customer_message)],
            "customer_id": "demo-customer-1",
            "issue_type": None,
            "resolution": None,
            "refund_amount": None,
            "refund_approved": None,
            "error_count": 0,
        },
        config,
    )

    # If the graph hit interrupt(), execution paused and result will
    # contain the interrupt payload instead of a normal final state.
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n--- PAUSED: {payload} ---")
        staff_input = input("Staff decision (approve/reject): ")

        # Resuming re-enters the SAME graph run from exactly where it
        # paused -- state isn't recomputed, it's picked back up.
        result = graph.invoke(Command(resume=staff_input), config)

    print("\nFinal resolution:", result.get("resolution"))


if __name__ == "__main__":
    run()
