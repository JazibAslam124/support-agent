
from langchain_core.tools import tool

from support_agent.db import get_account, get_order


@tool
def look_up_order(customer_id: str) -> dict:
    """Look up the most recent order for a customer by customer_id."""
    order = get_order(customer_id)
    return order if order else {"error": "no order found"}


@tool
def check_account_status(customer_id: str) -> dict:
    """Check billing/account status for a customer by customer_id."""
    account = get_account(customer_id)
    return account if account else {"error": "no account found"}