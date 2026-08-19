"""
Minimal eval suite for classify_issue.

Run:
    pytest tests/test_classification.py -v

This is intentionally small -- 10 cases is enough to catch a broken
prompt or a regression, not a rigorous benchmark. The point is having
*any* automated check on the LLM's classification behavior, since
that's the thing most tutorial projects skip and most job postings
explicitly ask about ("have you evaluated your agent?").

Requires GROQ_API_KEY to be set -- these are real LLM calls, not
mocks. That's a deliberate tradeoff: mocking the LLM would make the
test fast and free, but it would stop testing the thing you actually
care about, which is whether the PROMPT classifies correctly.
"""

import os

import pytest
from langchain_core.messages import HumanMessage

from support_agent.nodes import classify_issue

pytestmark = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"), reason="requires GROQ_API_KEY"
)

CASES = [
    ("I was charged twice for my subscription this month", "billing"),
    ("The app crashes every time I open the settings page", "technical"),
    ("I'd like my money back for the order I never received", "refund"),
    ("Can you update my card on file?", "billing"),
    ("Getting a 500 error when I try to log in", "technical"),
    ("This product broke after two days, I want a refund", "refund"),
    ("Why is my invoice higher than last month?", "billing"),
    ("The mobile app won't sync with my desktop", "technical"),
    ("Please cancel my order and refund the payment", "refund"),
    ("I can't reset my password, the email never arrives", "technical"),
]


@pytest.mark.parametrize("message,expected", CASES)
def test_classification(message, expected):
    state = {"messages": [HumanMessage(content=message)], "error_count": 0}
    result = classify_issue(state)
    assert result["issue_type"] == expected, (
        f"'{message}' -> got {result['issue_type']!r}, expected {expected!r}"
    )
