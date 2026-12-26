import asyncio
from contextlib import closing
import sqlite3
from unittest.mock import AsyncMock

import pytest
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from agent.graph import Classification, Review, build_graph
from eval.runtime import eval_tools

UNKNOWN = {"category": "payment_dispute", "priority": "high", "confidence": 0.99}
TICKET = {
    "ticket_id": "T-unknown-category", "sender": "buyer@example.com",
    "subject": "Extra charge", "body": "My card shows two charges for the same order.",
}
CONFIG = {"configurable": {"thread_id": TICKET["ticket_id"]}}


def test_classification_schema_rejects_unknown_category():
    with pytest.raises(ValidationError, match="category"):
        Classification(**UNKNOWN)


@pytest.mark.parametrize("starting_point", ("classified", "parser_error", "saved_send"))
def test_high_confidence_unknown_category_cannot_queue_reply(tmp_path, stub_model, starting_point):
    classifier = AsyncMock(return_value=Classification.model_construct(**UNKNOWN))
    if starting_point == "parser_error":
        classifier.side_effect = OutputParserException("Unknown category")
    reviewer = AsyncMock()
    model = stub_model({Classification: classifier, Review: reviewer})
    db = tmp_path / "triage.db"

    async def run():
        async with eval_tools(db) as tools:
            graph = build_graph(tools, model, InMemorySaver())
            if starting_point == "saved_send":
                await graph.aupdate_state(CONFIG, {
                    "ticket": TICKET, **UNKNOWN, "gate_decision": "send", "review_verdict": "pass",
                    "draft": "I can help with this order.",
                    "evidence": [{"id": "shipping#1", "text": "Support can assist with delivery."}],
                }, as_node="gate")
                return await graph.ainvoke(None, CONFIG)
            return await graph.ainvoke({"ticket": TICKET}, CONFIG)

    result = asyncio.run(run())
    assert result["__interrupt__"][0].value["reason"] == "invalid model classification"
    model.selections.assert_not_awaited()
    reviewer.assert_not_awaited()
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 0
