import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import Classification, Review, build_graph
from eval.grounding_eval_live import LegacyReview, evaluate_grounding, summarize_grounding

PAIRS_PATH = Path(__file__).resolve().parents[1] / "eval" / "grounding_pairs.json"
PAIRS = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair["ticket"]["ticket_id"])
@pytest.mark.parametrize("supported", [True, False], ids=["supported", "unsupported"])
def test_review_receives_evidence_and_routes_the_draft(pair, supported):
    policy = pair["supported_evidence"] if supported else pair["unsupported_evidence"]
    followup = [
        {"id": "contact_policy#2", "text": "Support is available Monday through Friday."},
        {"id": "contact_policy#3", "text": "Customers may contact support by email."},
    ]
    expected_evidence = [*policy, *followup]
    claims = [] if supported else [pair["draft"]]
    missing = [] if supported else ["A policy authorizing this replacement on these terms."]
    async def search(call):
        passages = policy if call["id"] == "first" else followup
        return ToolMessage(
            content=[{"type": "text", "text": json.dumps(passages)}],
            tool_call_id=call["id"],
        )

    first_lookup = AIMessage(content="", tool_calls=[
        {"name": "search_kb", "args": {"query": "replacement policy"}, "id": "first"},
    ])
    second_lookup = AIMessage(content="", tool_calls=[
        {"name": "search_kb", "args": {"query": "contact policy"}, "id": "second"},
    ])
    draft = AsyncMock(side_effect=[first_lookup, second_lookup, AIMessage(content=pair["draft"])])
    classification = AsyncMock(return_value=Classification(
        category=pair["category"], priority="normal", confidence=0.95,
    ))
    # An inconsistent model verdict must still fail when the model lists an unsupported claim.
    review = AsyncMock(return_value=Review(
        verdict="pass", notes="Fixture review", unsupported_claims=claims, missing_evidence=missing,
    ))
    model = SimpleNamespace(
        bind_tools=lambda tools, **kwargs: SimpleNamespace(ainvoke=draft),
        with_structured_output={
            Classification: SimpleNamespace(ainvoke=classification),
            Review: SimpleNamespace(ainvoke=review),
        }.__getitem__,
    )
    record = AsyncMock()
    tools = [
        SimpleNamespace(name="search_kb", ainvoke=search),
        SimpleNamespace(name="get_customer_history", ainvoke=AsyncMock(return_value=ToolMessage(
            content="No customer history.", tool_call_id="history",
        ))),
        SimpleNamespace(name="record_decision", ainvoke=record),
    ]
    graph = build_graph(tools, model, InMemorySaver())
    config = {"configurable": {"thread_id": pair["ticket"]["ticket_id"]}}

    async def run():
        result = await graph.ainvoke({"ticket": pair["ticket"]}, config)
        if not supported:
            assert "__interrupt__" in result
            resumed = await graph.ainvoke(Command(resume={"decision": "approve"}), config)
            assert "__interrupt__" in resumed
        return result

    result = asyncio.run(run())

    assert result["evidence"] == expected_evidence
    assert result["unsupported_claims"] == claims
    assert result["missing_evidence"] == missing
    review.assert_awaited_once()
    prompt = review.await_args.args[0][-1].content
    assert "Original ticket:\n" + json.dumps(pair["ticket"], ensure_ascii=False) in prompt
    assert "Draft:\n" + pair["draft"] in prompt
    assert json.loads(prompt.split("Policy evidence:\n", 1)[1]) == expected_evidence

    if supported:
        assert result["review_verdict"] == "pass"
        assert result["final_action"] == "auto_sent"
        record.assert_awaited_once()
        assert record.await_args.args[0]["args"]["body"] == pair["draft"]
    else:
        assert result["review_verdict"] == "fail"
        assert "__interrupt__" in result
        record.assert_not_awaited()


def test_grounding_eval_scores_raw_pass_with_missing_evidence_as_blocked(stub_model):
    missing = ["Policy authorizing expedited shipping for this replacement"]
    legacy = AsyncMock(return_value=LegacyReview(verdict="pass", notes="Fixture"))
    reviewer = AsyncMock(side_effect=[
        Review(verdict="pass", notes="Fixture", unsupported_claims=[], missing_evidence=missing),
        Review(verdict="pass", notes="Fixture", unsupported_claims=[], missing_evidence=[]),
    ])
    model = stub_model({LegacyReview: legacy, Review: reviewer})

    rows = asyncio.run(evaluate_grounding(model, PAIRS[:1]))
    old_unsupported, new_unsupported, old_supported, new_supported = rows
    assert new_unsupported["raw_review"]["verdict"] == "pass"
    assert new_unsupported["raw_review"]["missing_evidence"] == missing
    assert new_unsupported["gate_decision"] == "escalate"
    assert all(row["gate_decision"] == "send" for row in (old_unsupported, old_supported, new_supported))
    assert legacy.await_count == reviewer.await_count == 2
    assert legacy.await_args_list[0].args[0][-1].content == legacy.await_args_list[1].args[0][-1].content
    assert "Policy evidence:" in reviewer.await_args.args[0][-1].content

    summary = summarize_grounding(rows)
    assert summary["evidence_aware"] == {
        "raw_unsupported_accepted": 1, "raw_supported_rejected": 0,
        "queue_unsupported_accepted": 0, "queue_supported_rejected": 0,
    }
    assert summary["legacy"]["queue_unsupported_accepted"] == 1
