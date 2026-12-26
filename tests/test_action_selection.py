import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import Classification, Review, build_graph

TICKET = {
    "ticket_id": "exchange-1", "sender": "customer@example.com", "subject": "Exchange request",
    "body": "Can I exchange my unworn beanie for a different color?",
}
CONFIG = {"configurable": {"thread_id": TICKET["ticket_id"]}}
POLICY = {"id": "exchange#2", "text": "Unworn color exchanges are free within 30 days of delivery."}
ROUTINE_REPLY = "You can exchange your beanie at no charge within 30 days of delivery."
CLARIFICATION = "When was your beanie delivered?"


def tool_turn(name, args, call_id, *, content=""):
    return AIMessage(content=content, tool_calls=[{"name": name, "args": args, "id": call_id}])


def lookup(query, call_id="search-1", *, content=""):
    return tool_turn("search_kb", {"query": query}, call_id, content=content)


def review_result(*, missing=None):
    return Review(verdict="pass", notes="Fixture review", unsupported_claims=[], missing_evidence=missing or [])


@pytest.fixture
def stub_run(stub_model):
    def create(turns, *, passages=(), reviews=(), max_turns=4):
        reviewer = AsyncMock(side_effect=reviews)
        model = stub_model({
            Classification: AsyncMock(return_value=Classification(
                category="returns_exchange", priority="normal", confidence=0.95,
            )),
            Review: reviewer,
        }, turns)
        search_results = iter(passages)

        async def search(call):
            return ToolMessage(content=json.dumps(next(search_results)), tool_call_id=call["id"])

        search_mock = AsyncMock(side_effect=search)
        history = AsyncMock(return_value=ToolMessage(content="No history.", tool_call_id="history"))
        record = AsyncMock()
        tools = [SimpleNamespace(name=name, ainvoke=invoke) for name, invoke in (
            ("search_kb", search_mock), ("get_customer_history", history), ("record_decision", record),
        )]
        graph = build_graph(tools, model, InMemorySaver(), max_tool_iters=max_turns)
        return SimpleNamespace(graph=graph, selections=model.selections, review=reviewer,
                               search=search_mock, history=history, record=record)

    return create


@pytest.mark.parametrize(("body", "turns", "actions", "needed_queries", "reply"), [
    pytest.param(
        "What is your policy for exchanging a beanie for a different color?",
        [lookup("color exchange rules"), AIMessage(content=ROUTINE_REPLY)],
        ["look_up_policy", "draft"], ["color exchange rules"], ROUTINE_REPLY, id="policy-question",
    ),
    pytest.param(
        "Can you confirm that my unworn beanie qualifies for a color exchange?",
        [tool_turn("request_missing_detail", {"detail": "delivery date"}, "detail"),
         AIMessage(content=CLARIFICATION)],
        ["request_missing_detail"], [], CLARIFICATION, id="customer-has-missing-detail",
    ),
    pytest.param(
        "Two agents gave different decisions about my exchange exception. Please review my case.",
        [tool_turn("escalate", {"reason": "A human must verify the order records."}, "escalate")],
        ["escalate"], [], None, id="human-needed",
    ),
    pytest.param(
        "Can I exchange a beanie that I bought on clearance?",
        [AIMessage(content=ROUTINE_REPLY)], ["draft"], [], None, id="draft-with-no-policy",
    ),
])
def test_labeled_actions_and_unnecessary_lookups(stub_run, body, turns, actions, needed_queries, reply):
    run = stub_run(turns, passages=[[POLICY]] * len(needed_queries), reviews=[review_result()])
    result = asyncio.run(run.graph.ainvoke({"ticket": {**TICKET, "body": body}}, CONFIG))

    assert result["actions"] == actions
    queries = [call.args[0]["args"]["query"] for call in run.search.await_args_list]
    assert queries == needed_queries
    unnecessary_calls = len(queries) - len(needed_queries) + run.history.await_count
    assert unnecessary_calls == 0
    if reply is None:
        assert "__interrupt__" in result
        run.record.assert_not_awaited()
    else:
        assert result["final_action"] == "auto_sent"
        run.record.assert_awaited_once()
        assert run.record.await_args.args[0]["args"]["body"] == reply


@pytest.mark.parametrize("resolved", [True, False], ids=["found", "still-missing"])
def test_exactly_one_followup_lookup_for_missing_evidence(stub_run, resolved):
    first = {"id": "exchange#1", "text": "Agents can arrange color exchanges."}
    missing = ["The delivery window for a free color exchange"]
    run = stub_run(
        [lookup("exchange policy"), AIMessage(content=ROUTINE_REPLY),
         lookup("delivery window for free color exchange", "targeted"), AIMessage(content=ROUTINE_REPLY)],
        passages=[[first], [POLICY] if resolved else []],
        reviews=[review_result(missing=missing), review_result(missing=[] if resolved else missing)],
    )
    result = asyncio.run(run.graph.ainvoke({"ticket": TICKET}, CONFIG))

    assert run.search.await_count == 2
    assert run.search.await_args.args[0]["args"]["query"] == "delivery window for free color exchange"
    run.history.assert_not_awaited()
    assert result["actions"] == ["look_up_policy", "draft", "look_up_policy", "draft"]
    assert "Missing evidence: " + json.dumps(missing) in run.selections.await_args_list[2].args[0][1].content
    assert result["evidence"] == ([first, POLICY] if resolved else [first])
    if resolved:
        assert result["final_action"] == "auto_sent"
        run.record.assert_awaited_once()
    else:
        assert "__interrupt__" in result
        assert result["review_verdict"] == "pass"
        assert result["unsupported_claims"] == [] and result["missing_evidence"] == missing
        assert result["gate_decision"] == "escalate"
        run.record.assert_not_awaited()


@pytest.mark.parametrize(("last_turn", "reason"), [
    pytest.param(AIMessage(content=" \n\t"), "empty reply", id="empty"),
    pytest.param(lookup("run another lookup", "last", content="I will send you a free replacement."),
                 "final turn", id="tool-request-with-text-on-final-turn"),
    pytest.param(AIMessage(content=[
        {"type": "text", "text": ROUTINE_REPLY},
        {"type": "tool_use", "name": "search_kb", "input": {"query": "clearance"}, "id": "raw"},
    ]), "unhandled content", id="unparsed-tool-request-with-text"),
])
def test_incomplete_turn_never_becomes_a_reply(stub_run, last_turn, reason):
    run = stub_run([lookup("exchange policy"), last_turn], passages=[[POLICY]], max_turns=2)

    async def invoke_and_resume():
        result = await run.graph.ainvoke({"ticket": TICKET}, CONFIG)
        assert result["draft"] == ""
        assert reason in result["__interrupt__"][0].value["reason"]
        resumed = await run.graph.ainvoke(Command(resume={"decision": "approve"}), CONFIG)
        assert "__interrupt__" in resumed

    asyncio.run(invoke_and_resume())
    run.search.assert_awaited_once()
    run.history.assert_not_awaited()
    run.review.assert_not_awaited()
    run.record.assert_not_awaited()


def test_lookup_budget_blocks_a_third_lookup(stub_run):
    run = stub_run(
        [lookup("exchange policy"), lookup("delivery window", "second"), lookup("clearance exception", "third")],
        passages=[[], []],
    )
    result = asyncio.run(run.graph.ainvoke({"ticket": TICKET}, CONFIG))

    assert "lookup budget exhausted" in result["__interrupt__"][0].value["reason"]
    assert run.search.await_count == 2
    run.history.assert_not_awaited()
    run.review.assert_not_awaited()
    run.record.assert_not_awaited()
